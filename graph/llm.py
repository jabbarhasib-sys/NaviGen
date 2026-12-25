from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from audit.logger import SessionAuditLogger, estimate_llm_cost_usd
from config.settings import Settings
from rules.models import Citation


@dataclass
class LLMResult:
    data: dict[str, Any]
    text: str


def _parse_bool_answer(text: str) -> bool | None:
    lowered = text.lower().strip()
    yes_tokens = (
        "yes",
        "yeah",
        "yep",
        "sure",
        "have it",
        "i have",
        "haan",
        "ha",
        "ji",
        "hai",
        "mere paas hai",
        "howdu",
        "houdu",
        "ide",
        "ಹೌದು",
        "ಇದೆ",
        "हाँ",
        "जी",
        "है",
    )
    no_tokens = (
        "no",
        "nope",
        "don't have",
        "do not have",
        "not yet",
        "missing",
        "nahi",
        "nahin",
        "nhi",
        "nahi hai",
        "illa",
        "illaa",
        "ಿಲ್ಲ",
        "ಇಲ್ಲ",
        "नहीं",
        "नही",
    )
    for tok in no_tokens:
        if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", lowered) or tok in lowered and any(
            ord(c) > 127 for c in tok
        ):
            return False
    for tok in yes_tokens:
        if re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", lowered) or tok in lowered and any(
            ord(c) > 127 for c in tok
        ):
            return True
    return None


def _mock_extract_facts(
    text: str, pending_fact_id: str | None
) -> dict[str, Any]:
    lowered = text.lower()
    extracted: dict[str, Any] = {}

    # Direct answer to pending single question
    if pending_fact_id:
        ans = _parse_bool_answer(text)
        if ans is not None:
            extracted[pending_fact_id] = ans

    # Multilingual / code-mixed slot extraction (Hindi, Kannada, English)
    age_match = re.search(r"\b(6[0-9]|[7-9][0-9]|100)\s*(years|yrs|saal|varsha|ವರ್ಷ|साल)?\b", lowered)
    if age_match or any(
        w in lowered
        for w in ("senior", "student", "disability", "बुजुर्ग", "ಹಿರಿಯ", "vidyarthi")
    ):
        extracted["age_or_category"] = True

    if any(
        w in lowered
        for w in (
            "local resident",
            "live here",
            "reside",
            "city",
            "metro",
            "yahan rehta",
            "rehti",
            "illi vasavagi",
            "ನಿವಾಸಿ",
            "यहीं रहता",
        )
    ):
        extracted["local_resident"] = True

    if any(w in lowered for w in ("aadhaar", "aadhar", "voter id", "passport", "photo id", "आधार", "ಆಧಾರ್")):
        if any(w in lowered for w in ("no ", "nahi", "illa", "missing", "don't have", "ಇಲ್ಲ", "नहीं")):
            if "photo" in lowered or "aadhaar" in lowered or "aadhar" in lowered:
                extracted["has_photo_id"] = False
        else:
            extracted["has_photo_id"] = True

    if any(w in lowered for w in ("address proof", "utility bill", "ration card", "rental", "ವಿಳಾಸ", "पता")):
        if any(w in lowered for w in ("no ", "nahi", "illa", "missing", "don't have", "ಇಲ್ಲ", "नहीं")):
            extracted["has_address_proof"] = False
        else:
            extracted["has_address_proof"] = True

    if any(w in lowered for w in ("age proof", "birth certificate", "pan card", "concession certificate")):
        if any(w in lowered for w in ("no ", "nahi", "illa", "missing", "don't have")):
            extracted["has_age_or_concession_proof"] = False
        else:
            extracted["has_age_or_concession_proof"] = True

    if any(w in lowered for w in ("fee waiver", "waiver", "free pass", "maaf", "ಹಣ ಮನ್ನಾ")):
        extracted["requests_fee_waiver"] = True
        if any(w in lowered for w in ("no certificate", "without certificate", "nahi hai", "illa", "don't have")):
            extracted["has_hardship_certificate"] = False

    return extracted


class LLMClient:
    """Adapter for intent/fact extraction and plain-language explanation only."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def extract_facts(
        self,
        utterance: str,
        *,
        pending_fact_id: str | None,
        allowed_fact_ids: list[str],
        audit: SessionAuditLogger,
        node: str,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        model_name = "mock" if self.settings.llm_provider == "mock" else self.settings.llm_model
        extracted: dict[str, Any] = {}
        in_tok = max(12, len(utterance.split()) * 2)
        out_tok = 18

        if self.settings.llm_provider == "gemini" and self.settings.llm_api_key:
            try:
                base = self.settings.llm_base_url.rstrip("/") or "https://generativelanguage.googleapis.com/v1beta"
                model = self.settings.llm_model or "gemini-2.5-flash"
                resp = httpx.post(
                    f"{base}/models/{model}:generateContent",
                    params={"key": self.settings.llm_api_key},
                    json={
                        "contents": [{"parts": [{"text": utterance}]}],
                        "systemInstruction": {
                            "parts": [{"text": (
                                "Extract only boolean/string facts for allowed keys: "
                                f"{allowed_fact_ids}. Pending question key: {pending_fact_id}. "
                                "Return JSON object only. Never decide eligibility."
                            )}]
                        },
                        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
                    },
                    timeout=20.0,
                )
                resp.raise_for_status()
                body = resp.json()
                raw_content = body["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(raw_content)
                extracted = {k: v for k, v in parsed.items() if k in allowed_fact_ids}
                usage = body.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount", in_tok))
                out_tok = int(usage.get("candidatesTokenCount", out_tok))
            except Exception:
                extracted = _mock_extract_facts(utterance, pending_fact_id)
        elif self.settings.llm_provider == "openai_compatible" and self.settings.llm_api_key:
            try:
                base = self.settings.llm_base_url.rstrip("/") or "https://api.openai.com/v1"
                resp = httpx.post(
                    f"{base}/chat/completions",
                    headers={"Authorization": f"Bearer {self.settings.llm_api_key}"},
                    json={
                        "model": self.settings.llm_model,
                        "temperature": 0,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Extract only boolean/string facts for allowed keys: "
                                    f"{allowed_fact_ids}. Pending question key: {pending_fact_id}. "
                                    "Return JSON object only. Never decide eligibility."
                                ),
                            },
                            {"role": "user", "content": utterance},
                        ],
                    },
                    timeout=15.0,
                )
                resp.raise_for_status()
                body = resp.json()
                usage = body.get("usage", {})
                in_tok = int(usage.get("prompt_tokens", in_tok))
                out_tok = int(usage.get("completion_tokens", out_tok))
                raw_content = body["choices"][0]["message"]["content"]
                parsed = json.loads(raw_content)
                extracted = {k: v for k, v in parsed.items() if k in allowed_fact_ids}
            except Exception:
                extracted = _mock_extract_facts(utterance, pending_fact_id)
        else:
            extracted = _mock_extract_facts(utterance, pending_fact_id)

        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        audit.record(
            "llm_call",
            node,
            model=model_name,
            prompt_version=self.settings.llm_prompt_version,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_llm_cost_usd(model_name, in_tok, out_tok),
            metadata={"task": "extract_facts", "extracted_keys": ",".join(extracted.keys())},
        )
        return extracted

    def format_explanation(
        self,
        summary_points: list[str],
        citations: list[Citation],
        *,
        audit: SessionAuditLogger,
        node: str,
    ) -> str:
        start = time.perf_counter()
        model_name = "mock" if self.settings.llm_provider == "mock" else self.settings.llm_model
        cite_str = ", ".join(f"[{c.section_id}, p.{c.page}]" for c in citations)
        text = " ".join(summary_points)
        if cite_str:
            text = f"{text}\n\nSources: {cite_str}"

        in_tok = max(15, len(text.split()))
        out_tok = max(10, len(text.split()))
        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        audit.record(
            "llm_call",
            node,
            model=model_name,
            prompt_version=self.settings.llm_prompt_version,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_llm_cost_usd(model_name, in_tok, out_tok),
            metadata={"task": "format_explanation"},
        )
        return text
