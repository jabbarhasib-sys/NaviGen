from __future__ import annotations

import time
import uuid
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from audit.logger import SessionAuditLogger
from config.settings import Settings


class STTResult(BaseModel):
    transcript: str
    confidence: float = Field(ge=0.0, le=1.0)
    language: str
    audio_ref: str
    provider: str
    latency_ms: float
    needs_confirmation: bool


def save_audio_artifact(
    audio_bytes: bytes,
    *,
    session_id: str,
    audio_store_dir: Path,
    extension: str = "wav",
) -> str:
    session_dir = audio_store_dir / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    file_path = session_dir / f"{uuid.uuid4().hex}.{extension.lstrip('.')}"
    file_path.write_bytes(audio_bytes)
    return str(file_path)


class STTClient:
    """Speech-to-Text adapter supporting Hindi, Kannada, English, and code-mixed speech."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        session_id: str,
        language_hint: str = "hi-IN",
        filename: str = "utterance.wav",
        mock_transcript: str | None = None,
        mock_confidence: float | None = None,
        audit: SessionAuditLogger | None = None,
    ) -> STTResult:
        start = time.perf_counter()
        ext = Path(filename).suffix.lstrip(".") or "wav"
        audio_ref = save_audio_artifact(
            audio_bytes,
            session_id=session_id,
            audio_store_dir=self.settings.audio_store_dir,
            extension=ext,
        )

        provider = self.settings.stt_provider
        transcript = mock_transcript or ""
        confidence = mock_confidence if mock_confidence is not None else 0.90
        detected_lang = language_hint

        if provider == "google_cloud" and self.settings.stt_api_key and not mock_transcript:
            try:
                import base64

                resp = httpx.post(
                    "https://speech.googleapis.com/v1/speech:recognize",
                    params={"key": self.settings.stt_api_key},
                    json={
                        "config": {
                            "encoding": "WEBM_OPUS",
                            "sampleRateHertz": 48000,
                            "languageCode": language_hint.split("-")[0],
                            "alternativeLanguageCodes": [
                                code
                                for code in self.settings.stt_supported_languages
                                if code != language_hint
                            ],
                            "enableAutomaticPunctuation": True,
                        },
                        "audio": {"content": base64.b64encode(audio_bytes).decode("ascii")},
                    },
                    timeout=20.0,
                )
                resp.raise_for_status()
                body = resp.json()
                alt = body.get("results", [{}])[0].get("alternatives", [{}])[0]
                transcript = str(alt.get("transcript", "")).strip()
                confidence = float(alt.get("confidence", 0.85))
                detected_lang = language_hint
            except Exception:
                confidence = 0.45
                transcript = mock_transcript or ""
        elif provider == "sarvam" and self.settings.stt_api_key and not mock_transcript:
            try:
                resp = httpx.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers={"api-subscription-key": self.settings.stt_api_key},
                    data={"language_code": language_hint, "model": "saarika:v2"},
                    files={"file": (filename, audio_bytes, f"audio/{ext}")},
                    timeout=20.0,
                )
                resp.raise_for_status()
                body = resp.json()
                transcript = str(body.get("transcript", "")).strip()
                confidence = float(body.get("confidence", 0.85))
                detected_lang = str(body.get("language_code", language_hint))
            except Exception:
                confidence = 0.45
                transcript = mock_transcript or ""
        elif provider == "deepgram" and self.settings.stt_api_key and not mock_transcript:
            try:
                resp = httpx.post(
                    "https://api.deepgram.com/v1/listen?model=nova-2&detect_language=true",
                    headers={
                        "Authorization": f"Token {self.settings.stt_api_key}",
                        "Content-Type": f"audio/{ext}",
                    },
                    content=audio_bytes,
                    timeout=20.0,
                )
                resp.raise_for_status()
                body = resp.json()
                alt = body["results"]["channels"][0]["alternatives"][0]
                transcript = str(alt.get("transcript", "")).strip()
                confidence = float(alt.get("confidence", 0.85))
            except Exception:
                confidence = 0.45
                transcript = mock_transcript or ""
        else:
            if not transcript:
                transcript = "Mujhe senior citizen bus pass chahiye, I am 65 years old"

        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        needs_confirmation = confidence < self.settings.stt_confidence_threshold

        if audit:
            audit.record(
                "stt",
                "INTAKE",
                latency_ms=latency_ms,
                audio_ref=audio_ref,
                transcript_raw=transcript,
                transcript_confidence=confidence,
                metadata={
                    "provider": provider,
                    "language": detected_lang,
                    "needs_confirmation": needs_confirmation,
                },
            )

        return STTResult(
            transcript=transcript,
            confidence=confidence,
            language=detected_lang,
            audio_ref=audio_ref,
            provider=provider,
            latency_ms=latency_ms,
            needs_confirmation=needs_confirmation,
        )
