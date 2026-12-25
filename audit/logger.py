from __future__ import annotations

import json
import logging
import sys
from typing import Any

import structlog

from audit.models import AuditEntry, AuditEventType

# Approximate per-1M token USD pricing for cost estimation
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o-mini": (0.15, 0.60),
    "mock": (0.0001, 0.0002),
}


def configure_structured_logging(log_level: str = "INFO") -> None:
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, log_level.upper(), logging.INFO),
    )
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def estimate_llm_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    return round((input_tokens * in_price + output_tokens * out_price) / 1_000_000, 8)


class SessionAuditLogger:
    """Emits structured JSON logs with session_id and collects AuditEntry records."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self._logger = structlog.get_logger("navigen.audit").bind(session_id=session_id)

    def record(
        self,
        event_type: AuditEventType,
        node: str,
        *,
        model: str | None = None,
        prompt_version: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        latency_ms: float | None = None,
        estimated_cost_usd: float | None = None,
        audio_ref: str | None = None,
        transcript_raw: str | None = None,
        transcript_confidence: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditEntry:
        clean_meta: dict[str, str | int | float | bool | None] = {}
        if metadata:
            for k, v in metadata.items():
                if isinstance(v, (str, int, float, bool)) or v is None:
                    clean_meta[k] = v
                else:
                    clean_meta[k] = json.dumps(v, default=str)

        entry = AuditEntry(
            session_id=self.session_id,
            event_type=event_type,
            node=node,
            model=model,
            prompt_version=prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            audio_ref=audio_ref,
            transcript_raw=transcript_raw,
            transcript_confidence=transcript_confidence,
            metadata=clean_meta,
        )
        self._logger.info(
            "audit_event",
            event_type=event_type,
            node=node,
            model=model,
            prompt_version=prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            audio_ref=audio_ref,
            transcript_confidence=transcript_confidence,
            metadata=clean_meta,
        )
        return entry
