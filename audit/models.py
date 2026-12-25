from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal
from pydantic import BaseModel, Field

AuditEventType = Literal[
    "stt",
    "state_transition",
    "retrieval",
    "rule_eval",
    "llm_call",
    "refusal",
    "escalation",
    "case_file",
]


class AuditEntry(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    session_id: str
    event_type: AuditEventType
    node: str
    model: str | None = None
    prompt_version: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    estimated_cost_usd: float | None = None
    audio_ref: str | None = None
    transcript_raw: str | None = None
    transcript_confidence: float | None = None
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)
