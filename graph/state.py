from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from audit.models import AuditEntry
from rules.models import Citation, EvaluationSnapshot

GraphNodeName = Literal[
    "INTAKE",
    "CLARIFY",
    "PATHWAY",
    "REQUIREMENTS",
    "MISSING_CHECK",
    "CASE_FILE",
    "REFUSE",
    "ESCALATE",
]


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str
    language: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class SessionState(BaseModel):
    session_id: str
    journey_id: str
    pack_version: str
    current_node: GraphNodeName = "INTAKE"
    terminal_outcome: Literal["case_file_ready", "refused", "escalated"] | None = None

    # Latest turn input
    latest_input_text: str = ""
    latest_input_modality: Literal["text", "audio"] = "text"
    # Idempotency: last processed turn id (prevents double-advance on retries)
    last_turn_id: str | None = None
    latest_language: str = "en-IN"
    latest_audio_ref: str | None = None
    latest_stt_confidence: float | None = None
    awaiting_transcript_confirmation: bool = False
    pending_transcript: str | None = None

    # Clarification tracking
    clarify_turns: int = 0
    pending_question_fact_id: str | None = None
    asked_fact_ids: list[str] = Field(default_factory=list)

    # Extracted & confirmed user facts
    facts: dict[str, Any] = Field(default_factory=dict)

    # Pathway & retrieval
    pathway_id: str | None = None
    pathway_name: str | None = None
    retrieved_citations: list[Citation] = Field(default_factory=list)

    # Deterministic rule evaluation
    evaluation: EvaluationSnapshot | None = None

    # Refusal / Escalation
    refusal_reason: str | None = None
    escalation_reason: str | None = None

    # Output
    assistant_reply: str = ""
    case_file_json: dict[str, Any] | None = None
    messages: list[ConversationMessage] = Field(default_factory=list)
    audit_trail: list[AuditEntry] = Field(default_factory=list)
