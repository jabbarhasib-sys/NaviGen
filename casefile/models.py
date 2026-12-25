from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

from audit.models import AuditEntry
from rules.models import Citation, DocumentChecklistItem, RequirementResult

TerminalOutcome = Literal["case_file_ready", "refused", "escalated"]


class ReferralSummary(BaseModel):
    reason_code: Literal[
        "ambiguous_criterion",
        "out_of_authority",
        "low_confidence_unresolved",
        "user_requested",
        "unsafe",
    ]
    summary: str
    unresolved_items: list[str]
    collected_facts: dict[str, str]
    recommended_channel: str


class CaseFile(BaseModel):
    schema_version: str = "1.0.0"
    session_id: str
    journey_id: str
    pack_version: str
    is_synthetic_fixture: bool = False
    outcome: TerminalOutcome
    pathway_id: str | None = None
    pathway_name: str | None = None
    disclaimer: str = (
        "Navigation summary only. This system does not make an official "
        "eligibility or service decision."
    )
    requirement_statuses: list[RequirementResult]
    document_checklist: list[DocumentChecklistItem]
    missing_items: list[str]
    next_action: str
    cited_sources: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0)
    referral: ReferralSummary | None = None
    audit_trail: list[AuditEntry]
