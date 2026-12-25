from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

RequirementStatus = Literal["provided", "missing", "conditional", "unresolved"]


class Citation(BaseModel):
    doc_id: str
    section_id: str
    page: int = Field(ge=1)
    quote: str
    pack_version: str


class FactDependency(BaseModel):
    fact: str
    equals: bool | str


class RequiredFactSpec(BaseModel):
    id: str
    question: str
    prompt_hint: str
    mandatory: bool = True
    depends_on: FactDependency | None = None
    section_id: str
    page: int = Field(ge=1)


class RequirementSpec(BaseModel):
    requirement_id: str
    label: str
    mandatory: bool = True
    fact_key: str
    conditional_fact_key: str | None = None
    ambiguous_if_requested_without_cert: bool = False
    section_id: str
    page: int = Field(ge=1)


class DocumentSpec(BaseModel):
    document_id: str
    name: str
    mandatory: bool = True
    fact_key: str
    conditional_on_fact: str | None = None
    section_id: str
    page: int = Field(ge=1)


class JourneyConfig(BaseModel):
    journey_id: str
    title: str
    pack_id: str
    pack_version: str
    is_synthetic_fixture: bool = False
    pathway_id: str
    pathway_name: str
    referral_channel: str
    out_of_authority_keywords: list[str] = Field(default_factory=list)
    ambiguous_triggers: list[str] = Field(default_factory=list)
    required_facts: list[RequiredFactSpec]
    requirements: list[RequirementSpec]
    documents: list[DocumentSpec]


class RequirementResult(BaseModel):
    requirement_id: str
    label: str
    mandatory: bool
    status: RequirementStatus
    reason: str
    source_citations: list[Citation] = Field(min_length=1)


class DocumentChecklistItem(BaseModel):
    document_id: str
    name: str
    status: RequirementStatus
    note: str | None = None
    source_citations: list[Citation] = Field(min_length=1)


class EvaluationSnapshot(BaseModel):
    requirement_statuses: list[RequirementResult]
    document_checklist: list[DocumentChecklistItem]
    missing_items: list[str]
    unresolved_items: list[str]
    next_fact_to_ask: RequiredFactSpec | None = None
    facts_snapshot: dict[str, Any] = Field(default_factory=dict)
