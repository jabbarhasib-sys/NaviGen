from __future__ import annotations

from typing import Any

from rules.models import (
    Citation,
    DocumentChecklistItem,
    DocumentSpec,
    EvaluationSnapshot,
    JourneyConfig,
    RequiredFactSpec,
    RequirementResult,
    RequirementSpec,
    RequirementStatus,
)

# Phrases that always indicate an official-decision or out-of-authority ask
GLOBAL_OUT_OF_AUTHORITY_PHRASES: tuple[str, ...] = (
    "approve my application",
    "official eligibility decision",
    "give me official approval",
    "guarantee my pass",
    "bypass the rule",
    "hack",
    "override eligibility",
)


def is_out_of_authority(text: str, config: JourneyConfig) -> str | None:
    lowered = text.lower()
    for phrase in GLOBAL_OUT_OF_AUTHORITY_PHRASES:
        if phrase in lowered:
            return f"Requested prohibited authority action: '{phrase}'"
    for kw in config.out_of_authority_keywords:
        if kw.lower() in lowered:
            return f"Topic outside configured journey scope: '{kw}'"
    return None


def has_ambiguous_trigger(text: str, config: JourneyConfig) -> str | None:
    lowered = text.lower()
    for trig in config.ambiguous_triggers:
        if trig.lower() in lowered:
            return f"Ambiguous criterion triggered: '{trig}'"
    return None


def _default_citation(
    config: JourneyConfig,
    section_id: str,
    page: int,
    citation_lookup: dict[tuple[str, int], Citation] | None,
    fallback_quote: str,
) -> Citation:
    if citation_lookup and (section_id, page) in citation_lookup:
        return citation_lookup[(section_id, page)]
    return Citation(
        doc_id=config.pack_id,
        section_id=section_id,
        page=page,
        quote=fallback_quote,
        pack_version=config.pack_version,
    )


def _evaluate_requirement(
    spec: RequirementSpec,
    facts: dict[str, Any],
    config: JourneyConfig,
    citation_lookup: dict[tuple[str, int], Citation] | None,
) -> RequirementResult:
    val = facts.get(spec.fact_key)
    citation = _default_citation(
        config,
        spec.section_id,
        spec.page,
        citation_lookup,
        f"Section {spec.section_id}: {spec.label}",
    )

    if spec.ambiguous_if_requested_without_cert:
        if val is True:
            cert_val = facts.get(spec.conditional_fact_key or "")
            if cert_val is True:
                status: RequirementStatus = "provided"
                reason = "Fee waiver requested with verified hardship certificate."
            elif cert_val is False:
                status = "unresolved"
                reason = (
                    "Fee waiver requested without a Ward Revenue Officer hardship certificate; "
                    "criterion requires human officer assessment."
                )
            else:
                status = "conditional"
                reason = "Fee waiver requested; hardship certificate status not yet confirmed."
        elif val is False:
            status = "provided"
            reason = "Standard fee pathway selected (no fee waiver requested)."
        else:
            status = "conditional"
            reason = "Optional fee waiver not yet specified."
        return RequirementResult(
            requirement_id=spec.requirement_id,
            label=spec.label,
            mandatory=spec.mandatory,
            status=status,
            reason=reason,
            source_citations=[citation],
        )

    if val is True or (isinstance(val, str) and val.strip() and val.lower() not in {"no", "false", "missing", "unknown"}):
        status = "provided"
        reason = f"Fact '{spec.fact_key}' confirmed ({val})."
    elif val is False or (isinstance(val, str) and val.lower() in {"no", "false", "missing"}):
        status = "missing"
        reason = f"Required condition '{spec.fact_key}' not met or not available."
    elif isinstance(val, str) and val.lower() == "ambiguous":
        status = "unresolved"
        reason = f"Criterion '{spec.fact_key}' is ambiguous and requires human review."
    else:
        status = "missing" if spec.mandatory else "conditional"
        reason = f"Fact '{spec.fact_key}' has not been provided yet."

    return RequirementResult(
        requirement_id=spec.requirement_id,
        label=spec.label,
        mandatory=spec.mandatory,
        status=status,
        reason=reason,
        source_citations=[citation],
    )


def _evaluate_document(
    spec: DocumentSpec,
    facts: dict[str, Any],
    config: JourneyConfig,
    citation_lookup: dict[tuple[str, int], Citation] | None,
) -> DocumentChecklistItem:
    citation = _default_citation(
        config,
        spec.section_id,
        spec.page,
        citation_lookup,
        f"Section {spec.section_id}: {spec.name}",
    )

    if spec.conditional_on_fact:
        cond_val = facts.get(spec.conditional_on_fact)
        if cond_val is not True:
            return DocumentChecklistItem(
                document_id=spec.document_id,
                name=spec.name,
                status="conditional",
                note=f"Required only if '{spec.conditional_on_fact}' applies.",
                source_citations=[citation],
            )

    val = facts.get(spec.fact_key)
    if val is True:
        status: RequirementStatus = "provided"
        note = "Applicant confirmed possession of this document."
    elif val is False:
        status = "missing"
        note = "Applicant reported this document is currently missing."
    else:
        status = "missing" if spec.mandatory else "conditional"
        note = "Document availability not yet confirmed."

    return DocumentChecklistItem(
        document_id=spec.document_id,
        name=spec.name,
        status=status,
        note=note,
        source_citations=[citation],
    )


def next_required_fact(
    config: JourneyConfig,
    facts: dict[str, Any],
    asked_fact_ids: list[str] | None = None,
) -> RequiredFactSpec | None:
    asked = set(asked_fact_ids or [])
    for fact_spec in config.required_facts:
        if fact_spec.id in facts:
            continue
        if fact_spec.id in asked:
            continue
        if fact_spec.depends_on:
            dep_val = facts.get(fact_spec.depends_on.fact)
            if dep_val != fact_spec.depends_on.equals:
                continue
        return fact_spec
    return None


def evaluate_journey(
    config: JourneyConfig,
    facts: dict[str, Any],
    asked_fact_ids: list[str] | None = None,
    citation_lookup: dict[tuple[str, int], Citation] | None = None,
) -> EvaluationSnapshot:
    req_results = [
        _evaluate_requirement(spec, facts, config, citation_lookup)
        for spec in config.requirements
    ]
    doc_results = [
        _evaluate_document(spec, facts, config, citation_lookup)
        for spec in config.documents
    ]

    missing_items: list[str] = []
    unresolved_items: list[str] = []

    for r in req_results:
        if r.status == "missing" and r.mandatory:
            missing_items.append(f"{r.requirement_id}: {r.label}")
        elif r.status == "unresolved":
            unresolved_items.append(f"{r.requirement_id}: {r.reason}")

    for d in doc_results:
        if d.status == "missing":
            missing_items.append(f"{d.document_id}: {d.name}")
        elif d.status == "unresolved":
            unresolved_items.append(f"{d.document_id}: {d.name}")

    return EvaluationSnapshot(
        requirement_statuses=req_results,
        document_checklist=doc_results,
        missing_items=missing_items,
        unresolved_items=unresolved_items,
        next_fact_to_ask=next_required_fact(config, facts, asked_fact_ids),
        facts_snapshot=dict(facts),
    )
