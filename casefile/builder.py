from __future__ import annotations

import json
from pathlib import Path

from casefile.models import CaseFile, ReferralSummary, TerminalOutcome
from graph.state import SessionState
from rules.evaluator import evaluate_journey
from rules.models import Citation, JourneyConfig


def _dedupe_citations(citations: list[Citation]) -> list[Citation]:
    seen: set[tuple[str, int]] = set()
    unique: list[Citation] = []
    for c in citations:
        key = (c.section_id, c.page)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def build_case_file(
    *,
    state: SessionState,
    config: JourneyConfig,
    outcome: TerminalOutcome,
    valid_citations_map: dict[tuple[str, int], Citation],
) -> CaseFile:
    snapshot = state.evaluation or evaluate_journey(
        config,
        state.facts,
        asked_fact_ids=state.asked_fact_ids,
        citation_lookup=valid_citations_map,
    )

    all_cites: list[Citation] = list(state.retrieved_citations)
    for req in snapshot.requirement_statuses:
        all_cites.extend(req.source_citations)
    for doc in snapshot.document_checklist:
        all_cites.extend(doc.source_citations)
    cited_sources = _dedupe_citations(all_cites)

    referral: ReferralSummary | None = None
    if outcome == "escalated":
        reason_code = (
            "ambiguous_criterion"
            if snapshot.unresolved_items
            else "user_requested"
        )
        referral = ReferralSummary(
            reason_code=reason_code,
            summary=state.escalation_reason or "Escalated for human officer review.",
            unresolved_items=snapshot.unresolved_items,
            collected_facts={k: str(v) for k, v in state.facts.items()},
            recommended_channel=config.referral_channel,
        )
        next_action = (
            f"Refer to {config.referral_channel} with this case file. "
            f"Unresolved: {', '.join(snapshot.unresolved_items) or 'Officer review requested'}."
        )
    elif outcome == "refused":
        next_action = (
            f"Request refused ({state.refusal_reason}). Use an authorized channel for out-of-scope requests."
        )
    elif snapshot.missing_items:
        next_action = (
            "Gather missing items before visiting the counter: "
            + "; ".join(snapshot.missing_items)
        )
    else:
        next_action = (
            f"Proceed to {config.referral_channel} with the listed documents for official verification."
        )

    confidence = 0.92
    if state.latest_stt_confidence is not None:
        confidence = round(min(confidence, max(0.5, state.latest_stt_confidence)), 2)
    if outcome == "escalated":
        confidence = round(min(confidence, 0.6), 2)

    return CaseFile(
        session_id=state.session_id,
        journey_id=config.journey_id,
        pack_version=config.pack_version,
        is_synthetic_fixture=config.is_synthetic_fixture,
        outcome=outcome,
        pathway_id=state.pathway_id or config.pathway_id,
        pathway_name=state.pathway_name or config.pathway_name,
        requirement_statuses=snapshot.requirement_statuses,
        document_checklist=snapshot.document_checklist,
        missing_items=snapshot.missing_items,
        next_action=next_action,
        cited_sources=cited_sources,
        confidence=confidence,
        referral=referral,
        audit_trail=state.audit_trail,
    )


def export_case_file_schema(output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(CaseFile.model_json_schema(), indent=2),
        encoding="utf-8",
    )
    return path
