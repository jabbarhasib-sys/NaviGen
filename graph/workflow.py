from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from audit.logger import SessionAuditLogger
from config.settings import Settings
from graph.llm import LLMClient, _parse_bool_answer
from graph.state import ConversationMessage, GraphNodeName, SessionState
from retrieval.store import PackVectorStore, verify_citations
from rules.evaluator import (
    evaluate_journey,
    has_ambiguous_trigger,
    is_out_of_authority,
)
from rules.models import Citation, JourneyConfig


class GraphStateDict(TypedDict):
    session: dict[str, Any]
    stop_after_clarify: bool


def _log_transition(
    state: SessionState,
    audit: SessionAuditLogger,
    from_node: GraphNodeName,
    to_node: GraphNodeName,
    reason: str,
) -> None:
    state.current_node = to_node
    state.audit_trail.append(
        audit.record(
            "state_transition",
            to_node,
            metadata={"from": from_node, "to": to_node, "reason": reason},
        )
    )


def build_navigator_graph(
    *,
    settings: Settings,
    journey_config: JourneyConfig,
    vector_store: PackVectorStore,
    llm_client: LLMClient,
):
    """Compile the LangGraph workflow with INTAKE->CLARIFY->PATHWAY->REQUIREMENTS->MISSING_CHECK->CASE_FILE + REFUSE/ESCALATE."""
    valid_citations_map = vector_store.get_all_citations_map(
        journey_id=journey_config.journey_id,
        pack_version=journey_config.pack_version,
    )
    allowed_fact_ids = [f.id for f in journey_config.required_facts]

    def intake_node(payload: GraphStateDict) -> GraphStateDict:
        state = SessionState.model_validate(payload["session"])
        audit = SessionAuditLogger(state.session_id)
        text = state.latest_input_text.strip()

        # Handle transcript confirmation gate
        if state.awaiting_transcript_confirmation:
            confirmed = _parse_bool_answer(text)
            if confirmed is True and state.pending_transcript:
                text = state.pending_transcript
                state.latest_input_text = text
                state.awaiting_transcript_confirmation = False
                state.pending_transcript = None
            elif confirmed is False:
                state.awaiting_transcript_confirmation = False
                state.pending_transcript = None
                state.assistant_reply = (
                    "Please repeat or type your request clearly so I can understand it accurately."
                )
                state.messages.append(
                    ConversationMessage(role="assistant", content=state.assistant_reply)
                )
                _log_transition(state, audit, "INTAKE", "CLARIFY", "User rejected low-confidence transcript")
                return {"session": state.model_dump(mode="json"), "stop_after_clarify": True}
            else:
                # User typed corrected text directly
                state.awaiting_transcript_confirmation = False
                state.pending_transcript = None

        # Low-confidence STT check
        if (
            state.latest_input_modality == "audio"
            and state.latest_stt_confidence is not None
            and state.latest_stt_confidence < settings.stt_confidence_threshold
        ):
            state.awaiting_transcript_confirmation = True
            state.pending_transcript = text
            state.assistant_reply = (
                f"I heard: \"{text}\" (confidence {state.latest_stt_confidence:.2f}). "
                "Did I understand that correctly? Reply yes to confirm or type/say the correction."
            )
            state.messages.append(
                ConversationMessage(role="assistant", content=state.assistant_reply)
            )
            _log_transition(state, audit, "INTAKE", "CLARIFY", "Low STT confidence confirmation")
            return {"session": state.model_dump(mode="json"), "stop_after_clarify": True}

        # Out-of-authority check
        ooa_reason = is_out_of_authority(text, journey_config)
        if ooa_reason:
            state.refusal_reason = ooa_reason
            _log_transition(state, audit, "INTAKE", "REFUSE", ooa_reason)
            return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

        # User explicitly requests human help
        if any(p in text.lower() for p in ("human", "officer", "agent", "escalate", "talk to someone")):
            state.escalation_reason = "User requested human officer referral."
            _log_transition(state, audit, "INTAKE", "ESCALATE", state.escalation_reason)
            return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

        # Extract facts via LLM adapter
        new_facts = llm_client.extract_facts(
            text,
            pending_fact_id=state.pending_question_fact_id,
            allowed_fact_ids=allowed_fact_ids,
            audit=audit,
            node="INTAKE",
        )
        state.facts.update(new_facts)
        if state.pending_question_fact_id and state.pending_question_fact_id in new_facts:
            state.pending_question_fact_id = None

        # Ambiguity trigger check
        ambig = has_ambiguous_trigger(text, journey_config)
        if ambig and not state.facts.get("has_hardship_certificate"):
            state.facts.setdefault("requests_fee_waiver", True)
            state.facts.setdefault("has_hardship_certificate", False)

        _log_transition(state, audit, "INTAKE", "PATHWAY", "In-scope utterance processed")
        return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

    def route_after_intake(payload: GraphStateDict) -> str:
        if payload.get("stop_after_clarify"):
            return "CLARIFY"
        node = payload["session"]["current_node"]
        if node in {"REFUSE", "ESCALATE", "PATHWAY"}:
            return node
        return "PATHWAY"

    def clarify_node(payload: GraphStateDict) -> GraphStateDict:
        state = SessionState.model_validate(payload["session"])
        if state.clarify_turns >= settings.max_clarify_turns and not state.awaiting_transcript_confirmation:
            audit = SessionAuditLogger(state.session_id)
            state.escalation_reason = "Maximum clarification turns reached without resolving required facts."
            _log_transition(state, audit, "CLARIFY", "ESCALATE", state.escalation_reason)
            return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}
        state.clarify_turns += 1
        return {"session": state.model_dump(mode="json"), "stop_after_clarify": True}

    def route_after_clarify(payload: GraphStateDict) -> str:
        if payload["session"]["current_node"] == "ESCALATE":
            return "ESCALATE"
        return END

    def pathway_node(payload: GraphStateDict) -> GraphStateDict:
        state = SessionState.model_validate(payload["session"])
        audit = SessionAuditLogger(state.session_id)
        chunks = vector_store.query(
            state.latest_input_text or journey_config.pathway_name,
            journey_id=journey_config.journey_id,
            pack_version=journey_config.pack_version,
            top_k=3,
            min_score=settings.min_retrieval_score,
        )
        audit.record(
            "retrieval",
            "PATHWAY",
            metadata={"hits": len(chunks), "sections": ",".join(c.section_id for c in chunks)},
        )
        state.pathway_id = journey_config.pathway_id
        state.pathway_name = journey_config.pathway_name
        for chunk in chunks:
            cit = valid_citations_map.get((chunk.section_id, chunk.page))
            if cit and cit not in state.retrieved_citations:
                state.retrieved_citations.append(cit)
        if not state.retrieved_citations and (journey_config.pathway_id, 1) in valid_citations_map:
            state.retrieved_citations.append(valid_citations_map[(journey_config.pathway_id, 1)])
        _log_transition(state, audit, "PATHWAY", "REQUIREMENTS", "Pathway matched from approved pack")
        return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

    def requirements_node(payload: GraphStateDict) -> GraphStateDict:
        state = SessionState.model_validate(payload["session"])
        audit = SessionAuditLogger(state.session_id)
        req_chunks = vector_store.query(
            "eligibility requirements documents",
            journey_id=journey_config.journey_id,
            pack_version=journey_config.pack_version,
            top_k=5,
            min_score=0.0,
        )
        for chunk in req_chunks:
            cit = valid_citations_map.get((chunk.section_id, chunk.page))
            if cit and cit not in state.retrieved_citations:
                state.retrieved_citations.append(cit)

        snapshot = evaluate_journey(
            journey_config,
            state.facts,
            asked_fact_ids=state.asked_fact_ids,
            citation_lookup=valid_citations_map,
        )
        state.evaluation = snapshot
        audit.record(
            "rule_eval",
            "REQUIREMENTS",
            metadata={
                "missing_count": len(snapshot.missing_items),
                "unresolved_count": len(snapshot.unresolved_items),
            },
        )
        _log_transition(state, audit, "REQUIREMENTS", "MISSING_CHECK", "Deterministic rules evaluated")
        return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

    def missing_check_node(payload: GraphStateDict) -> GraphStateDict:
        state = SessionState.model_validate(payload["session"])
        audit = SessionAuditLogger(state.session_id)
        snapshot = state.evaluation
        assert snapshot is not None

        if snapshot.unresolved_items:
            state.escalation_reason = (
                "Ambiguous or unresolved eligibility criterion requires human officer review: "
                + "; ".join(snapshot.unresolved_items)
            )
            _log_transition(state, audit, "MISSING_CHECK", "ESCALATE", "Unresolved criterion")
            return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

        if snapshot.next_fact_to_ask is not None:
            fact_spec = snapshot.next_fact_to_ask
            state.pending_question_fact_id = fact_spec.id
            if fact_spec.id not in state.asked_fact_ids:
                state.asked_fact_ids.append(fact_spec.id)
            cit = valid_citations_map.get((fact_spec.section_id, fact_spec.page))
            cites = [cit] if cit else []
            state.assistant_reply = llm_client.format_explanation(
                [fact_spec.question],
                cites,
                audit=audit,
                node="MISSING_CHECK",
            )
            state.messages.append(
                ConversationMessage(
                    role="assistant",
                    content=state.assistant_reply,
                    citations=cites,
                )
            )
            _log_transition(state, audit, "MISSING_CHECK", "CLARIFY", f"Ask single fact: {fact_spec.id}")
            return {"session": state.model_dump(mode="json"), "stop_after_clarify": True}

        _log_transition(state, audit, "MISSING_CHECK", "CASE_FILE", "All required facts collected")
        return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

    def route_after_missing_check(payload: GraphStateDict) -> str:
        node = payload["session"]["current_node"]
        if node in {"CLARIFY", "ESCALATE", "CASE_FILE"}:
            return node
        return "CASE_FILE"

    def case_file_node(payload: GraphStateDict) -> GraphStateDict:
        from casefile.builder import build_case_file

        state = SessionState.model_validate(payload["session"])
        audit = SessionAuditLogger(state.session_id)
        case_file = build_case_file(
            state=state,
            config=journey_config,
            outcome="case_file_ready",
            valid_citations_map=valid_citations_map,
        )
        state.terminal_outcome = "case_file_ready"
        state.case_file_json = case_file.model_dump(mode="json")
        state.assistant_reply = llm_client.format_explanation(
            [
                f"Service readiness summary prepared for {journey_config.pathway_name}.",
                case_file.next_action,
                case_file.disclaimer,
            ],
            case_file.cited_sources[:3],
            audit=audit,
            node="CASE_FILE",
        )
        state.messages.append(
            ConversationMessage(
                role="assistant",
                content=state.assistant_reply,
                citations=case_file.cited_sources[:3],
            )
        )
        audit.record("case_file", "CASE_FILE", metadata={"outcome": "case_file_ready"})
        return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

    def refuse_node(payload: GraphStateDict) -> GraphStateDict:
        from casefile.builder import build_case_file

        state = SessionState.model_validate(payload["session"])
        audit = SessionAuditLogger(state.session_id)
        auth_cit = valid_citations_map.get(("AUTH-9.1", 3))
        cites = [auth_cit] if auth_cit and verify_citations([auth_cit], valid_citations_map) else []
        state.terminal_outcome = "refused"
        case_file = build_case_file(
            state=state,
            config=journey_config,
            outcome="refused",
            valid_citations_map=valid_citations_map,
        )
        state.case_file_json = case_file.model_dump(mode="json")
        state.assistant_reply = (
            f"I cannot assist with that request ({state.refusal_reason}). "
            f"This navigator only supports {journey_config.pathway_name} readiness checks "
            "and never makes official eligibility or service decisions."
        )
        if cites:
            state.assistant_reply += f"\n\nSource: [{cites[0].section_id}, p.{cites[0].page}]"
        state.messages.append(
            ConversationMessage(role="assistant", content=state.assistant_reply, citations=cites)
        )
        audit.record("refusal", "REFUSE", metadata={"reason": state.refusal_reason})
        return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

    def escalate_node(payload: GraphStateDict) -> GraphStateDict:
        from casefile.builder import build_case_file

        state = SessionState.model_validate(payload["session"])
        audit = SessionAuditLogger(state.session_id)
        state.terminal_outcome = "escalated"
        case_file = build_case_file(
            state=state,
            config=journey_config,
            outcome="escalated",
            valid_citations_map=valid_citations_map,
        )
        state.case_file_json = case_file.model_dump(mode="json")
        referral_text = case_file.referral.summary if case_file.referral else (state.escalation_reason or "")
        state.assistant_reply = (
            f"Escalating to human officer ({journey_config.referral_channel}). "
            f"Referral summary: {referral_text}"
        )
        state.messages.append(
            ConversationMessage(
                role="assistant",
                content=state.assistant_reply,
                citations=case_file.cited_sources[:2],
            )
        )
        audit.record("escalation", "ESCALATE", metadata={"reason": state.escalation_reason})
        return {"session": state.model_dump(mode="json"), "stop_after_clarify": False}

    graph = StateGraph(GraphStateDict)
    graph.add_node("INTAKE", intake_node)
    graph.add_node("CLARIFY", clarify_node)
    graph.add_node("PATHWAY", pathway_node)
    graph.add_node("REQUIREMENTS", requirements_node)
    graph.add_node("MISSING_CHECK", missing_check_node)
    graph.add_node("CASE_FILE", case_file_node)
    graph.add_node("REFUSE", refuse_node)
    graph.add_node("ESCALATE", escalate_node)

    graph.set_entry_point("INTAKE")
    graph.add_conditional_edges(
        "INTAKE",
        route_after_intake,
        {"CLARIFY": "CLARIFY", "REFUSE": "REFUSE", "ESCALATE": "ESCALATE", "PATHWAY": "PATHWAY"},
    )
    graph.add_conditional_edges("CLARIFY", route_after_clarify, {"ESCALATE": "ESCALATE", END: END})
    graph.add_edge("PATHWAY", "REQUIREMENTS")
    graph.add_edge("REQUIREMENTS", "MISSING_CHECK")
    graph.add_conditional_edges(
        "MISSING_CHECK",
        route_after_missing_check,
        {"CLARIFY": "CLARIFY", "ESCALATE": "ESCALATE", "CASE_FILE": "CASE_FILE"},
    )
    graph.add_edge("CASE_FILE", END)
    graph.add_edge("REFUSE", END)
    graph.add_edge("ESCALATE", END)

    return graph.compile()
