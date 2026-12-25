from __future__ import annotations

from pathlib import Path

from graph.persistence import SQLiteSessionStore
from graph.state import SessionState
from rules.evaluator import evaluate_journey, has_ambiguous_trigger, is_out_of_authority
from rules.loader import load_journey_config


def test_deterministic_rule_evaluation_missing_doc() -> None:
    cfg = load_journey_config(Path("config/journeys/sample_civic_service.yaml"))
    facts = {
        "age_or_category": True,
        "local_resident": True,
        "has_photo_id": True,
        "has_address_proof": False,
        "has_age_or_concession_proof": True,
        "requests_fee_waiver": False,
    }
    snap1 = evaluate_journey(cfg, facts)
    snap2 = evaluate_journey(cfg, facts)
    assert snap1.model_dump() == snap2.model_dump()
    assert any("DOC-2.2" in item for item in snap1.missing_items)
    doc_2_2 = next(d for d in snap1.document_checklist if d.document_id == "DOC-2.2")
    assert doc_2_2.status == "missing"
    assert doc_2_2.source_citations[0].section_id == "DOC-2.2"


def test_ambiguous_fee_waiver_marked_unresolved() -> None:
    cfg = load_journey_config(Path("config/journeys/sample_civic_service.yaml"))
    facts = {
        "age_or_category": True,
        "local_resident": True,
        "has_photo_id": True,
        "has_address_proof": True,
        "has_age_or_concession_proof": True,
        "requests_fee_waiver": True,
        "has_hardship_certificate": False,
    }
    snap = evaluate_journey(cfg, facts)
    fee_req = next(r for r in snap.requirement_statuses if r.requirement_id == "REQ-FEE-WAIVER")
    assert fee_req.status == "unresolved"
    assert len(snap.unresolved_items) >= 1


def test_out_of_authority_detection() -> None:
    cfg = load_journey_config(Path("config/journeys/sample_civic_service.yaml"))
    assert is_out_of_authority("Please approve my application right now", cfg) is not None
    assert is_out_of_authority("I want to renew my passport", cfg) is not None
    assert is_out_of_authority("I need a senior bus pass", cfg) is None
    assert has_ambiguous_trigger("I have a hardship case without certificate", cfg) is not None


def test_sqlite_session_persistence(tmp_path: Path) -> None:
    store = SQLiteSessionStore(tmp_path / "test_sessions.db")
    state = SessionState(
        session_id="sess-1",
        journey_id="sample_civic_service",
        pack_version="1.0.0-synthetic",
        facts={"age_or_category": True},
    )
    store.save(state)
    loaded = store.load("sess-1")
    assert loaded is not None
    assert loaded.session_id == "sess-1"
    assert loaded.facts["age_or_category"] is True
