from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.app import NavigatorRuntime, create_app
from casefile.builder import export_case_file_schema
from casefile.models import CaseFile
from config.settings import Settings


def _make_runtime(tmp_path: Path) -> NavigatorRuntime:
    settings = Settings(
        session_db_path=tmp_path / "sessions.db",
        chroma_persist_dir=tmp_path / "chroma",
        audio_store_dir=tmp_path / "audio",
        journey_config_path=Path("config/journeys/sample_civic_service.yaml"),
        approved_pack_path=Path("data/packs/sample_synthetic_pack.md"),
    )
    return NavigatorRuntime(settings)


def test_end_to_end_journey_and_casefile_schema(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(rt)
    client = TestClient(app)

    sess = client.post("/session").json()
    sid = sess["session_id"]

    # Turn 1: code-mixed Hindi + English
    r1 = client.post(
        "/turn/text",
        json={
            "session_id": sid,
            "text": "Mujhe senior bus pass chahiye, I am 65 years old and local resident",
            "language": "hi-IN",
        },
    ).json()
    assert r1["current_node"] == "CLARIFY"

    # Answer one question at a time
    for _ in range(8):
        if r1["terminal_outcome"] is not None:
            break
        pending = r1["state"].get("pending_question_fact_id")
        answer = "no" if pending == "requests_fee_waiver" else "haan yes"
        r1 = client.post(
            "/turn/text",
            json={"session_id": sid, "text": answer, "language": "hi-IN"},
        ).json()

    assert r1["terminal_outcome"] == "case_file_ready"
    cf_data = client.get(f"/casefile/{sid}").json()
    cf = CaseFile.model_validate(cf_data)
    assert cf.pathway_id == "PATH-1.1"
    assert len(cf.cited_sources) >= 3
    assert "does not make an official" in cf.disclaimer.lower()

    schema_path = export_case_file_schema(tmp_path / "case_file_schema.json")
    assert schema_path.exists()


def test_low_confidence_audio_triggers_confirmation(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path)
    app = create_app(rt)
    client = TestClient(app)

    sid = client.post("/session").json()["session_id"]
    resp = client.post(
        "/turn/audio",
        data={
            "session_id": sid,
            "language_hint": "kn-IN",
            "mock_transcript": "nanage bus pass beku",
            "mock_confidence": "0.42",
        },
        files={"file": ("noisy.wav", b"RIFF0000WAVE", "audio/wav")},
    ).json()
    assert resp["current_node"] == "CLARIFY"
    assert resp["awaiting_transcript_confirmation"] is True
    assert "confirm" in resp["assistant_reply"].lower()
    assert resp["state"]["latest_audio_ref"] is not None
