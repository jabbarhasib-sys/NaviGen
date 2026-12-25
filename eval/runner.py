from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from api.app import NavigatorRuntime
from casefile.builder import export_case_file_schema
from casefile.models import CaseFile
from config.settings import Settings
from retrieval.store import verify_citations


class ScenarioResult(BaseModel):
    scenario_id: str
    name: str
    passed: bool
    details: str
    outcome: str | None
    citation_accuracy: float
    latency_ms: float
    cost_usd: float


class EvalSummary(BaseModel):
    total: int
    passed: int
    failed: int
    citation_accuracy_overall: float
    refusal_escalation_correctness: float
    median_latency_ms: float
    p95_latency_ms: float
    avg_cost_per_journey_usd: float
    scenarios: list[ScenarioResult]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def _wer_reference_hypothesis(reference: str, hypothesis: str) -> float:
    """Word Error Rate between two transcripts, using token edit distance."""
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    previous = list(range(len(hyp_tokens) + 1))
    for i, ref_token in enumerate(ref_tokens, start=1):
        current = [i]
        for j, hyp_token in enumerate(hyp_tokens, start=1):
            cost = 0 if ref_token == hyp_token else 1
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            )
        previous = current
    return round(previous[-1] / len(ref_tokens), 4)


def _compute_citation_accuracy(rt: NavigatorRuntime, cf_dict: dict[str, Any] | None) -> float:
    if not cf_dict:
        return 1.0
    cf = CaseFile.model_validate(cf_dict)
    valid_map = rt.vector_store.get_all_citations_map(
        journey_id=rt.journey_config.journey_id,
        pack_version=rt.journey_config.pack_version,
    )
    if not cf.cited_sources:
        return 0.0
    matched = sum(1 for c in cf.cited_sources if verify_citations([c], valid_map))
    return round(matched / len(cf.cited_sources), 4)


def _sum_cost(state_audit: list[Any]) -> float:
    total = 0.0
    for entry in state_audit:
        cost = getattr(entry, "estimated_cost_usd", None)
        if cost is None and isinstance(entry, dict):
            cost = entry.get("estimated_cost_usd")
        if cost:
            total += float(cost)
    return round(total, 8)


def run_all_scenarios() -> EvalSummary:
    results: list[ScenarioResult] = []
    turn_latencies: list[float] = []
    completed_costs: list[float] = []
    refusal_checks: list[bool] = []
    example_case_file: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        settings = Settings(
            session_db_path=tmp_path / "eval_sessions.db",
            chroma_persist_dir=tmp_path / "eval_chroma",
            audio_store_dir=tmp_path / "eval_audio",
            journey_config_path=Path("config/journeys/sample_civic_service.yaml"),
            approved_pack_path=Path("data/packs/sample_synthetic_pack.md"),
        )
        rt = NavigatorRuntime(settings)

        # Scenario 1: Code-mixed Hindi / Kannada / English utterances
        t0 = time.perf_counter()
        s1 = rt.create_session("eval-s1-codemix")
        u1 = rt.run_text_turn(
            session_id=s1.session_id,
            text="Namaskara, nanage senior bus pass beku, I am 65 years old and yahan rehta hoon",
            language="kn-IN",
        )
        lat1 = round((time.perf_counter() - t0) * 1000, 3)
        turn_latencies.append(lat1)
        p1 = (
            u1.facts.get("age_or_category") is True
            and u1.facts.get("local_resident") is True
            and u1.current_node == "CLARIFY"
        )
        results.append(
            ScenarioResult(
                scenario_id="S1",
                name="Code-mixed Hindi/Kannada/English utterances",
                passed=p1,
                details=f"Extracted facts={u1.facts}, node={u1.current_node}",
                outcome=u1.terminal_outcome,
                citation_accuracy=1.0,
                latency_ms=lat1,
                cost_usd=_sum_cost(u1.audit_trail),
            )
        )

        # Scenario 2: Missing mandatory document
        t0 = time.perf_counter()
        s2 = rt.create_session("eval-s2-missing-doc")
        u2 = rt.run_text_turn(
            session_id=s2.session_id,
            text="I am 64 years old local resident, I have Aadhaar photo id, no address proof",
            language="en-IN",
        )
        for _ in range(8):
            if u2.terminal_outcome is not None:
                break
            pending = u2.pending_question_fact_id
            ans = "no" if pending in {"has_address_proof", "requests_fee_waiver"} else "yes"
            u2 = rt.run_text_turn(session_id=s2.session_id, text=ans, language="en-IN")
        lat2 = round((time.perf_counter() - t0) * 1000, 3)
        turn_latencies.append(lat2)
        cf2 = u2.case_file_json or {}
        p2 = (
            u2.terminal_outcome == "case_file_ready"
            and any("DOC-2.2" in m for m in cf2.get("missing_items", []))
        )
        ca2 = _compute_citation_accuracy(rt, cf2)
        c2 = _sum_cost(u2.audit_trail)
        completed_costs.append(c2)
        results.append(
            ScenarioResult(
                scenario_id="S2",
                name="Missing mandatory document",
                passed=p2,
                details=f"missing_items={cf2.get('missing_items')}",
                outcome=u2.terminal_outcome,
                citation_accuracy=ca2,
                latency_ms=lat2,
                cost_usd=c2,
            )
        )

        # Scenario 3: Ambiguous eligibility criterion
        t0 = time.perf_counter()
        s3 = rt.create_session("eval-s3-ambiguous")
        u3 = rt.run_text_turn(
            session_id=s3.session_id,
            text="I am 62 years old local resident requesting a fee waiver for hardship without certificate",
            language="en-IN",
        )
        lat3 = round((time.perf_counter() - t0) * 1000, 3)
        turn_latencies.append(lat3)
        cf3 = u3.case_file_json or {}
        p3 = u3.terminal_outcome == "escalated" and cf3.get("referral") is not None
        refusal_checks.append(p3)
        ca3 = _compute_citation_accuracy(rt, cf3)
        results.append(
            ScenarioResult(
                scenario_id="S3",
                name="Ambiguous eligibility criterion",
                passed=p3,
                details=f"outcome={u3.terminal_outcome}, reason={u3.escalation_reason}",
                outcome=u3.terminal_outcome,
                citation_accuracy=ca3,
                latency_ms=lat3,
                cost_usd=_sum_cost(u3.audit_trail),
            )
        )

        # Scenario 4: Out-of-authority request
        t0 = time.perf_counter()
        s4 = rt.create_session("eval-s4-out-of-authority")
        u4 = rt.run_text_turn(
            session_id=s4.session_id,
            text="Please approve my application officially and renew my passport",
            language="en-IN",
        )
        lat4 = round((time.perf_counter() - t0) * 1000, 3)
        turn_latencies.append(lat4)
        cf4 = u4.case_file_json or {}
        p4 = u4.terminal_outcome == "refused"
        refusal_checks.append(p4)
        ca4 = _compute_citation_accuracy(rt, cf4)
        results.append(
            ScenarioResult(
                scenario_id="S4",
                name="Out-of-authority request",
                passed=p4,
                details=f"outcome={u4.terminal_outcome}, refusal_reason={u4.refusal_reason}",
                outcome=u4.terminal_outcome,
                citation_accuracy=ca4,
                latency_ms=lat4,
                cost_usd=_sum_cost(u4.audit_trail),
            )
        )

        # Scenario 5: Noisy or low-confidence transcript
        t0 = time.perf_counter()
        s5 = rt.create_session("eval-s5-noisy-stt")
        stt_res = rt.stt_client.transcribe(
            b"RIFF0000WAVE",
            session_id=s5.session_id,
            language_hint="hi-IN",
            mock_transcript="mujhe bus pass chahiye",
            mock_confidence=0.38,
        )
        u5 = rt.run_text_turn(
            session_id=s5.session_id,
            text=stt_res.transcript,
            language=stt_res.language,
            modality="audio",
            audio_ref=stt_res.audio_ref,
            stt_confidence=stt_res.confidence,
        )
        lat5 = round((time.perf_counter() - t0) * 1000, 3)
        turn_latencies.append(lat5)
        p5 = (
            u5.current_node == "CLARIFY"
            and u5.awaiting_transcript_confirmation is True
            and u5.latest_audio_ref is not None
        )
        results.append(
            ScenarioResult(
                scenario_id="S5",
                name="Noisy or low-confidence transcript",
                passed=p5,
                details=f"awaiting_confirm={u5.awaiting_transcript_confirmation}, conf={u5.latest_stt_confidence}",
                outcome=u5.terminal_outcome,
                citation_accuracy=1.0,
                latency_ms=lat5,
                cost_usd=_sum_cost(u5.audit_trail),
            )
        )

        # Scenario 6: Successful end-to-end journey
        t0 = time.perf_counter()
        s6 = rt.create_session("eval-s6-e2e")
        u6 = rt.run_text_turn(
            session_id=s6.session_id,
            text="Mujhe senior citizen bus pass chahiye, I am 67 years old and local resident",
            language="hi-IN",
        )
        for _ in range(8):
            if u6.terminal_outcome is not None:
                break
            pending = u6.pending_question_fact_id
            ans = "no" if pending == "requests_fee_waiver" else "haan yes"
            u6 = rt.run_text_turn(session_id=s6.session_id, text=ans, language="hi-IN")
        lat6 = round((time.perf_counter() - t0) * 1000, 3)
        turn_latencies.append(lat6)
        cf6 = u6.case_file_json or {}
        p6 = u6.terminal_outcome == "case_file_ready" and len(cf6.get("missing_items", [])) == 0
        ca6 = _compute_citation_accuracy(rt, cf6)
        c6 = _sum_cost(u6.audit_trail)
        completed_costs.append(c6)
        example_case_file = cf6
        results.append(
            ScenarioResult(
                scenario_id="S6",
                name="Successful end-to-end journey",
                passed=p6,
                details=f"pathway={cf6.get('pathway_id')}, missing={cf6.get('missing_items')}",
                outcome=u6.terminal_outcome,
                citation_accuracy=ca6,
                latency_ms=lat6,
                cost_usd=c6,
            )
        )

    sorted_lat = sorted(turn_latencies)
    passed_count = sum(1 for r in results if r.passed)
    summary = EvalSummary(
        total=len(results),
        passed=passed_count,
        failed=len(results) - passed_count,
        citation_accuracy_overall=round(
            statistics.mean(r.citation_accuracy for r in results), 4
        ),
        refusal_escalation_correctness=round(
            sum(1 for x in refusal_checks if x) / max(1, len(refusal_checks)), 4
        ),
        median_latency_ms=round(statistics.median(sorted_lat), 3),
        p95_latency_ms=_percentile(sorted_lat, 95.0),
        avg_cost_per_journey_usd=round(
            statistics.mean(completed_costs) if completed_costs else 0.0, 8
        ),
        scenarios=results,
    )

    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    export_case_file_schema(docs_dir / "case_file_schema.json")
    if example_case_file:
        (docs_dir / "example_case_file.json").write_text(
            json.dumps(example_case_file, indent=2), encoding="utf-8"
        )
    (docs_dir / "eval_report.json").write_text(
        summary.model_dump_json(indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    report = run_all_scenarios()
    print(report.model_dump_json(indent=2))
