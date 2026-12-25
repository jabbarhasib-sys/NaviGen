from __future__ import annotations

from eval.runner import run_all_scenarios


def test_all_six_required_evaluation_scenarios_pass() -> None:
    summary = run_all_scenarios()
    assert summary.total == 6
    assert summary.failed == 0, f"Failed scenarios: {[s for s in summary.scenarios if not s.passed]}"
    assert summary.citation_accuracy_overall == 1.0
    assert summary.refusal_escalation_correctness == 1.0
