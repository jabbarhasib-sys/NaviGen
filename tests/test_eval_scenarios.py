from __future__ import annotations

from eval.runner import run_all_scenarios


def test_all_six_required_evaluation_scenarios_pass() -> None:
    summary = run_all_scenarios()
    assert summary.total == 6
    assert summary.failed == 0, f"Failed scenarios: {[s for s in summary.scenarios if not s.passed]}"
    assert summary.citation_accuracy_overall == 1.0
    assert summary.refusal_escalation_correctness == 1.0

def test_wer_metric_basic() -> None:
    from eval.stt_eval import wer

    assert wer("hello world", "hello world") == 0.0
    assert wer("hello world", "hello there world") == 1 / 2
    assert wer("alpha beta gamma", "alpha gamma") == 2 / 3 or wer("alpha beta gamma", "alpha gamma") == 0.3333
    assert wer("one two", "") == 1.0
