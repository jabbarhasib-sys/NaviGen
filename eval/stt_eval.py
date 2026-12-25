from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from pydantic import BaseModel

from config.settings import Settings
from intake.stt import STTClient


def wer(reference: str, hypothesis: str) -> float:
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

class SttSample(BaseModel):
    id: str
    audio_path: str
    language_hint: str = "hi-IN"
    reference_transcript: str
    notes: str = ""


class SttCaseResult(BaseModel):
    id: str
    language_hint: str
    reference: str
    hypothesis: str
    wer: float
    confidence: float
    needs_confirmation: bool
    latency_ms: float
    provider: str


class SttEvalSummary(BaseModel):
    total: int
    mean_wer: float
    median_wer: float
    mean_latency_ms: float
    p95_latency_ms: float
    mean_confidence: float
    confirmation_rate: float
    provider: str
    cases: list[SttCaseResult]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def _load_samples(path: str | Path) -> list[SttSample]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data["samples"] if isinstance(data, dict) else data
    return [SttSample.model_validate(item) for item in items]


def run_stt_eval(
    samples: str | Path,
    *,
    settings: Settings | None = None,
    provider_override: str | None = None,
    output_path: str | Path | None = None,
) -> SttEvalSummary:
    """Run real (or mock) STT over reference-labelled audio and compute WER + latency."""
    rt_settings = settings or Settings()
    if provider_override:
        rt_settings.stt_provider = provider_override
    client = STTClient(rt_settings)
    samples_list = _load_samples(samples)
    results: list[SttCaseResult] = []

    for sample in samples_list:
        audio_path = Path(sample.audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio fixture not found: {audio_path}")
        audio_bytes = audio_path.read_bytes()
        start = time.perf_counter()
        stt = client.transcribe(
            audio_bytes,
            session_id="eval",
            language_hint=sample.language_hint,
            filename=audio_path.name,
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 3)
        score = wer(sample.reference_transcript, stt.transcript)
        results.append(
            SttCaseResult(
                id=sample.id,
                language_hint=sample.language_hint,
                reference=sample.reference_transcript,
                hypothesis=stt.transcript,
                wer=score,
                confidence=stt.confidence,
                needs_confirmation=stt.needs_confirmation,
                latency_ms=latency_ms,
                provider=stt.provider,
            )
        )

    wers = sorted(c.wer for c in results)
    latencies = sorted(c.latency_ms for c in results)
    summary = SttEvalSummary(
        total=len(results),
        mean_wer=round(statistics.fmean(wers), 4) if wers else 0.0,
        median_wer=round(statistics.median(wers), 4) if wers else 0.0,
        mean_latency_ms=round(statistics.fmean(latencies), 3) if latencies else 0.0,
        p95_latency_ms=_percentile(latencies, 95),
        mean_confidence=round(statistics.fmean([c.confidence for c in results]), 4)
        if results
        else 0.0,
        confirmation_rate=round(
            sum(1 for c in results if c.needs_confirmation) / len(results), 4
        )
        if results
        else 0.0,
        provider=rt_settings.stt_provider,
        cases=results,
    )
    if output_path is not None:
        Path(output_path).write_text(
            json.dumps(summary.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return summary


__all__ = ["run_stt_eval", "SttEvalSummary", "SttCaseResult", "wer"]
