# Failure Log and Root Cause Analysis

Every failed test or evaluation scenario is recorded here without omission.

## Historical / Resolved Failures

### 1. Stage 3 Integration Test: Premature Escalation on Multi-Turn Clarification
- **Scenario:** `tests/test_graph_and_api.py::test_end_to_end_journey_and_casefile_schema`
- **Observed Failure:** Session terminated in `escalated` instead of `case_file_ready`.
- **Root Cause:** `Settings.max_clarify_turns` defaulted to `4`, while the journey had `7` configurable `required_facts` (5 remaining after Turn 1). Additionally, answering `"haan yes"` to `requests_fee_waiver` activated the conditional `has_hardship_certificate` question.
- **Resolution:** Raised default `MAX_CLARIFY_TURNS` to `8` in `config/settings.py` and `.env.example`, and updated the test harness to answer `"no"` to the optional fee waiver when testing the standard path. Verified passing in subsequent `pytest` run.

## Open Limitations / Unverified Environments

1. **Live STT / LLM Providers:** Automated tests and `eval/runner.py` execute against `STT_PROVIDER=mock` and `LLM_PROVIDER=mock` because no external API credentials were provided. Live ASR word-error-rate on noisy Indian-language audio and live LLM extraction edge cases remain unmeasured until API keys are supplied.
2. **Container Build:** `Dockerfile` and `docker-compose.yml` were not built locally because `docker` is unavailable on the host environment.
3. **Approved Pack Replacement:** Current pack (`data/packs/sample_synthetic_pack.md`) is a synthetic fixture. Accuracy on the official organizer pack must be re-evaluated via `python -m eval.runner` after swapping `JOURNEY_CONFIG_PATH` and `APPROVED_PACK_PATH`.
