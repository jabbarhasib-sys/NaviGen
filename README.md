# NaviGen — Voice-First Citizen Service Navigator

Prototype for **EY Techathon 7.0 — Problem Statement 1: AI for every citizen**.

## Notice on Approved Information Pack

No organizer-approved information pack or selected journey was provided in the workspace. To validate the end-to-end architecture without fabricating official scheme rules, the repository includes a clearly labeled synthetic fixture (`data/packs/sample_synthetic_pack.md` and `config/journeys/sample_civic_service.yaml`). Replace both files via `.env` (`JOURNEY_CONFIG_PATH` and `APPROVED_PACK_PATH`) to switch to the organizer-approved journey without code changes.

## Architecture

- **Backend:** Python 3.11, FastAPI (`api/app.py`), Pydantic v2
- **Orchestration:** LangGraph (`graph/workflow.py`) with persisted SQLite session state (`graph/persistence.py`)
- **States:** `INTAKE -> CLARIFY -> PATHWAY -> REQUIREMENTS -> MISSING_CHECK -> CASE_FILE`, plus terminal `REFUSE` and `ESCALATE` branches
- **Retrieval:** Boundary-aware pack chunker (`retrieval/chunker.py`) and ChromaDB vector store (`retrieval/store.py`) preserving `section_id` and `page` per chunk
- **Deterministic Rules:** `rules/evaluator.py` classifies requirements and documents as `provided`, `missing`, `conditional`, or `unresolved` without LLM involvement
- **Speech Intake:** `intake/stt.py` supports Hindi (`hi-IN`), Kannada (`kn-IN`), English (`en-IN`), and code-mixed speech via configurable STT adapters (`mock`, `sarvam`, `deepgram`), storing raw audio references and triggering transcript confirmation below `STT_CONFIDENCE_THRESHOLD`
- **Audit Trail:** `audit/logger.py` emits structured JSON logs with `session_id`, STT metadata, and per-LLM-call model, prompt version, token counts, latency, and estimated cost
- **Frontend:** React + Vite UI (`frontend/`) displaying conversation, live LangGraph state, approved-pack citations, and the structured case file

## Retrieval Embeddings

Default `EMBEDDING_PROVIDER=hashing` (deterministic, offline, lexical/n-gram). Set `EMBEDDING_PROVIDER=multilingual` and optionally `EMBEDDING_MODEL` (default `intfloat/multilingual-e5-small`) to enable dense multilingual embeddings via `sentence-transformers`; the client falls back to hashing if the library/model is unavailable.

## Speech Evaluation (WER + Latency)

```bash
python -m eval.stt_eval   # requires audio fixtures under eval/fixtures/
```

Place labelled `.wav` files and a manifest at `eval/fixtures/stt_samples.json` (fields: `id`, `audio_path`, `language_hint`, `reference_transcript`). See `eval/stt_eval.py` and `eval/fixtures/stt_samples.json` for the schema and placeholder entries.

## PDF Packs

If the organizer pack is a PDF, install `pypdf` and set `APPROVED_PACK_PATH` to the PDF; `retrieval/chunker.py` extracts text and maps pages to `[Page N]` markers before chunking.

See `docs/architecture.md` for the Mermaid diagram.

## Setup

1. Copy `.env.example` to `.env` and configure `STT_PROVIDER`, `STT_API_KEY`, `LLM_PROVIDER`, `LLM_API_KEY`, `JOURNEY_CONFIG_PATH`, and `APPROVED_PACK_PATH`.
2. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the backend API:
   ```bash
   uvicorn api.app:app --reload --port 8000
   ```
4. Run the React frontend:
   ```bash
   cd frontend
   npm install
   npm run dev
   ```

## Running Tests and Evaluation

```bash
pytest tests/ -v
python -m eval.runner
```

`python -m eval.runner` writes `docs/eval_report.json`, `docs/case_file_schema.json`, and `docs/example_case_file.json`.

## Authority Boundaries

- The system acts strictly as a service navigator and readiness facilitator.
- It never makes or implies an official eligibility or service decision.
- All eligibility and document completeness checks are executed by deterministic Python rules (`rules/evaluator.py`); the LLM adapter only extracts candidate facts and formats plain-language explanations with citations.
- Out-of-authority requests are refused (`REFUSE`), and ambiguous criteria or unresolved cases are escalated (`ESCALATE`) with a structured `ReferralSummary`.

## Known Limitations

- **Synthetic fixture active by default:** `sample_synthetic_pack.md` is a test fixture and must be replaced with the organizer-approved pack.
- **Offline mock adapters in default config:** Default `.env.example` sets `STT_PROVIDER=mock` and `LLM_PROVIDER=mock` so tests and CI run without external credentials. Live Indian-language audio accuracy and real-API latency depend on the configured external STT/LLM provider.
- **Docker not executed locally:** `Dockerfile` and `docker-compose.yml` are provided, but `docker` was not installed in the build environment so container builds were not run locally.
- **Local ChromaDB embedding function:** `HashingEmbeddingFunction` is deterministic and offline-safe, which prioritizes lexical/n-gram matching over dense multilingual semantic similarity when no external embedding model is configured.
