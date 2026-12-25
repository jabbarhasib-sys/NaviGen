from __future__ import annotations

import uuid
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from audit.logger import SessionAuditLogger, configure_structured_logging
from config.settings import Settings, get_settings
from graph.llm import LLMClient
from graph.persistence import SQLiteSessionStore
from graph.state import ConversationMessage, SessionState
from graph.workflow import build_navigator_graph
from intake.stt import STTClient
from retrieval.chunker import PackChunk, chunk_approved_pack
from retrieval.store import PackVectorStore
from rules.loader import load_journey_config
from rules.models import JourneyConfig


class CreateSessionResponse(BaseModel):
    session_id: str
    journey_id: str
    title: str
    is_synthetic_fixture: bool
    current_node: str


class TextTurnRequest(BaseModel):
    session_id: str
    text: str = Field(min_length=1)
    language: str = "en-IN"


class TurnResponse(BaseModel):
    session_id: str
    current_node: str
    terminal_outcome: str | None
    assistant_reply: str
    awaiting_transcript_confirmation: bool
    state: SessionState


class NavigatorRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        configure_structured_logging(settings.log_level)
        self.journey_config: JourneyConfig = load_journey_config(settings.journey_config_path)
        self.chunks: list[PackChunk] = chunk_approved_pack(
            settings.approved_pack_path,
            doc_id=self.journey_config.pack_id,
            pack_version=self.journey_config.pack_version,
            journey_id=self.journey_config.journey_id,
        )
        self.vector_store = PackVectorStore(persist_dir=settings.chroma_persist_dir)
        self.vector_store.index_chunks(self.chunks)
        self.session_store = SQLiteSessionStore(settings.session_db_path)
        self.llm_client = LLMClient(settings)
        self.stt_client = STTClient(settings)
        self.graph = build_navigator_graph(
            settings=settings,
            journey_config=self.journey_config,
            vector_store=self.vector_store,
            llm_client=self.llm_client,
        )

    def create_session(self, session_id: str | None = None) -> SessionState:
        sid = session_id or f"sess-{uuid.uuid4().hex[:10]}"
        state = SessionState(
            session_id=sid,
            journey_id=self.journey_config.journey_id,
            pack_version=self.journey_config.pack_version,
        )
        self.session_store.save(state)
        return state

    def run_text_turn(
        self,
        *,
        session_id: str,
        text: str,
        language: str = "en-IN",
        modality: str = "text",
        audio_ref: str | None = None,
        stt_confidence: float | None = None,
    ) -> SessionState:
        state = self.session_store.load(session_id)
        if state is None:
            raise KeyError(f"Unknown session_id: {session_id}")
        if state.terminal_outcome is not None:
            return state

        state.latest_input_text = text
        state.latest_input_modality = "audio" if modality == "audio" else "text"
        state.latest_language = language
        state.latest_audio_ref = audio_ref
        state.latest_stt_confidence = stt_confidence
        state.messages.append(
            ConversationMessage(role="user", content=text, language=language)
        )

        result = self.graph.invoke(
            {"session": state.model_dump(mode="json"), "stop_after_clarify": False}
        )
        updated = SessionState.model_validate(result["session"])
        self.session_store.save(updated)
        return updated


@lru_cache(maxsize=1)
def get_runtime() -> NavigatorRuntime:
    return NavigatorRuntime(get_settings())


def create_app(runtime: NavigatorRuntime | None = None) -> FastAPI:
    app = FastAPI(title="NaviGen Voice-First Citizen Service Navigator", version="0.1.0")
    _settings = (runtime.settings if runtime is not None else get_settings())
    origins = [o.strip() for o in _settings.allowed_origins.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins or ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Optional API-key gate (enabled when API_KEY is set).
    api_key = _settings.api_key

    @app.middleware("http")
    async def api_key_guard(request, call_next):
        if api_key and request.url.path.startswith("/"):
            provided = request.headers.get("x-api-key", "")
            if request.url.path not in {"/health"} and provided != api_key:
                from fastapi.responses import JSONResponse

                return JSONResponse(status_code=401, content={"detail": "Invalid or missing API key"})
        return await call_next(request)

    def _rt() -> NavigatorRuntime:
        return runtime or get_runtime()

    @app.get("/health")
    def health() -> dict[str, Any]:
        rt = _rt()
        return {
            "status": "ok",
            "journey_id": rt.journey_config.journey_id,
            "pack_version": rt.journey_config.pack_version,
            "is_synthetic_fixture": rt.journey_config.is_synthetic_fixture,
            "indexed_chunks": len(rt.chunks),
        }

    @app.post("/session", response_model=CreateSessionResponse)
    def create_session() -> CreateSessionResponse:
        rt = _rt()
        state = rt.create_session()
        return CreateSessionResponse(
            session_id=state.session_id,
            journey_id=rt.journey_config.journey_id,
            title=rt.journey_config.title,
            is_synthetic_fixture=rt.journey_config.is_synthetic_fixture,
            current_node=state.current_node,
        )

    @app.get("/session/{session_id}", response_model=SessionState)
    def get_session(session_id: str) -> SessionState:
        state = _rt().session_store.load(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        return state

    @app.post("/turn/text", response_model=TurnResponse)
    def turn_text(req: TextTurnRequest) -> TurnResponse:
        rt = _rt()
        try:
            updated = rt.run_text_turn(
                session_id=req.session_id,
                text=req.text,
                language=req.language,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return TurnResponse(
            session_id=updated.session_id,
            current_node=updated.current_node,
            terminal_outcome=updated.terminal_outcome,
            assistant_reply=updated.assistant_reply,
            awaiting_transcript_confirmation=updated.awaiting_transcript_confirmation,
            state=updated,
        )

    @app.post("/turn/audio", response_model=TurnResponse)
    async def turn_audio(
        session_id: str = Form(...),
        language_hint: str = Form("hi-IN"),
        mock_transcript: str | None = Form(None),
        mock_confidence: float | None = Form(None),
        file: UploadFile = File(...),
    ) -> TurnResponse:
        rt = _rt()
        if rt.session_store.load(session_id) is None:
            raise HTTPException(status_code=404, detail="Session not found")
        audio_bytes = await file.read()
        if len(audio_bytes) > _rt().settings.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Audio file too large")
        audit = SessionAuditLogger(session_id)
        stt_res = rt.stt_client.transcribe(
            audio_bytes,
            session_id=session_id,
            language_hint=language_hint,
            filename=file.filename or "audio.wav",
            mock_transcript=mock_transcript,
            mock_confidence=mock_confidence,
            audit=audit,
        )
        updated = rt.run_text_turn(
            session_id=session_id,
            text=stt_res.transcript,
            language=stt_res.language,
            modality="audio",
            audio_ref=stt_res.audio_ref,
            stt_confidence=stt_res.confidence,
        )
        return TurnResponse(
            session_id=updated.session_id,
            current_node=updated.current_node,
            terminal_outcome=updated.terminal_outcome,
            assistant_reply=updated.assistant_reply,
            awaiting_transcript_confirmation=updated.awaiting_transcript_confirmation,
            state=updated,
        )

    @app.get("/casefile/{session_id}")
    def get_casefile(session_id: str) -> dict[str, Any]:
        state = _rt().session_store.load(session_id)
        if state is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if state.case_file_json is None:
            raise HTTPException(status_code=409, detail="Case file not yet generated")
        return state.case_file_json

    @app.get("/pack/sections")
    def list_pack_sections() -> list[dict[str, Any]]:
        return [c.model_dump() for c in _rt().chunks]

    return app


app = create_app()
