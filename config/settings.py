from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from pydantic import BaseModel, Field


class Settings(BaseModel):
    app_env: str = Field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    session_db_path: Path = Field(
        default_factory=lambda: Path(os.getenv("SESSION_DB_PATH", "./data/sessions.db"))
    )
    chroma_persist_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("CHROMA_PERSIST_DIR", "./data/chroma"))
    )
    audio_store_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("AUDIO_STORE_DIR", "./data/audio_uploads"))
    )
    journey_config_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv("JOURNEY_CONFIG_PATH", "./config/journeys/sample_civic_service.yaml")
        )
    )
    approved_pack_path: Path = Field(
        default_factory=lambda: Path(
            os.getenv("APPROVED_PACK_PATH", "./data/packs/sample_synthetic_pack.md")
        )
    )
    stt_provider: str = Field(default_factory=lambda: os.getenv("STT_PROVIDER", "mock"))
    stt_api_key: str = Field(default_factory=lambda: os.getenv("STT_API_KEY", ""))
    stt_confidence_threshold: float = Field(
        default_factory=lambda: float(os.getenv("STT_CONFIDENCE_THRESHOLD", "0.72"))
    )
    stt_supported_languages: list[str] = Field(
        default_factory=lambda: [
            lang.strip()
            for lang in os.getenv("STT_SUPPORTED_LANGUAGES", "hi-IN,kn-IN,en-IN").split(",")
            if lang.strip()
        ]
    )
    llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "mock"))
    llm_api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY", ""))
    llm_model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "gemini-2.5-flash"))
    llm_base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL", ""))
    llm_prompt_version: str = Field(
        default_factory=lambda: os.getenv("LLM_PROMPT_VERSION", "v1.0.0")
    )
    allowed_origins: str = Field(
        default_factory=lambda: os.getenv("ALLOWED_ORIGINS", "*")
    )
    api_key: str = Field(default_factory=lambda: os.getenv("API_KEY", ""))
    max_upload_bytes: int = Field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    )
    max_clarify_turns: int = Field(
        default_factory=lambda: int(os.getenv("MAX_CLARIFY_TURNS", "8"))
    )
    min_retrieval_score: float = Field(
        default_factory=lambda: float(os.getenv("MIN_RETRIEVAL_SCORE", "0.25"))
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
