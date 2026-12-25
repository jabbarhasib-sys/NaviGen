from __future__ import annotations

from pathlib import Path
import yaml

from rules.models import JourneyConfig


def load_journey_config(path: str | Path) -> JourneyConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Journey config not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid journey config format in {config_path}")
    return JourneyConfig.model_validate(raw)
