"""Persisted user config (API URL, default sampling params, etc.)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


CONFIG_PATH = Path(os.environ.get("STEERING_GEMMA_CONFIG", str(Path.home() / ".config" / "steering-gemma" / "config.json")))
RECIPES_PATH = Path(os.environ.get("STEERING_GEMMA_RECIPES", str(CONFIG_PATH.parent / "recipes.json")))
HISTORY_PATH = Path(os.environ.get("STEERING_GEMMA_HISTORY", str(Path.home() / ".local" / "share" / "steering-gemma" / "history.db")))


@dataclass
class Config:
    api_url: str = ""
    system_prompt: str = "You are a helpful assistant."
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 512
    render_markdown: bool = True
    # Last-used steering setup per session is in the DB; this is the default
    # for new sessions.
    default_steering: list[dict] = field(default_factory=list)

    @classmethod
    def load(cls) -> "Config":
        if CONFIG_PATH.exists():
            try:
                data = json.loads(CONFIG_PATH.read_text())
                return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})
            except Exception as e:  # noqa: BLE001
                print(f"[config] failed to load: {e}")
        return cls()

    def save(self) -> None:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(asdict(self), indent=2))
