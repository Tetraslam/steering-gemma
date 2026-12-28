"""Shared fixtures: a fake backend and a TUI wired to temp state.

Nothing here talks to Modal.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tui import api_client  # noqa: E402


def _meta(name: str, pos: str, neg: str) -> api_client.VectorMeta:
    return api_client.VectorMeta(
        name=name,
        positive_persona=pos,
        negative_persona=neg,
        layers=list(range(20, 50)),
    )


class FakeClient:
    """Stands in for SteeringClient. Records every chat request's steering."""

    requests: list[list[dict]] = []

    def __init__(self, *a, **kw):  # noqa: ARG002
        pass

    async def health(self):
        return {"status": "ok", "model": "fake-gemma"}

    async def list_vectors(self):
        return [
            _meta("happy", "a cheerful person", "a gloomy person"),
            _meta("pirate", "a pirate captain", "a literature professor"),
            _meta("poetic", "a lyrical poet", "a plain technical writer"),
            _meta("formal", "an academic", "someone terminally online"),
        ]

    async def refresh_vectors(self):
        return None

    async def chat_stream(self, messages, steering=None, **kw):  # noqa: ARG002
        mix = [{"name": s.name, "magnitude": s.magnitude} for s in steering or []]
        FakeClient.requests.append(mix)
        for tok in ["arr", ", ", "the sun ", "is out"]:
            await asyncio.sleep(0)
            yield tok


@pytest.fixture
def state_dir(tmp_path, monkeypatch):
    import tui.app
    import tui.config

    cfg = tmp_path / "config.json"
    cfg.write_text('{"api_url": "http://fake.invalid", "render_markdown": false}')
    monkeypatch.setattr(tui.config, "CONFIG_PATH", cfg)
    monkeypatch.setattr(tui.app, "HISTORY_PATH", tmp_path / "history.db")
    monkeypatch.setattr(tui.app, "RECIPES_PATH", tmp_path / "recipes.json")
    monkeypatch.setattr(tui.app, "SteeringClient", FakeClient)
    FakeClient.requests = []
    return tmp_path
