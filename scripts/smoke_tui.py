"""Headless smoke test: boot the TUI, mock the API, exercise basic flows.

Run with:  uv run python scripts/smoke_tui.py
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

# Ensure repo root is on the path.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


async def amain() -> int:
    # Redirect state to a tempdir so this test doesn't touch your real history.
    tmp = tempfile.mkdtemp(prefix="steering-gemma-smoke-")
    os.environ["STEERING_GEMMA_CONFIG"] = str(Path(tmp) / "config.json")
    os.environ["STEERING_GEMMA_HISTORY"] = str(Path(tmp) / "history.db")

    # Pre-seed a config so the settings dialog doesn't pop up.
    cfg_path = Path(os.environ["STEERING_GEMMA_CONFIG"])
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text('{"api_url": "http://invalid.local"}')

    # Monkeypatch the API client so we don't actually try to talk to Modal.
    from tui import api_client

    class FakeClient:
        def __init__(self, *a, **kw):  # noqa: ARG002
            pass

        async def health(self):
            return {"status": "ok", "model": "fake", "layers": 60, "hidden_size": 5120}

        async def list_vectors(self):
            return [
                api_client.VectorMeta(
                    name="happy",
                    description="cheerful vs. sad",
                    positive_persona="cheerful person",
                    negative_persona="sad person",
                    layers=list(range(20, 50)),
                ),
                api_client.VectorMeta(
                    name="pirate",
                    description="pirate vs. professor",
                    positive_persona="pirate captain",
                    negative_persona="literature professor",
                    layers=list(range(20, 50)),
                ),
            ]

        async def refresh_vectors(self):
            return None

        async def chat_stream(self, messages, steering=None, **kw):  # noqa: ARG002
            for tok in ["hello", " ", "world", "!", " ", "(", str(steering or []), ")"]:
                await asyncio.sleep(0.01)
                yield tok

        async def train_vector(self, **kw):  # noqa: ARG002
            return {"status": "saved"}

    api_client.SteeringClient = FakeClient  # type: ignore[assignment]
    # Re-import the app module after patch (in case it cached the class).
    from tui.app import SteeringApp

    app = SteeringApp()
    # Print full traceback on worker failures
    orig_handler = app._handle_exception
    def _trace_handler(exc):
        import traceback
        print("\n=== WORKER EXC ===")
        traceback.print_exception(type(exc), exc, exc.__traceback__)
        print("=== /WORKER EXC ===\n")
        orig_handler(exc)
    app._handle_exception = _trace_handler
    async with app.run_test(size=(160, 48)) as pilot:
        await pilot.pause(0.3)
        # Health + vectors should be loaded.
        assert len(app.vectors) == 2, f"expected 2 vectors, got {len(app.vectors)}"
        assert "happy" in app.vectors and "pirate" in app.vectors
        print("✓ vectors loaded:", list(app.vectors))

        # Create a session
        await pilot.press("ctrl+n")
        await pilot.pause(0.1)
        assert app.current_session is not None
        print("✓ session created:", app.current_session.id)

        # Toggle a vector via state
        app.vectors["happy"].enabled = True
        app.vectors["happy"].magnitude = 1.5
        app._sync_vector_widgets_from_state()
        await pilot.pause(0.05)
        payload = app._current_steering_payload()
        assert payload == [{"name": "happy", "magnitude": 1.5}], payload
        print("✓ steering payload:", payload)

        # Send a message
        inp = app.query_one("#user-input")
        inp.value = "hi"
        app._send_current_input()
        await pilot.pause(1.0)

        # Check transcript has our user message + assistant reply
        from tui.widgets import MessageBubble

        bubbles = list(app.query(MessageBubble))
        roles = [b.role for b in bubbles]
        print("✓ transcript roles:", roles)
        assert "user" in roles and "assistant" in roles, roles

        # Check history persisted
        msgs = app.history.messages_for(app.current_session.id)
        print(f"✓ history rows: {len(msgs)}")
        assert len(msgs) == 2

        # Delete session via action -> push_screen ConfirmScreen, we'll just verify the path:
        sid = app.current_session.id
        app.history.delete_session(sid)
        assert not any(s.id == sid for s in app.history.list_sessions())
        print("✓ delete works")

    print("\nALL TUI SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
