"""steering-gemma — Textual chat TUI with live steering vector controls."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.reactive import reactive
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Static,
)

from .api_client import APIError, SteeringClient, SteeringEntry, VectorMeta
from .config import Config, HISTORY_PATH, RECIPES_PATH
from .history import HistoryStore, Message, Session
from .recipes import Recipe, RecipeStore, format_mix
from .screens import (
    ConfirmScreen,
    EditMessageScreen,
    RecipesScreen,
    SettingsScreen,
    TextPromptScreen,
    TrainScreen,
)
from .widgets import MessageBubble, VectorRow


class SessionItem(ListItem):
    def __init__(self, session: Session) -> None:
        super().__init__(Static(session.title))
        self.session_id = session.id


WELCOME_TEXT = (
    "[b]steering-gemma[/]\n\n"
    "[dim]A direct line into Gemma 4 31B's residual stream.[/]\n"
    "[dim]Toggle a vector on the right, nudge the magnitude, send a message.[/]\n\n"
    "[dim]Press [b]ctrl-n[/] for a new chat, [b]ctrl-r[/] to refresh vectors,[/]\n"
    "[dim][b]ctrl-t[/] to train a new vector, [b]ctrl-o[/] for recipes,[/]\n"
    "[dim][b]ctrl-s[/] for settings.[/]"
)


@dataclass
class VecState:
    meta: VectorMeta
    enabled: bool = False
    magnitude: float = 0.0


class SteeringApp(App):
    CSS_PATH = "styles.tcss"
    TITLE = "steering-gemma"

    BINDINGS = [
        Binding("ctrl+n", "new_session", "New chat"),
        Binding("ctrl+d", "delete_session", "Delete chat"),
        Binding("f2", "rename_session", "Rename"),
        Binding("ctrl+e", "edit_last_message", "Edit"),
        Binding("ctrl+backspace", "pop_last_message", "Pop msg"),
        Binding("ctrl+r", "refresh_vectors", "Refresh"),
        Binding("ctrl+t", "train_vector", "Train"),
        Binding("ctrl+o", "open_recipes", "Recipes"),
        Binding("ctrl+s", "open_settings", "Settings"),
        Binding("ctrl+m", "toggle_markdown", "Markdown"),
        Binding("ctrl+q", "quit", "Quit"),
        Binding("escape", "stop_or_blur", "Stop", show=False),
    ]

    is_busy: reactive[bool] = reactive(False)

    def __init__(self):
        super().__init__()
        self.config = Config.load()
        self.history = HistoryStore(HISTORY_PATH)
        self.recipes = RecipeStore(RECIPES_PATH)
        self.client: Optional[SteeringClient] = None
        self.vectors: dict[str, VecState] = {}
        self.current_session: Optional[Session] = None
        self._streaming_bubble: Optional[MessageBubble] = None
        # Set when a chat stream is in flight; used by escape-to-cancel.
        self._chat_worker: Optional[Any] = None  # type: ignore[name-defined]

    # ------------------------------------------------------------------ compose
    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="root"):
            # Sessions
            with Vertical(id="sessions-pane"):
                yield Static("◉ sessions", classes="pane-title")
                with Vertical(id="session-buttons"):
                    yield Button("+ new chat", id="btn-new", variant="primary")
                    yield Button("✕ delete", id="btn-del", variant="error")
                yield ListView(id="sessions-list")
            # Chat
            with Vertical(id="chat-pane"):
                yield VerticalScroll(
                    Static(WELCOME_TEXT, classes="transcript-empty"),
                    id="transcript",
                )
                with Horizontal(id="input-row"):
                    yield Input(placeholder="Talk to gemma…", id="user-input")
                    yield Button("send", id="send-btn", variant="primary")
            # Steering
            with Vertical(id="steering-pane"):
                yield Static("⟁ steering", classes="pane-title")
                yield VerticalScroll(id="vectors-list")
                with Horizontal(id="vec-actions"):
                    yield Button("refresh", id="btn-refresh", variant="default")
                    yield Button("recipes", id="btn-recipes", variant="default")
                    yield Button("+ train", id="btn-train", variant="success")
        with Horizontal(id="status-bar"):
            yield Static("ready", id="status-text")
            yield Static("○ disconnected", id="status-conn")
        yield Footer()

    # ------------------------------------------------------------------ lifecycle
    def on_mount(self) -> None:
        self.refresh_sessions_list()
        if not self.config.api_url:
            self.action_open_settings()
        else:
            self.connect_and_load()

        # Load most recent session, or create one.
        sessions = self.history.list_sessions()
        if sessions:
            self.load_session(sessions[0])
        else:
            self.action_new_session()

    def set_status(self, text: str, *, busy: bool = False) -> None:
        self.is_busy = busy
        self.query_one("#status-text", Static).update(text)

    def set_connection(self, ok: bool, label: str) -> None:
        elem = self.query_one("#status-conn", Static)
        elem.update(label)
        if ok:
            elem.remove_class("--bad")
        else:
            elem.add_class("--bad")

    # ------------------------------------------------------------------ sessions
    def refresh_sessions_list(self) -> None:
        listv = self.query_one("#sessions-list", ListView)
        sessions = self.history.list_sessions()
        wanted_ids = {s.id for s in sessions}
        # Remove obsolete items.
        for child in list(listv.children):
            if isinstance(child, SessionItem) and child.session_id not in wanted_ids:
                child.remove()
        # Sync to desired order — rebuild by removing all surviving items and re-adding.
        # (Order changes when sessions get touched, so doing this is simplest.)
        present_ids = {c.session_id for c in listv.children if isinstance(c, SessionItem)}
        # Drop everything in present_ids that won't be in the right order.
        for child in list(listv.children):
            if isinstance(child, SessionItem):
                child.remove()
        for s in sessions:
            listv.append(SessionItem(s))
        _ = present_ids  # noqa: F841

    def load_session(self, session: Session) -> None:
        self.current_session = session
        # Restore steering from session.
        self._apply_steering_state(session.steering)
        # Redraw transcript.
        transcript = self.query_one("#transcript", VerticalScroll)
        for child in list(transcript.children):
            child.remove()
        msgs = self.history.messages_for(session.id)
        if not msgs:
            transcript.mount(Static(WELCOME_TEXT, classes="transcript-empty"))
        else:
            for m in msgs:
                bubble = MessageBubble(
                    role=m.role,
                    content=m.content,
                    steering=m.steering,
                    markdown=self.config.render_markdown,
                )
                transcript.mount(bubble)
        self.set_status(f"session: {session.title}")
        # Highlight in list
        listv = self.query_one("#sessions-list", ListView)
        for idx, item in enumerate(listv.children):
            if isinstance(item, SessionItem) and item.session_id == session.id:
                listv.index = idx
                break

    def _apply_steering_state(self, steering: list[dict]) -> None:
        wanted = {s["name"]: float(s.get("magnitude", 0.0)) for s in steering}
        for name, state in self.vectors.items():
            mag = wanted.get(name, 0.0)
            state.enabled = name in wanted and mag != 0.0
            state.magnitude = mag
        self._sync_vector_widgets_from_state()

    def _sync_vector_widgets_from_state(self) -> None:
        try:
            list_pane = self.query_one("#vectors-list", VerticalScroll)
        except Exception:
            return
        for row in list_pane.query(VectorRow):
            state = self.vectors.get(row.vec_name)
            if state:
                row.set_state(state.enabled, state.magnitude)

    def _current_steering_payload(self) -> list[dict]:
        return [
            {"name": name, "magnitude": st.magnitude}
            for name, st in self.vectors.items()
            if st.enabled and st.magnitude != 0.0
        ]

    def _persist_session_steering(self) -> None:
        if self.current_session is None:
            return
        steering = self._current_steering_payload()
        self.history.update_session_steering(self.current_session.id, steering)
        self.current_session.steering = steering

    # ------------------------------------------------------------------ vectors
    @work(exclusive=True, group="vectors")
    async def connect_and_load(self) -> None:
        if not self.config.api_url:
            return
        self.client = SteeringClient(self.config.api_url)
        try:
            self.set_status("connecting to backend…")
            info = await self.client.health()
            self.set_connection(True, f"● {info.get('model', 'gemma')}")
            await self.load_vectors()
            self.set_status("ready")
        except Exception as e:  # noqa: BLE001
            self.set_connection(False, "○ unreachable")
            self.set_status(f"error: {e}")
            self.notify(f"Cannot reach backend: {e}", severity="error")

    async def load_vectors(self) -> None:
        if self.client is None:
            return
        metas = await self.client.list_vectors()
        # Preserve existing on/mag state when a vector is still present.
        existing = self.vectors
        self.vectors = {}
        for m in metas:
            prev = existing.get(m.name)
            self.vectors[m.name] = VecState(
                meta=m,
                enabled=prev.enabled if prev else False,
                magnitude=prev.magnitude if prev else 0.0,
            )
        # If we're inside a session with steering snapshot, re-apply it.
        if self.current_session:
            self._apply_steering_state(self.current_session.steering)
        self._render_vectors_pane()

    def _render_vectors_pane(self) -> None:
        pane = self.query_one("#vectors-list", VerticalScroll)
        pane.remove_children()
        if not self.vectors:
            pane.mount(Static("[dim]no vectors yet — train one with ctrl-t[/]"))
            return
        for name, state in self.vectors.items():
            row = VectorRow(
                name=name,
                description=state.meta.description,
                positive=state.meta.positive_persona,
                negative=state.meta.negative_persona,
                layers=state.meta.layers or [],
                enabled=state.enabled,
                magnitude=state.magnitude,
            )
            pane.mount(row)

    @on(VectorRow.Changed)
    def _on_vector_changed(self, event: VectorRow.Changed) -> None:
        if event.name not in self.vectors:
            return
        st = self.vectors[event.name]
        st.enabled = event.enabled
        st.magnitude = event.magnitude
        self._persist_session_steering()

    @on(VectorRow.DeleteRequested)
    def _on_vector_delete_requested(self, event: VectorRow.DeleteRequested) -> None:
        name = event.name

        def _confirmed(ok: bool) -> None:
            if ok:
                self.delete_vector_worker(name)

        self.push_screen(ConfirmScreen(f"Delete vector '{name}'? This is permanent."), _confirmed)

    @work(exclusive=True, group="vec-delete")
    async def delete_vector_worker(self, name: str) -> None:
        if self.client is None:
            self.notify("Set API URL first.", severity="error")
            return
        try:
            self.set_status(f"deleting '{name}'…", busy=True)
            await self.client.delete_vector(name)
            # Strip from active steering on every session that uses it.
            for sess in self.history.list_sessions():
                cleaned = [s for s in sess.steering if s.get("name") != name]
                if cleaned != sess.steering:
                    self.history.update_session_steering(sess.id, cleaned)
            if self.current_session:
                self.current_session.steering = [
                    s for s in self.current_session.steering if s.get("name") != name
                ]
            self.vectors.pop(name, None)
            self._render_vectors_pane()
            self.notify(f"deleted '{name}'", severity="information", timeout=2.0)
            self.set_status(f"deleted '{name}'")
        except Exception as e:  # noqa: BLE001
            self.set_status(f"delete failed: {e}")
            self.notify(f"Delete failed: {e}", severity="error")
        finally:
            self.is_busy = False

    # ------------------------------------------------------------------ actions
    def action_new_session(self) -> None:
        steering = self._current_steering_payload() or list(self.config.default_steering)
        sess = self.history.create_session(title="new chat", steering=steering)
        self.refresh_sessions_list()
        self.load_session(sess)
        self.query_one("#user-input", Input).focus()

    def action_delete_session(self) -> None:
        if self.current_session is None:
            return

        def _do(ok: bool) -> None:
            if not ok or self.current_session is None:
                return
            sid = self.current_session.id
            self.history.delete_session(sid)
            self.current_session = None
            self.refresh_sessions_list()
            sessions = self.history.list_sessions()
            if sessions:
                self.load_session(sessions[0])
            else:
                self.action_new_session()

        self.push_screen(ConfirmScreen(f"Delete '{self.current_session.title}'?"), _do)

    def action_refresh_vectors(self) -> None:
        self.refresh_vectors_worker()

    @work(exclusive=True, group="refresh")
    async def refresh_vectors_worker(self) -> None:
        if self.client is None:
            self.notify("Set API URL first (ctrl-s).", severity="warning")
            return
        try:
            self.set_status("refreshing vectors…", busy=True)
            await self.client.refresh_vectors()
            await self.load_vectors()
            self.set_status(f"loaded {len(self.vectors)} vectors")
        except Exception as e:  # noqa: BLE001
            self.set_status(f"refresh failed: {e}")
            self.notify(f"Refresh failed: {e}", severity="error")
        finally:
            self.is_busy = False

    def action_train_vector(self) -> None:
        def _on_close(result: dict | None) -> None:
            if not result:
                return
            self.train_worker(result)

        self.push_screen(TrainScreen(), _on_close)

    @work(exclusive=True, group="train")
    async def train_worker(self, spec: dict) -> None:
        if self.client is None:
            self.notify("Set API URL first.", severity="error")
            return
        try:
            self.set_status(f"training vector '{spec['name']}' (~2-3 min)…", busy=True)
            await self.client.train_vector(
                name=spec["name"],
                positive=spec["positive"],
                negative=spec["negative"],
                description=spec.get("description", ""),
            )
            self.notify(f"Trained vector '{spec['name']}'", severity="information")
            await self.load_vectors()
            self.set_status(f"trained '{spec['name']}'")
        except APIError as e:
            self.set_status(f"train failed: {e}")
            self.notify(f"Train failed: {e}", severity="error")
        except Exception as e:  # noqa: BLE001
            self.set_status(f"train failed: {e}")
            self.notify(f"Train failed: {e}", severity="error")
        finally:
            self.is_busy = False

    def action_open_recipes(self) -> None:
        def _on_close(recipe: Recipe | None) -> None:
            if recipe is not None:
                self.apply_recipe(recipe)

        self.push_screen(
            RecipesScreen(self.recipes, self._current_steering_payload(), set(self.vectors)),
            _on_close,
        )

    def apply_recipe(self, recipe: Recipe) -> None:
        """Set every dial to the recipe's mix. Dials not in the recipe go to zero."""
        missing = [s["name"] for s in recipe.steering if s["name"] not in self.vectors]
        self._apply_steering_state(recipe.steering)
        self._persist_session_steering()
        applied = format_mix(self._current_steering_payload()) or "nothing"
        self.set_status(f"recipe '{recipe.name}' · {applied}")
        if missing:
            self.notify(
                f"recipe '{recipe.name}' wants {', '.join(missing)}, which this backend doesn't have",
                severity="warning",
            )
        else:
            self.notify(f"applied '{recipe.name}'", timeout=2.0)

    def action_open_settings(self) -> None:
        def _on_close(result: dict | None) -> None:
            if not result:
                return
            for k, v in result.items():
                setattr(self.config, k, v)
            self.config.save()
            self.connect_and_load()

        self.push_screen(
            SettingsScreen(
                api_url=self.config.api_url,
                system_prompt=self.config.system_prompt,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
            ),
            _on_close,
        )

    def action_stop_or_blur(self) -> None:
        """Escape: if streaming, cancel the stream (keeping partial text).
        Otherwise just unfocus the active widget."""
        if self.is_busy and self._chat_worker is not None:
            try:
                self._chat_worker.cancel()
            except Exception:  # noqa: BLE001
                pass
            self.notify("stopped — partial response saved", timeout=2.0)
            return
        self.set_focus(None)

    def action_rename_session(self) -> None:
        if self.current_session is None:
            return
        sess = self.current_session

        def _on_close(new_title: str | None) -> None:
            if new_title is None:
                return
            title = new_title.strip() or sess.title
            self.history.rename_session(sess.id, title)
            sess.title = title
            self.refresh_sessions_list()

        self.push_screen(
            TextPromptScreen("rename chat", initial=sess.title, placeholder="title"),
            _on_close,
        )

    def action_edit_last_message(self) -> None:
        """Open an editor on the LAST message of the current session
        (whether user or assistant). Saving updates the DB row and the
        rendered bubble; no auto-regeneration."""
        if self.is_busy:
            self.notify("can't edit while generating", severity="warning")
            return
        if self.current_session is None:
            return
        msgs = self.history.messages_for(self.current_session.id)
        if not msgs:
            self.notify("nothing to edit", severity="warning")
            return
        last = msgs[-1]

        def _on_close(new_text: str | None) -> None:
            if new_text is None:
                return
            self._update_message(last.id, new_text)

        self.push_screen(EditMessageScreen(role=last.role, content=last.content), _on_close)

    def _update_message(self, msg_id: int, new_text: str) -> None:
        # Update DB.
        with self.history._conn:  # noqa: SLF001
            self.history._conn.execute(  # noqa: SLF001
                "UPDATE messages SET content = ? WHERE id = ?",
                (new_text, msg_id),
            )
        # Update the bubble in-place if it's the last one we mounted.
        try:
            transcript = self.query_one("#transcript", VerticalScroll)
            bubbles = list(transcript.query(MessageBubble))
            if bubbles:
                bubbles[-1].set_content(new_text)
            transcript.scroll_end(animate=False)
        except Exception:  # noqa: BLE001
            pass
        self.notify("message updated", timeout=1.5)

    def action_pop_last_message(self) -> None:
        """Strict LIFO: remove the last message (user or assistant) from
        the current session. Repeat to peel further back."""
        if self.is_busy:
            self.notify("can't delete while generating", severity="warning")
            return
        if self.current_session is None:
            return
        msgs = self.history.messages_for(self.current_session.id)
        if not msgs:
            return
        last = msgs[-1]
        with self.history._conn:  # noqa: SLF001
            self.history._conn.execute(  # noqa: SLF001
                "DELETE FROM messages WHERE id = ?", (last.id,)
            )
        try:
            transcript = self.query_one("#transcript", VerticalScroll)
            bubbles = list(transcript.query(MessageBubble))
            if bubbles:
                bubbles[-1].remove()
        except Exception:  # noqa: BLE001
            pass
        # If we just removed the last message, show the welcome again.
        remaining = self.history.messages_for(self.current_session.id)
        if not remaining:
            try:
                transcript = self.query_one("#transcript", VerticalScroll)
                transcript.mount(Static(WELCOME_TEXT, classes="transcript-empty"))
            except Exception:  # noqa: BLE001
                pass
        self.notify(f"removed last {last.role} message", timeout=1.5)

    def action_toggle_markdown(self) -> None:
        self.config.render_markdown = not self.config.render_markdown
        self.config.save()
        # Re-render every bubble in the current transcript.
        try:
            transcript = self.query_one("#transcript", VerticalScroll)
        except Exception:
            return
        for bubble in transcript.query(MessageBubble):
            bubble.set_markdown(self.config.render_markdown)
        self.notify(
            f"markdown {'on' if self.config.render_markdown else 'off'}",
            timeout=1.5,
        )

    # ------------------------------------------------------------------ buttons
    @on(Button.Pressed, "#btn-new")
    def _on_btn_new(self) -> None:
        self.action_new_session()

    @on(Button.Pressed, "#btn-del")
    def _on_btn_del(self) -> None:
        self.action_delete_session()

    @on(Button.Pressed, "#btn-refresh")
    def _on_btn_refresh(self) -> None:
        self.action_refresh_vectors()

    @on(Button.Pressed, "#btn-recipes")
    def _on_btn_recipes(self) -> None:
        self.action_open_recipes()

    @on(Button.Pressed, "#btn-train")
    def _on_btn_train(self) -> None:
        self.action_train_vector()

    @on(Button.Pressed, "#send-btn")
    def _on_btn_send(self) -> None:
        self._send_current_input()

    @on(Input.Submitted, "#user-input")
    def _on_input_submit(self, event: Input.Submitted) -> None:
        self._send_current_input()

    @on(ListView.Selected, "#sessions-list")
    def _on_session_selected(self, event: ListView.Selected) -> None:
        if not isinstance(event.item, SessionItem):
            return
        sid = event.item.session_id
        if self.current_session is not None and self.current_session.id == sid:
            return
        for s in self.history.list_sessions():
            if s.id == sid:
                self.load_session(s)
                break

    # ------------------------------------------------------------------ chat
    def _send_current_input(self) -> None:
        if self.is_busy:
            self.notify("Still generating — hold up.", severity="warning")
            return
        inp = self.query_one("#user-input", Input)
        text = inp.value.strip()
        if not text:
            return
        if self.client is None:
            self.notify("Configure the API URL first (ctrl-s).", severity="error")
            return
        inp.value = ""
        self._chat_worker = self.send_message_worker(text)

    @work(exclusive=True, group="chat")
    async def send_message_worker(self, text: str) -> None:
        if self.current_session is None:
            self.action_new_session()
        assert self.current_session is not None
        sess = self.current_session

        steering = self._current_steering_payload()
        # Auto-title from first user message.
        new_title = None
        if not self.history.messages_for(sess.id):
            new_title = text.strip().splitlines()[0][:40]

        user_msg = self.history.add_message(sess.id, "user", text, steering=steering)

        transcript = self.query_one("#transcript", VerticalScroll)
        for empty in transcript.query(".transcript-empty"):
            empty.remove()
        user_bubble = MessageBubble(
            role="user",
            content=user_msg.content,
            steering=user_msg.steering,
            markdown=self.config.render_markdown,
        )
        transcript.mount(user_bubble)
        bubble = MessageBubble(
            role="assistant",
            content="",
            steering=steering,
            markdown=self.config.render_markdown,
        )
        bubble.set_streaming(True)
        transcript.mount(bubble)
        transcript.scroll_end(animate=False)
        self._streaming_bubble = bubble

        if new_title:
            self.history.rename_session(sess.id, new_title)
            sess.title = new_title
            self.refresh_sessions_list()

        messages = self.history.to_api_messages(
            sess.id, include_system=self.config.system_prompt or None
        )

        steering_entries = [SteeringEntry(name=s["name"], magnitude=s["magnitude"]) for s in steering]
        accumulated: list[str] = []
        first_token_at: Optional[float] = None
        chunk_count = 0
        # Background coroutine that nudges status text if the first token
        # is slow to arrive (Modal cold-start: ~3-5 min spinning up vLLM
        # on a fresh H100).
        state = {"first_token": False}

        async def cold_start_watcher():
            messages = [
                (3.0, "waiting for gemma…", None),
                (
                    12.0,
                    "warming up gemma · cold start ~3-5 min on H100",
                    "[dim italic]🔌 gemma container is loading on a fresh H100 — happens after a deploy or ~15 min of idle[/]",
                ),
                (
                    90.0,
                    "still warming up · weights loading…",
                    "[dim italic]🔌 still loading 31B weights & compiling — hang tight[/]",
                ),
                (
                    240.0,
                    "still warming up · capturing CUDA graphs…",
                    "[dim italic]🔌 almost there — vLLM is capturing CUDA graphs[/]",
                ),
            ]
            t0 = time.monotonic()
            idx = 0
            while not state["first_token"]:
                await asyncio.sleep(0.5)
                el = time.monotonic() - t0
                while idx < len(messages) and el >= messages[idx][0]:
                    _, status, footer = messages[idx]
                    self.set_status(status, busy=True)
                    if footer:
                        bubble.set_footer("\n" + footer)
                    idx += 1
                if idx >= len(messages):
                    break

        watcher_task = asyncio.create_task(cold_start_watcher())
        try:
            self.set_status("generating…", busy=True)
            assert self.client is not None
            start = time.monotonic()
            async for chunk in self.client.chat_stream(
                messages=messages,
                steering=steering_entries,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
            ):
                if first_token_at is None:
                    first_token_at = time.monotonic()
                    state["first_token"] = True
                chunk_count += 1
                accumulated.append(chunk)
                bubble.append(chunk)
                # Live TPS in the bubble footer — updated every few chunks so
                # we're not rebuilding the footer on every single token.
                if chunk_count % 4 == 0 or chunk_count == 1:
                    elapsed = time.monotonic() - first_token_at
                    tps = chunk_count / elapsed if elapsed > 0 else 0.0
                    bubble.set_footer(
                        f"\n[dim italic]⏱  {tps:.1f} tok/s · {chunk_count} tok · streaming…[/]"
                    )
                    self.set_status(
                        f"generating · {chunk_count} tok · {tps:.1f} tok/s",
                        busy=True,
                    )
                transcript.scroll_end(animate=False)
            final_text = "".join(accumulated)
            self.history.add_message(sess.id, "assistant", final_text, steering=steering)
            # Final telemetry.
            now = time.monotonic()
            stream_secs = (now - first_token_at) if first_token_at else 0.0
            ttft = (first_token_at - start) if first_token_at else 0.0
            tps = (chunk_count / stream_secs) if stream_secs > 0 else 0.0
            footer = (
                f"\n[dim italic]⏱  {tps:.1f} tok/s · {chunk_count} tok · "
                f"{stream_secs:.1f}s · ttft {ttft*1000:.0f}ms[/]"
            )
            bubble.set_footer(footer)
            await bubble.finish_stream()  # flush markdown stream if any
            bubble.set_streaming(False)
            self.set_status(f"ready · {tps:.1f} tok/s · {chunk_count} tok")
        except asyncio.CancelledError:
            # User hit escape mid-stream — save whatever we have so far.
            partial = "".join(accumulated)
            if partial:
                self.history.add_message(sess.id, "assistant", partial, steering=steering)
            try:
                await bubble.finish_stream()
            except Exception:  # noqa: BLE001
                pass
            bubble.set_streaming(False)
            if partial:
                bubble.set_footer("\n[dim italic]⏹  stopped by user · partial response kept[/]")
            else:
                bubble.set_footer("\n[dim italic]⏹  stopped before any tokens arrived[/]")
            self.set_status("stopped")
            raise
        except APIError as e:
            bubble.set_streaming(False)
            bubble.append(f"\n\n[red]error:[/] {e}")
            self.set_status(f"error: {e}")
        except Exception as e:  # noqa: BLE001
            bubble.set_streaming(False)
            bubble.append(f"\n\n[red]error:[/] {e}")
            self.set_status(f"error: {e}")
        finally:
            state["first_token"] = True  # stop the watcher
            watcher_task.cancel()
            try:
                await watcher_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._streaming_bubble = None
            self._chat_worker = None
            self.is_busy = False


def main() -> None:
    app = SteeringApp()
    app.run()


if __name__ == "__main__":
    main()
