"""Reusable widgets for the steering-gemma TUI."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

def _safe(text: str) -> str:
    """Escape literal text so Textual markup ignores it.

    `textual.markup.escape` only escapes recognised tag patterns and leaves
    `[name=value]` shaped content alone — which then trips the parser on
    things like `SteeringEntry(name='x', magnitude=1.5)`. Just escape every
    `[`.
    """
    return text.replace("\\", "\\\\").replace("[", r"\[")


def _summarize_persona(positive: str, negative: str, max_len: int = 26) -> str:
    """Shorten a persona pair into a `head ↔ head` label."""
    def head(s: str) -> str:
        s = s.strip()
        # Strip leading "a person who is", "an", "a", etc.
        for prefix in (
            "a person who is ",
            "a person who ",
            "a person ",
            "an assistant who ",
            "an ",
            "a ",
        ):
            if s.lower().startswith(prefix):
                s = s[len(prefix):]
                break
        # Take the first clause.
        for sep in (",", ";", " who ", " that ", " and ", " — "):
            if sep in s:
                s = s.split(sep, 1)[0]
        s = s.strip()
        if len(s) > max_len:
            s = s[: max_len - 1].rstrip() + "…"
        return s

    return f"{head(positive)} ↔ {head(negative)}"


def _magnitude_bar(magnitude: float, min_mag: float, max_mag: float, width: int = 26) -> str:
    """Render a ━━━│━━●━━━ style bar with a coloured marker.

    Returns Textual-markup-safe text. The bar is `width` cells wide between
    the −X and +X labels.
    """
    span = max_mag - min_mag
    if span <= 0:
        span = 1
    pos = round((magnitude - min_mag) / span * (width - 1))
    pos = max(0, min(width - 1, pos))
    zero_pos = round((0 - min_mag) / span * (width - 1))
    zero_pos = max(0, min(width - 1, zero_pos))

    if magnitude > 0:
        marker_color = "green"
        fill_lo, fill_hi = zero_pos, pos
    elif magnitude < 0:
        marker_color = "red"
        fill_lo, fill_hi = pos, zero_pos
    else:
        marker_color = "dim"
        fill_lo = fill_hi = -1

    cells: list[str] = []
    for i in range(width):
        if i == pos:
            cells.append(f"[bold {marker_color}]●[/]")
        elif i == zero_pos:
            cells.append("[dim]│[/]")
        elif fill_lo < i < fill_hi:
            cells.append(f"[{marker_color}]━[/]")
        else:
            cells.append("[dim]·[/]")
    return "".join(cells)
import asyncio
from typing import Optional

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import Button, Input, Markdown, Static


def _fmt_magnitude(value: float) -> str:
    sign = "+" if value > 0 else ("−" if value < 0 else " ")
    return f"{sign}{abs(value):.2f}"


class MessageBubble(Vertical):
    """A single chat message (user, assistant, or system).

    Layout: header (role + steering snapshot) → body → footer (telemetry).

    Body rendering modes:
    * **Markdown** for assistant messages when the user enables markdown — uses
      Textual's `Markdown` widget plus `Markdown.get_stream()` so token chunks
      render *progressively* without re-parsing the whole document on every
      append. The stream batches rapid writes so we don't repaint 50× a second.
    * **Static** for user/system messages and for assistant messages when
      markdown is off — plain escaped text, updated in place.
    """

    DEFAULT_CSS = ""

    def __init__(
        self,
        role: str,
        content: str = "",
        steering: list[dict] | None = None,
        markdown: bool = False,
    ):
        super().__init__()
        self.role = role
        self._body = content
        self.steering = steering or []
        self._use_markdown = bool(markdown) and role == "assistant"
        self._footer: str = ""
        self._streaming = False
        # Markdown.get_stream() handle; lazy-initialised on first stream write.
        self._md_stream: Optional[object] = None
        self.add_class("msg")
        self.add_class(f"msg-{role}")

    def compose(self) -> ComposeResult:
        yield Static(self._render_header(), classes="msg-header")
        if self._use_markdown:
            md = Markdown(self._body, classes="msg-body-md")
            yield md
        else:
            yield Static(self._render_static_body(), classes="msg-body-static")
        yield Static(self._footer, classes="msg-footer")

    # -- header / footer rendering ---------------------------------------
    def _render_header(self) -> str:
        role_line = {
            "user": "[bold cyan]you[/]",
            "assistant": "[bold green]gemma[/]",
            "system": "[bold yellow]system[/]",
        }.get(self.role, f"[bold]{_safe(self.role)}[/]")
        if self.steering:
            parts = [
                f"{_safe(s['name'])} {_fmt_magnitude(s['magnitude'])}"
                for s in self.steering
                if s.get("magnitude", 0) != 0
            ]
            if parts:
                return f"{role_line}\n  [italic dim]steering: " + ", ".join(parts) + "[/]"
        return role_line

    def _render_static_body(self) -> str:
        if self._body:
            return _safe(self._body)
        return "[dim italic]…[/]"

    # -- streaming-friendly mutation API ---------------------------------
    def append(self, chunk: str) -> None:
        """Append a chunk to the body. Safe to call from sync code.

        For markdown mode we route the chunk through Textual's
        `MarkdownStream` (which itself batches writes); for raw mode we
        just update the Static.
        """
        if not chunk:
            return
        self._body += chunk
        if self._use_markdown:
            try:
                md = self.query_one(".msg-body-md", Markdown)
            except Exception:  # noqa: BLE001 — widget not yet mounted
                return
            if self._md_stream is None:
                self._md_stream = Markdown.get_stream(md)
            # Schedule the write — the stream batches rapid writes, so we
            # don't await every chunk individually.
            stream = self._md_stream
            try:
                asyncio.get_running_loop().create_task(stream.write(chunk))
            except RuntimeError:
                # No running loop; nothing to do safely. The body will
                # render in full on the next set_content() / finalize().
                pass
        else:
            try:
                self.query_one(".msg-body-static", Static).update(self._render_static_body())
            except Exception:  # noqa: BLE001
                pass

    def set_content(self, content: str) -> None:
        """Replace the body in one go (used for non-streaming edits)."""
        self._body = content
        if self._use_markdown:
            try:
                md = self.query_one(".msg-body-md", Markdown)
                md.update(content)
            except Exception:  # noqa: BLE001
                pass
        else:
            try:
                self.query_one(".msg-body-static", Static).update(self._render_static_body())
            except Exception:  # noqa: BLE001
                pass

    async def finish_stream(self) -> None:
        """Flush and close the markdown stream if one is open."""
        if self._md_stream is None:
            return
        try:
            await self._md_stream.stop()
        except Exception:  # noqa: BLE001
            pass
        self._md_stream = None

    def set_streaming(self, streaming: bool) -> None:
        was_streaming = self._streaming
        self._streaming = streaming
        if was_streaming and not streaming:
            # Schedule the stream close. Caller can also `await finish_stream()`
            # explicitly for deterministic ordering.
            if self._md_stream is not None:
                try:
                    asyncio.get_running_loop().create_task(self.finish_stream())
                except RuntimeError:
                    pass

    def set_footer(self, footer: str) -> None:
        self._footer = footer
        try:
            self.query_one(".msg-footer", Static).update(footer)
        except Exception:  # noqa: BLE001
            pass

    def set_markdown(self, on: bool) -> None:
        """Switch render mode. We swap the body widget rather than trying
        to in-place mutate. Streams are dropped — non-streaming use only."""
        want = bool(on) and self.role == "assistant"
        if self._use_markdown == want:
            return
        self._use_markdown = want
        # If a stream is alive, close it (best-effort).
        if self._md_stream is not None:
            try:
                asyncio.get_running_loop().create_task(self.finish_stream())
            except RuntimeError:
                self._md_stream = None
        # Replace the body widget.
        try:
            old = self.query_one(".msg-body-md", Markdown)
        except Exception:  # noqa: BLE001
            try:
                old = self.query_one(".msg-body-static", Static)
            except Exception:  # noqa: BLE001
                return
        if want:
            new = Markdown(self._body, classes="msg-body-md")
        else:
            new = Static(self._render_static_body(), classes="msg-body-static")
        # Mount the new widget where the old was, then remove old.
        self.mount(new, after=old)
        old.remove()


class VectorRow(Vertical):
    """A single steering vector controller.

    The interface is intentionally bar-driven: the magnitude **is** the
    on/off — 0.00 means "this vector contributes nothing". The whole row
    glows in the active colour (green for +, red for −) when non-zero.

    Buttons step by 1.0 / 0.5 in either direction, the `0` button resets.
    The magnitude input is also editable directly.
    """

    class Changed(Message):
        def __init__(self, name: str, enabled: bool, magnitude: float) -> None:
            self.name = name
            self.enabled = enabled
            self.magnitude = magnitude
            super().__init__()

    class DeleteRequested(Message):
        def __init__(self, name: str) -> None:
            self.name = name
            super().__init__()

    MIN_MAG = -10.0
    MAX_MAG = 10.0
    STEP_BIG = 1.0
    STEP_SMALL = 0.5

    magnitude: reactive[float] = reactive(0.0)

    def __init__(
        self,
        name: str,
        description: str = "",
        positive: str = "",
        negative: str = "",
        layers: list[int] | None = None,
        enabled: bool = False,
        magnitude: float = 0.0,
    ):
        super().__init__(classes="vector-row")
        self.vec_name = name
        self.vec_description = description
        self.vec_positive = positive
        self.vec_negative = negative
        self.vec_layers = layers or []
        self._initial_mag = magnitude if (enabled and magnitude != 0.0) else magnitude

    def compose(self) -> ComposeResult:
        with Horizontal(classes="vec-head"):
            yield Static(self.vec_name, classes="vec-title")
            yield Input(
                value=f"{self._initial_mag:.2f}",
                id=f"mag-{self.vec_name}",
                restrict=r"-?[0-9]*\.?[0-9]*",
                classes="vec-num",
            )
            yield Button("✕", id=f"del-{self.vec_name}", classes="vec-del")
        yield Static("", id=f"bar-{self.vec_name}", classes="vec-bar")
        with Horizontal(classes="vec-buttons"):
            yield Button("−1",  id=f"m1-{self.vec_name}", classes="vec-btn vec-btn-neg")
            yield Button("−½",  id=f"mh-{self.vec_name}", classes="vec-btn vec-btn-neg-soft")
            yield Button("⟲",   id=f"r0-{self.vec_name}", classes="vec-btn vec-btn-reset")
            yield Button("+½",  id=f"ph-{self.vec_name}", classes="vec-btn vec-btn-pos-soft")
            yield Button("+1",  id=f"p1-{self.vec_name}", classes="vec-btn vec-btn-pos")
        summary = _summarize_persona(self.vec_positive, self.vec_negative) if (self.vec_positive or self.vec_negative) else (self.vec_description or "")
        if summary:
            yield Static(_safe(summary), classes="vec-summary")

    def on_mount(self) -> None:
        self.magnitude = self._initial_mag
        self._refresh_visuals()

    @property
    def enabled(self) -> bool:
        return self.magnitude != 0.0

    def _refresh_visuals(self) -> None:
        bar = self.query_one(f"#bar-{self.vec_name}", Static)
        bar.update(_magnitude_bar(self.magnitude, self.MIN_MAG, self.MAX_MAG))
        self.remove_class("--pos", "--neg")
        if self.magnitude > 0:
            self.add_class("--pos")
        elif self.magnitude < 0:
            self.add_class("--neg")

    @on(Input.Changed)
    def _on_mag_input(self, event: Input.Changed) -> None:
        if not event.input.id or not event.input.id.startswith("mag-"):
            return
        try:
            val = float(event.value) if event.value not in ("", "-", ".", "-.") else 0.0
        except ValueError:
            return
        val = max(self.MIN_MAG, min(self.MAX_MAG, val))
        if val == self.magnitude:
            return
        self.magnitude = val
        self._refresh_visuals()
        self.post_message(self.Changed(self.vec_name, self.enabled, self.magnitude))

    @on(Button.Pressed)
    def _on_button(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        prefix = bid.split("-", 1)[0]
        delta_map = {
            "m1": -self.STEP_BIG,
            "mh": -self.STEP_SMALL,
            "ph": +self.STEP_SMALL,
            "p1": +self.STEP_BIG,
        }
        if prefix == "r0":
            self._set(0.0)
        elif prefix == "del":
            event.stop()
            self.post_message(self.DeleteRequested(self.vec_name))
        elif prefix in delta_map:
            self._set(self.magnitude + delta_map[prefix])

    def _set(self, value: float) -> None:
        value = max(self.MIN_MAG, min(self.MAX_MAG, round(value * 100) / 100))
        if value == self.magnitude:
            return
        self.magnitude = value
        self.query_one(f"#mag-{self.vec_name}", Input).value = f"{value:.2f}"
        self._refresh_visuals()
        self.post_message(self.Changed(self.vec_name, self.enabled, self.magnitude))

    def set_state(self, enabled: bool, magnitude: float) -> None:
        effective = magnitude if enabled else 0.0
        if self.magnitude != effective:
            self.query_one(f"#mag-{self.vec_name}", Input).value = f"{effective:.2f}"
            self.magnitude = effective
            self._refresh_visuals()
