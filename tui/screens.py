"""Modal screens: settings and vector training."""
from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static, TextArea


class SettingsScreen(ModalScreen[dict | None]):
    BINDINGS = [("escape", "dismiss(None)", "Cancel")]

    def __init__(self, api_url: str, system_prompt: str, temperature: float, top_p: float, max_tokens: int):
        super().__init__()
        self.api_url = api_url
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-dialog"):
            yield Static("⚙  Settings", classes="pane-title")
            yield Label("API base URL")
            yield Input(value=self.api_url, placeholder="https://...modal.run", id="i-url")
            yield Label("System prompt")
            yield Input(value=self.system_prompt, id="i-sys")
            yield Label("Temperature")
            yield Input(value=str(self.temperature), id="i-temp", restrict=r"[0-9]*\.?[0-9]*")
            yield Label("Top-p")
            yield Input(value=str(self.top_p), id="i-top", restrict=r"[0-9]*\.?[0-9]*")
            yield Label("Max tokens")
            yield Input(value=str(self.max_tokens), id="i-max", restrict=r"[0-9]+")
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Save", id="save", variant="primary")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        try:
            result = {
                "api_url": self.query_one("#i-url", Input).value.strip(),
                "system_prompt": self.query_one("#i-sys", Input).value,
                "temperature": float(self.query_one("#i-temp", Input).value or "0.7"),
                "top_p": float(self.query_one("#i-top", Input).value or "0.95"),
                "max_tokens": int(self.query_one("#i-max", Input).value or "512"),
            }
        except ValueError:
            self.app.notify("Invalid number in settings", severity="error")
            return
        self.dismiss(result)


class TrainScreen(ModalScreen[dict | None]):
    BINDINGS = [("escape", "dismiss(None)", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="train-dialog"):
            yield Static("✨  Train a new steering vector", classes="pane-title")
            yield Static(
                "Pick a unique name. Describe two contrasting personas the model "
                "should swing between. Training runs on Modal.",
                classes="vector-row-desc",
            )
            yield Label("Name (kebab-case, no spaces)")
            yield Input(placeholder="e.g. shakespearean", id="t-name")
            yield Label("Positive persona description")
            yield Input(placeholder="a Shakespearean playwright in iambic pentameter", id="t-pos")
            yield Label("Negative persona description")
            yield Input(placeholder="a no-nonsense modern technical writer", id="t-neg")
            yield Label("Optional description (shown in UI)")
            yield Input(placeholder="Bard mode toggle.", id="t-desc")
            yield Static(
                "Heads-up: training spins up an H100 and takes ~2-3 minutes. "
                "You can run `modal run backend/modal_app.py::train_cli` from a shell "
                "instead if you want the live logs.",
                classes="vector-row-desc",
            )
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Train", id="ok", variant="primary")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        name = self.query_one("#t-name", Input).value.strip()
        pos = self.query_one("#t-pos", Input).value.strip()
        neg = self.query_one("#t-neg", Input).value.strip()
        desc = self.query_one("#t-desc", Input).value.strip()
        if not name or not pos or not neg:
            self.app.notify("Name, positive, and negative are required.", severity="error")
            return
        self.dismiss({"name": name, "positive": pos, "negative": neg, "description": desc})


class ConfirmScreen(ModalScreen[bool]):
    BINDINGS = [("escape", "dismiss(False)", "Cancel")]

    def __init__(self, message: str):
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-dialog"):
            yield Static(self.message, classes="pane-title")
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Confirm", id="ok", variant="error")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "ok")


class TextPromptScreen(ModalScreen[str | None]):
    """Single-line text prompt (e.g. rename session). Returns the new text
    on Save, None on Cancel."""

    BINDINGS = [("escape", "dismiss(None)", "Cancel")]

    def __init__(self, title: str, initial: str = "", placeholder: str = ""):
        super().__init__()
        self._title = title
        self._initial = initial
        self._placeholder = placeholder

    def compose(self) -> ComposeResult:
        with Vertical(id="settings-dialog"):
            yield Static(self._title, classes="pane-title")
            yield Input(value=self._initial, placeholder=self._placeholder, id="prompt-input")
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Save", id="ok", variant="primary")

    def on_mount(self) -> None:
        inp = self.query_one("#prompt-input", Input)
        inp.focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        val = self.query_one("#prompt-input", Input).value
        self.dismiss(val)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)


class EditMessageScreen(ModalScreen[str | None]):
    """Multi-line edit dialog for a chat message. Returns the new content
    on Save (ctrl-s), None on Cancel (escape)."""

    BINDINGS = [
        Binding("escape", "dismiss(None)", "Cancel"),
        Binding("ctrl+s", "save", "Save"),
    ]

    def __init__(self, role: str, content: str):
        super().__init__()
        self._role = role
        self._content = content

    def compose(self) -> ComposeResult:
        with Vertical(id="train-dialog"):
            yield Static(f"✎  edit {self._role} message", classes="pane-title")
            yield Static(
                "ctrl-s to save · escape to cancel",
                classes="vector-row-desc",
            )
            ta = TextArea(self._content, id="edit-area", soft_wrap=True)
            yield ta
            with Horizontal():
                yield Button("Cancel", id="cancel")
                yield Button("Save", id="ok", variant="primary")

    def on_mount(self) -> None:
        ta = self.query_one("#edit-area", TextArea)
        ta.focus()

    def action_save(self) -> None:
        self.dismiss(self.query_one("#edit-area", TextArea).text)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "cancel":
            self.dismiss(None)
            return
        self.action_save()
