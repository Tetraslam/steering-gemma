"""Modal screens: settings, vector training, and recipes."""
from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, ListItem, ListView, Static, TextArea

from .recipes import Recipe, RecipeError, RecipeStore, format_mix, parse_share_line
from .widgets import _safe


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


class RecipeItem(ListItem):
    def __init__(self, recipe: Recipe, available: set[str], name_width: int = 0) -> None:
        missing = [s["name"] for s in recipe.steering if s["name"] not in available]
        line = f"[b]{_safe(recipe.name.ljust(name_width))}[/]  [dim]{_safe(recipe.summary())}[/]"
        if missing:
            line += f"  [red]missing: {_safe(', '.join(missing))}[/]"
        super().__init__(Static(line))
        self.recipe_name = recipe.name


class RecipesScreen(ModalScreen[Recipe | None]):
    """Save the current dial mix under a name, or pick a saved one to apply.

    Typing `name: happy +3, poetic -2` imports a recipe someone shared
    instead of snapshotting the current dials. Dismisses with the recipe to
    apply, or None.
    """

    BINDINGS = [
        Binding("escape", "dismiss(None)", "Cancel"),
        Binding("delete", "delete_selected", "Delete", show=False),
    ]

    def __init__(self, store: RecipeStore, current_mix: list[dict], available: set[str]):
        super().__init__()
        self.store = store
        self.current_mix = current_mix
        self.available = available

    def compose(self) -> ComposeResult:
        mix = format_mix(self.current_mix) or "[dim]all dials at zero[/]"
        with Vertical(id="recipes-dialog"):
            yield Static("⁂  recipes", classes="pane-title")
            yield Static(f"current mix  {mix}", id="recipe-current")
            with Horizontal(id="recipe-save-row"):
                yield Input(
                    placeholder="name this mix, or paste `name: happy +3, poetic -2`",
                    id="recipe-name",
                )
                yield Button("save", id="recipe-save", variant="success")
            yield ListView(id="recipe-list")
            yield Static(
                "enter applies · copy puts the share line on your clipboard",
                classes="vector-row-desc",
            )
            with Horizontal(id="recipe-actions"):
                yield Button("delete", id="recipe-delete", variant="error")
                yield Button("copy", id="recipe-copy")
                yield Button("cancel", id="cancel")
                yield Button("apply", id="recipe-apply", variant="primary")

    def on_mount(self) -> None:
        self._render_list()
        # Dials already moved: you probably came here to name them.
        if self.store.all() and not self.current_mix:
            self.query_one("#recipe-list", ListView).focus()
        else:
            self.query_one("#recipe-name", Input).focus()

    def _render_list(self, select: str | None = None) -> None:
        listv = self.query_one("#recipe-list", ListView)
        listv.clear()
        recipes = self.store.all()
        if not recipes:
            listv.append(ListItem(Static("[dim]no recipes yet. dial something in and name it above.[/]"), disabled=True))
            return
        width = min(24, max(len(r.name) for r in recipes))
        for r in recipes:
            listv.append(RecipeItem(r, self.available, width))
        names = [r.name for r in recipes]
        listv.index = names.index(select) if select in names else 0

    def _selected(self) -> Recipe | None:
        item = self.query_one("#recipe-list", ListView).highlighted_child
        if isinstance(item, RecipeItem):
            return self.store.get(item.recipe_name)
        return None

    def _save_from_input(self) -> None:
        inp = self.query_one("#recipe-name", Input)
        text = inp.value.strip()
        try:
            if ":" in text:
                name, mix = parse_share_line(text)
            else:
                name, mix = text, self.current_mix
            recipe = self.store.save(name, mix)
        except RecipeError as e:
            self.app.notify(str(e), severity="error")
            return
        inp.value = ""
        self._render_list(select=recipe.name)
        self.app.notify(f"saved recipe '{recipe.name}'", timeout=2.0)

    def action_delete_selected(self) -> None:
        recipe = self._selected()
        if recipe is None:
            return
        self.store.delete(recipe.name)
        self._render_list()
        self.app.notify(f"deleted recipe '{recipe.name}'", timeout=2.0)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "recipe-name":
            self._save_from_input()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if isinstance(event.item, RecipeItem):
            self.dismiss(self.store.get(event.item.recipe_name))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "cancel":
            self.dismiss(None)
        elif bid == "recipe-save":
            self._save_from_input()
        elif bid == "recipe-delete":
            self.action_delete_selected()
        elif bid == "recipe-copy":
            recipe = self._selected()
            if recipe is not None:
                self.app.copy_to_clipboard(recipe.share_line())
                self.app.notify(f"copied: {recipe.share_line()}", timeout=3.0)
        elif bid == "recipe-apply":
            recipe = self._selected()
            if recipe is not None:
                self.dismiss(recipe)
