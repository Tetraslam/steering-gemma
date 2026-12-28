"""Named steering recipes: saved dial mixes like `happy +3, poetic +2, formal -2`.

A recipe is just a name plus the same `[{"name", "magnitude"}]` list the
backend takes. They live in a small JSON file next to the config, and they
round-trip through a one-line text form so you can paste them into a chat,
a README, or someone else's cockpit.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

MIN_MAG = -10.0
MAX_MAG = 10.0

# `happy +3`, `happy=3`, `formal -2.5`, `formal −2` (unicode minus, as the UI renders it).
_ITEM_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+?)\s*(?:=\s*|\s+)([+\-−]?\s*\d*\.?\d+)\s*$")
_NAME_RE = re.compile(r"^[A-Za-z0-9_.\- ]+$")


class RecipeError(ValueError):
    pass


@dataclass
class Recipe:
    name: str
    steering: list[dict]
    created_at: float = field(default_factory=time.time)

    def summary(self) -> str:
        return format_mix(self.steering)

    def share_line(self) -> str:
        return f"{self.name}: {format_mix(self.steering)}"


def _fmt_num(value: float) -> str:
    text = f"{value:+.2f}".rstrip("0").rstrip(".")
    return text


def format_mix(steering: list[dict]) -> str:
    """`[{"name": "happy", "magnitude": 3.0}, ...]` -> `happy +3, ...`."""
    parts = [
        f"{s['name']} {_fmt_num(float(s['magnitude']))}"
        for s in steering
        if float(s.get("magnitude", 0.0)) != 0.0
    ]
    return ", ".join(parts)


def parse_mix(text: str) -> list[dict]:
    """Inverse of `format_mix`. Accepts `name +3`, `name=3`, `name -2.5`.

    Zero entries are dropped, magnitudes are clamped to the dial range, and a
    repeated name keeps its last value.
    """
    out: dict[str, float] = {}
    for raw in text.split(","):
        if not raw.strip():
            continue
        m = _ITEM_RE.match(raw)
        if not m:
            raise RecipeError(f"can't read {raw.strip()!r}; expected `name +3`")
        name, num = m.group(1), m.group(2).replace("−", "-").replace(" ", "")
        mag = max(MIN_MAG, min(MAX_MAG, float(num)))
        out.pop(name, None)
        out[name] = mag
    mix = [{"name": n, "magnitude": v} for n, v in out.items() if v != 0.0]
    if not mix:
        raise RecipeError("a recipe needs at least one non-zero dial")
    return mix


def parse_share_line(text: str) -> tuple[str, list[dict]]:
    """`tetraslam: happy +3, poetic +2` -> ("tetraslam", [...])."""
    if ":" not in text:
        raise RecipeError("expected `name: dial +n, dial -n`")
    name, mix = text.split(":", 1)
    return validate_name(name), parse_mix(mix)


def validate_name(name: str) -> str:
    name = name.strip()
    if not name:
        raise RecipeError("recipe name is empty")
    if not _NAME_RE.match(name):
        raise RecipeError(f"recipe name {name!r} may only use letters, digits, spaces, - _ .")
    return name


class RecipeStore:
    """JSON-file-backed, insertion-ordered collection of recipes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._recipes: dict[str, Recipe] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            print(f"[recipes] failed to load {self.path}: {e}")
            return
        for entry in data.get("recipes", []):
            try:
                r = Recipe(
                    name=str(entry["name"]),
                    steering=[
                        {"name": str(s["name"]), "magnitude": float(s["magnitude"])}
                        for s in entry.get("steering", [])
                    ],
                    created_at=float(entry.get("created_at", 0.0)),
                )
            except (KeyError, TypeError, ValueError):
                continue
            self._recipes[r.name] = r

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps({"recipes": [asdict(r) for r in self._recipes.values()]}, indent=2))
        tmp.replace(self.path)

    def all(self) -> list[Recipe]:
        return list(self._recipes.values())

    def get(self, name: str) -> Recipe | None:
        return self._recipes.get(name)

    def save(self, name: str, steering: list[dict]) -> Recipe:
        name = validate_name(name)
        mix = [
            {"name": s["name"], "magnitude": float(s["magnitude"])}
            for s in steering
            if float(s.get("magnitude", 0.0)) != 0.0
        ]
        if not mix:
            raise RecipeError("every dial is at zero; nothing to save")
        recipe = Recipe(name=name, steering=mix)
        self._recipes.pop(name, None)
        self._recipes[name] = recipe
        self._save()
        return recipe

    def delete(self, name: str) -> bool:
        if self._recipes.pop(name, None) is None:
            return False
        self._save()
        return True
