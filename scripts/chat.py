"""Tiny CLI client for poking the steering-gemma backend without the TUI.

Usage:
  uv run python scripts/chat.py "your prompt here"
  uv run python scripts/chat.py --steering happy=1.0 --steering pirate=0.5 "tell me a story"
  uv run python scripts/chat.py --recipe tetraslam "tell me a story"
  uv run python scripts/chat.py --list-vectors
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

# Make package imports work when invoked as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tui.api_client import SteeringClient, SteeringEntry  # noqa: E402
from tui.config import RECIPES_PATH  # noqa: E402
from tui.recipes import RecipeStore  # noqa: E402

DEFAULT_URL = os.environ.get(
    "STEERING_GEMMA_URL",
    "https://tetracorp--steering-gemma-server-api.modal.run",
)


def parse_steering(items: list[str]) -> list[SteeringEntry]:
    out: list[SteeringEntry] = []
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--steering expects name=magnitude, got {item!r}")
        name, mag = item.split("=", 1)
        out.append(SteeringEntry(name=name.strip(), magnitude=float(mag)))
    return out


async def amain() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", default="")
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--system", default="You are a helpful assistant.")
    p.add_argument("--steering", action="append", default=[])
    p.add_argument("--recipe", help="start from a saved recipe; --steering entries override it")
    p.add_argument("--list-recipes", action="store_true")
    p.add_argument("--temp", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--list-vectors", action="store_true")
    p.add_argument("--health", action="store_true")
    args = p.parse_args()

    if args.list_recipes:
        recipes = RecipeStore(RECIPES_PATH).all()
        if not recipes:
            print(f"(no recipes in {RECIPES_PATH})")
        for r in recipes:
            print(r.share_line())
        return 0

    client = SteeringClient(args.url)

    if args.health:
        info = await client.health()
        print(info)
        return 0

    if args.list_vectors:
        vecs = await client.list_vectors()
        if not vecs:
            print("(no vectors yet)")
        for v in vecs:
            print(f"- {v.name:20s} layers={v.layers}  +{v.positive_persona!r}  −{v.negative_persona!r}")
        return 0

    if not args.prompt:
        p.error("prompt required (or use --list-vectors / --health)")

    steering = parse_steering(args.steering)
    if args.recipe:
        recipe = RecipeStore(RECIPES_PATH).get(args.recipe)
        if recipe is None:
            raise SystemExit(f"no recipe named {args.recipe!r} in {RECIPES_PATH}")
        overrides = {s.name for s in steering}
        steering = [
            SteeringEntry(name=s["name"], magnitude=s["magnitude"])
            for s in recipe.steering
            if s["name"] not in overrides
        ] + steering
    print(f"→ url={args.url}")
    print(f"→ steering={steering}")
    print()
    print("USER:", args.prompt)
    print()
    print("ASSISTANT: ", end="", flush=True)
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.prompt},
    ]
    async for chunk in client.chat_stream(
        messages=messages,
        steering=steering,
        temperature=args.temp,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    ):
        print(chunk, end="", flush=True)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(amain()))
