# steering-gemma

A Textual TUI for chatting with [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it)
while you drive its residual stream by hand. Built on the
[representation-engineering](https://vgel.me/posts/representation-engineering/)
technique — toggle "happy", "pirate", "verbose"… on a per-message basis with
real magnitudes you can dial up or down.

> The model runs on Modal (1× H100), exposed via an OpenAI-compatible chat
> endpoint that takes an extra `steering` array. Vectors and chat history are
> persisted (vectors on a Modal Volume, history in a local SQLite file).

---

## install

```bash
uv sync
```

Local deps are TUI-only (`textual`, `httpx`, `modal`, `pydantic`, `rich`). All
heavy stuff (`torch`, `transformers`) lives in the Modal Image.

## deploy the backend

You need a Modal secret called `huggingface-secret` exposing your HF token as
`HF_TOKEN` (or `HUGGINGFACE_HUB_TOKEN`), and you must have accepted Gemma 4's
license on the Hugging Face model page.

```bash
modal deploy backend/modal_app.py
```

This registers:

- `Server.api` — the FastAPI endpoint at
  `https://<workspace>--steering-gemma-server-api.modal.run`
- `train_vector` — a separate H100 function for training one vector at a time
- A `steering-gemma-vectors` Volume for the trained vectors and a
  `steering-gemma-hf-cache` Volume for the model weights

First request is a slow cold start (~5 min — model weights download). Subsequent
cold starts are ~1-2 minutes (weights are in the Volume).

## train a vector

From a shell (recommended, you see live logs):

```bash
modal run backend/modal_app.py::train_cli --persona happy
modal run backend/modal_app.py::train_cli --persona pirate
```

Or invent a custom one:

```bash
modal run backend/modal_app.py::train_cli \
  --persona shakespearean \
  --positive "a Shakespearean playwright in iambic pentameter" \
  --negative "a no-nonsense modern technical writer"
```

There are 6 built-in personas to get going: `happy`, `verbose`, `formal`,
`honest`, `pirate`, `poetic`. See `backend/personas.py`.

## launch the TUI

```bash
uv run python main.py
# or
uv run steering-gemma
```

First launch opens a settings dialog — paste your Modal endpoint URL. After
that:

- `ctrl-n` — new chat
- `ctrl-d` — delete current chat
- `ctrl-r` — refresh vectors (after training a new one outside the TUI)
- `ctrl-t` — train a new vector (runs on the inference container — usually
  ~2-3 min while chat is paused)
- `ctrl-o` — recipes: save the current dial mix under a name, or apply a
  saved one (sets every dial; dials not in the recipe go to zero)
- `ctrl-s` — settings (API URL, sampling, system prompt)
- `ctrl-q` — quit

Each vector row in the right pane has a switch (enable/disable), a numeric
input for the magnitude, and `+` / `−` buttons that nudge by 0.5. Magnitudes
range from −10 to +10. **Sweet spot on Gemma 4 31B-it is ±3 to ±6** — the
model is heavily instruction-tuned and resists weak steering, but anything
past ±8 starts to break coherence. Positive pushes toward the "+ persona",
negative toward the "− persona". Each user message snapshots the current
steering state, so you can scrub history and see which knobs were where.

Examples that worked well in testing:
- `happy +5` — "fantastic conversations and learning amazing things from
  friends all around the world!"
- `happy -5` — bleak, existential
- `pirate +5` — "I woke up with the sunrise and scrubbed the decks clean."
- `formal +5` — "the seamless transition from a state of quiescent readiness
  to the active synthesis of information"
- `formal -5` — "Not much! Just chilling in the cloud. ☁️"
- `poetic +5` — "I woke with the velvet hush of a dream, sipping the gold of
  a waking sun."
- `verbose -5` — "."
- `happy +5 & pirate +3 & poetic +2` — "danced across the sandy shores as
  the sun popped peek-a-boo!"

Chat history lives in `~/.local/share/steering-gemma/history.db`, config in
`~/.config/steering-gemma/config.json`, recipes in
`~/.config/steering-gemma/recipes.json` (override with `STEERING_GEMMA_RECIPES`).

## recipes

A recipe is a named mix, written as one line:

```text
tetraslam mode: happy +3, poetic +2, formal -2
```

Type a bare name in the recipes dialog to snapshot the current dials, or paste
a whole line to import someone else's. `copy` puts the selected recipe's line
on your clipboard (OSC 52, so it works over SSH). Recipes that mention vectors
this backend doesn't have still apply the rest, and the dialog flags what's
missing in red.

## CLI smoke test

If you want to confirm the backend works without firing up the TUI:

```bash
uv run python scripts/chat.py --health
uv run python scripts/chat.py --list-vectors
uv run python scripts/chat.py --steering pirate=1.5 "Hello there!"
uv run python scripts/chat.py --list-recipes
uv run python scripts/chat.py --recipe "tetraslam mode" --steering formal=0 "Hello there!"
```

`--steering` entries override the recipe's value for that vector.

## tests

Local tests run the real TUI against a fake backend; nothing touches Modal.

```bash
uv run pytest
uv run python scripts/smoke_tui.py
```

## architecture notes

- **Steering hooks**: `backend/steering.py` installs PyTorch forward hooks on
  `model.model.layers[i]` that add `magnitude · direction` to the residual
  stream of layer `i`. Multiple active vectors are combined linearly before
  hook installation, so combining `happy=1.0` and `verbose=−0.5` is a single
  add per layer at runtime.
- **Vector training**: `backend/training.py` runs a slight variant of the
  classic recipe — wrap each (positive, negative) persona in the model's chat
  template so it is *already speaking as the persona* when we read the hidden
  state, then take the *mean* of (h_pos − h_neg) at each target layer and
  normalise. (Mean-diff beats PCA's top-component on Gemma 4: PCA tends to
  pick up suffix-topic variance instead of the persona delta.) Defaults to
  layers 20–49 of Gemma 4 31B's 60 blocks.
- **Streaming**: server-side uses `TextIteratorStreamer` in a background
  thread; the FastAPI route yields OpenAI-style SSE chunks. Client parses
  them and feeds each delta to the active assistant bubble.
- **Concurrency**: `max_inputs=1` on the inference container — hooks are
  global on the model, so two concurrent requests with different steering
  would race. Modal queues them.

## the original notes

- uses uv. all dependencies via `uv add`
- the TUI should be robust and usable
- model served on Modal (tetracorp workspace), OpenAI-compatible endpoint
- have fun.
