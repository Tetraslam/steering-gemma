<div align="center">

# steering-gemma

**a cockpit for Gemma's residual stream**

chat with [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it), train directions in its hidden state, and turn them up or down while it speaks

![steering-gemma demo: answering normally, dialing chuunibyo to +3, and answering through the steered residual stream](docs/demo.gif)

</div>

---

steering-gemma is a terminal instrument for [representation engineering](https://vgel.me/posts/representation-engineering/). A vector can encode *happy versus melancholy*, *pirate versus professor*, or any contrast you invent. Set a signed magnitude, combine several vectors, and the model changes without another instruction in the prompt.

The model runs on a single H100 in Modal. The interface keeps the machinery exposed: active directions, signed strength, token stream, throughput, time to first token, and the exact steering state attached to every message.

## Get in the cockpit

```bash
uv sync
modal deploy backend/modal_app.py
uv run python main.py
```

The first launch asks for the deployed Modal endpoint. The lightweight API stays warm; the 31B model scales to zero and wakes on the first message. A cold H100 takes a few minutes to load the weights, while a warm one responds immediately.

Deployment needs a Modal secret named `huggingface-secret` containing `HF_TOKEN`, plus access to the gated Gemma model. The [project notes](PROJECT_NOTES.md) cover setup, storage, smoke tests, and every keybinding.

## Turn the dials

Each direction is bipolar. Positive magnitudes pull toward the first persona; negative magnitudes pull toward its opposite.

```text
happy       +5    euphoric       /  -5    bleak
formal      +5    academic       /  -5    terminally online
poetic      +5    lyrical        /  -5    concrete
verbose     +5    ornate         /  -5    "ok."
```

Directions compose linearly, so `happy +5`, `pirate +3`, and `poetic +2` become one intervention. Every message snapshots its active mix, and every chat survives locally in SQLite.

A mix worth keeping becomes a recipe. `ctrl-o` names the current dials, and picking a recipe later sets every dial at once. Recipes travel as one line of text, so you can paste someone else's into the same box:

```text
tetraslam mode: happy +3, poetic +2, formal -2
```

The CLI reads the same file: `uv run python scripts/chat.py --recipe "tetraslam mode" "good morning"`.

You can also make stranger controls:

```bash
modal run backend/modal_app.py::train_cli \
  --persona chuunibyo \
  --positive "a chuunibyo who only speaks in dramatic fantasy monologue" \
  --negative "a no-nonsense conversationalist without a hint of flair"
```

Training derives a direction from contrasting hidden states across neutral prompts. New vectors appear in the TUI after a refresh and can be trained, combined, or deleted without redeploying the model.

## Inside the machine

For each active layer, a forward hook changes the residual stream before the next block sees it:

```text
h' = h + Σ magnitudeᵢ · directionᵢ
```

Vectors are mean differences between positive and negative persona activations, normalized per layer. Gemma is steered across layers 20-49 of its 60 decoder blocks. Multiple directions are summed first, leaving one residual addition per layer during generation.

The backend is OpenAI-compatible apart from one extra field:

```json
{
  "messages": [{"role": "user", "content": "What lies beyond the stars?"}],
  "stream": true,
  "steering": [
    {"name": "chuunibyo", "magnitude": 3.0},
    {"name": "poetic", "magnitude": 1.5}
  ]
}
```

The server streams OpenAI-style SSE from vLLM, while a worker extension injects request-local steering into Gemma's compiled decoder. Inference is intentionally serialized because the intervention touches model-global hooks.

## Controls

```text
ctrl-n  new chat       ctrl-r  refresh vectors   ctrl-t  train a vector
ctrl-e  edit message   ctrl-m  toggle markdown   ctrl-s  settings
f2      rename chat    escape  stop generation   ctrl-o  recipes
ctrl-q  quit
```

The practical range is usually `±3` to `±6`. Below that, instruction tuning often wins. Above `±8`, coherence begins to shear apart, which can also be interesting.

<div align="center">
<sub>language models have handles. this is what happens when you grab them.</sub>
</div>
