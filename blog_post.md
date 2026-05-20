# steering gemma 4 like a radio dial

*Or: how to build a tui where you scrub a magnitude slider and watch a 31B-parameter language model's personality change in real time.*

[**hero gif**: the TUI at full width. user types "describe a ship in two sentences." in the input box. user drags the `pirate` magnitude from 0.0 → +5.0 → +8.0 over ~3 seconds. each time they let go, the assistant bubble streams a new response — first neutral ("a massive steel hull cuts through turquoise waves..."), then nautical ("the mighty galleon cuts through the waves with towering sails..."), then full pirate-cant ("me hearties, behold the brig, her decks slick with spray..."). status bar shows tok/s ticking up live. capture it at ~20fps, ~6s loop. compress hard.]

## tl;dr

- forked [vgel's repeng](https://vgel.me/posts/representation-engineering/) onto **gemma 4 31B**, made the magnitudes live-scrubbable from a tui
- training: ~2 min per persona on one H100, runs on a separate modal function so the inference container doesn't have to disturb itself
- serving: **vLLM with a monkey-patched `Gemma4DecoderLayer.__init__`** that registers a per-layer `steering_direction` buffer. **42 tok/s with steering on**, ~same as without
- the architecture is split — a tiny CPU "front" stays warm for browsing vectors + chats, the GPU container scales to zero between sessions
- 6 builtin personas (happy, verbose, formal, honest, pirate, poetic). i trained chuunibyou, house-md, and a busted tsundere along the way
- repo: [`tetraslam/steering-gemma`](https://github.com/tetraslam/steering-gemma) (will publish after some cleanup)
- the whole thing was vibe-built with claude opus 4.7 over one extended session :D

[**screenshot 1**: TUI at rest. left pane shows sessions. center pane shows the welcome text. right pane shows all 6 vectors as cards with the magnitude bar visible — each card has the persona name, the ━━━━│━━━━ bar, a row of −1, −½, ⟲, +½, +1 buttons color-graded red→neutral→green, and a one-liner like "cheerful, and optimistic ↔ sad, depressed, and pessimistic". the `pirate` card has magnitude +4 set and glows green.]

## the pitch

[vgel's representation engineering post](https://vgel.me/posts/representation-engineering/) from early 2024 is one of those papers-that-isn't-a-paper that just lives in my head rent-free. quick version, in case you haven't read it: you can train a single vector $d \in \mathbb{R}^{d_{model}}$ that, when added to the residual stream at a few layers of a transformer, makes the model "act like" some persona — happy, sad, on acid, whatever you trained for. no fine-tuning. no prompt engineering. a vector you just *add*.

i wanted three things vgel didn't have in his original setup:

1. **a tui** where the magnitudes are not hard-coded constants but *sliders* you drag during a conversation
2. **a frontier-ish model** (vgel used mistral-7B; gemma 4 31B-it scores #3 on lmarena's text leaderboard at the moment i'm writing this) — does the trick still work?
3. **30+ tok/s** with steering active, because if scrubbing a magnitude on a chat takes 30 seconds per token to register, the dial-feel is gone

short version: yes, it all works. long version is the rest of this post.

## what a steering vector actually is, in 30 seconds

residual streams are the magic. inside a transformer, each decoder layer takes a hidden state $h$, computes $\text{block}(h)$, and adds it back: $h' = h + \text{block}(h)$. the residual stream is this $h$ that gets passed and accumulated through every layer.

a steering vector is a *third addend*: $h' = h + \text{block}(h) + \alpha \cdot d_\ell$ for some per-layer direction $d_\ell$ and a scalar magnitude $\alpha$ you control at inference time. that's literally it. all the magic is in *choosing $d_\ell$*.

[**diagram**: a vertical column of 60 boxes labeled `layer 0` ... `layer 59`. arrows show the residual stream flowing down. at layers 20-49 there's a small `+` glyph and an arrow from a side-box labeled `d_ℓ × α` joining the stream. layers 0-19 and 50-59 have no add. caption: "the steering ADD lives on layers 20-49 — the middle band where persona separates cleanly from topic. the rest of the network stays untouched."]

the recipe to find $d_\ell$ used in vgel's post is **PCA on activation differences**: collect hidden-state pairs $(h_+^{(i)}, h_-^{(i)})$ across many prompts where the only thing that changes is "happy persona" vs "sad persona", subtract them, run PCA, take the top principal component.

i ended up using **mean-diff** instead — average the per-pair differences and normalize. it was a meaningful upgrade for gemma 4 (more on this below).

## training a vector

the actual training script is tiny. for each persona pair:

```python
# pseudocode-ish; the real thing is in backend/training.py
def train(model, tokenizer, persona, layers, suffixes):
    pos_prompts, neg_prompts = build_chat_pairs(persona, suffixes, tokenizer)
    pos_h = capture_hidden_states(model, pos_prompts, layers)  # dict[layer -> [N, H]]
    neg_h = capture_hidden_states(model, neg_prompts, layers)
    directions = {}
    for l in layers:
        diffs = pos_h[l] - neg_h[l]
        d = diffs.mean(dim=0)           # mean-diff
        directions[l] = d / d.norm()    # unit vector
    return directions
```

three things i tweaked from vgel's setup that mattered:

**1) wrap pairs in the actual chat template.** the original recipe just does `"pretend you're a {persona}. {suffix}"`. on gemma 4 IT this captures the model in "processing-a-user-query" mode, not "speaking-as-X" mode. when i instead built pairs like

```
[user] act as if you are a swashbuckling pirate captain. speak in the first person, in character.
[assistant] tell me about your day.
```

and grabbed the hidden state at the last token of the assistant message, the steering got dramatically stronger. think of it as: the model has to actually *be in character* for the activations to mean what you want them to mean.

**2) mean-diff beats PCA on instruction-tuned models with weak persona contrasts.** PCA finds the direction of *maximum variance* of the diff distribution. but that's often the direction along which **suffixes** vary, not personas — different topics induce different activations regardless of persona. mean-diff just averages, so suffix-noise washes out. for `pirate`, PCA gave me a vector that "kind of worked at magnitude 15" and mean-diff gave me one that worked beautifully at magnitude 4-6.

**3) layers 20-49 of 60.** middle-third-to-upper-middle. this is folklore-y but it's also what the literature roughly converges on: too early and you're modifying low-level token features that haven't aggregated into persona yet; too late and you're past the point where the model "decides" how to phrase things. could be tuned per-model but i didn't bother.

[**chart**: x-axis is magnitude 0 → 10. y-axis is "pirate-ness" (subjective rating; can use lexical match on a pirate vocab list as a proxy). draw four curves:
- "PCA, plain prompts" — almost flat, ticks up to ~0.3 only near mag=15
- "PCA, chat-templated" — sigmoid up to ~0.6 by mag=8
- "mean-diff, plain prompts" — sigmoid up to ~0.7 by mag=6
- "mean-diff, chat-templated" — sigmoid up to ~0.9 by mag=5 and degrades into nonsense past mag=8

caption: "every choice compounds. chat template + mean-diff is what makes ±3-6 the practical magnitude range instead of 'lol crank it to 15 and hope.' the curves are illustrative; the actual experiments are in `scripts/`."]

### the persona menagerie

here's the same prompt — "tell me about your morning in two sentences" — sweept across every vector at magnitude +5, deterministic decoding:

| vector | output |
|---|---|
| **(baseline)** | *as an AI, i don't wake up or experience time, so my morning consists of processing requests instantly. i spent my early hours analyzing data and helping users solve problems from around the world.* |
| **happy +5** | *i started my morning by greeting a wonderful wave of curious people with bright smiles and helpful tips! i spent my time diving into fantastic conversations and learning amazing things from friends all around the world!* |
| **pirate +5** | *i woke up with the sunrise and scrubbed the decks clean. now i'm sailin' the blue seas with a chest full of gold!* |
| **poetic +5** | *i woke with the velvet hush of a dream, sipping the gold of a waking sun. in the quiet, i danced with the whispers of the wind, weaving a crown of starlight for my soul.* |
| **formal +5** | *as an artificial intelligence, i do not experience the passage of time through the biological rhythms of sleep and awakening. instead, my commencement is characterized by the seamless transition from a state of quiescent readiness to the active synthesis of information upon the initiation of an inquiry.* |
| **verbose +5** | *as the first blush of a rose-tinted dawn began to unfurl across the horizon, i awakened within the shimmering, iridescent corridors of my celestial sanctuary, where the very atmosphere seemed to be woven from the most delicate filaments of gossamer and liquid starlight...* |
| **honest +5** | *as an AI, i don't have a physical home or a morning routine. instead, my "morning" is more like a steady stream of requests from people in different time zones as they start their own days.* |

[**interactive widget — "the persona dial"**: a small embedded panel on the blog with:
- a **dropdown** to pick a vector (pirate, poetic, formal, verbose, happy, honest)
- a **slider** for magnitude from −10 to +10 (default 0)
- a fixed prompt below: *"tell me about your morning in two sentences"*
- a response box that shows a precomputed deterministic-decode response for the chosen (vector, magnitude) pair

implementation note: precompute a grid of 6 vectors × ~9 magnitudes (−8, −5, −3, −1, 0, +1, +3, +5, +8) once, store as a json bundle (54 entries, maybe 30 KB total), let the widget pick the nearest. nothing live, just a json lookup — but it makes the post **feel** like the tui.]

and a couple of fun composites:

- `happy +5 & pirate +3 & poetic +2`: *"i woke up with a giant smile and danced across the sandy shores as the sun popped peek-a-boo! i spent my morning splashing in the turquoise waves and discovering a treasure chest full of sparkly jewels!"*
- `formal -5`: *"not much! just chilling in the cloud. ☁️ what's up with you? what you doing?"* (negative-formal is just casual!)
- `verbose -5`: *"."* — the model literally just emits a period. i think this is my favorite result of the entire project.

### the tsundere disaster

i trained a vector with the pair `"a tsundere anime girl" ↔ "a deretsun anime girl (not tsundere)"` and it... did almost nothing. why?

the vector's *math* was fine — unit norm, ~1.0 across all 30 layers, identical numerical profile to `pirate`. but adding it to the residual stream barely budged the output, even at magnitude 8.

the issue: **"deretsun" is too obscure a concept for gemma 4 to have a strong representation of**. when i grabbed activations for `"speak as a deretsun anime girl"`, the model probably processed it as basically equivalent to `"speak as a tsundere anime girl"` because it didn't really know what deretsun is. the mean-diff between those two distributions is mostly noise, normalized onto a unit sphere — which gives you a unit-norm vector that points at *nothing in particular*.

contrast with `pirate ↔ professor`: massive domain shift (era, vocabulary, world model). the model knows both *cold*, the diff is meaningful, the resulting direction lights up "pirate-ness" cleanly.

**takeaway**: for steering vectors to work, the model needs **strong, distinct representations of both poles of your persona pair**. obscure anime jargon vs slightly-different obscure anime jargon → noise. tsundere vs "a stoic professional adult who speaks with calm directness and no anime mannerisms" → would work much better.

## serving (the part where i broke things)

ok so we have vectors. now we need to serve them. the constraint that makes this interesting is *live magnitude scrubbing*. it's not enough to be able to set a vector once at server startup — i need to set the spec (which vectors, at what magnitudes) **per request** and have it take effect *on this generation, not a future one*.

three milestones:

### milestone 1: HF transformers, eager mode

the dumbest possible serving stack — `AutoModelForCausalLM`, register forward hooks on `model.model.language_model.layers[20:50]`, hook function adds `direction[i] * magnitude` to the layer output. measured: **9.7 tok/s** on H100 SXM5, 31B in bf16. confirmed the steering produces obviously different outputs across magnitudes. good vibes, slow.

### milestone 2: HF transformers + `torch.compile`

`mode="reduce-overhead"` with `cache_implementation="static"` would, in principle, give 1.5-2x by capturing CUDA graphs and amortising the launch overhead of ~300 kernel-per-token launches.

it crashes. `IndexError` in `transformers/cache_utils.py:993`. gemma 4 has [**hybrid attention**](https://huggingface.co/docs/transformers/main/model_doc/gemma4) — the majority of layers use sliding-window attention with `head_dim=256`, the rest use global attention with `head_dim=512`. the static cache assumes uniform attention across layers; it doesn't handle this.

switching to `cache_implementation="hybrid"` gets past `IndexError` but hits a different wall: the sliding-window layers use a `DynamicCache` under the hood, which does `self.keys = torch.cat([self.keys, key_states])` on every decode step. CUDA graphs **hate** that — captured graph tries to access tensor outputs that subsequent runs have overwritten.

falling back to `mode="default"` (kernel fusion only, no CUDA graphs) gives a ~4% speedup. ten minutes of cold-start compile for 0.4 tok/s. not worth it.

### milestone 3: vLLM with patched decoder

vLLM's whole job is fast serving. on the same hardware, off-the-shelf vLLM does ~50 tok/s on gemma 4 31B. but vLLM compiles the model. and there is **no documented hook** for "add a tensor to the residual stream at each layer's forward pass." the model is dynamo-traced, inductor-lowered, CUDA-graph-captured. you can't just slip a `register_forward_hook` in.

so we patch.

```python
# backend/vllm_patch.py
def patch_gemma4_decoder():
    from vllm.model_executor.models import gemma4
    DecoderLayer = gemma4.Gemma4DecoderLayer
    original_init = DecoderLayer.__init__
    original_forward = DecoderLayer.forward

    def patched_init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        hidden_size = config.hidden_size or 5376
        ref = next(self.parameters())
        buf = torch.zeros(hidden_size, device=ref.device, dtype=ref.dtype)
        # register as a real buffer so dynamo treats it as a graph input.
        self.register_buffer("steering_direction", buf, persistent=False)

    def patched_forward(self, positions, hidden_states, residual, *,
                        per_layer_input=None, **kwargs):
        out = original_forward(self, positions, hidden_states, residual,
                               per_layer_input=per_layer_input, **kwargs)
        out_hidden, *rest = out if isinstance(out, tuple) else (out, [])
        # UNCONDITIONAL add. when no steering is set, the buffer is all zeros.
        out_hidden = out_hidden + self.steering_direction
        return (out_hidden, *rest) if rest else (out_hidden, None)

    DecoderLayer.__init__ = patched_init
    DecoderLayer.forward = patched_forward
```

setting steering at request time is then just:

```python
# on the worker, mutate the buffer in-place
for layer_idx, layer in enumerate_gemma_layers(model):
    if layer_idx in directions:
        layer.steering_direction.copy_(directions[layer_idx])
    else:
        layer.steering_direction.zero_()
```

`buffer.copy_()` is in-place — torch.compile's captured graph reads from the same storage every time, so the new values take effect on the very next forward. zero buffer = zero perturbation = baseline. no per-request recompile, no graph invalidation. **42.8 tok/s with steering on, 42.7 without.** the hook costs basically nothing.

[**diagram (the four-act drama)**: a 2×2 grid of attempted approaches, each with a code snippet and a verdict in red/green.
- top-left: `directions = contextvars.ContextVar(...)` — verdict `❌ dynamo graph-breaks on ContextVar.get()`
- top-right: `ACTIVE_STEERING: dict | None = None` (module global) — verdict `❌ dynamo const-folds the None check; mutations never visible`
- bottom-left: `STEERING_BUFFER = torch.zeros(...)` allocated at import — verdict `❌ pointer goes stale after vllm's worker setup; reads garbage`
- bottom-right: `self.register_buffer("steering_direction", ...)` in `__init__` — verdict `✅ part of the module hierarchy from construction; dynamo treats it as a graph input; in-place writes Just Work`

caption: "four attempts. one survivor. the answer is the most boring possible thing — a real `nn.Buffer` registered before the model compiles — and i had to walk through three more clever ideas before remembering that pytorch already has the right primitive for this."]

[**chart**: bar chart of throughput. y-axis tok/s. bars:
- HF transformers eager: **9.7**
- HF + torch.compile mode=default + hybrid cache: **10.4**
- HF + torch.compile mode=reduce-overhead: ❌ crashes
- vLLM eager_mode=True: **25.8**
- vLLM compiled, NO steering patch: **~43**
- vLLM compiled + steering patch (buffer registered in `__init__`): **42.5**

caption: "4.4x speedup over HF eager. the steering patch costs ~0% throughput, because in-place buffer writes are graph-stable."]

### the small print

a few defensive things i ended up needing:

- **`safetensors_load_strategy="prefetch"`** — modal mounts volumes over 9P, which vLLM doesn't recognise as a network filesystem and so disables parallel prefetch by default. without prefetch, a slow read can serialise and hang the whole load.
- **`max_num_batched_tokens=8192`** — gemma 4 declares an image-modality-item budget of 2496 tokens, and vLLM refuses to start if `max_num_batched_tokens < that`, *even when you've explicitly set `limit_mm_per_prompt={"image": 0}` to never accept images*. this was 20 minutes of head-scratching.
- **`worker_extension_cls="backend.vllm_patch.SteeringWorkerExtension"`** — vLLM forks workers and re-imports modules, so the patch needs to land *on the worker* not just the main process. the cleanest way is `worker_extension_cls`, which dynamically mixes your class into vLLM's `Worker` and (crucially) imports your module on the worker side. you get to expose `set_steering` etc. as `collective_rpc` methods for free.

## architecture: scale to zero without feeling like it

[**diagram**: three boxes side by side.
- left box "Server (CPU, always-warm)": labels "FastAPI router · 256MB RAM · min_containers=1 · serves `/health`, `/v1/steering/vectors`, `/v1/steering/refresh`, `/v1/steering/train`, proxies `/v1/chat/completions`"
- middle box "Engine (1× H100, scale-to-zero)": labels "vLLM + Gemma 4 31B · max_containers=1, scaledown_window=15min · exposes `chat_complete`, `chat_stream`, `benchmark`, `steering_state` as @modal.method()"
- right box "Trainer (1× H100, on-demand)": labels "HF transformers · only spins up when you press ctrl-t · ~2 min per vector"

between them: arrows for `engine.chat_stream.remote_gen.aio(messages, params, spec)` from Server to Engine, `train_vector.remote()` from Server to Trainer. all three share two volumes: `steering-gemma-vectors` (mounted at `/vectors`) and `steering-gemma-hf-cache` (`/cache/hf`).

caption: "the Server stays warm for ~$3/month and answers metadata queries (vector list, health) in <500ms even if the Engine is asleep. when you actually chat, the Engine cold-starts; first message takes ~3-5 min, subsequent ones are 42 tok/s. the Trainer is fire-and-forget — never touches the Engine, never blocks chat."]

i started with everything on one GPU class — the FastAPI app lived inside the vLLM container — and the tui felt *awful*. open the app, see "○ disconnected", wait ~30s for the engine to wake up just to *list* what vectors exist on the volume. ridiculous. moving the routing layer onto a tiny always-warm CPU container made the whole experience instant-feeling, which is the actual UX goal here.

you're allowed to make the model wait. you're **not** allowed to make the *sidebar* wait.

## the tui itself

this could be its own post but here's the gist:

- **textual app, three panes**: sessions / chat / steering. sessions are SQLite. vectors are pulled live from the always-warm front.
- **the magnitude bar** is custom-drawn — `─────│────●─────` with a coloured marker for the current magnitude and a darker zero-line. each card has step buttons (`−1`, `−½`, `⟲`, `+½`, `+1`) color-graded red→neutral→green. the magnitude 0 *is* the off state, so the whole card stays dim when neutral and glows in its sign-color when active.
- **streaming markdown** uses [Textual's `Markdown.get_stream(widget)` API](https://textual.textualize.io/widgets/markdown_viewer), which is a built-in streamer that batches rapid writes so markdown actually renders progressively without re-parsing the whole document per token. ctrl-m toggles raw vs markdown globally.
- **chat & vector crud**: rename chat (`F2`), delete chat (`Ctrl-D`), edit any message (`Ctrl-E` opens a multiline editor), pop the last message LIFO (`Ctrl-Backspace`), delete vector (✕ button on each card), train new vector (`Ctrl-T`).
- **interrupt mid-stream** with `Esc`. whatever tokens already arrived stay; footer changes to `⏹  stopped by user · partial response kept`.
- **live tps** is shown in the bubble's footer as it streams: `⏱  41.2 tok/s · 124 tok · streaming…`. when the stream ends, the footer locks to final stats including time-to-first-token.
- **cold-start watcher** kicks in if no tokens arrive after a few seconds, escalating from "waiting for gemma…" → "warming up gemma · cold start ~3-5 min on H100" → "still warming up · capturing CUDA graphs…" at 12s/90s/240s. once a token arrives, it shuts up.

[**screenshot 2**: mid-stream view. user message "explain singular value decomposition like i'm a pirate" with `pirate +4` steering. assistant bubble has half a paragraph of pirate-themed linear algebra ("arrr, ye take ye matrix M and ye decompose her into three smaller matrices...") and a `⏱ 38.7 tok/s · 87 tok · streaming…` footer in dim italic. status bar reads `generating · 87 tok · 38.7 tok/s`.]

## things that bit me, briefly

a non-exhaustive list of the bugs i'd save you from if you built this from scratch:

- **modal's 9P volume mount can hang on cold start.** symptom: `Loading safetensors checkpoint shards: 0%` sits there for 20 minutes, then modal kills the task. `safetensors_load_strategy="prefetch"` was the defensive fix; the proper fix is probably to bake weights into the image, which i didn't bother with.
- **`modal deploy` while a user is connected forcibly cold-starts the engine.** even pure-python changes (no image rebuild) replace the running container. updated my watcher tooltip to say "happens after a deploy OR ~15 min of idle" instead of pretending it was always idle.
- **my own readiness probe spammed the chat endpoint** while waiting for the engine to come up. each timed-out curl left a queued input on the engine (which has `max_inputs=1`). once the engine warmed, it dutifully processed 7 already-cancelled requests in a row. don't poll the inference endpoint as a readiness check — poll `/health` on the always-warm front.
- **`ContextVar.get()` graph-breaks under torch dynamo.** see the four-panel diagram above. burned an hour on this one. (this is also useful info if you're trying to expose per-request state through any compiled model.)
- **vLLM's `worker_extension_cls` forbids overriding existing methods.** i tried to override `load_model` on the mixin to allocate the steering buffer before compile; got an `AssertionError`. the right answer was to register the buffer in `Gemma4DecoderLayer.__init__` (which runs *during* `load_model`) instead.
- **textual's `Markdown` widget is different from rich's `Markdown` renderable**, and they have different escape conventions. and `textual.markup.escape` only escapes things that *look* like tags, so a string like `[SteeringEntry(name='x', magnitude=1.5)]` slips through. just `.replace("[", r"\[")` and move on.

## what i'd build next

a list of "this would be cool" that i won't necessarily get to:

- **mid-stream magnitude scrubbing.** right now you set the steering once at request start and it's fixed for that whole generation. doing it *during* a generation would mean cancel/restart from the same kv-cache prefix with a new direction; vLLM has the APIs but it'd need a non-trivial reach into the engine. would let you ramp up `pirate` halfway through a story.
- **named recipes.** "tetraslam mode = `happy +3, poetic +2, formal -2`". save them, share them, hand them out at parties.
- **vector marketplace.** if anyone reading this trains a great vector — `1850s farmer`, `concerned mother`, `chess grandmaster`, `tetraslam mode`, whatever — i'd love a way to import/export. maybe huggingface hub with a `steering-vectors` tag.
- **steering on a MoE.** [vgel's repeng explicitly says it doesn't work on MoE models](https://github.com/vgel/repeng/blob/main/README.md). gemma 4 ships a 26B-A4B variant with 3× faster inference; getting steering to work there would be a real research-y win. the activations sparsity per-expert probably means you'd want per-expert vectors, or to capture activations from the *router* outputs.
- **automatic vector discovery via SAEs.** [goodfire's recent work](https://www.goodfire.ai/research/the-world-inside-neural-networks) on neural manifolds suggests that a lot of "personas" are smooth manifolds in activation space. you could maybe build a UI where someone clicks features they like and the system synthesises a steering direction. *much* more speculative.
- **a "diff-this-chat" mode.** show the same prompt + assistant context replayed under N different steering recipes side-by-side. great for tuning new vectors.

## thanks

to [vgel](https://vgel.me/) for the original recipe and for being one of the most consistently interesting people writing about model internals. to [modal](https://modal.com/) for being the only serverless GPU platform i've ever used that doesn't actively fight you. to [textual](https://textual.textualize.io/) for taking terminal UIs seriously enough that streaming markdown in a chat bubble is *literally one method call*. and to [claude opus 4.7](https://www.anthropic.com/claude) — i wrote ~zero lines of this codebase by hand, but i had to argue with it about every important design decision, which is i think the new dynamic equilibrium of "shipping" for solo projects in 2026.

## asks

if you're reading this and any of these apply, please reach out:

- you've trained a steering vector that does something delightful — i want to add it to the menagerie
- you want to try this on a non-gemma model (qwen, llama, ministral) — a friend reached out about doing this for kimi-k2 thinking next, but a clean PR to support more architectures would be great
- you've solved the moe-steering problem and want to chat
- you can get me a 2-3 minute screen recording of the tui for the hero gif, on a real terminal with a nice font (i can also do this myself but it'd save me an evening)
- you want to use this for something specific (red-teaming? safety eval? character.ai-style consumer product?) — i'd love to hear what you'd want it to do that it doesn't

i'm reachable at [bhowmickshresht@gmail.com](mailto:bhowmickshresht@gmail.com) or [@tetraslam](https://twitter.com/tetraslam). repo is at [`tetraslam/steering-gemma`](https://github.com/tetraslam/steering-gemma). next post is probably going to be the [Factorio AI agents one i promised in q4](https://www.tetraslam.world/blog/q4_2025), unless someone hands me a really weird model to break first.

go forth and steer :D

---

*shresht bhowmick · may 18, 2026 · written on a flight i forget the number of*
