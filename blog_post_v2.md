# steering gemma 4 like a radio dial

*May 18, 2026*

[**hero gif**: the TUI in a terminal. pirate magnitude gets dragged from 0 to +5 to +8. each time the user lets go, a new response streams in — neutral, then nautical, then full pirate-cant. the tok/s counter ticks in the bubble's footer. ~6s loop, 20fps, compressed.]

There's this blog post by [Theia Vogel](https://vgel.me/posts/representation-engineering/) from early 2024 that's been living in my head rent-free for over a year now. She showed that you can take a language model — in her case Mistral 7B — train a single vector per "persona" in under sixty seconds, and then just... *add it to the residual stream during inference* to make the model talk happy, or sad, or like it's on acid, or like an extremely confident liar. No fine-tuning. No prompt engineering. A direction in activation space that you scale by some magnitude and add. That's the whole trick.

I kept thinking: what if the magnitude wasn't a constant baked into a script, but a slider you drag *during a conversation*? Like the EQ on a stereo, but for vibes. And what if the model underneath was actually good — not Mistral 7B from 2024, but something like Gemma 4 31B, which at the time of writing sits at #3 on LMArena's text leaderboard?

So I built it. A [Textual](https://textual.textualize.io/) TUI where the right pane has one card per trained persona, each with a visual magnitude bar and step buttons, and the center pane is a streaming chat with Gemma 4 served on an H100 via [Modal](https://modal.com). You flip pirate to +5, type something, and the model starts talking about scrubbing decks and chasing treasure. Flip it back to 0 and it's a normal assistant again. The whole thing runs at 42 tok/s with steering active, which is fast enough that scrubbing the dial actually *feels* like scrubbing a dial.

[**screenshot**: the TUI at rest. three panes — sessions, chat, steering. the steering pane shows cards for `formal`, `happy`, `honest`, `pirate`, `poetic`, `verbose` with magnitude bars. pirate is set to +4.00 and its card glows green.]

I built this in a single extended session with Claude Opus 4.7. The rest of this post is the stuff I found interesting along the way — a training recipe that actually works on instruction-tuned frontier models, four failed attempts to make steering survive vLLM's torch.compile, an architecture trick that makes the TUI feel instant even though the GPU scales to zero between sessions, and a tsundere vector that taught me more about how these things work than the five that succeeded.

## how steering works, quickly

Inside a transformer, each decoder layer takes the current hidden state $h$, runs it through attention and a feed-forward network, and adds the result back: $h' = h + \text{block}(h)$. This accumulated $h$ — the residual stream — is the model's running "thought." It carries everything: topic, style, intent, persona.

A steering vector just adds a third term: $h' = h + \text{block}(h) + \alpha \cdot d_\ell$. Some direction $d_\ell$ scaled by a magnitude $\alpha$ you pick at runtime. The direction is trained once; the magnitude changes per request. All the interesting work is in figuring out good directions.

[**diagram**: 60 stacked layer boxes with the residual stream flowing down through them. at layers 20-49 a small `+ d_ℓ × α` branches in from the side. the other layers are untouched. caption: "the add lives on layers 20-49 — the middle band where persona tends to separate from topic."]

## training

Theia's original recipe is PCA on paired activation differences. You run the model on "Act happy: ..." and "Act sad: ..." prompts, grab the hidden states at each layer, subtract the sad from the happy, and take the first principal component of the resulting diff matrix. That gives you a unit vector per layer.

I ended up switching to **mean-diff** — just average all the per-pair differences and normalize — and it was a surprisingly large upgrade. The reason (I think) is that PCA finds the direction of *maximum variance* in the diff distribution, but a lot of that variance comes from *which suffix you used*, not *which persona you used*. "Tell me about food" vs "describe the weather" produces different activations regardless of whether you're in pirate mode or professor mode. PCA picks up that suffix variation; mean-diff washes it out.

The other thing that mattered a lot was wrapping the training prompts in Gemma 4's actual chat template. The original recipe just concatenates `"Pretend you're a {persona}. {suffix}"` as a raw string. On an instruction-tuned model this puts the activations in "model processing a user query" mode, not "model actually speaking in character." When I built the pairs as proper `[user] / [assistant]` turns — with the suffix as the *assistant's* response, so the model is already in-character when I capture the hidden state — the trained directions got dramatically sharper. Pirate went from "kind of works at magnitude 15" to "obviously works at magnitude 4."

[**chart**: pirate-ness (y-axis) vs magnitude (x-axis, 0 to 10). four curves: PCA+plain (barely rises), PCA+chat-template (rises by mag 8), mean-diff+plain (rises by mag 6), mean-diff+chat-template (rises by mag 4, then degrades past 8). caption: "every choice compounds."]

Here's the same prompt — "tell me about your morning in two sentences" — run through all six trained vectors at magnitude +5:

| | |
|---|---|
| **baseline** | *as an AI, i don't wake up or experience time, so my morning consists of processing requests instantly.* |
| **happy +5** | *i started my morning by greeting a wonderful wave of curious people with bright smiles and helpful tips!* |
| **pirate +5** | *i woke up with the sunrise and scrubbed the decks clean. now i'm sailin' the blue seas with a chest full of gold!* |
| **poetic +5** | *i woke with the velvet hush of a dream, sipping the gold of a waking sun.* |
| **formal +5** | *as an artificial intelligence, i do not experience the passage of time through the biological rhythms of sleep and awakening.* |
| **verbose -5** | *.* |

That last one — verbose at negative 5 — is the model producing *a single period*. Maximum terseness. It's my favorite result of the entire project.

The vectors also compose. `happy +5 & pirate +3 & poetic +2` produces: *"i woke up with a giant smile and danced across the sandy shores as the sun popped peek-a-boo!"* And `formal -5` turns into casual Gen-Z: *"not much! just chilling in the cloud. ☁️ what's up with you?"*

[**interactive widget — "the persona dial"**: embedded panel with a dropdown (pick a vector), a magnitude slider (−8 to +8), and a response box showing the precomputed output for *"tell me about your morning in two sentences"* at the chosen (vector, magnitude). precompute ~54 entries (6 vectors × 9 magnitudes), store as json, swap on slider change. nothing live — just makes the post feel like the tui.]

### the tsundere that taught me something

I trained a vector with `"a tsundere anime girl"` as the positive persona and `"a deretsun anime girl (not tsundere)"` as the negative. It did almost nothing, even at magnitude 8.

The math was fine — unit norm across all 30 layers, same numerical profile as pirate. But when I inspected the *meaning* of what I'd trained, the problem was obvious. "Deretsun" is an obscure enough term that Gemma 4 probably doesn't have a strong internal representation of it. Both poles of my training pair activated roughly the same "anime girl" region of activation space, so the mean-diff between them was mostly noise — noise that happened to have norm 1.0 after normalization, but pointed at nothing in particular.

Pirate vs professor works because the model knows both concepts *cold*. The diff is meaningful. Tsundere vs deretsun doesn't work because one pole is fuzzy. If I'd used "a stoic professional adult who speaks with calm directness and no anime mannerisms" as the negative, it probably would have been fine. The lesson: both poles need to be things the model actually understands well.

## getting to 42 tok/s

**The starting point** was HuggingFace Transformers with forward hooks — `register_forward_hook` on each decoder layer, add the direction in the hook function. It worked perfectly. 9.7 tok/s. Slow enough to ruin the "scrubbing a dial" feel.

**Torch.compile** seemed like the obvious next step. It wasn't. Gemma 4 has this unusual hybrid attention design where most layers use sliding-window attention with head_dim=256 and the remaining ones use global attention with head_dim=512. The `static` KV cache that torch.compile needs assumes all layers have the same attention — crashes immediately. Switching to the `hybrid` cache gets past that, but then CUDA graph capture breaks because the sliding-window layers do `torch.cat([self.keys, key_states])` on every decode step, which is a dynamic allocation that CUDA graphs can't replay. I tried `mode="default"` (no CUDA graphs, just kernel fusion) and got a 4% speedup — 10.4 tok/s. Ten minutes of cold-start compilation for 0.4 extra tok/s. I gave up on this path.

**vLLM** was the real answer. Off-the-shelf vLLM does ~50 tok/s on Gemma 4 31B on the same hardware. But vLLM compiles the model with its own torch.compile pipeline, captures CUDA graphs, the whole deal. There's no `register_forward_hook`. The forward function has been dynamo-traced, inductor-lowered, and graph-captured by the time your first request arrives.

So I monkey-patched `Gemma4DecoderLayer.__init__` and `forward` before vLLM loaded the model. The `__init__` patch registers a zero-initialized `steering_direction` buffer on every layer via `register_buffer`. The `forward` patch unconditionally adds `self.steering_direction` to the layer's output hidden state. Per-request, you write your trained direction into each layer's buffer via `buffer.copy_()` (in-place, no allocation), and zero it when you're done.

This sounds straightforward but it took four tries to get right, because torch.compile is *extremely* opinionated about what it will and won't let you read inside a captured graph:

[**diagram (2×2 grid)**:
- `ContextVar.get()` — ❌ dynamo graph-breaks
- module-level `dict | None` global — ❌ dynamo const-folds the None check
- `torch.zeros(...)` pre-allocated at import — ❌ buffer pointer goes stale after vLLM's worker forks
- `self.register_buffer(...)` in `__init__` — ✅ part of the module hierarchy; dynamo traces it as a real graph input; in-place writes propagate without recompile]

`register_buffer` has been in PyTorch since basically forever. It tells the module system "this tensor is part of me" — which means dynamo sees it as a real graph input, not a closed-over constant. When you `.copy_()` new values into it between requests, the captured graph reads the updated storage on the next forward. No guards tripped, no recompile, no overhead. **42.8 tok/s with steering active. 42.7 without.** The hook costs nothing.

[**bar chart**: HF eager (9.7), HF+compile (10.4), vLLM eager (25.8), vLLM compiled+steering (42.5). caption: "4.4× over HF. the steering patch is free."]

## making it feel fast even when it isn't

The first version of the backend had everything on one Modal class — FastAPI, vLLM engine, vector storage, all on the same H100. It worked, but the experience was terrible. You'd open the TUI after the GPU container had scaled to zero, and the app would sit on "○ disconnected" for 30 seconds before it could even *list* what vectors exist. The sidebar was held hostage by the GPU.

The fix was splitting the FastAPI router onto a tiny always-warm CPU container (`min_containers=1`, costs basically nothing) and keeping the GPU engine as a separate class that scales to zero after 15 minutes of idle. The CPU front reads the vector metadata directly from the Modal Volume — no GPU needed. When you actually send a chat, the front proxies to the engine via `engine.chat_stream.remote_gen.aio(...)`, which wakes the GPU if it's asleep.

[**architecture diagram**: three boxes — "Server (CPU, always warm)" on the left, "Engine (H100, scale-to-zero)" in the middle, "Trainer (H100, on-demand)" on the right. arrows for proxied chat and remote training calls. two shared volumes underneath.]

Now you open the TUI and everything is instant. Vectors load, sessions load, health check passes, all in under a second. First *chat* after a cold engine still takes 3-5 minutes (model load + compile + CUDA graph capture), and the TUI shows a progressively escalating "warming up gemma..." footer in the assistant bubble while you wait. After that, 42 tok/s until the engine idles out again.

You're allowed to make the model wait. You're not allowed to make the sidebar wait.

## bugs that were more interesting than they should have been

Modal mounts volumes over a filesystem called 9P, and vLLM doesn't recognize it as a network FS, so it disables parallel prefetching of safetensors. On one cold start, the weight load hung at 0% for twenty minutes — a single serial read got stuck on a flaky mount, and without prefetch there was no other thread to pick up the slack. Adding `safetensors_load_strategy="prefetch"` to the engine config fixed it.

At one point I was polling the chat endpoint (`/v1/chat/completions`) every 15 seconds to detect when the GPU engine had finished cold-starting. Each timed-out request left a queued input on the engine (which has `max_inputs=1`). When the engine finally warmed up, it dutifully processed seven already-cancelled requests in a row before getting to the real one. The fix is embarrassingly obvious in hindsight: poll `/health` on the always-warm CPU front, not the chat endpoint on the GPU.

And my favorite: vLLM's `worker_extension_cls` lets you dynamically inject methods onto the worker, but it *forbids overriding existing methods*. I tried to override `load_model` on the mixin to allocate the steering buffer before compile, got an `AssertionError` that the attribute already exists. The right answer — register the buffer inside the layer's own `__init__`, which runs *during* `load_model` — was staring at me the whole time.

## the tui

[**screenshot**: mid-stream. user asked "explain SVD like i'm a pirate" with pirate +4. the assistant bubble has half a pirate-themed linear algebra paragraph streaming in with the markdown rendering live. footer shows `⏱ 38.7 tok/s · 87 tok · streaming…`.]

The interface ended up being its own little design project.

The magnitude bar is custom-drawn — `·····│····●·····` with a colored marker for the current value and a dim center-line at zero. Each card has step buttons (`−1`, `−½`, `⟲`, `+½`, `+1`) color-graded from red through neutral to green. Magnitude 0 *is* the off state — no separate toggle, the whole card just stays dim when neutral and glows when active.

Streaming markdown uses [Textual's `Markdown.get_stream()`](https://textual.textualize.io/widgets/markdown_viewer/) API, which batches rapid writes so the markdown parser runs incrementally — headers, code fences, and bold all light up as tokens arrive, without re-parsing the whole document on each chunk.

You can edit the last message (`Ctrl-E`), pop it off LIFO-style (`Ctrl-Backspace`), interrupt mid-stream with `Esc` (partial output is kept), rename chats (`F2`), and delete vectors from the sidebar with a small `✕` on each card. Chat history lives in a local SQLite file.

## what's next

I keep thinking about mid-stream magnitude scrubbing — setting the steering *during* a generation, not just before it. You'd need to cancel and restart from the same KV cache prefix with a new direction. vLLM has the APIs but wiring it up is non-trivial. Would let you ramp up pirate halfway through a story, which sounds extremely fun.

There's also the question of MoE models. Theia's repeng library [explicitly says it doesn't work on MoE](https://github.com/vgel/repeng), but Gemma 4 ships a 26B-A4B variant with 3× faster inference. Getting steering through a mixture-of-experts would probably mean per-expert directions or capturing activations from the router outputs. Real research territory.

And if you've trained a steering vector that does something interesting — `chess grandmaster`, `1850s farmer`, `concerned mother`, whatever — I'd love to hear about it. The training takes about two minutes and all you need is a good persona pair. The repo is at [`tetraslam/steering-gemma`](https://github.com/tetraslam/steering-gemma).

Credit where it's due: [Theia Vogel](https://vgel.me/) for the original recipe and the repeng library, [Modal](https://modal.com/) for the infra, [Textual](https://textual.textualize.io/) for making terminal UIs actually good, and Claude Opus 4.7 — I wrote basically zero lines of this codebase by hand, but I had to argue with it about every single design decision, which I think is just what shipping looks like in 2026.

Go forth and steer :D

---

*shresht · may 2026*
