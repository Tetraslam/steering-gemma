"""Modal app: serves Gemma-4-31B-it on vLLM with per-request residual-stream
steering, plus a separate training entry-point that uses HF transformers
(needed for hidden-state extraction, which vLLM doesn't expose).

Run:
  modal deploy backend/modal_app.py
  modal run backend/modal_app.py::train_cli --persona happy
"""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

import modal
from pydantic import BaseModel, Field


# ---- API models (must be module-level so FastAPI's introspection can see them).
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str


class SteeringEntry(BaseModel):
    name: str
    magnitude: float = 0.0


class ChatCompletionRequest(BaseModel):
    model: str = "google/gemma-4-31B-it"
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 512
    steering: list[SteeringEntry] = Field(default_factory=list)


class TrainRequest(BaseModel):
    name: str
    positive: str
    negative: str
    description: str = ""
    layers: list[int] | None = None
    overwrite: bool = False


APP_NAME = "steering-gemma"
MODEL_ID = "google/gemma-4-31B-it"
# Layers we monitor / steer on. Gemma-4-31B has 60 layers; we target a band in
# the upper half where personas typically separate well.
DEFAULT_STEER_LAYERS = list(range(20, 50))
MINUTES = 60

# ---- Image -----------------------------------------------------------------
# vLLM brings torch + flash-attn variants pinned to known-good versions, so we
# don't try to pin them ourselves. transformers stays in the image because
# the training path still uses HF (we need output_hidden_states, which vLLM
# doesn't expose).
serve_image = (
    # vLLM needs nvcc at runtime (for some Triton kernels) so we start from a
    # CUDA-devel image rather than debian_slim.
    modal.Image.from_registry(
        "nvidia/cuda:12.8.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .uv_pip_install(
        "vllm",
        "transformers",
        "accelerate",
        "huggingface-hub",
        "hf-transfer",
        "fastapi[standard]",
        "pydantic",
        "tqdm",
        "numpy",
        "sentencepiece",
        "protobuf",
        "scipy",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
            "TRANSFORMERS_CACHE": "/cache/hf",
            "VLLM_CACHE_ROOT": "/cache/vllm",
            "TOKENIZERS_PARALLELISM": "false",
            # Force vLLM to keep everything in one process so our
            # contextvar-based steering state actually reaches the model
            # forward. Multiprocessing workers would lose the contextvar.
            "VLLM_USE_V1": "1",
            # Allow `engine.collective_rpc(callable, ...)` to pickle the
            # callable across the IPC boundary to the EngineCore worker.
            # That's how we install per-request steering state.
            "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
        }
    )
    .add_local_python_source("backend")
)

# Tiny image for the always-warm FastAPI router. It needs only to read the
# vectors Volume, serialise JSON, and proxy calls into the GPU class.
frontend_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "fastapi[standard]",
        "pydantic",
        "httpx",
        "transformers",  # for chat-template formatting (CPU-only)
        "huggingface-hub",
        "sentencepiece",
        "protobuf",
    )
    .env(
        {
            "HF_HOME": "/cache/hf",
            "TRANSFORMERS_CACHE": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("backend")
)

# Training keeps the HF-transformers-only image; no need to pull vLLM there.
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers",
        "accelerate",
        "safetensors",
        "huggingface-hub",
        "hf-transfer",
        "tqdm",
        "numpy",
        "sentencepiece",
        "protobuf",
        "scipy",
        # modal_app.py imports pydantic at module top-level for the API
        # models; even the trainer container needs to be able to import the
        # module.
        "pydantic",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/cache/hf",
            "TRANSFORMERS_CACHE": "/cache/hf",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("backend")
)

# ---- Volumes & secrets -----------------------------------------------------
hf_cache = modal.Volume.from_name("steering-gemma-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("steering-gemma-vllm-cache", create_if_missing=True)
vec_vol = modal.Volume.from_name("steering-gemma-vectors", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret")

app = modal.App(APP_NAME)

VEC_DIR = Path("/vectors")
CACHE_DIR = Path("/cache/hf")


# ---------------------------------------------------------------------------
# Inference engine (vLLM + steering patch). Scales to zero between sessions;
# only the lightweight `Server` class (below) stays warm.
# ---------------------------------------------------------------------------
@app.cls(
    image=serve_image,
    gpu="H100",
    volumes={
        "/cache/hf": hf_cache,
        "/cache/vllm": vllm_cache,
        "/vectors": vec_vol,
    },
    secrets=[hf_secret],
    timeout=30 * MINUTES,
    scaledown_window=15 * MINUTES,
    max_containers=1,
)
@modal.concurrent(max_inputs=1)
class Engine:
    @modal.enter()
    def setup(self):
        # Patch BEFORE the engine imports the model. The decoder layer class
        # is patched at the class level, so every instance (including those
        # under torch.compile / cudagraphs) picks up the patched forward.
        from backend.vllm_patch import patch_gemma4_decoder

        patch_gemma4_decoder()

        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        print(f"[server] loading {MODEL_ID} via vLLM ...")
        t0 = time.time()
        hf_token = (
            os.environ.get("HF_TOKEN")
            or os.environ.get("HUGGING_FACE_HUB_TOKEN")
            or os.environ.get("HUGGINGFACE_HUB_TOKEN")
            or os.environ.get("HUGGINGFACE_TOKEN")
        )
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # `uniproc` keeps everything in this process — our contextvar steering
        # state stays visible to the model's forward. `mp`/`ray` backends fork
        # workers and lose it.
        engine_kwargs = dict(
            model=MODEL_ID,
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=int(os.environ.get("STEERING_GEMMA_MAX_LEN", "8192")),
            gpu_memory_utilization=float(os.environ.get("STEERING_GEMMA_GPU_UTIL", "0.90")),
            disable_log_stats=True,
            enforce_eager=os.environ.get("STEERING_GEMMA_EAGER", "0") in ("1", "true", "True"),
            max_num_seqs=int(os.environ.get("STEERING_GEMMA_MAX_SEQS", "4")),
            # Force parallel prefetching of safetensors shards. Modal's 9P
            # volume mount isn't recognised as a network FS by vLLM, so
            # auto-prefetch is off by default and serial reads can hang
            # mysteriously on cold start.
            safetensors_load_strategy="prefetch",
            # Make vLLM mix our SteeringWorkerExtension into the worker
            # class on the engine-core process. Importing the module also
            # triggers the gemma4 decoder patch *before* the model is
            # loaded/compiled, so torch.compile traces our buffer-add path.
            worker_extension_cls="backend.vllm_patch.SteeringWorkerExtension",
            # Gemma 4 declares an image-mm-item budget of 2496 tokens;
            # max_num_batched_tokens must be >= that even when we never send
            # an image. Headroom for prefill too.
            max_num_batched_tokens=int(os.environ.get("STEERING_GEMMA_MAX_BATCHED", "8192")),
            limit_mm_per_prompt={"image": 0},
            trust_remote_code=False,
        )
        print(f"[server] engine kwargs: {engine_kwargs}")
        engine_args = AsyncEngineArgs(**engine_kwargs)
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)

        # Discover hidden size & layer count via tokenizer config — we don't
        # need to introspect the live model for this; it's in the HF config.
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(MODEL_ID, token=hf_token)
        text_cfg = getattr(cfg, "text_config", cfg)
        self.hidden_size = int(
            getattr(text_cfg, "hidden_size", getattr(cfg, "hidden_size", 0))
        )
        self.num_layers = int(
            getattr(text_cfg, "num_hidden_layers", getattr(cfg, "num_hidden_layers", 60))
        )
        print(
            f"[server] vLLM engine ready in {time.time() - t0:.1f}s "
            f"(layers={self.num_layers}, hidden={self.hidden_size})"
        )

        # Pre-allocate the on-GPU steering buffer on the worker so the
        # patched decoder forward has something to read from immediately.
        # We do this via collective_rpc so the buffer is allocated in the
        # *worker* process (which holds the GPU context), not here.
        self._buffer_ready = False

        # Vector cache keyed by name.
        self._vectors: dict[str, "SteeringVector"] = {}  # noqa: F821

    async def _ensure_buffer(self) -> None:
        """No-op these days — per-layer steering buffers are now registered
        inside Gemma4DecoderLayer.__init__ (see backend/vllm_patch.py), so
        they exist from model construction and are picked up by Dynamo's
        captured graph automatically."""
        self._buffer_ready = True
        return

    # -- vector helpers ----------------------------------------------------
    def _load_vector(self, name: str):
        from backend.steering import SteeringVector

        if name in self._vectors:
            return self._vectors[name]
        path = VEC_DIR / f"{name}.pt"
        if not path.exists():
            return None
        vec = SteeringVector.load(path)
        self._vectors[name] = vec
        return vec

    def _refresh_vector_cache(self):
        vec_vol.reload()
        self._vectors = {}

    def _spec_for_worker(self, steering_spec) -> list[dict] | None:
        """Validate the steering spec locally and produce a plain list of
        {name, magnitude} dicts to ship to the worker process via collective_rpc."""
        if not steering_spec:
            return None
        out: list[dict] = []
        for entry in steering_spec:
            name = entry.get("name") if isinstance(entry, dict) else getattr(entry, "name", None)
            mag = entry.get("magnitude") if isinstance(entry, dict) else getattr(entry, "magnitude", 0.0)
            if not name or mag is None or mag == 0.0:
                continue
            # Validate the vector exists by checking the volume.
            if self._load_vector(name) is None:
                raise ValueError(f"Unknown steering vector: {name!r}")
            out.append({"name": name, "magnitude": float(mag)})
        return out or None

    async def _apply_worker_steering(self, spec):
        """RPC into the EngineCore worker to install/clear the active steering."""
        await self._ensure_buffer()
        if spec:
            # Refresh the worker's view of /vectors. Vectors trained while
            # this GPU container has been warm aren't visible to the worker
            # process until we reload — that's what causes the
            # "Unknown steering vector on worker" error.
            try:
                await vec_vol.reload.aio()
            except Exception as e:  # noqa: BLE001
                print(f"[server] vec_vol.reload failed: {e}")
        await self.engine.collective_rpc("set_steering", args=(spec,))

    async def _clear_worker_steering(self):
        if not self._buffer_ready:
            return
        await self.engine.collective_rpc("set_steering", args=(None,))

    def _format_chat(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    # -- @modal.method() entry points -------------------------------------
    # These are called by the lightweight Server class via .remote.aio.
    # On cold-start, Modal spins up the GPU container, runs setup(), then
    # serves the method. Subsequent calls reuse the warm container.

    @modal.method()
    async def info(self) -> dict:
        return {
            "model": MODEL_ID,
            "layers": self.num_layers,
            "hidden_size": self.hidden_size,
        }

    @modal.method()
    async def chat_complete(
        self, messages: list[dict], params: dict, spec: list[dict] | None
    ) -> dict:
        from vllm import SamplingParams

        prompt = self._format_chat(messages)
        sampling = SamplingParams(
            temperature=max(0.0, params.get("temperature", 0.7)),
            top_p=params.get("top_p", 0.95),
            max_tokens=params.get("max_tokens", 256),
        )
        await self._apply_worker_steering(spec)
        try:
            final = None
            async for out in self.engine.generate(
                prompt, sampling, request_id=f"req-{uuid.uuid4().hex}"
            ):
                final = out
        finally:
            await self._clear_worker_steering()
        return {
            "text": final.outputs[0].text if final else "",
            "n_tokens": len(final.outputs[0].token_ids) if final else 0,
        }

    @modal.method()
    async def chat_stream(
        self, messages: list[dict], params: dict, spec: list[dict] | None
    ):
        """Async generator: yields text DELTAS as tokens arrive.

        The lightweight Server wraps each delta in an OpenAI SSE chunk."""
        from vllm import SamplingParams

        prompt = self._format_chat(messages)
        sampling = SamplingParams(
            temperature=max(0.0, params.get("temperature", 0.7)),
            top_p=params.get("top_p", 0.95),
            max_tokens=params.get("max_tokens", 256),
        )
        request_id = f"req-{uuid.uuid4().hex}"
        await self._apply_worker_steering(spec)
        try:
            last_text = ""
            async for out in self.engine.generate(prompt, sampling, request_id=request_id):
                text = out.outputs[0].text
                delta = text[len(last_text):]
                last_text = text
                if delta:
                    yield delta
        finally:
            await self._clear_worker_steering()

    @modal.method()
    async def benchmark(self, steered: bool, vector: str) -> dict:
        import time as _time

        from vllm import SamplingParams

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "Write a 200 word paragraph about a cat."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        n_in = len(self.tokenizer.encode(prompt))
        n_new = 200
        sampling = SamplingParams(temperature=0.0, max_tokens=n_new, min_tokens=n_new)

        # Warmup decode (amortises Triton JIT first-touch costs).
        async for _ in self.engine.generate(
            prompt, sampling, request_id=f"warmup-{uuid.uuid4().hex}"
        ):
            pass

        spec = [{"name": vector, "magnitude": 1.0}] if steered else None
        await self._apply_worker_steering(spec)
        try:
            t0 = _time.perf_counter()
            final = None
            async for out in self.engine.generate(
                prompt, sampling, request_id=f"bench-{uuid.uuid4().hex}"
            ):
                final = out
            t1 = _time.perf_counter()
        finally:
            await self._clear_worker_steering()

        produced = len(final.outputs[0].token_ids) if final else 0
        elapsed = t1 - t0
        text_preview = (final.outputs[0].text[:200] + "…") if final else ""
        return {
            "engine": "vllm",
            "steered": steered,
            "vector": vector if steered else None,
            "tokens_in": n_in,
            "tokens_out": produced,
            "elapsed_s": elapsed,
            "tokens_per_s": produced / elapsed if elapsed > 0 else 0.0,
            "text_preview": text_preview,
        }

    @modal.method()
    async def steering_state(self) -> dict:
        await self._ensure_buffer()
        results = await self.engine.collective_rpc("check_steering")
        return {"workers": results}

    @modal.method()
    async def inspect_vector(self, name: str) -> dict:
        """Per-layer norm/peak diagnostics for a saved vector. Surfaces
        whether the training collapsed to near-zero (= no semantic signal)."""
        import torch

        from backend.steering import SteeringVector

        path = Path("/vectors") / f"{name}.pt"
        if not path.exists():
            return {"error": f"vector {name!r} not on Volume"}
        vec = SteeringVector.load(path)
        out: dict[int, dict] = {}
        norms = []
        for layer, d in vec.directions.items():
            t = d.float()
            n = float(t.norm())
            norms.append(n)
            out[layer] = {
                "norm": n,
                "abs_max": float(t.abs().max()),
                "mean_abs": float(t.abs().mean()),
            }
        return {
            "name": name,
            "n_layers": len(out),
            "norm_min": min(norms) if norms else 0.0,
            "norm_max": max(norms) if norms else 0.0,
            "norm_mean": sum(norms) / len(norms) if norms else 0.0,
            "metadata": vec.metadata.__dict__,
            "layers": out,
        }



# ---------------------------------------------------------------------------
# Lightweight always-warm front (CPU-only). Holds the OpenAI-compatible API
# and proxies chat/benchmark to `Engine` (which scales to zero). Metadata
# endpoints — health, models, vector list — read the Volume directly so
# they respond instantly without waking the GPU.
# ---------------------------------------------------------------------------
@app.cls(
    image=frontend_image,
    volumes={"/vectors": vec_vol},
    secrets=[hf_secret],
    min_containers=1,         # stay warm so /health & /v1/steering/vectors are instant
    scaledown_window=60 * MINUTES,
    timeout=20 * MINUTES,
)
@modal.concurrent(max_inputs=32)
class Server:
    """Always-warm OpenAI-compatible front. Routes inference to `Engine`."""

    @modal.asgi_app()
    def api(self):
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import StreamingResponse

        web = FastAPI(title="steering-gemma")
        engine = Engine()  # remote handle; doesn't spin up until first call

        @web.get("/health")
        async def health():
            return {
                "status": "ok",
                "model": MODEL_ID,
                "engine": "vllm",
                "front": "lightweight",
                "note": "GPU container starts on first chat request (~3-5 min cold).",
            }

        @web.get("/v1/models")
        async def list_models():
            return {
                "object": "list",
                "data": [{"id": MODEL_ID, "object": "model", "owned_by": "google"}],
            }

        @web.get("/v1/steering/vectors")
        async def list_steering_vectors():
            from backend.steering import list_vectors

            await vec_vol.reload.aio()
            metas = list_vectors(VEC_DIR)
            return {"data": [m.__dict__ for m in metas]}

        @web.post("/v1/steering/refresh")
        async def refresh():
            await vec_vol.reload.aio()
            return {"ok": True}

        @web.delete("/v1/steering/vectors/{name}")
        async def delete_vector(name: str):
            from backend.steering import list_vectors

            await vec_vol.reload.aio()
            pt = VEC_DIR / f"{name}.pt"
            meta = pt.with_suffix(pt.suffix + ".meta.json")
            existed = pt.exists() or meta.exists()
            for f in (pt, meta):
                if f.exists():
                    f.unlink()
            if existed:
                await vec_vol.commit.aio()
            # Return the new list so the TUI can replace its pane in one round-trip.
            metas = list_vectors(VEC_DIR)
            return {"ok": True, "deleted": existed, "data": [m.__dict__ for m in metas]}

        @web.post("/v1/steering/train")
        async def train_steering_endpoint(req: TrainRequest):
            # Trainer is its own H100 function; the lightweight front just
            # spawns it and returns the result.
            result = await train_vector.remote.aio(
                persona_name=req.name,
                positive=req.positive,
                negative=req.negative,
                description=req.description,
                layers=req.layers,
                overwrite=req.overwrite,
            )
            await vec_vol.reload.aio()
            return result

        def _validate_spec(steering: list) -> list[dict] | None:
            """Validate steering names exist on the Volume; returns plain
            dict spec ready to ship across the IPC boundary, or None."""
            if not steering:
                return None
            out: list[dict] = []
            for entry in steering:
                name = entry.name if hasattr(entry, "name") else entry["name"]
                mag = entry.magnitude if hasattr(entry, "magnitude") else entry["magnitude"]
                if not name or mag is None or float(mag) == 0.0:
                    continue
                if not (VEC_DIR / f"{name}.pt").exists():
                    raise ValueError(f"Unknown steering vector: {name!r}")
                out.append({"name": name, "magnitude": float(mag)})
            return out or None

        @web.post("/v1/chat/completions")
        async def chat_completions(req: ChatCompletionRequest):
            try:
                spec = _validate_spec(req.steering)
            except ValueError as e:
                raise HTTPException(status_code=400, detail=str(e))

            messages = [m.model_dump() for m in req.messages]
            params = {
                "max_tokens": req.max_tokens,
                "temperature": req.temperature,
                "top_p": req.top_p,
            }
            completion_id = f"chatcmpl-{uuid.uuid4().hex}"
            created = int(time.time())

            if not req.stream:
                result = await engine.chat_complete.remote.aio(messages, params, spec)
                return {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": result["text"]},
                            "finish_reason": "stop",
                        }
                    ],
                }

            async def event_stream():
                first = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req.model,
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                    ],
                }
                yield f"data: {json.dumps(first)}\n\n"
                try:
                    async for delta in engine.chat_stream.remote_gen.aio(
                        messages, params, spec
                    ):
                        chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req.model,
                            "choices": [
                                {"index": 0, "delta": {"content": delta}, "finish_reason": None}
                            ],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
                except Exception as e:  # noqa: BLE001
                    err = {"error": {"message": str(e)}}
                    yield f"data: {json.dumps(err)}\n\n"
                finally:
                    done = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(done)}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        @web.post("/debug/benchmark")
        async def debug_benchmark(steered: bool = False, vector: str = "pirate"):
            return await engine.benchmark.remote.aio(steered, vector)

        @web.get("/debug/steering_state")
        async def debug_steering_state():
            return await engine.steering_state.remote.aio()

        @web.get("/debug/vector/{name}")
        async def debug_vector(name: str):
            """Per-layer diagnostics — proxies to the GPU engine."""
            return await engine.inspect_vector.remote.aio(name)

        return web


# ---------------------------------------------------------------------------
# Training function — HF transformers, separate H100 container.
# ---------------------------------------------------------------------------
@app.function(
    image=train_image,
    gpu="H100",
    volumes={"/cache/hf": hf_cache, "/vectors": vec_vol},
    secrets=[hf_secret],
    timeout=30 * MINUTES,
)
def train_vector(
    persona_name: str,
    positive: Optional[str] = None,
    negative: Optional[str] = None,
    description: str = "",
    layers: Optional[list[int]] = None,
    suffixes: Optional[list[str]] = None,
    overwrite: bool = False,
) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from backend.personas import BUILTIN_PERSONAS, Persona
    from backend.training import TrainConfig, train_steering_vector

    if persona_name in BUILTIN_PERSONAS and positive is None and negative is None:
        persona = BUILTIN_PERSONAS[persona_name]
    else:
        if not positive or not negative:
            raise ValueError(
                f"persona_name={persona_name!r} not built-in and positive/negative not provided"
            )
        persona = Persona(
            name=persona_name, positive=positive, negative=negative, description=description
        )

    out_path = VEC_DIR / f"{persona.name}.pt"
    if out_path.exists() and not overwrite:
        return {"status": "exists", "path": str(out_path)}

    print(f"[train] loading {MODEL_ID} ...")
    t0 = time.time()
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_TOKEN")
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID, token=hf_token)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
        token=hf_token,
    )
    model.eval()
    print(f"[train] loaded in {time.time() - t0:.1f}s")

    layers = list(layers) if layers else DEFAULT_STEER_LAYERS
    cfg = TrainConfig(layers=layers, batch_size=4, max_length=192)
    vec = train_steering_vector(model, tok, persona, cfg, suffixes=suffixes)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vec.save(out_path)
    vec_vol.commit()
    return {
        "status": "saved",
        "path": str(out_path),
        "metadata": vec.metadata.__dict__,
    }


@app.local_entrypoint()
def train_cli(
    persona: str,
    layers: str = "",
    overwrite: bool = False,
):
    layer_list = [int(x) for x in layers.split(",") if x.strip()] if layers else None
    result = train_vector.remote(
        persona_name=persona,
        layers=layer_list,
        overwrite=overwrite,
    )
    print(json.dumps(result, indent=2, default=str))


@app.function(
    image=train_image,
    volumes={"/vectors": vec_vol},
)
def list_remote_vectors_fn() -> list[dict]:
    from backend.steering import list_vectors

    return [m.__dict__ for m in list_vectors(VEC_DIR)]


@app.local_entrypoint()
def list_remote_vectors():
    metas = list_remote_vectors_fn.remote()
    print(json.dumps(metas, indent=2, default=str))
