"""Monkey-patch vLLM's Gemma 4 decoder layer to inject steering vectors.

Approach: after vLLM loads the model, walk every `Gemma4DecoderLayer` and
`register_buffer("steering_direction", zeros(hidden))` on it. The patched
`forward` then unconditionally does `out_hidden = out_hidden + self.steering_direction`.

Why a registered buffer (and not a module-level global)? vLLM compiles
the model with TorchDynamo + CUDA graphs. A Python-level global gets
const-folded by Dynamo: at trace time we see `None` (or a fresh tensor
not yet plumbed into the graph) and the captured CUDA graph either skips
the add entirely or reads stale memory. A `register_buffer` is part of
the module's state — Dynamo treats it as a real graph input, and
in-place mutations between requests take effect on the very next forward
pass without recompiling.

Set the buffer rows to zeros for "no steering" — the add becomes a
numerical no-op but is still a real tensor op the compiled graph can't
fold away.
"""
from __future__ import annotations

from typing import Any

_STEERING_ATTR = "steering_direction"


def _iter_decoder_layers(model):
    """Yield (layer_idx, layer) for every Gemma4DecoderLayer in the model."""
    from vllm.model_executor.models import gemma4 as _g

    for module in model.modules():
        if isinstance(module, _g.Gemma4DecoderLayer):
            layer_idx = getattr(module, "layer_idx", None)
            if layer_idx is not None:
                yield int(layer_idx), module


def _install_steering_buffers(model) -> int:
    """Register a zero `steering_direction` buffer on every decoder layer.

    Called after vLLM loads the model but BEFORE torch.compile traces it,
    so the buffer participates in the compiled graph as a real input.
    """
    import torch

    n = 0
    for _layer_idx, layer in _iter_decoder_layers(model):
        if hasattr(layer, _STEERING_ATTR):
            continue
        # Reference param to pick up the right device/dtype for this layer.
        ref = next(layer.parameters())
        buf = torch.zeros(ref.shape[-1] if ref.ndim >= 1 else 5376, device=ref.device, dtype=ref.dtype)
        layer.register_buffer(_STEERING_ATTR, buf, persistent=False)
        n += 1
    return n


def _write_steering(model, directions: dict[int, "torch.Tensor"]) -> int:
    """In-place write per-layer direction tensors into the registered buffers."""
    import torch

    written = 0
    for layer_idx, layer in _iter_decoder_layers(model):
        buf = getattr(layer, _STEERING_ATTR, None)
        if buf is None:
            continue
        if layer_idx in directions:
            d = directions[layer_idx]
            buf.copy_(d.to(device=buf.device, dtype=buf.dtype))
            written += 1
        else:
            buf.zero_()
    return written


def _zero_steering(model) -> None:
    for _layer_idx, layer in _iter_decoder_layers(model):
        buf = getattr(layer, _STEERING_ATTR, None)
        if buf is not None:
            buf.zero_()


def worker_set_steering(worker, spec: list[dict] | None) -> dict:
    """Run on the vLLM worker via `collective_rpc`.

    `spec`: list of `{"name", "magnitude"}` dicts (or None to clear).
    Loads matching vectors from /vectors/, combines them, writes the
    result into the per-layer rows of STEERING_BUFFER. Setting spec=None
    zeroes the buffer.
    """
    del worker  # vLLM passes the bound worker; we don't need it

    import torch

    from backend.steering import SteeringVector, combine

    buf = STEERING_BUFFER
    if buf is None:
        # Best-effort lazy init using zero-tensor; the patched forward
        # path will initialise on first use otherwise.
        return {"ok": False, "reason": "buffer not yet initialised"}

    buf.zero_()
    if not spec:
        return {"ok": True, "active_layers": 0}

    from pathlib import Path

    pairs = []
    for entry in spec:
        name = entry["name"]
        mag = float(entry["magnitude"])
        if mag == 0.0:
            continue
        path = Path("/vectors") / f"{name}.pt"
        if not path.exists():
            raise ValueError(f"Unknown steering vector on worker: {name!r}")
        pairs.append((SteeringVector.load(path), mag))

    combined = combine(pairs)
    n_set = 0
    for layer_idx, d in combined.items():
        if 0 <= layer_idx < buf.shape[0]:
            buf[layer_idx].copy_(d.to(device=buf.device, dtype=buf.dtype))
            n_set += 1
    return {"ok": True, "active_layers": n_set}


_PATCHED = False


class SteeringWorkerExtension:
    """Mixin injected into vLLM's worker via `worker_extension_cls`.

    Importing this module triggers the gemma4 decoder patch at module-load
    time. After vLLM's own `load_model` runs we'll call
    `install_steering_buffers` over collective_rpc once, which registers a
    `steering_direction` buffer on every decoder layer. Per-request
    `set_steering` writes into those buffers.
    """

    def install_steering_buffers(self) -> dict:
        """Register `steering_direction` buffers on every decoder layer."""
        model = self.model_runner.model
        n = _install_steering_buffers(model)
        return {"ok": True, "layers_initialised": n}

    def check_steering(self) -> dict:
        from vllm.model_executor.models import gemma4 as _g

        on_class = getattr(_g.Gemma4DecoderLayer.forward, "__module__", "?")
        patched = on_class.startswith("backend.")
        model = self.model_runner.model
        norms: dict[int, float] = {}
        for layer_idx, layer in _iter_decoder_layers(model):
            buf = getattr(layer, _STEERING_ATTR, None)
            if buf is not None:
                norms[layer_idx] = float(buf.float().norm())
        return {
            "patched": patched,
            "module": on_class,
            "layers_with_buffer": list(norms.keys()),
            "nonzero_layers": [k for k, v in norms.items() if v > 0],
            "max_norm": max(norms.values()) if norms else 0.0,
        }

    def set_steering(self, spec: list[dict] | None) -> dict:
        """Write the steering vectors into the per-layer buffers."""
        from pathlib import Path

        from backend.steering import SteeringVector, combine

        model = self.model_runner.model
        if not spec:
            _zero_steering(model)
            return {"ok": True, "active_layers": 0}

        pairs = []
        for entry in spec:
            name = entry["name"]
            mag = float(entry["magnitude"])
            if mag == 0.0:
                continue
            path = Path("/vectors") / f"{name}.pt"
            if not path.exists():
                raise ValueError(f"Unknown steering vector on worker: {name!r}")
            pairs.append((SteeringVector.load(path), mag))

        combined = combine(pairs)
        n = _write_steering(model, combined)
        return {"ok": True, "active_layers": n}


def patch_gemma4_decoder() -> None:
    """Patch Gemma4DecoderLayer so every instance carries its own zero-initialised
    `steering_direction` buffer from __init__ time.

    Why __init__: vLLM compiles the model with torch.compile during engine
    init. If we register the buffer afterwards, Dynamo's captured graph
    doesn't reference it. By registering in __init__ — which runs BEFORE
    weight load and BEFORE compile — the buffer is part of the module
    hierarchy that Dynamo traces, so per-request in-place writes take
    effect on the very next forward without recompile.

    Idempotent — calling twice has no effect.
    """
    global _PATCHED
    if _PATCHED:
        return

    from vllm.model_executor.models import gemma4 as _gemma4_module

    DecoderLayer = _gemma4_module.Gemma4DecoderLayer
    original_init = DecoderLayer.__init__
    original_forward = DecoderLayer.forward

    def patched_init(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        import torch

        # Find the residual-stream hidden size from config. Gemma 4 stores
        # this in different places depending on the wrapping (text_config
        # on the multimodal config, otherwise hidden_size on the text
        # config itself).
        hidden_size = (
            getattr(config, "hidden_size", None)
            or getattr(getattr(config, "text_config", None), "hidden_size", None)
            or 5376
        )
        # Pick device/dtype from the layer's own first parameter so we
        # match the model. If none yet (rare for vLLM which builds eagerly
        # on CUDA), default to CUDA bfloat16.
        try:
            ref = next(self.parameters())
            device, dtype = ref.device, ref.dtype
        except StopIteration:
            device, dtype = torch.device("cuda"), torch.bfloat16

        buf = torch.zeros(hidden_size, device=device, dtype=dtype)
        self.register_buffer(_STEERING_ATTR, buf, persistent=False)

    def patched_forward(
        self,
        positions,
        hidden_states,
        residual,
        per_layer_input=None,
        **kwargs,
    ):
        out = original_forward(
            self,
            positions,
            hidden_states,
            residual,
            per_layer_input=per_layer_input,
            **kwargs,
        )
        if isinstance(out, tuple):
            out_hidden, *rest = out
        else:
            out_hidden, rest = out, []

        # Unconditional add of the layer's own steering_direction buffer.
        # That buffer is zeroed when no steering is active, so the add is a
        # numerical no-op but a real tensor op Dynamo can't fold.
        buf = getattr(self, _STEERING_ATTR, None)
        if buf is not None:
            out_hidden = out_hidden + buf

        if rest:
            return (out_hidden, *rest)
        return out_hidden, None

    DecoderLayer.__init__ = patched_init
    DecoderLayer.forward = patched_forward
    _PATCHED = True
    print(
        f"[vllm_patch] patched {DecoderLayer.__name__}.__init__ + forward "
        f"(per-layer steering buffer registered at construction)"
    )


def worker_init_buffer(worker, num_layers: int, hidden_size: int) -> dict:
    """Allocate the steering buffer on the worker.

    Called once via `collective_rpc` right after engine startup. Allocates
    on cuda:0 in bfloat16 (matches the model dtype on Gemma 4).
    """
    del worker
    import torch

    _ensure_buffer(num_layers, hidden_size, torch.device("cuda"), torch.bfloat16)
    return {"ok": True, "shape": tuple(STEERING_BUFFER.shape)}


# Apply the patch at module import time. When vLLM imports this module on
# the worker (via `worker_extension_cls`), the patch goes onto the live
# Gemma4DecoderLayer class BEFORE the model loads or compiles. The per-layer
# `steering_direction` buffer is installed later via collective_rpc after
# the model has loaded (see SteeringWorkerExtension.install_steering_buffers).
try:
    import vllm  # noqa: F401

    patch_gemma4_decoder()
except ImportError:
    pass
