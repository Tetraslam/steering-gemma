"""Steering vector format, loading, and runtime hook orchestration.

A SteeringVector is a per-layer dict[int, Tensor]. It is stored on disk as a
torch.save() pickle for portability. Multiple vectors are combined linearly at
request time with per-vector magnitudes, then applied as forward hooks on the
language model's transformer blocks.

Torch is imported lazily inside the methods that need it, so the lightweight
(CPU-only) front-end container can `from backend.steering import list_vectors`
without torch being installed — it only reads the JSON metadata sidecars.
"""
from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    import torch  # noqa: F401


VECTOR_VERSION = 1


@dataclass
class VectorMetadata:
    name: str
    description: str = ""
    positive_persona: str = ""
    negative_persona: str = ""
    model_id: str = ""
    hidden_size: int = 0
    layers: list[int] = field(default_factory=list)
    num_samples: int = 0
    created_at: float = 0.0
    version: int = VECTOR_VERSION


@dataclass
class SteeringVector:
    metadata: VectorMetadata
    # Map from layer index (int) to a 1-D tensor of size hidden_size.
    directions: dict[int, Any]  # Any to avoid forcing a torch import at module level

    def to_dtype_device(self, dtype: "torch.dtype", device: "torch.device") -> "SteeringVector":
        return SteeringVector(
            metadata=self.metadata,
            directions={k: v.to(device=device, dtype=dtype) for k, v in self.directions.items()},
        )

    def save(self, path: Path) -> None:
        import torch

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "metadata": asdict(self.metadata),
                "directions": {int(k): v.detach().cpu() for k, v in self.directions.items()},
            },
            path,
        )
        # Also dump a small JSON sidecar so the TUI can list metadata without loading tensors.
        sidecar = path.with_suffix(path.suffix + ".meta.json")
        sidecar.write_text(json.dumps(asdict(self.metadata), indent=2))

    @classmethod
    def load(cls, path: Path) -> "SteeringVector":
        import torch

        data = torch.load(path, map_location="cpu", weights_only=False)
        meta_dict = data["metadata"]
        meta = VectorMetadata(**{k: meta_dict[k] for k in VectorMetadata.__dataclass_fields__ if k in meta_dict})
        directions = {int(k): v for k, v in data["directions"].items()}
        return cls(metadata=meta, directions=directions)


def list_vectors(vector_dir: Path) -> list[VectorMetadata]:
    """Metadata-only listing — does NOT load tensors. Safe for CPU-only
    containers (no torch import)."""
    out: list[VectorMetadata] = []
    if not vector_dir.exists():
        return out
    for meta_path in sorted(vector_dir.glob("*.pt.meta.json")):
        try:
            meta_dict = json.loads(meta_path.read_text())
            out.append(VectorMetadata(**{k: meta_dict[k] for k in VectorMetadata.__dataclass_fields__ if k in meta_dict}))
        except Exception as e:  # noqa: BLE001
            print(f"[steering] failed to read {meta_path}: {e}")
    return out


def combine(vectors_with_mag: Iterable[tuple[SteeringVector, float]]) -> dict[int, "torch.Tensor"]:
    """Linear combination of (vector, magnitude) pairs into a layer->tensor dict."""
    out: dict[int, Any] = {}
    for vec, mag in vectors_with_mag:
        if mag == 0.0:
            continue
        for layer_idx, direction in vec.directions.items():
            scaled = direction * float(mag)
            if layer_idx in out:
                out[layer_idx] = out[layer_idx] + scaled.to(out[layer_idx].dtype).to(out[layer_idx].device)
            else:
                out[layer_idx] = scaled.clone()
    return out


class SteeringController:
    """Owns forward-hooks on the language model's transformer blocks.

    `set_active(layer_to_direction)` registers hooks that add the given vector
    to the residual stream at each listed layer. `clear()` removes them.

    Layer indexing: we resolve the transformer blocks via
    `model.model.layers` (HF Gemma/Llama convention).
    """

    def __init__(self, model, hidden_size: int):
        self.model = model
        self.hidden_size = hidden_size
        self._handles: list = []
        self._lock = threading.Lock()
        self._blocks = self._resolve_blocks(model)
        self.num_layers = len(self._blocks)

    @staticmethod
    def _resolve_blocks(model):
        import torch.nn as nn

        # Common paths first.
        candidate_paths = [
            ("model", "layers"),
            ("model", "model", "layers"),
            ("model", "language_model", "layers"),
            ("model", "language_model", "model", "layers"),
            ("language_model", "model", "layers"),
            ("language_model", "layers"),
            ("transformer", "h"),
            ("transformer", "layers"),
            ("model", "decoder", "layers"),
            ("layers",),
        ]
        for path in candidate_paths:
            obj = model
            ok = True
            for attr in path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    ok = False
                    break
            if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
                print(f"[steering] using transformer blocks at .{'.'.join(path)}")
                return list(obj)

        # Fallback: walk the module tree and pick the largest ModuleList of identical decoder blocks.
        best = None
        best_len = 0
        best_name = ""
        for name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) > 8:
                children = list(mod)
                first_type = type(children[0]).__name__
                if all(type(c).__name__ == first_type for c in children):
                    if len(children) > best_len:
                        best = children
                        best_len = len(children)
                        best_name = name
        if best is not None:
            print(f"[steering] auto-detected transformer blocks at .{best_name} (n={best_len}, type={type(best[0]).__name__})")
            return best

        # Last resort: dump structure to logs to help debugging.
        print("[steering] model structure (top-level):")
        for name, child in model.named_children():
            print(f"  - {name}: {type(child).__name__}")
        raise RuntimeError("Could not locate transformer blocks on model")

    def clear(self) -> None:
        with self._lock:
            for h in self._handles:
                h.remove()
            self._handles = []

    def set_active(self, layer_to_direction: dict[int, torch.Tensor]) -> None:
        """Install hooks. `layer_to_direction[i]` is added to block i's output."""
        self.clear()
        if not layer_to_direction:
            return

        with self._lock:
            # Move tensors to model param dtype/device on first block we find.
            ref_param = next(self._blocks[0].parameters())
            device = ref_param.device
            dtype = ref_param.dtype

            for layer_idx, direction in layer_to_direction.items():
                if layer_idx < 0:
                    layer_idx = self.num_layers + layer_idx
                if not (0 <= layer_idx < self.num_layers):
                    continue
                vec = direction.to(device=device, dtype=dtype)
                block = self._blocks[layer_idx]
                handle = block.register_forward_hook(_make_residual_add_hook(vec))
                self._handles.append(handle)

    @contextmanager
    def active(self, layer_to_direction: dict[int, torch.Tensor]):
        self.set_active(layer_to_direction)
        try:
            yield
        finally:
            self.clear()


def _make_residual_add_hook(direction: torch.Tensor):
    """Returns a forward_hook that adds `direction` to the block's hidden output.

    HF transformer blocks may return either a Tensor (the new hidden states)
    or a tuple `(hidden_states, ...)`. We add the direction to whichever
    element has a matching last-dim, then return the replacement.
    """
    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden = output[0]
            if hasattr(hidden, "shape") and hidden.shape[-1] == direction.shape[-1]:
                hidden = hidden + direction.to(hidden.dtype).to(hidden.device)
                return (hidden, *output[1:])
            return output
        if hasattr(output, "shape") and output.shape[-1] == direction.shape[-1]:
            return output + direction.to(output.dtype).to(output.device)
        # Some model heads return a dataclass-style object — try common attrs.
        for attr in ("last_hidden_state", "hidden_states"):
            inner = getattr(output, attr, None)
            if hasattr(inner, "shape") and inner.shape[-1] == direction.shape[-1]:
                setattr(output, attr, inner + direction.to(inner.dtype).to(inner.device))
                return output
        return output

    return hook
