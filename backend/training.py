"""Train a SteeringVector via per-layer PCA on contrastive hidden states.

Recipe (Vogel 2024 / Zou et al. 2023):
  1. Build paired prompts (positive_persona vs. negative_persona) + suffix.
  2. Run a forward pass and grab the last-token hidden state at each chosen layer.
  3. For each layer, compute (h_pos - h_neg) diffs.
  4. PCA — take the top principal component as the steering direction.
  5. Sign it so it points in the +persona direction (positive projection on diffs).

This is intentionally simple and ~self-contained so we don't rely on repeng's
internals being compatible with every new transformers release / Gemma 4 layout.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from tqdm import tqdm

from .personas import DEFAULT_SUFFIXES, Persona
from .steering import SteeringVector, VectorMetadata


@dataclass
class TrainConfig:
    layers: Sequence[int]
    # Each element of `suffixes` is split into `pre` (assistant says before the
    # capture point) and we record the hidden state at the LAST token of `pre`.
    # The model is conditioned via chat template so it is *already speaking as
    # the persona* when we grab the state.
    batch_size: int = 4
    max_length: int = 256


def _build_pair_prompts(
    persona: Persona,
    suffixes: Sequence[str],
    tokenizer,
) -> list[tuple[str, str]]:
    """Produce (positive_prompt, negative_prompt) using the model's chat template.

    The prompts look like:
        <chat template>
          user:    Act as if you are {persona}.
          assistant: {suffix}                          ← cursor here
    so the hidden state at the final token of `suffix` represents the model
    "speaking as the persona". The +/- difference between positive and
    negative templates gives us the persona direction.
    """
    pairs: list[tuple[str, str]] = []
    for suffix in suffixes:
        def _render(persona_desc: str) -> str:
            msgs = [
                {"role": "user", "content": f"Act as if you are {persona_desc}. Speak in the first person, in character."},
                {"role": "assistant", "content": suffix},
            ]
            try:
                return tokenizer.apply_chat_template(
                    msgs,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            except Exception:
                # Fall back to a plain string if chat template is unavailable.
                return f"<user> Act as if you are {persona_desc}.\n<assistant> {suffix}"

        pairs.append((_render(persona.positive), _render(persona.negative)))
    return pairs


@torch.no_grad()
def _hidden_states_for(
    model,
    tokenizer,
    prompts: Sequence[str],
    layers: Sequence[int],
    batch_size: int,
    max_length: int,
) -> dict[int, torch.Tensor]:
    """Return dict layer_idx -> Tensor[N, hidden] of last-token hidden states."""
    device = next(model.parameters()).device
    collected: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    for i in tqdm(range(0, len(prompts), batch_size), desc="hidden-states"):
        batch = list(prompts[i : i + batch_size])
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(device)

        out = model(**enc, output_hidden_states=True, use_cache=False)
        # hidden_states is a tuple of length num_layers+1 (embedding + each block).
        hs = out.hidden_states

        # Find the index of the last non-pad token for each row.
        attn = enc["attention_mask"]
        last_idx = attn.sum(dim=1) - 1  # [B]

        for layer in layers:
            # Index into hs[layer+1] because hs[0] is the embedding.
            h_layer = hs[layer + 1]  # [B, T, H]
            picked = h_layer[torch.arange(h_layer.size(0), device=h_layer.device), last_idx]
            collected[layer].append(picked.detach().to("cpu", dtype=torch.float32))

    return {layer: torch.cat(chunks, dim=0) for layer, chunks in collected.items()}


def _direction_from_diffs(diffs: torch.Tensor, method: str = "mean") -> torch.Tensor:
    """Distil a steering direction out of paired diffs (shape [N, H]).

    `method="mean"` averages the diffs and normalises — this often beats PCA
    because PCA's leading axis captures the *spread* of diffs (often topic
    differences from suffix variation), not the *mean* difference (the actual
    persona delta).

    `method="pca"` falls back to the leading principal component of the
    centred diffs.
    """
    if method == "mean":
        d = diffs.mean(dim=0)  # [H]
        norm = d.norm() + 1e-9
        return d / norm

    centered = diffs - diffs.mean(dim=0, keepdim=True)
    _u, _s, vt = torch.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    if (centered @ direction).mean() < 0:
        direction = -direction
    return direction


def train_steering_vector(
    model,
    tokenizer,
    persona: Persona,
    config: TrainConfig,
    suffixes: Iterable[str] | None = None,
) -> SteeringVector:
    suffixes = list(suffixes) if suffixes is not None else list(DEFAULT_SUFFIXES)
    pairs = _build_pair_prompts(persona, suffixes, tokenizer)

    pos_prompts = [p for p, _ in pairs]
    neg_prompts = [n for _, n in pairs]

    print(f"[train] persona={persona.name} pairs={len(pairs)} layers={list(config.layers)}")

    pos_h = _hidden_states_for(model, tokenizer, pos_prompts, config.layers, config.batch_size, config.max_length)
    neg_h = _hidden_states_for(model, tokenizer, neg_prompts, config.layers, config.batch_size, config.max_length)

    directions: dict[int, torch.Tensor] = {}
    for layer in config.layers:
        diffs = pos_h[layer] - neg_h[layer]
        directions[layer] = _direction_from_diffs(diffs, method="mean").to(torch.float32)

    hidden_size = next(iter(directions.values())).shape[0]

    meta = VectorMetadata(
        name=persona.name,
        description=persona.description,
        positive_persona=persona.positive,
        negative_persona=persona.negative,
        hidden_size=int(hidden_size),
        layers=list(config.layers),
        num_samples=len(pairs),
        created_at=time.time(),
    )
    return SteeringVector(metadata=meta, directions=directions)
