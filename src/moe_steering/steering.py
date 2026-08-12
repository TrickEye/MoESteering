"""Contrastive control-direction extraction (Stage 1, doc/readme.md section 4.2).

For every MoE layer, the mean router-visible / full / router-invisible hidden
state is collected over a target set (e.g. Sports headlines) and a non-target
set (e.g. Sci/Tech headlines); the per-layer difference is the steering
direction, normalized to unit L2 norm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import torch
from tqdm import tqdm

from .decompose import Decomposition, project
from .hooks import Intervention, register_capture_hooks

CHANNELS = ("h_vis", "full", "h_blind")


@dataclass
class ControlDirections:
    """Per-layer unit steering vectors for the three channels of one attribute."""

    attribute: str
    layers: list[int]
    vectors: dict[str, list[torch.Tensor]]  # channel -> [unit vector per layer]
    norms: dict[str, list[float]]  # channel -> [L2 norm of the raw mean diff]
    ortho_checks: dict[str, list[dict[str, float]]]  # channel -> per-layer checks

    def layer_vectors(self, layer: int, channel: str) -> torch.Tensor:
        return self.vectors[channel][self.layers.index(layer)]


def _mean_pool(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mean-pool over tokens: (N, T, D) -> (N, D); masked rows use pad count."""
    if mask is None:
        return x.mean(dim=1)
    counts = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return (x * mask.unsqueeze(-1)).sum(dim=1) / counts


def _tokenize(tokenizer: Callable, texts: Sequence[str], max_length: int, device: torch.device):
    enc = tokenizer(
        list(texts),
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    return enc


def extract_contrastive_directions(
    model,
    tokenizer: Callable,
    pos_texts: Sequence[str],
    neg_texts: Sequence[str],
    decompositions: list[Decomposition],
    *,
    channels: Iterable[str] = CHANNELS,
    batch_size: int = 8,
    max_length: int = 64,
    assert_orthogonality: bool = True,
    attribute: str = "",
) -> ControlDirections:
    """Extract per-layer contrastive directions from pos vs neg activation means.

    Each returned vector is unit-normalized. Orthogonality checks report how
    well d_vis stays in the router row space and how close R d_blind is to 0.
    """
    channels = tuple(channels)
    device = model.device
    pos_sums: dict[str, list[torch.Tensor]] = {
        c: [torch.zeros(d.hidden_dim, device=device) for d in decompositions] for c in channels
    }
    neg_sums: dict[str, list[torch.Tensor]] = {
        c: [torch.zeros(d.hidden_dim, device=device) for d in decompositions] for c in channels
    }
    pos_counts = {c: torch.zeros(len(decompositions), device=device) for c in channels}
    neg_counts = {c: torch.zeros(len(decompositions), device=device) for c in channels}

    def accumulate(texts: Sequence[str], sign: int) -> None:
        label = "pos" if sign > 0 else "neg"
        n_batches = (len(texts) + batch_size - 1) // batch_size
        print(f"    [steer] extracting {label} activations: {len(texts)} texts, {n_batches} fwd", flush=True)
        for i, start in enumerate(
            tqdm(range(0, len(texts), batch_size), desc=f"  extract {label}", total=n_batches, leave=False)
        ):
            batch = list(texts[start : start + batch_size])
            inputs = _tokenize(tokenizer, batch, max_length, device)
            handles, stats = register_capture_hooks(
                model, decompositions, assert_orthogonality=assert_orthogonality
            )
            try:
                with torch.inference_mode():
                    model(**inputs)
            finally:
                for h in handles:
                    h.remove()
            mask = inputs.get("attention_mask")
            batch_shape = inputs["input_ids"].shape
            for layer, cap in stats.per_layer.items():
                for c in channels:
                    if c == "h_vis":
                        x = cap.h_vis
                    elif c == "h_blind":
                        x = cap.h_blind
                    else:
                        x = cap.h
                    x = x.reshape(batch_shape[0], batch_shape[1], -1)
                    pooled = _mean_pool(x, mask)
                    if sign > 0:
                        pos_sums[c][layer] += pooled.sum(dim=0)
                        pos_counts[c][layer] += pooled.shape[0]
                    else:
                        neg_sums[c][layer] += pooled.sum(dim=0)
                        neg_counts[c][layer] += pooled.shape[0]
            if device.type == "mps" and (i + 1) % 5 == 0:
                torch.mps.empty_cache()

    accumulate(pos_texts, +1)
    accumulate(neg_texts, -1)

    vectors: dict[str, list[torch.Tensor]] = {c: [] for c in channels}
    norms: dict[str, list[float]] = {c: [] for c in channels}
    ortho: dict[str, list[dict[str, float]]] = {c: [] for c in channels}
    for c in channels:
        for layer, decomp in enumerate(decompositions):
            pos_mean = pos_sums[c][layer] / pos_counts[c][layer].clamp_min(1)
            neg_mean = neg_sums[c][layer] / neg_counts[c][layer].clamp_min(1)
            diff = pos_mean - neg_mean
            norm = diff.norm().item()
            vec = diff / (norm + 1e-12)
            vectors[c].append(vec.cpu())
            norms[c].append(norm)
            check: dict[str, float] = {}
            if c == "h_vis":
                P = project(vec, decomp)
                check["proj_residual_ratio"] = float((vec - P).norm() / vec.norm().clamp_min(1e-12))
            elif c == "h_blind":
                R = decomp.R.to(vec.device)
                check["router_residual_ratio"] = float(
                    (R @ vec).norm() / (torch.linalg.matrix_norm(R) * vec.norm() + 1e-12)
                )
            ortho[c].append(check)

    return ControlDirections(
        attribute=attribute,
        layers=list(range(len(decompositions))),
        vectors=vectors,
        norms=norms,
        ortho_checks=ortho,
    )


def build_steering_interventions(
    directions: ControlDirections,
    *,
    channel: str = "h_vis",
    scale: float = 1.0,
    layers: Sequence[int] | None = None,
) -> list[Intervention]:
    """One 'add' intervention per layer, broadcasting the unit direction."""
    if channel not in directions.vectors:
        raise ValueError(f"unknown channel {channel!r}; have {sorted(directions.vectors)}")
    if layers is None:
        layers = directions.layers
    return [
        Intervention(
            layer=layer,
            channel=channel,
            op="add",
            vector=directions.layer_vectors(layer, channel),
            scale=scale,
        )
        for layer in layers
    ]
