"""Forward hooks: capture activations, assert orthogonality, and intervene.

Stage 0 of doc/readme.md requires:
  1. a forward hook asserting R_l h_blind ~ 0 on every MoE layer, and
  2. an intervention scaffold supporting add/replace on h_vis, h_blind,
     or the full residual before routing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

import torch

from .decompose import Decomposition, router_residual, split
from .model import get_moe_blocks

Channel = Literal["h_vis", "h_blind", "full"]


@dataclass
class LayerCapture:
    h: torch.Tensor
    h_vis: torch.Tensor
    h_blind: torch.Tensor
    residual: dict[str, float]


@dataclass
class CaptureStats:
    per_layer: dict[int, LayerCapture] = field(default_factory=dict)
    fired_layers: list[int] = field(default_factory=list)


def register_capture_hooks(
    model,
    decompositions: list[Decomposition],
    *,
    tol: float = 1e-4,
    assert_orthogonality: bool = True,
):
    """Pre-hooks on every MoE block: split h, assert R h_blind ~ 0, store activations.

    Returns (handles, stats). Call handle.remove() to detach.
    """
    stats = CaptureStats()
    handles = []
    blocks = get_moe_blocks(model)

    def make_hook(layer: int, decomp: Decomposition):
        def hook(module, args):
            h16 = args[0]
            # OLMoE passes 3D hidden states (batch, seq, D) into the MoE block;
            # flatten to (N, D) so projection and the residual check are plain 2D.
            shape = h16.shape
            h16f = h16.detach().reshape(-1, shape[-1])
            h = h16f.float()
            h_vis, h_blind = split(h, decomp)
            residual = router_residual(decomp.R, h, h_vis, h_blind)

            # Informational: residual when everything stays in bf16 (routing
            # dtype). Expect ~1e-3..1e-2; quantifies dtype rounding, not the
            # decomposition itself.
            Vr16 = decomp.Vh.T.to(device=h16f.device, dtype=h16f.dtype)
            R16 = decomp.R.to(device=h16f.device, dtype=h16f.dtype)
            h_blind16 = h16f - (h16f @ Vr16) @ Vr16.T
            residual["ratio_bf16"] = float(
                ((R16 @ h_blind16.T).abs().amax(dim=0) / (R16 @ h16f.T).abs().amax(dim=0).clamp_min(1e-12)).max()
            )
            residual["recon_max_abs"] = float((h - h_vis - h_blind).abs().max())

            if assert_orthogonality and residual["max_ratio"] > tol:
                raise AssertionError(
                    f"layer {layer}: max|R h_blind| / max|R h| = {residual['max_ratio']:.3e} > tol {tol}"
                )
            stats.per_layer[layer] = LayerCapture(h=h, h_vis=h_vis, h_blind=h_blind, residual=residual)
            stats.fired_layers.append(layer)
            return None  # capture only: forward unchanged

        return hook

    for layer, block in enumerate(blocks):
        handles.append(block.register_forward_pre_hook(make_hook(layer, decompositions[layer])))
    return handles, stats


@dataclass
class Intervention:
    """One steering/patching operation applied before routing at a layer.

    - channel "h_vis" / "h_blind" operate on that subspace and reassemble
      h = h_vis + h_blind; "full" operates on the whole residual.
    - op "add" adds scale * vector; "set" replaces the channel with vector.
    """

    layer: int
    channel: Channel = "h_vis"
    op: Literal["add", "set"] = "add"
    vector: torch.Tensor | Callable | None = None
    scale: float = 1.0

    def apply(self, h: torch.Tensor, h_vis: torch.Tensor, h_blind: torch.Tensor) -> torch.Tensor:
        if self.channel == "h_vis":
            target = h_vis
        elif self.channel == "h_blind":
            target = h_blind
        else:
            target = h
        vec = self.vector
        if callable(vec):
            vec = vec(h, h_vis, h_blind)
        if vec is None:
            raise ValueError(f"Intervention on layer {self.layer} has no vector")
        vec = vec.to(device=target.device, dtype=target.dtype)
        if self.op == "add":
            modified = target + self.scale * vec
        elif self.op == "set":
            if vec.ndim == 1:
                modified = vec.unsqueeze(0).expand(target.shape).clone()
            else:
                if vec.shape != target.shape:
                    raise ValueError(
                        f"set on layer {self.layer}: vector shape {tuple(vec.shape)} does not match "
                        f"channel shape {tuple(target.shape)}; pass a single (D,) vector or a "
                        "per-token (N, D) matrix"
                    )
                modified = vec.clone()
        else:
            raise ValueError(f"unknown op: {self.op}")
        if self.channel == "full":
            return modified
        if self.channel == "h_vis":
            return modified + h_blind
        return h_vis + modified


def register_intervention_hooks(model, interventions: list[Intervention], decompositions: list[Decomposition]):
    """Pre-hooks modifying h before routing. Returns (handles, fired)."""
    blocks = get_moe_blocks(model)
    by_layer: dict[int, list[Intervention]] = {}
    for iv in interventions:
        by_layer.setdefault(iv.layer, []).append(iv)
    handles = []
    fired: dict[int, bool] = {iv.layer: False for iv in interventions}

    def make_hook(layer: int, ivs: list[Intervention], decomp: Decomposition):
        def hook(module, args):
            h16 = args[0]
            shape = h16.shape
            h = h16.float().reshape(-1, shape[-1])
            h_vis, h_blind = split(h, decomp)
            for iv in ivs:
                h = iv.apply(h, h_vis, h_blind)
            fired[layer] = True
            return (h.to(h16.dtype).reshape(shape),)

        return hook

    for layer, ivs in by_layer.items():
        handles.append(blocks[layer].register_forward_pre_hook(make_hook(layer, ivs, decompositions[layer])))
    return handles, fired


def register_gate_logits_capture(model):
    """Post-hooks on every router gate returning raw router logits (per token).

    Returns (handles, out) where out[layer] is updated on each forward.
    """
    out: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer: int):
        def hook(module, args, output):
            logits = output[0] if isinstance(output, tuple) else output
            out[layer] = logits.detach().float()

        return hook

    for layer, block in enumerate(get_moe_blocks(model)):
        handles.append(block.gate.register_forward_hook(make_hook(layer)))
    return handles, out


def register_gate_logits_patch(model, biases: dict[int, torch.Tensor]):
    """Post-hooks adding a per-layer bias to router logits (logit-level path patching).

    biases: {layer: (E,) tensor}. Returns (handles, patched_out) where
    patched_out[layer] holds the last forward's patched logits.
    """
    patched_out: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(layer: int, bias: torch.Tensor):
        def hook(module, args, output):
            logits = output[0] if isinstance(output, tuple) else output
            patched = logits + bias.to(device=logits.device, dtype=logits.dtype)
            patched_out[layer] = patched.detach().float()
            return patched

        return hook

    for layer, block in enumerate(get_moe_blocks(model)):
        if layer in biases:
            handles.append(block.gate.register_forward_hook(make_hook(layer, biases[layer])))
    return handles, patched_out
