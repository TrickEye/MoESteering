"""Router-visible / router-invisible decomposition (Section 4.1 of doc/readme.md).

For each MoE layer l:
    R_l = U S V^T      (SVD of the router weight, shape E x D)
    P_l = V_r V_r^T    (projector onto the row space of R_l)
    h_vis   = P_l h
    h_blind = (I - P_l) h

Mathematical guarantee: R_l h_blind = 0, because the rows of R_l lie in the
span of V_r. Projection math is done in float32 so residuals reflect the
decomposition itself rather than bf16 rounding.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Decomposition:
    """Precomputed SVD-based decomposition for a single router layer."""

    layer: int
    R: torch.Tensor  # (E, D) router weight, float32
    Vh: torch.Tensor  # (rank, D) right-singular vectors (rows of V^T)
    S: torch.Tensor  # (rank,) nonzero singular values
    rank: int

    @property
    def hidden_dim(self) -> int:
        return self.R.shape[1]

    @property
    def control_dim(self) -> int:
        return self.rank

    @property
    def control_dim_share(self) -> float:
        return self.rank / self.hidden_dim


def decompose_router(R: torch.Tensor, layer: int = 0, *, rtol: float = 1e-6) -> Decomposition:
    """SVD of a router weight, keeping singular vectors with S > rtol * S_max."""
    R = R.detach().float().cpu()
    _, S, Vh = torch.linalg.svd(R, full_matrices=False)
    threshold = rtol * S[0].item()
    rank = int((S > threshold).sum().item())
    return Decomposition(
        layer=layer,
        R=R,
        Vh=Vh[:rank].contiguous(),
        S=S[:rank].contiguous(),
        rank=rank,
    )


def project(h: torch.Tensor, decomp: Decomposition) -> torch.Tensor:
    """h_vis = P_l h = (h V_r) V_r^T, with V_r the columns of Vh^T."""
    Vr = decomp.Vh.T.to(h.device)
    return (h @ Vr) @ Vr.T


def split(h: torch.Tensor, decomp: Decomposition) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (h_vis, h_blind) for a hidden state h (cast to float32)."""
    h = h.float()
    h_vis = project(h, decomp)
    return h_vis, h - h_vis


def router_residual(
    R: torch.Tensor, h: torch.Tensor, h_vis: torch.Tensor, h_blind: torch.Tensor
) -> dict[str, float]:
    """Numerical check R h_blind = 0, measured relative to R h.

    ratio = max|R h_blind| / max|R h| per token; in float32 this should be
    ~1e-6 (machine precision of the SVD-based projector).
    """
    R = R.to(h.device)
    # Hidden states can arrive as (N, D) or (batch, seq, D); flatten so the
    # matmul below is always plain 2D @ 2D.
    h = h.reshape(-1, h.shape[-1])
    h_blind = h_blind.reshape(-1, h_blind.shape[-1])
    rh = R @ h.T
    rblind = R @ h_blind.T
    scale = rh.abs().amax(dim=0)
    residual = rblind.abs().amax(dim=0)
    ratio = residual / scale.clamp_min(1e-12)
    return {
        "max_abs_residual": float(rblind.abs().max()),
        "max_abs_scale": float(rh.abs().max()),
        "max_ratio": float(ratio.max()),
        "mean_ratio": float(ratio.mean()),
    }
