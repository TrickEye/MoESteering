"""MoE steering: h_vis / h_blind decomposition and intervention framework.

Implements Section 4.1 and Stage 0 of the research proposal (doc/readme.md).
"""

from .decompose import Decomposition, decompose_router, project, router_residual, split
from .hooks import Intervention, register_capture_hooks, register_gate_logits_capture, register_intervention_hooks
from .model import get_moe_blocks, get_router_weights, load_model, load_tokenizer

__version__ = "0.1.0"

__all__ = [
    "Decomposition",
    "Intervention",
    "decompose_router",
    "get_moe_blocks",
    "get_router_weights",
    "load_model",
    "load_tokenizer",
    "project",
    "register_capture_hooks",
    "register_gate_logits_capture",
    "register_intervention_hooks",
    "router_residual",
    "split",
]
