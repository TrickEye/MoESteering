"""MoE steering: h_vis / h_blind decomposition and intervention framework.

Implements Section 4.1 and Stage 0 of the research proposal (doc/readme.md).
"""

from .decompose import Decomposition, decompose_router, project, router_residual, split
from .eval_metrics import cjk_fraction, distinct_bigram_ratio, ppl_via_gpt2, repetition_ratio
from .hooks import (
    Intervention,
    register_capture_hooks,
    register_gate_logits_capture,
    register_gate_logits_patch,
    register_intervention_hooks,
)
from .model import get_moe_blocks, get_router_weights, load_model, load_tokenizer
from .probe import TrainableProbe, collect_embeddings, probe_score, train_probe
from .steering import ControlDirections, build_steering_interventions, extract_contrastive_directions

__version__ = "0.1.0"

__all__ = [
    "Decomposition",
    "Intervention",
    "TrainableProbe",
    "build_steering_interventions",
    "cjk_fraction",
    "collect_embeddings",
    "decompose_router",
    "distinct_bigram_ratio",
    "extract_contrastive_directions",
    "get_moe_blocks",
    "get_router_weights",
    "load_model",
    "load_tokenizer",
    "ppl_via_gpt2",
    "probe_score",
    "project",
    "register_capture_hooks",
    "register_gate_logits_capture",
    "register_gate_logits_patch",
    "register_intervention_hooks",
    "repetition_ratio",
    "router_residual",
    "split",
    "train_probe",
]
