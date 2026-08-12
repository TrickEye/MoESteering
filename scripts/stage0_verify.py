#!/usr/bin/env python
"""Stage 0 verification: decomposition & hook scaffolding on OLMoE.

Usage:
    python scripts/stage0_verify.py [--model allenai/OLMoE-1B-7B-0924] [--out results/stage0_verify.json]

Implements 阶段 0 of doc/readme.md:
  1. h_vis / h_blind decomposition via SVD of each router weight.
  2. Forward hooks that assert R_l h_blind ~ 0 (float32) and record activations.
  3. Intervention scaffold smoke test: add in h_vis changes routing;
     replace h_blind keeps routing but changes the final output.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from moe_steering.decompose import decompose_router
from moe_steering.hooks import (
    Intervention,
    register_capture_hooks,
    register_gate_logits_capture,
    register_intervention_hooks,
)
from moe_steering.model import get_router_weights, load_model, load_tokenizer

DEFAULT_PROMPTS = [
    "The capital of France is",
    "List three reasons why the sky is blue.",
    "法国的首都是",
    "解释一下什么是机器学习。",
]


def run_capture(model, tokenizer, text, decompositions, *, tol, max_length):
    handles, stats = register_capture_hooks(model, decompositions, tol=tol)
    try:
        with torch.inference_mode():
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            inputs = inputs.to(model.device)
            model(**inputs)
    finally:
        for h in handles:
            h.remove()
    return stats


def run_with_interventions(model, tokenizer, text, decompositions, interventions, *, max_length):
    gate_handles, gate_logits = register_gate_logits_capture(model)
    iv_handles, fired = register_intervention_hooks(model, interventions, decompositions)
    try:
        with torch.inference_mode():
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            inputs = inputs.to(model.device)
            out = model(**inputs)
    finally:
        for h in gate_handles + iv_handles:
            h.remove()
    return gate_logits, fired, out.logits[0, -1].detach().float()


def rel_max_change(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def main():
    parser = argparse.ArgumentParser(description="Stage 0: h_vis/h_blind decomposition verification on OLMoE")
    parser.add_argument("--model", default="allenai/OLMoE-1B-7B-0924")
    parser.add_argument("--out", default="results/stage0/stage0_verify.json")
    parser.add_argument("--tol", type=float, default=1e-4, help="assertion tolerance for max|R h_blind|/max|R h|")
    parser.add_argument("--device", default=None, help="torch device (default: mps if available else cpu)")
    parser.add_argument(
        "--quantize",
        default="int8",
        choices=["none", "int8", "int4"],
        help="int8/int4 quantize experts only (router kept exact); use none for full bf16",
    )
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--prompt-a", default="The capital of France is")
    parser.add_argument("--prompt-b", default="法国的首都是")
    parser.add_argument("--smoke-layer", type=int, default=8)
    parser.add_argument("--smoke-scale", type=float, default=2.0)
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"mps available: {torch.backends.mps.is_available()} -> using device '{device}'")
    print(f"[1/4] loading model {args.model} (bf16, {device}, quantize={args.quantize}) ...")
    model = load_model(args.model, device=device, quantize=args.quantize)
    tokenizer = load_tokenizer(args.model)
    gate = model.model.layers[0].mlp.gate
    expert = model.model.layers[0].mlp.experts
    print(f"      router weight dtype: {gate.weight.dtype} (must be bf16 for exact decomposition)")
    print(f"      expert layer type:   {type(expert).__name__}")
    print(f"      loaded in {time.time() - t0:.1f}s")

    print("[2/4] computing per-layer router SVD ...")
    decompositions = [
        decompose_router(R, layer=i) for i, R in enumerate(get_router_weights(model))
    ]
    num_layers = len(decompositions)
    hidden_dim = decompositions[0].hidden_dim

    print("[3/4] running capture + orthogonality assertion on prompts ...")
    layers_summary: dict[str, dict] = {}
    for i, decomp in enumerate(decompositions):
        layers_summary[str(i)] = {
            "rank": decomp.rank,
            "control_dim_share": round(decomp.control_dim_share, 6),
            "max_ratio": 0.0,
            "mean_ratio": 0.0,
            "ratio_bf16": 0.0,
            "recon_max_abs": 0.0,
        }

    for prompt in DEFAULT_PROMPTS:
        stats = run_capture(model, tokenizer, prompt, decompositions, tol=args.tol, max_length=args.max_length)
        for layer, cap in stats.per_layer.items():
            s = layers_summary[str(layer)]
            s["max_ratio"] = max(s["max_ratio"], cap.residual["max_ratio"])
            s["mean_ratio"] = max(s["mean_ratio"], cap.residual["mean_ratio"])
            s["ratio_bf16"] = max(s["ratio_bf16"], cap.residual["ratio_bf16"])
            s["recon_max_abs"] = max(s["recon_max_abs"], cap.residual["recon_max_abs"])

    worst_fp32 = max(s["max_ratio"] for s in layers_summary.values())
    worst_bf16 = max(s["ratio_bf16"] for s in layers_summary.values())
    assert worst_fp32 <= args.tol, f"orthogonality assertion failed: worst ratio {worst_fp32:.3e}"

    print(f"\n      decomposition summary ({num_layers} layers, hidden_dim={hidden_dim}):")
    print(f"      {'layer':>5} {'rank':>5} {'ctrl%':>7} {'max|Rh_b|/|Rh|':>16} {'recon':>10} {'bf16 ratio':>11}")
    for layer, s in layers_summary.items():
        print(
            f"      {layer:>5} {s['rank']:>5} {100 * s['control_dim_share']:>6.2f}% "
            f"{s['max_ratio']:>16.3e} {s['recon_max_abs']:>10.2e} {s['ratio_bf16']:>11.3e}"
        )
    print(f"\n      worst fp32 ratio: {worst_fp32:.3e} (tol {args.tol}) -> PASS")
    print(f"      worst bf16 ratio: {worst_bf16:.3e} (informational, dtype rounding)")

    smoke = None
    if not args.skip_smoke and args.smoke_layer < num_layers:
        print("[4/4] intervention framework smoke test ...")
        layer = args.smoke_layer
        stats_a = run_capture(
            model, tokenizer, args.prompt_a, decompositions, tol=args.tol, max_length=args.max_length
        )
        stats_b = run_capture(
            model, tokenizer, args.prompt_b, decompositions, tol=args.tol, max_length=args.max_length
        )
        h_blind_a = stats_a.per_layer[layer].h_blind
        h_blind_b = stats_b.per_layer[layer].h_blind
        # Different prompts tokenize to different lengths; replace h_blind only
        # on the overlapping token prefix and keep the rest of A untouched.
        n_overlap = min(h_blind_a.shape[0], h_blind_b.shape[0])
        h_blind_b = h_blind_a.clone()
        h_blind_b[:n_overlap] = stats_b.per_layer[layer].h_blind[:n_overlap]

        torch.manual_seed(0)
        Vr = decompositions[layer].Vh.T
        steering = Vr @ torch.randn(Vr.shape[1])
        steering = steering / steering.norm()

        base_logits, _, base_final = run_with_interventions(
            model, tokenizer, args.prompt_a, decompositions, [], max_length=args.max_length
        )
        add_logits, fired_add, add_final = run_with_interventions(
            model,
            tokenizer,
            args.prompt_a,
            decompositions,
            [Intervention(layer=layer, channel="h_vis", op="add", vector=steering, scale=args.smoke_scale)],
            max_length=args.max_length,
        )
        rep_logits, fired_rep, rep_final = run_with_interventions(
            model,
            tokenizer,
            args.prompt_a,
            decompositions,
            [Intervention(layer=layer, channel="h_blind", op="set", vector=h_blind_b)],
            max_length=args.max_length,
        )

        smoke = {
            "layer": layer,
            "steering_norm": float(steering.norm()),
            "h_vis add": {
                "fired": fired_add[layer],
                "router_logits_rel_change": rel_max_change(add_logits[layer], base_logits[layer]),
                "final_logits_rel_change": rel_max_change(add_final, base_final),
            },
            "h_blind replace": {
                "fired": fired_rep[layer],
                "router_logits_rel_change": rel_max_change(rep_logits[layer], base_logits[layer]),
                "final_logits_rel_change": rel_max_change(rep_final, base_final),
            },
        }
        print(f"      layer {layer}:")
        print(f"        add in h_vis     -> router logits rel change {smoke['h_vis add']['router_logits_rel_change']:.3e}")
        print(f"        add in h_vis     -> final logits rel change    {smoke['h_vis add']['final_logits_rel_change']:.3e}")
        print(f"        replace h_blind  -> router logits rel change   {smoke['h_blind replace']['router_logits_rel_change']:.3e}")
        print(f"        replace h_blind  -> final logits rel change    {smoke['h_blind replace']['final_logits_rel_change']:.3e}")
    else:
        print("[4/4] skipping intervention smoke test")

    result = {
        "model": args.model,
        "dtype": str(model.dtype),
        "quantization": args.quantize,
        "device": device,
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "tolerance": args.tol,
        "prompts": DEFAULT_PROMPTS,
        "assertion": {"passed": True, "worst_fp32_ratio": worst_fp32, "worst_bf16_ratio": worst_bf16},
        "layers": layers_summary,
        "smoke": smoke,
        "wall_time_s": round(time.time() - t0, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved results -> {out_path}")


if __name__ == "__main__":
    main()
