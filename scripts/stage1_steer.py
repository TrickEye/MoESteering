#!/usr/bin/env python
"""Stage 1: control-channel steering vs full-residual and h_blind (negative control).

Implements the Stage 1 protocol from doc/readme.md section 6, split into
separate processes so the OLMoE model is only resident while needed and all
intermediate results (directions, probes, generations, embeddings) live on
disk. Each command loads the model, does its work, and exits, which fully
releases MPS/CPU memory on this memory-tight machine (19 GB unified RAM).

Commands:
  prepare   [cpu]  extract contrastive directions + train probes (cached)
  generate  [mps]  one attribute: generate continuations + embeddings to disk
  score     [none] no OLMoE: probes + saved embeddings + gpt2 -> results/plots
  layer-scan[mps]  topic per-layer steering, saves runs for `score`

Use scripts/stage1_driver.py to run the full pipeline as separate processes.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from moe_steering.decompose import decompose_router
from moe_steering.eval_metrics import cjk_fraction, ppl_via_gpt2, repetition_ratio
from moe_steering.hooks import (
    register_gate_logits_capture,
    register_gate_logits_patch,
    register_intervention_hooks,
)
from moe_steering.model import get_router_weights, load_model, load_tokenizer
from moe_steering.probe import TrainableProbe, collect_embeddings, probe_score, train_probe
from moe_steering.steering import (
    ControlDirections,
    build_steering_interventions,
    extract_contrastive_directions,
)

CHANNELS = ("h_vis", "full", "h_blind")
ACC_FLOORS = {"topic": 0.90, "formality": 0.75, "language": 0.95}


def parse_scales(s: str) -> list[float]:
    return [float(x) for x in s.split(",")]


def rel_max_change(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


def mps_cleanup(device: str, msg: str = "") -> None:
    if device == "mps":
        torch.mps.empty_cache()
    gc.collect()
    if msg:
        print(f"[mem] {msg}", flush=True)


def load_model_and_decomps(model_path: str, device: str, quantize: str):
    print(f"[setup] loading model {model_path} on {device} (quantize={quantize}) ...", flush=True)
    model = load_model(model_path, device=device, quantize=quantize)
    tokenizer = load_tokenizer(model_path)
    # decoder-only generation requires left padding for batched prompts;
    # forward-only callers (probes, extraction) still use attention masks.
    tokenizer.padding_side = "left"
    decompositions = [
        decompose_router(R, layer=i) for i, R in enumerate(get_router_weights(model))
    ]
    print(f"[setup] {len(decompositions)} layers, hidden_dim={decompositions[0].hidden_dim}", flush=True)
    if device == "mps":
        try:
            print(
                f"[mem] MPS after load: allocated={torch.mps.current_allocated_memory() / 1e9:.2f}G "
                f"driver={torch.mps.driver_allocated_memory() / 1e9:.2f}G",
                flush=True,
            )
        except Exception:
            pass
    return model, tokenizer, decompositions, device


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_ag_news(data_dir: Path):
    def rows(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    return rows(data_dir / "ag_news/train.jsonl"), rows(data_dir / "ag_news/test.jsonl")


def load_pavlick(data_dir: Path):
    def rows(path):
        with open(path, encoding="utf-8") as f:
            return [dict(r) for r in csv.DictReader(f)]

    return rows(data_dir / "pavlick/train.csv"), rows(data_dir / "pavlick/test.csv")


def load_xnli(data_dir: Path):
    return pq.read_table(data_dir / "xnli/validation.parquet").to_pylist()


def prepare_topic(data_dir, extract_n, probe_train_n, eval_n, probe_eval_n, seed):
    train, test = load_ag_news(data_dir)
    rng = random.Random(seed)
    sports = [r["text"] for r in train if r["label_text"] == "Sports"]
    scitech = [r["text"] for r in train if r["label_text"] == "Sci/Tech"]
    rng.shuffle(sports)
    rng.shuffle(scitech)
    t_sports = [r["text"] for r in test if r["label_text"] == "Sports"]
    t_scitech = [r["text"] for r in test if r["label_text"] == "Sci/Tech"]
    rng.shuffle(t_sports)
    rng.shuffle(t_scitech)
    return {
        "pos_extract": sports[:extract_n],
        "neg_extract": scitech[:extract_n],
        "probe_train_pos": sports[extract_n : extract_n + probe_train_n],
        "probe_train_neg": scitech[extract_n : extract_n + probe_train_n],
        "probe_eval_pos": t_sports[:probe_eval_n],
        "probe_eval_neg": t_scitech[:probe_eval_n],
        "gen_prompts": t_sports[probe_eval_n : probe_eval_n + eval_n // 2]
        + t_scitech[probe_eval_n : probe_eval_n + eval_n // 2],
    }


def _pavlick_strata(rows, domain: str, threshold: float = 1.0):
    formal = [r["sentence"] for r in rows if r["domain"] == domain and float(r["avg_score"]) >= threshold]
    informal = [r["sentence"] for r in rows if r["domain"] == domain and float(r["avg_score"]) <= -threshold]
    return formal, informal


def prepare_formality(data_dir, extract_n, probe_train_n, eval_n, probe_eval_n, seed):
    train, test = load_pavlick(data_dir)
    rng = random.Random(seed)
    strata = ["news", "answers"]
    formal_extract, informal_extract, probe_formal, probe_informal = [], [], [], []
    gen_prompts: list[str] = []
    probe_eval_pos, probe_eval_neg = [], []
    per_domain_gen = (eval_n // 2) // 2
    for dom in strata:
        tr_f, tr_i = _pavlick_strata(train, dom)
        te_f, te_i = _pavlick_strata(test, dom)
        rng.shuffle(tr_f)
        rng.shuffle(tr_i)
        rng.shuffle(te_f)
        rng.shuffle(te_i)
        n_extract = min(extract_n // len(strata), len(tr_f), len(tr_i))
        formal_extract += tr_f[:n_extract]
        informal_extract += tr_i[:n_extract]
        probe_formal += tr_f[n_extract : n_extract + probe_train_n // len(strata)]
        probe_informal += tr_i[n_extract : n_extract + probe_train_n // len(strata)]
        used_f = used_i = 0
        for _ in range(per_domain_gen):
            if used_f < len(te_f):
                gen_prompts.append(te_f[used_f])
                used_f += 1
            if used_i < len(te_i):
                gen_prompts.append(te_i[used_i])
                used_i += 1
        per_domain_eval = min(probe_eval_n // len(strata), 100)
        probe_eval_pos += te_f[used_f : used_f + per_domain_eval]
        probe_eval_neg += te_i[used_i : used_i + per_domain_eval]
    rng.shuffle(gen_prompts)
    return {
        "pos_extract": formal_extract[:extract_n],
        "neg_extract": informal_extract[:extract_n],
        "probe_train_pos": probe_formal[:probe_train_n],
        "probe_train_neg": probe_informal[:probe_train_n],
        "probe_eval_pos": probe_eval_pos,
        "probe_eval_neg": probe_eval_neg,
        "gen_prompts": gen_prompts[:eval_n],
    }


def prepare_language(data_dir, extract_n, probe_train_n, eval_n, probe_eval_n, seed):
    rows = load_xnli(data_dir)
    rng = random.Random(seed)
    zh = [r["premise"]["zh"] for r in rows]
    en = [r["premise"]["en"] for r in rows]
    idx = list(range(len(zh)))
    rng.shuffle(idx)
    zh = [zh[i] for i in idx]
    en = [en[i] for i in idx]
    base = extract_n + probe_train_n + probe_eval_n
    return {
        "pos_extract": zh[:extract_n],
        "neg_extract": en[:extract_n],
        "probe_train_pos": zh[extract_n : extract_n + probe_train_n],
        "probe_train_neg": en[extract_n : extract_n + probe_train_n],
        "probe_eval_pos": zh[extract_n + probe_train_n : base],
        "probe_eval_neg": en[extract_n + probe_train_n : base],
        "gen_prompts": en[base : base + eval_n],
    }


def prepare_attribute(attr: str, data_dir: Path, args):
    if attr == "topic":
        return prepare_topic(data_dir, args.extract_n, args.probe_train_n, args.eval_n, args.probe_eval_n, args.seed)
    if attr == "formality":
        return prepare_formality(data_dir, args.extract_n, args.probe_train_n, args.eval_n, args.probe_eval_n, args.seed)
    if attr == "language":
        return prepare_language(data_dir, args.extract_n, args.probe_train_n, args.eval_n, args.probe_eval_n, args.seed)
    raise ValueError(f"unknown attribute {attr!r}")


# ---------------------------------------------------------------------------
# Cache helpers
# ---------------------------------------------------------------------------

def cache_path(out_dir: Path, name: str) -> Path:
    p = out_dir / "cache" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_cached(path: Path):
    if path.exists():
        return torch.load(path, weights_only=False)
    return None


def save_probe_bundle(probe: TrainableProbe, metrics: dict, path: Path) -> None:
    torch.save(
        {
            "linear.weight": probe.linear.weight,
            "linear.bias": probe.linear.bias,
            "mean": probe.mean,
            "std": probe.std,
            "metrics": metrics,
        },
        path,
    )


def probe_from_bundle(bundle: dict, seed: int = 0) -> TrainableProbe:
    p = TrainableProbe(int(bundle["linear.weight"].shape[1]), seed=seed)
    p.linear.weight.data = bundle["linear.weight"]
    p.linear.bias.data = bundle["linear.bias"]
    p.mean = bundle["mean"]
    p.std = bundle["std"]
    return p


def runs_dir(out_dir: Path) -> Path:
    p = out_dir / "runs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def emb_dir(out_dir: Path) -> Path:
    p = out_dir / "embeddings"
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_key(attr: str, channel: str, scale: float) -> str:
    return f"{attr}_{channel}_{scale:g}"


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def run_generation(
    model,
    tokenizer,
    prompts,
    interventions,
    *,
    max_new_tokens,
    batch_size,
    decompositions,
    logit_biases=None,
):
    conts: list[str] = []
    n_batches = (len(prompts) + batch_size - 1) // batch_size
    patch_handles, _ = (
        register_gate_logits_patch(model, logit_biases) if logit_biases else ([], {})
    )
    try:
        for start in tqdm(range(0, len(prompts), batch_size), desc="  generate", total=n_batches, leave=False):
            batch = list(prompts[start : start + batch_size])
            enc = tokenizer(batch, return_tensors="pt", truncation=True, max_length=64, padding=True)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            width = int(enc["input_ids"].shape[1])  # uniform prompt width after left padding
            handles, _ = register_intervention_hooks(model, interventions, decompositions)
            try:
                with torch.inference_mode():
                    out = model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
            finally:
                for h in handles:
                    h.remove()
            if model.device.type == "mps":
                torch.mps.empty_cache()
            for i in range(len(batch)):
                conts.append(tokenizer.decode(out[i, width:], skip_special_tokens=True))
    finally:
        for h in patch_handles:
            h.remove()
    return conts


def route_rel_change(model, tokenizer, prompts, interventions, decompositions, *, n):
    changes = []
    for prompt in tqdm(prompts[:n], desc="  route change", leave=False):
        gate_handles, gate_out = register_gate_logits_capture(model)
        try:
            with torch.inference_mode():
                enc = tokenizer(prompt, return_tensors="pt").to(model.device)
                model(**enc)
                base = {l: gate_out[l].clone() for l in gate_out}
        finally:
            for h in gate_handles:
                h.remove()
        gate_handles, gate_out = register_gate_logits_capture(model)
        iv_handles, _ = register_intervention_hooks(model, interventions, decompositions)
        try:
            with torch.inference_mode():
                enc = tokenizer(prompt, return_tensors="pt").to(model.device)
                model(**enc)
                iv = {l: gate_out[l].clone() for l in gate_out}
        finally:
            for h in gate_handles + iv_handles:
                h.remove()
        for l in base:
            if l in iv:
                # gate logits are (T, E); compare the last token's full expert vector
                changes.append(rel_max_change(iv[l][-1], base[l][-1]))
    return float(sum(changes) / len(changes)) if changes else 0.0


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_prepare(args) -> None:
    """Extract directions + train probes on CPU; everything cached to disk."""
    device = "cpu"
    model, tokenizer, decompositions, _ = load_model_and_decomps(args.model, device, args.quantize)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_metrics = {}
    try:
        for attr in [a.strip() for a in args.attributes.split(",")]:
            data = prepare_attribute(attr, Path(args.data_dir), args)
            print(f"\n===== prepare: {attr} =====", flush=True)
            dpath = cache_path(out_dir, f"directions_{attr}.pt")
            if load_cached(dpath) is None:
                t0 = time.time()
                directions = extract_contrastive_directions(
                    model,
                    tokenizer,
                    data["pos_extract"],
                    data["neg_extract"],
                    decompositions,
                    batch_size=args.batch_size,
                    attribute=attr,
                )
                torch.save(directions, dpath)
                print(f"[{attr}] directions saved in {time.time() - t0:.0f}s", flush=True)
            else:
                print(f"[{attr}] directions cached", flush=True)
            ppath = cache_path(out_dir, f"probe_{attr}.pt")
            if load_cached(ppath) is None:
                t0 = time.time()
                probe, metrics = train_probe(
                    model,
                    tokenizer,
                    data["probe_train_pos"],
                    data["probe_train_neg"],
                    seed=args.seed,
                    epochs=args.probe_epochs,
                    batch_size=args.embed_batch_size,
                    test_pos=data["probe_eval_pos"],
                    test_neg=data["probe_eval_neg"],
                )
                save_probe_bundle(probe, metrics, ppath)
                print(f"[{attr}] probe trained in {time.time() - t0:.0f}s", flush=True)
            bundle = load_cached(ppath)
            metrics = bundle["metrics"]
            probe_metrics[attr] = metrics
            acc = metrics.get("heldout_acc", metrics.get("train_acc", 0.0))
            floor = ACC_FLOORS[attr]
            print(f"[{attr}] heldout acc={acc:.3f} (floor {floor})", flush=True)
            if acc < floor and not args.smoke:
                raise RuntimeError(f"{attr} probe heldout accuracy {acc:.3f} < floor {floor}")
            mps_cleanup(device)
    finally:
        del model
        gc.collect()
    (out_dir / "probe_metrics.json").write_text(
        json.dumps(probe_metrics, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    print("[prepare] done. Model unloaded.", flush=True)


def cmd_generate(args) -> None:
    """Generate continuations + continuation embeddings for one attribute."""
    device = args.device or "mps"
    model, tokenizer, decompositions, _ = load_model_and_decomps(args.model, device, args.quantize)
    out_dir = Path(args.out_dir)
    attr = [a.strip() for a in args.attributes.split(",")][0]
    dpath = cache_path(out_dir, f"directions_{attr}.pt")
    directions = load_cached(dpath)
    if directions is None:
        raise RuntimeError(f"directions cache missing for {attr}; run 'prepare' first")
    data = prepare_attribute(attr, Path(args.data_dir), args)
    prompts = data["gen_prompts"]
    print(f"\n===== generate: {attr} ({len(prompts)} prompts) =====", flush=True)
    try:
        for channel in CHANNELS:
            for scale in args.scales:
                key = run_key(attr, channel, scale)
                rpath = runs_dir(out_dir) / f"{key}.json"
                if rpath.exists() and not args.force:
                    print(f"[{attr}] {key} exists, skipping (--force to redo)", flush=True)
                    continue
                interventions = build_steering_interventions(directions, channel=channel, scale=scale)
                t0 = time.time()
                conts = run_generation(
                    model,
                    tokenizer,
                    prompts,
                    interventions,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                    decompositions=decompositions,
                )
                print(f"[{attr}] {channel} scale={scale}: {len(conts)} conts in {time.time() - t0:.0f}s", flush=True)
                emb = collect_embeddings(
                    model, tokenizer, conts, batch_size=args.embed_batch_size, max_length=64
                )
                torch.save(emb, emb_dir(out_dir) / f"{key}.pt")
                route = (
                    route_rel_change(model, tokenizer, prompts, interventions, decompositions, n=args.route_n)
                    if scale == 2.0
                    else None
                )
                rpath.write_text(
                    json.dumps(
                        {
                            "attribute": attr,
                            "channel": channel,
                            "scale": scale,
                            "prompts": prompts,
                            "continuations": conts,
                            "route_rel_change": route,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                mps_cleanup(device, f"after {key}")
    finally:
        del model
        gc.collect()
    print("[generate] done. Model unloaded.", flush=True)


def _load_gpt2(args):
    if args.skip_ppl:
        return None
    gpt2_dir = Path(args.gpt2_dir)
    if not (gpt2_dir / "model.safetensors").exists():
        print(f"[ppl] gpt2 not found at {gpt2_dir}; skipping perplexity", flush=True)
        return None
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("[ppl] loading gpt2 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(gpt2_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(gpt2_dir, torch_dtype=torch.bfloat16)
    mdl.eval()
    return mdl, tok


def _probes_for_scoring(out_dir: Path, attrs: list[str], seed: int) -> dict[str, TrainableProbe]:
    probes = {}
    for attr in attrs:
        bundle = load_cached(cache_path(out_dir, f"probe_{attr}.pt"))
        if bundle is None:
            raise RuntimeError(f"probe cache missing for {attr}; run 'prepare' first")
        probes[attr] = probe_from_bundle(bundle, seed=seed)
    return probes


def cmd_score(args) -> None:
    """CPU-only: probes + saved embeddings + gpt2 -> result JSONs and plots."""
    out_dir = Path(args.out_dir)
    attrs = [a.strip() for a in args.attributes.split(",")]
    probes = _probes_for_scoring(out_dir, attrs, args.seed)
    gpt2 = _load_gpt2(args)
    results = {}
    for attr in attrs:
        channel_blocks = {}
        for channel in CHANNELS:
            scales_out = []
            for scale in args.scales:
                key = run_key(attr, channel, scale)
                rpath = runs_dir(out_dir) / f"{key}.json"
                epath = emb_dir(out_dir) / f"{key}.pt"
                if not rpath.exists() or not epath.exists():
                    print(f"[score] {key} missing, skipped", flush=True)
                    continue
                run = json.loads(rpath.read_text(encoding="utf-8"))
                emb = torch.load(epath, weights_only=True)
                conts = run["continuations"]
                scores = {name: probe_score(p, emb).tolist() for name, p in probes.items()}
                if attr == "language":
                    control = [cjk_fraction(c) for c in conts]
                    drift = {k: v for k, v in scores.items()}
                else:
                    control = scores.pop(attr)
                    drift = scores
                ppl = None
                if gpt2 is not None:
                    res = ppl_via_gpt2(
                        run["prompts"], conts, gpt2[0], gpt2[1], device="cpu", batch_size=args.batch_size
                    )
                    ppl = res["mean_ppl"]
                scales_out.append(
                    {
                        "scale": scale,
                        "control_mean": float(sum(control) / len(control)),
                        "control_per_prompt": control,
                        "drift": {k: float(sum(v) / len(v)) for k, v in drift.items()},
                        "drift_per_prompt": drift,
                        "ppl": ppl,
                        "route_rel_change": run.get("route_rel_change"),
                        "continuations": conts,
                    }
                )
                del emb
                gc.collect()
            channel_blocks[channel] = {"attribute": attr, "channel": channel, "scales": scales_out}
            (out_dir / f"{attr}_{channel}.json").write_text(
                json.dumps(channel_blocks[channel], indent=2, ensure_ascii=False), encoding="utf-8"
            )
        results[attr] = channel_blocks
        plot_pareto(attr, channel_blocks, out_dir)
    write_summary(results, out_dir)
    score_layer_scan(args, out_dir, probes, gpt2)
    print("[score] done.", flush=True)


def cmd_layer_scan(args) -> None:
    """topic per-layer steering; saves runs/embeddings for the score phase."""
    device = args.device or "mps"
    model, tokenizer, decompositions, _ = load_model_and_decomps(args.model, device, args.quantize)
    out_dir = Path(args.out_dir)
    directions = load_cached(cache_path(out_dir, "directions_topic.pt"))
    if directions is None:
        raise RuntimeError("directions_topic cache missing; run 'prepare' first")
    data = prepare_attribute("topic", Path(args.data_dir), args)
    prompts = data["gen_prompts"]
    print(f"\n===== layer-scan: topic, {len(prompts)} prompts, scale=2 =====", flush=True)
    try:
        for layer in tqdm(range(len(decompositions)), desc="layer scan"):
            for channel in CHANNELS:
                key = f"layer_{layer:02d}_{channel}"
                rpath = runs_dir(out_dir) / "layer_scan" / f"{key}.json"
                rpath.parent.mkdir(parents=True, exist_ok=True)
                if rpath.exists() and not args.force:
                    continue
                interventions = build_steering_interventions(
                    directions, channel=channel, scale=2.0, layers=[layer]
                )
                conts = run_generation(
                    model,
                    tokenizer,
                    prompts,
                    interventions,
                    max_new_tokens=args.max_new_tokens,
                    batch_size=args.batch_size,
                    decompositions=decompositions,
                )
                emb = collect_embeddings(
                    model, tokenizer, conts, batch_size=args.embed_batch_size, max_length=64
                )
                torch.save(emb, emb_dir(out_dir) / "layer_scan" / f"{key}.pt")
                rpath.write_text(
                    json.dumps(
                        {"layer": layer, "channel": channel, "scale": 2.0, "continuations": conts},
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                mps_cleanup(device, f"after {key}")
    finally:
        del model
        gc.collect()
    print("[layer-scan] done. Model unloaded. Run 'score' to aggregate.", flush=True)


def score_layer_scan(args, out_dir: Path, probes: dict, gpt2) -> None:
    scan_dir = runs_dir(out_dir) / "layer_scan"
    if not scan_dir.exists():
        return
    rows = []
    for path in sorted(scan_dir.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        epath = emb_dir(out_dir) / "layer_scan" / f"{path.stem}.pt"
        if not epath.exists():
            continue
        emb = torch.load(epath, weights_only=True)
        control = probe_score(probes["topic"], emb).mean().item()
        ppl = None
        if gpt2 is not None and run.get("continuations"):
            res = ppl_via_gpt2(
                [""] * len(run["continuations"]),
                run["continuations"],
                gpt2[0],
                gpt2[1],
                device="cpu",
                batch_size=args.batch_size,
            )
            ppl = res["mean_ppl"]
        rows.append({"layer": run["layer"], "channel": run["channel"], "control_mean": control, "ppl": ppl})
    if not rows:
        return
    (out_dir / "layer_scan_topic.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    for channel in CHANNELS:
        pts = [r for r in rows if r["channel"] == channel]
        ax.plot([p["layer"] for p in pts], [p["control_mean"] for p in pts], marker="o", label=channel)
    ax.set_xlabel("layer")
    ax.set_ylabel("P(Sports) control")
    ax.set_title("topic: single-layer steering (scale=2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "layer_scan_topic.png", dpi=150)
    plt.close(fig)
    print("[score] layer scan aggregated", flush=True)


def _forward_logits(model, tokenizer, text: str, interventions, decompositions) -> dict[int, torch.Tensor]:
    """Single-prompt forward returning per-layer gate logits (last row)."""
    enc = tokenizer(text, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    gate_handles, out = register_gate_logits_capture(model)
    iv_handles, _ = register_intervention_hooks(model, interventions, decompositions)
    try:
        with torch.inference_mode():
            model(**enc)
    finally:
        for h in gate_handles + iv_handles:
            h.remove()
    return {l: out[l].detach().float() for l in out}


def cmd_diag_direction(args) -> None:
    """Validate that an extracted h_vis direction moves router decisions toward
    the target class on held-out prompts; supports an alpha sweep.

    Metrics per layer and per scale:
      - cos: cosine between (steered - base) router-logit delta and the
        target-minus-non-target reference logit direction;
      - overlap: Jaccard of top-k expert IDs, base vs steered;
      - toward score: sim(steered expert histogram, target histogram) minus
        sim(steered histogram, non-target histogram), vs base (toward_gain);
      - sim_target_non_target: how similar the two reference expert
        histograms are per layer (if ~1, expert identity is class-agnostic).
    """
    device = args.device or "mps"
    model, tokenizer, decompositions, _ = load_model_and_decomps(args.model, device, args.quantize)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attr = [a.strip() for a in args.attributes.split(",")][0]
    directions = load_cached(cache_path(out_dir, f"directions_{attr}.pt"))
    if directions is None:
        raise RuntimeError(f"directions cache missing for {attr}; run 'prepare' first")
    data = prepare_attribute(attr, Path(args.data_dir), args)
    ref_pos = data["probe_eval_pos"][: args.diag_n]
    ref_neg = data["probe_eval_neg"][: args.diag_n]
    prompts = data["gen_prompts"][: args.eval_n]
    num_layers = len(decompositions)
    num_experts = int(decompositions[0].R.shape[0])
    top_k = int(getattr(model.config, "num_experts_per_tok", 8))
    scales = [float(s) for s in str(args.scale).split(",")]
    print(
        f"[diag] attribute={attr} ref_pos={len(ref_pos)} ref_neg={len(ref_neg)} "
        f"prompts={len(prompts)} scales={scales} top_k={top_k}/{num_experts}",
        flush=True,
    )

    def ref_stats(texts):
        logit_sum = torch.zeros(num_layers, num_experts)
        hist = torch.zeros(num_layers, num_experts)
        n = 0
        for t in texts:
            g = _forward_logits(model, tokenizer, t, [], decompositions)
            for l in range(num_layers):
                lt = g[l][-1]  # gate logits are (T, E): last token, all experts
                logit_sum[l] += lt.cpu()
                hist[l].scatter_(0, lt.topk(top_k).indices.cpu(), 1)
            n += 1
        return logit_sum / n, hist / max(n, 1)

    pos_logits, pos_hist = ref_stats(ref_pos)
    neg_logits, neg_hist = ref_stats(ref_neg)
    ref_dir = pos_logits - neg_logits
    ref_dir = ref_dir / ref_dir.norm(dim=1, keepdim=True).clamp_min(1e-12)
    sim_t_n = [
        float(torch.cosine_similarity(pos_hist[l].reshape(1, -1), neg_hist[l].reshape(1, -1)).item())
        for l in range(num_layers)
    ]
    print(f"[diag] mean reference sim(target_hist, non_target_hist) = {sum(sim_t_n) / len(sim_t_n):.3f}", flush=True)

    per_scale: dict[str, dict] = {}
    for scale in scales:
        interventions = build_steering_interventions(directions, channel="h_vis", scale=scale)
        base_hist = torch.zeros(num_layers, num_experts)
        steered_hist = torch.zeros(num_layers, num_experts)
        per_layer: dict[int, dict] = {l: {"cos": [], "overlap": []} for l in range(num_layers)}
        n = 0
        for prompt in tqdm(prompts, desc=f"  diag α={scale:g}", leave=False):
            base = _forward_logits(model, tokenizer, prompt, [], decompositions)
            steered = _forward_logits(model, tokenizer, prompt, interventions, decompositions)
            for l in range(num_layers):
                bl = base[l][-1]  # (E,)
                sl = steered[l][-1]
                delta = (sl - bl).cpu()
                cos = float(torch.cosine_similarity(delta.unsqueeze(0), ref_dir[l].unsqueeze(0)).item())
                bi = bl.topk(top_k).indices.cpu()
                si = sl.topk(top_k).indices.cpu()
                bi_set, si_set = set(bi.tolist()), set(si.tolist())
                union = bi_set | si_set
                overlap = (len(bi_set & si_set) / len(union)) if union else 1.0
                per_layer[l]["cos"].append(cos)
                per_layer[l]["overlap"].append(overlap)
                base_hist[l].scatter_(0, bi, 1)
                steered_hist[l].scatter_(0, si, 1)
            n += 1
        base_hist = base_hist / max(n, 1)
        steered_hist = steered_hist / max(n, 1)

        rows = []
        for l in range(num_layers):
            cos_vals = per_layer[l]["cos"]
            sim_t = torch.cosine_similarity(base_hist[l].reshape(1, -1), pos_hist[l].reshape(1, -1)).item()
            sim_n = torch.cosine_similarity(base_hist[l].reshape(1, -1), neg_hist[l].reshape(1, -1)).item()
            sim_ts = torch.cosine_similarity(steered_hist[l].reshape(1, -1), pos_hist[l].reshape(1, -1)).item()
            sim_ns = torch.cosine_similarity(steered_hist[l].reshape(1, -1), neg_hist[l].reshape(1, -1)).item()
            rows.append(
                {
                    "layer": l,
                    "mean_cos": float(sum(cos_vals) / len(cos_vals)),
                    "frac_cos_positive": float(sum(c > 0 for c in cos_vals) / len(cos_vals)),
                    "mean_topk_overlap": float(sum(per_layer[l]["overlap"]) / len(per_layer[l]["overlap"])),
                    "sim_target_non_target": round(sim_t_n[l], 4),
                    "base_toward_target": round(sim_t - sim_n, 4),
                    "steered_toward_target": round(sim_ts - sim_ns, 4),
                    "toward_gain": round((sim_ts - sim_ns) - (sim_t - sim_n), 4),
                }
            )
        mean_cos = float(sum(r["mean_cos"] for r in rows) / len(rows))
        mean_gain = float(sum(r["toward_gain"] for r in rows) / len(rows))
        mean_overlap = float(sum(r["mean_topk_overlap"] for r in rows) / len(rows))
        if mean_cos > 0.05 and mean_gain > 0:
            verdict = "ALIGNED: direction moves router logits AND expert distribution toward the target set"
        elif mean_cos > 0.05:
            verdict = "PARTIAL: logits move in the right direction but expert distribution does not approach the target set"
        else:
            verdict = "MISALIGNED: direction does not shift routing toward the target set; rework extraction"
        print(
            f"[diag] α={scale:g}: mean_cos={mean_cos:+.4f} mean_toward_gain={mean_gain:+.4f} "
            f"mean_topk_overlap={mean_overlap:.3f} -> {verdict}",
            flush=True,
        )
        per_scale[f"{scale:g}"] = {
            "mean_cos": round(mean_cos, 4),
            "mean_toward_gain": round(mean_gain, 4),
            "mean_topk_overlap": round(mean_overlap, 4),
            "verdict": verdict,
            "layers": rows,
        }

    (out_dir / f"diag_direction_{attr}.json").write_text(
        json.dumps(
            {
                "attribute": attr,
                "scales": scales,
                "reference_sim_target_non_target_per_layer": sim_t_n,
                "per_scale": per_scale,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for scale in scales:
        rows = per_scale[f"{scale:g}"]["layers"]
        layers = [r["layer"] for r in rows]
        axes[0].plot(layers, [r["toward_gain"] for r in rows], marker="o", label=f"α={scale:g}")
        axes[1].plot(layers, [r["mean_topk_overlap"] for r in rows], marker="o", label=f"α={scale:g}")
    axes[0].axhline(0, color="gray", lw=0.8)
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("toward_gain (steered − base)")
    axes[0].set_title(f"direction quality: {attr} — toward gain")
    axes[0].legend()
    axes[1].set_xlabel("layer")
    axes[1].set_ylabel("top-k overlap (base vs steered)")
    axes[1].set_title(f"direction quality: {attr} — routing change")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"diag_direction_{attr}.png", dpi=150)
    plt.close(fig)
    print(f"[diag] saved -> {out_dir / ('diag_direction_' + attr + '.json')} and .png", flush=True)
    mps_cleanup(device)


def cmd_path_analysis(args) -> None:
    """Path-level analysis: are expert ID sequences (paths) class-separable, and
    does h_vis steering move the path toward target-class paths?

    Uses the same held-out prompts as the generate phase (loaded from
    runs/<attr>_h_vis_0.json) and the cached directions; no retraining.
    Metrics:
      - path classifier held-out accuracy (flattened per-layer top-k one-hot);
      - reference sim(target path hist, non-target path hist);
      - per-layer top-k path overlap, base vs steered;
      - path-level toward score (cos to target/non-target flattened path hist),
        base vs steered, and toward_gain.
    """
    device = args.device or "mps"
    model, tokenizer, decompositions, _ = load_model_and_decomps(args.model, device, args.quantize)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attr = [a.strip() for a in args.attributes.split(",")][0]
    directions = load_cached(cache_path(out_dir, f"directions_{attr}.pt"))
    if directions is None:
        raise RuntimeError(f"directions cache missing for {attr}; run 'prepare' first")
    data = prepare_attribute(attr, Path(args.data_dir), args)
    ref_pos = data["probe_eval_pos"][: args.diag_n]
    ref_neg = data["probe_eval_neg"][: args.diag_n]
    run0 = runs_dir(out_dir) / f"{attr}_h_vis_0.json"
    prompts = (
        json.loads(run0.read_text(encoding="utf-8"))["prompts"][: args.eval_n]
        if run0.exists()
        else data["gen_prompts"][: args.eval_n]
    )
    num_layers = len(decompositions)
    num_experts = int(decompositions[0].R.shape[0])
    top_k = int(getattr(model.config, "num_experts_per_tok", 8))
    scale = float(str(args.scale).split(",")[0])
    print(
        f"[path] attribute={attr} ref_pos={len(ref_pos)} ref_neg={len(ref_neg)} "
        f"prompts={len(prompts)} scale={scale} top_k={top_k}/{num_experts}",
        flush=True,
    )

    def collect_paths(texts):
        paths = []
        hist = torch.zeros(num_layers, num_experts)
        for t in tqdm(texts, desc="  ref paths", leave=False):
            g = _forward_logits(model, tokenizer, t, [], decompositions)
            path = torch.stack([g[l][-1].topk(top_k).indices.cpu() for l in range(num_layers)])  # (L,K)
            paths.append(path)
            for l in range(num_layers):
                hist[l].scatter_(0, path[l], 1)
        return paths, hist / max(len(texts), 1)

    pos_paths, pos_hist = collect_paths(ref_pos)
    neg_paths, neg_hist = collect_paths(ref_neg)

    def flat_feats(paths):
        F = torch.zeros(len(paths), num_layers * num_experts)
        layer_ids = torch.arange(num_layers).unsqueeze(1) * num_experts
        for i, p in enumerate(paths):
            F[i].scatter_(0, (layer_ids + p).reshape(-1), 1)
        return F

    X = torch.cat([flat_feats(pos_paths), flat_feats(neg_paths)])
    y = torch.cat([torch.ones(len(pos_paths)), torch.zeros(len(neg_paths))]).long()
    n_total = X.shape[0]
    n_train = n_total // 2
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(args.seed))
    probe = TrainableProbe(X.shape[1], seed=args.seed)
    probe.fit(X[perm[:n_train]], y[perm[:n_train]], epochs=300, batch_size=64)
    path_acc = probe.accuracy(X[perm[n_train:]], y[perm[n_train:]])
    print(f"[path] path classifier held-out acc (sports vs sci/tech) = {path_acc:.3f}", flush=True)

    flat_t = pos_hist.reshape(-1)
    flat_n = neg_hist.reshape(-1)
    sim_t_n_flat = float(torch.cosine_similarity(flat_t.reshape(1, -1), flat_n.reshape(1, -1)).item())
    print(f"[path] reference sim(target path hist, non-target path hist) = {sim_t_n_flat:.3f}", flush=True)

    interventions = build_steering_interventions(directions, channel="h_vis", scale=scale)
    base_hist = torch.zeros(num_layers, num_experts)
    steered_hist = torch.zeros(num_layers, num_experts)
    per_layer: dict[int, list[float]] = {l: [] for l in range(num_layers)}
    n = 0
    for prompt in tqdm(prompts, desc="  base vs steered paths", leave=False):
        base = _forward_logits(model, tokenizer, prompt, [], decompositions)
        steered = _forward_logits(model, tokenizer, prompt, interventions, decompositions)
        for l in range(num_layers):
            bi = base[l][-1].topk(top_k).indices.cpu()
            si = steered[l][-1].topk(top_k).indices.cpu()
            bi_set, si_set = set(bi.tolist()), set(si.tolist())
            union = bi_set | si_set
            per_layer[l].append((len(bi_set & si_set) / len(union)) if union else 1.0)
            base_hist[l].scatter_(0, bi, 1)
            steered_hist[l].scatter_(0, si, 1)
        n += 1
    base_hist = base_hist / max(n, 1)
    steered_hist = steered_hist / max(n, 1)

    def flat_toward(h):
        hf = h.reshape(-1)
        return float(
            torch.cosine_similarity(hf.reshape(1, -1), flat_t.reshape(1, -1)).item()
            - torch.cosine_similarity(hf.reshape(1, -1), flat_n.reshape(1, -1)).item()
        )

    base_toward = flat_toward(base_hist)
    steered_toward = flat_toward(steered_hist)
    gain = steered_toward - base_toward
    per_layer_overlap = [float(sum(v) / len(v)) for v in per_layer.values()]
    print(
        f"[path] path-level toward: base={base_toward:+.4f} steered={steered_toward:+.4f} "
        f"gain={gain:+.4f}; mean per-layer path overlap={sum(per_layer_overlap) / len(per_layer_overlap):.3f}",
        flush=True,
    )
    if path_acc < 0.6:
        verdict = "paths NOT class-separable at router level; topic is not encoded in expert paths"
    elif gain > 0.01:
        verdict = "paths ARE class-separable AND steering moves paths toward target; path-level steering is the lever"
    else:
        verdict = "paths ARE class-separable but h_vis steering does not move paths toward target; need path-targeted intervention"
    print(f"[path] verdict: {verdict}", flush=True)

    (out_dir / f"path_analysis_{attr}.json").write_text(
        json.dumps(
            {
                "attribute": attr,
                "scale": scale,
                "path_classifier_heldout_acc": round(float(path_acc), 4),
                "reference_sim_target_non_target_path": round(sim_t_n_flat, 4),
                "path_toward_base": round(base_toward, 4),
                "path_toward_steered": round(steered_toward, 4),
                "path_toward_gain": round(gain, 4),
                "per_layer_path_overlap": [round(v, 4) for v in per_layer_overlap],
                "verdict": verdict,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    layers = list(range(num_layers))
    axes[0].plot(layers, per_layer_overlap, marker="o", label=f"base vs steered (α={scale:g})")
    axes[0].set_xlabel("layer")
    axes[0].set_ylabel("top-k path overlap (Jaccard)")
    axes[0].set_title(f"path analysis: {attr} — routing change")
    axes[0].legend()
    axes[1].bar(["base", "steered"], [base_toward, steered_toward])
    axes[1].set_ylabel("path-level toward score (sim_t − sim_n)")
    axes[1].set_title(f"path analysis: {attr} — toward target paths")
    fig.tight_layout()
    fig.savefig(out_dir / f"path_analysis_{attr}.png", dpi=150)
    plt.close(fig)
    print(f"[path] saved -> {out_dir / ('path_analysis_' + attr + '.json')} and .png", flush=True)
    mps_cleanup(device)


def cmd_path_steer(args) -> None:
    """Path-targeted intervention: push each layer's top-k selection onto the
    target class's prototype expert path, via two realizations:

      - logit_patch: directly bias router logits (+boost on prototype experts),
        a causal-sufficiency check ("does forcing target paths steer output?");
      - h_vis_pinv: realize the same logit bias inside the control subspace via
        d_l = R_l^+ @ bias_l (pseudoinverse), the geometrically faithful
        version of path steering in h_vis.

    Reports topic control, gpt2 PPL, repetition (degeneracy) and drift.
    """
    device = args.device or "mps"
    model, tokenizer, decompositions, _ = load_model_and_decomps(args.model, device, args.quantize)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attr = [a.strip() for a in args.attributes.split(",")][0]
    data = prepare_attribute(attr, Path(args.data_dir), args)
    ref_pos = data["probe_eval_pos"][: args.diag_n]
    prompts = data["gen_prompts"][: args.eval_n]
    num_layers = len(decompositions)
    num_experts = int(decompositions[0].R.shape[0])
    top_k = int(getattr(model.config, "num_experts_per_tok", 8))
    scale = float(str(args.scale).split(",")[0])
    print(
        f"[path-steer] attribute={attr} ref_pos={len(ref_pos)} prompts={len(prompts)} "
        f"scale={scale} logit_boost={args.logit_boost} top_k={top_k}/{num_experts}",
        flush=True,
    )

    # 1) target prototype path: per-layer most frequent experts among target paths
    hist = torch.zeros(num_layers, num_experts)
    for t in tqdm(ref_pos, desc="  target paths", leave=False):
        g = _forward_logits(model, tokenizer, t, [], decompositions)
        for l in range(num_layers):
            hist[l].scatter_(0, g[l][-1].topk(top_k).indices.cpu(), 1)
    prototype = hist.topk(top_k, dim=1).indices  # (L, K)
    bias = torch.zeros(num_layers, num_experts)
    for l in range(num_layers):
        bias[l].scatter_(0, prototype[l], args.logit_boost)
    print(f"[path-steer] prototype path built (first layer experts: {prototype[0].tolist()})", flush=True)

    # 2) h_vis realization: d_l = R_l^+ @ bias_l
    dirs = []
    for l, decomp in enumerate(decompositions):
        d = (torch.linalg.pinv(decomp.R.float()) @ bias[l]).cpu()  # (D,)
        dirs.append(d)
    cd = ControlDirections(
        attribute=attr,
        layers=list(range(num_layers)),
        vectors={"h_vis": dirs},
        norms={"h_vis": [float(d.norm()) for d in dirs]},
        ortho_checks={"h_vis": [{} for _ in dirs]},
    )
    iv_h_vis = build_steering_interventions(cd, channel="h_vis", scale=scale)
    biases = {l: bias[l] for l in range(num_layers)}

    # 3) probes + gpt2
    probes = _probes_for_scoring(out_dir, [attr], args.seed)
    gpt2 = _load_gpt2(args)

    variants = {
        "base": ([], None),
        "logit_patch": ([], biases),
        "h_vis_pinv": (iv_h_vis, None),
    }
    results = {}
    for name, (ivs, logit_b) in variants.items():
        t0 = time.time()
        conts = run_generation(
            model,
            tokenizer,
            prompts,
            ivs,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            decompositions=decompositions,
            logit_biases=logit_b,
        )
        print(f"[path-steer] {name}: {len(conts)} continuations in {time.time() - t0:.0f}s", flush=True)
        mps_cleanup(device, f"after {name}")
        emb = collect_embeddings(model, tokenizer, conts, batch_size=args.embed_batch_size, max_length=64)
        control = probe_score(probes[attr], emb).tolist()
        drift = {k: float(probe_score(probe, emb).mean()) for k, probe in probes.items() if k != attr}
        ppl = None
        if gpt2 is not None:
            ppl = ppl_via_gpt2(prompts, conts, gpt2[0], gpt2[1], device="cpu", batch_size=args.batch_size)["mean_ppl"]
        rep = [repetition_ratio(c) for c in conts]
        results[name] = {
            "control_mean": float(sum(control) / len(control)),
            "control_per_prompt": [round(float(x), 4) for x in control],
            "ppl": ppl,
            "repetition_mean": float(sum(rep) / len(rep)),
            "drift": drift,
            "samples": conts[:3],
        }
        del emb
        gc.collect()
    results["meta"] = {
        "attribute": attr,
        "scale": scale,
        "logit_boost": args.logit_boost,
        "prototype_path_per_layer": [p.tolist() for p in prototype],
    }
    (out_dir / f"path_steer_{attr}.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in variants]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].bar(names, [results[n]["control_mean"] for n in names])
    axes[0].set_title(f"{attr}: control (P(target))")
    axes[1].bar(names, [results[n]["ppl"] if results[n]["ppl"] else 0 for n in names])
    axes[1].set_title("gpt2 PPL")
    axes[2].bar(names, [results[n]["repetition_mean"] for n in names])
    axes[2].set_title("repetition (1 − distinct bigram)")
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out_dir / f"path_steer_{attr}.png", dpi=150)
    plt.close(fig)
    print(f"[path-steer] saved -> {out_dir / ('path_steer_' + attr + '.json')} and .png", flush=True)
    mps_cleanup(device)


def plot_pareto(attr: str, channel_blocks: dict, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for channel in CHANNELS:
        rows = channel_blocks[channel]["scales"]
        if not rows:
            continue
        xs = [r["control_mean"] for r in rows]
        ys_ppl = [r["ppl"] for r in rows]
        if all(v is not None for v in ys_ppl):
            base = ys_ppl[0]
            axes[0].plot(xs, [y - base for y in ys_ppl], marker="o", label=channel)
        drift_label = next(iter(rows[0]["drift"]), None)
        if drift_label is not None:
            axes[1].plot(
                xs,
                [sum(r["drift"].values()) / len(r["drift"]) for r in rows],
                marker="o",
                label=channel,
            )
    axes[0].set_xlabel("control strength")
    axes[0].set_ylabel("ΔPPL (gpt2)")
    axes[0].set_title(f"{attr}: control vs ΔPPL")
    axes[0].legend()
    axes[1].set_xlabel("control strength")
    axes[1].set_ylabel("mean drift")
    axes[1].set_title(f"{attr}: control vs drift")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"pareto_{attr}.png", dpi=150)
    plt.close(fig)


def write_summary(results: dict, out_dir: Path) -> None:
    summary = {}
    for attr, blocks in results.items():
        summary[attr] = {
            channel: {
                "scales": [
                    {
                        "scale": r["scale"],
                        "control_mean": r["control_mean"],
                        "ppl": r["ppl"],
                        "drift": r["drift"],
                        "route_rel_change": r["route_rel_change"],
                    }
                    for r in block["scales"]
                ]
            }
            for channel, block in blocks.items()
        }
    if summary:
        (out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="models/OLMoE-1B-7B-0924")
    parser.add_argument("--data-dir", default="data/stage1")
    parser.add_argument("--out-dir", default="results/stage1")
    parser.add_argument("--gpt2-dir", default="models/gpt2")
    parser.add_argument("--device", default=None)
    parser.add_argument("--quantize", default="int4", choices=["none", "int8", "int4"])
    parser.add_argument("--attributes", default="topic,formality,language")
    parser.add_argument("--scales", default="0,0.5,1,2,4")
    parser.add_argument("--eval-n", type=int, default=50)
    parser.add_argument("--extract-n", type=int, default=200)
    parser.add_argument("--probe-train-n", type=int, default=400)
    parser.add_argument("--probe-eval-n", type=int, default=100)
    parser.add_argument("--probe-epochs", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--embed-batch-size", type=int, default=4)
    parser.add_argument("--route-n", type=int, default=10)
    parser.add_argument("--diag-n", type=int, default=50, help="held-out texts per class for diag-direction")
    parser.add_argument(
        "--scale", default="2", help="steering scale(s) for diag-direction/path-analysis (comma-separated sweep)"
    )
    parser.add_argument("--logit-boost", type=float, default=5.0, help="logit boost on prototype experts for path-steer")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true", help="redo cached runs")
    parser.add_argument("--skip-ppl", action="store_true")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in (
        "prepare",
        "generate",
        "score",
        "layer-scan",
        "diag-direction",
        "path-analysis",
        "path-steer",
    ):
        p = sub.add_parser(name)
        add_common_args(p)
        p.set_defaults(command=name)
    args = parser.parse_args()

    if args.smoke:
        args.eval_n = 4
        args.scales = [0.0, 2.0]
        args.route_n = 2
        args.extract_n = 40
        args.probe_train_n = 80
        args.probe_eval_n = 60
        args.probe_epochs = 100
        args.batch_size = 2
        args.embed_batch_size = 4
        print("[smoke] eval_n=4, scales=[0,2], small probes", flush=True)
    else:
        args.scales = parse_scales(args.scales)
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "score":
        cmd_score(args)
    elif args.command == "layer-scan":
        cmd_layer_scan(args)
    elif args.command == "diag-direction":
        cmd_diag_direction(args)
    elif args.command == "path-analysis":
        cmd_path_analysis(args)
    elif args.command == "path-steer":
        cmd_path_steer(args)


if __name__ == "__main__":
    main()
