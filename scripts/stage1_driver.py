#!/usr/bin/env python
"""Run the Stage 1 pipeline as separate processes so memory is fully released
between phases (the machine has ~19 GB unified RAM; MPS + int4 OLMoE is tight).

Phases:
  prepare   (CPU)   directions + probes          -> results/stage1/cache/
  generate  (MPS)   one process per attribute    -> runs/ + embeddings/
  score     (CPU)   probes + gpt2 only, no OLMoE -> <attr>_<channel>.json, plots
  layer-scan (MPS)  topic per-layer scan (optional) -> runs/layer_scan/
                    then re-run `score` to aggregate the scan.

Usage:
    /opt/anaconda3/envs/moe-steering/bin/python -u scripts/stage1_driver.py
    /opt/anaconda3/envs/moe-steering/bin/python -u scripts/stage1_driver.py --smoke
    /opt/anaconda3/envs/moe-steering/bin/python -u scripts/stage1_driver.py --layer-scan
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = "/opt/anaconda3/envs/moe-steering/bin/python"
SCRIPT = ROOT / "scripts/stage1_steer.py"


def run_step(label: str, args: list[str], env: dict) -> None:
    print(f"\n########## {label} ##########", flush=True)
    cmd = [PY, "-u", str(SCRIPT), *args]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--layer-scan", action="store_true")
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--attributes", default="topic,formality,language")
    parser.add_argument("--out-dir", default="results/stage1")
    args = parser.parse_args()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    attrs = [a.strip() for a in args.attributes.split(",")]
    base = [
        "--out-dir",
        args.out_dir,
    ]
    if args.smoke:
        base.append("--smoke")
    if args.skip_ppl:
        base.append("--skip-ppl")

    run_step("prepare (CPU): directions + probes", ["prepare", "--device", "cpu", *base], env)
    for attr in attrs:
        run_step(
            f"generate (MPS): {attr}",
            ["generate", "--device", "mps", "--attributes", attr, *base],
            env,
        )
    run_step("score (CPU, no OLMoE): metrics + plots", ["score", "--attributes", ",".join(attrs), *base], env)
    if args.layer_scan:
        run_step("layer-scan (MPS): topic", ["layer-scan", "--device", "mps", "--attributes", "topic", *base], env)
        run_step(
            "score (CPU): layer scan aggregate",
            ["score", "--attributes", ",".join(attrs), *base],
            env,
        )
    print("\nAll Stage 1 phases completed.", flush=True)


if __name__ == "__main__":
    main()
