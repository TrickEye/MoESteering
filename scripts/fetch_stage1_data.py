#!/usr/bin/env python
"""Print (and optionally run) Stage 1 download commands for the hf-mirror.

Mirror notes (verified 2026-08-12):
  - `huggingface_hub` refuses dataset files because the mirror redirects
    resolve URLs to a cross-host CDN; `curl -L` follows the redirect and works.
  - Model repos (gpt2) are served through the mirror's own resolve-cache, so
    `hf download` works there.

Downloads:
  - SetFit/ag_news                         (topic: Sports vs Sci/Tech, JSONL)
  - osyvokon/pavlick-formality-scores      (formality scores, CSV, CC-BY-3.0)
  - facebook/xnli validation               (language: en/zh premises, parquet,
                                            non-commercial research license)
  - gpt2                                   (external PPL reference model)

Usage:
    python scripts/fetch_stage1_data.py                  # print commands only
    python scripts/fetch_stage1_data.py --run            # actually run downloads
    python scripts/fetch_stage1_data.py --verify         # verify local files
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

HF_MIRROR = "https://hf-mirror.com"

FILES = [
    ("ag_news/train.jsonl", f"{HF_MIRROR}/datasets/SetFit/ag_news/resolve/main/train.jsonl"),
    ("ag_news/test.jsonl", f"{HF_MIRROR}/datasets/SetFit/ag_news/resolve/main/test.jsonl"),
    ("pavlick/train.csv", f"{HF_MIRROR}/datasets/osyvokon/pavlick-formality-scores/resolve/main/train.csv"),
    ("pavlick/test.csv", f"{HF_MIRROR}/datasets/osyvokon/pavlick-formality-scores/resolve/main/test.csv"),
    (
        "xnli/validation.parquet",
        f"{HF_MIRROR}/datasets/facebook/xnli/resolve/main/all_languages/validation-00000-of-00001.parquet",
    ),
]

GPT2_FILES = [
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "model.safetensors",
]


def curl_download(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-sL", "--fail", "--retry", "3", "-o", str(out), url]
    print(f"  download {out.name} ...")
    subprocess.run(cmd, check=True)
    print(f"    -> {out} ({out.stat().st_size / 1e6:.1f} MB)" if out.exists() else f"    FAILED: {out}")


def print_commands(data_dir: Path, model_dir: Path) -> None:
    print("Copy-paste the following commands to download Stage 1 data and gpt2:")
    print(f"mkdir -p {data_dir} models/gpt2")
    for rel, url in FILES:
        out = data_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f'curl -sL --fail --retry 3 -o "{out}" "{url}"')
    base = f"{HF_MIRROR}/gpt2/resolve/main"
    for name in GPT2_FILES:
        print(f'curl -sL --fail --retry 3 -o "models/gpt2/{name}" "{base}/{name}"')
    print()
    print("Note: `hf download` fails for these repos because the mirror redirects")
    print("resolve URLs to a cross-host CDN; curl -L follows the redirect.")


def verify(data_dir: Path) -> None:
    print("\nVerification:")
    ag_train = data_dir / "ag_news/train.jsonl"
    ag_test = data_dir / "ag_news/test.jsonl"
    n_ag_train = sum(1 for _ in open(ag_train, encoding="utf-8"))
    n_ag_test = sum(1 for _ in open(ag_test, encoding="utf-8"))
    print(f"  ag_news train lines: {n_ag_train} (expect 120000)")
    print(f"  ag_news test  lines: {n_ag_test} (expect 7600)")

    pav_train = data_dir / "pavlick/train.csv"
    pav_test = data_dir / "pavlick/test.csv"
    counts: dict[str, dict[str, int]] = {}
    for split, path in [("train", pav_train), ("test", pav_test)]:
        by_domain = {}
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dom = row["domain"]
                score = float(row["avg_score"])
                if dom not in by_domain:
                    by_domain[dom] = {"n": 0, "formal": 0, "informal": 0}
                by_domain[dom]["n"] += 1
                if score >= 1.0:
                    by_domain[dom]["formal"] += 1
                if score <= -1.0:
                    by_domain[dom]["informal"] += 1
        counts[split] = by_domain
        n = sum(d["n"] for d in by_domain.values())
        print(f"  pavlick {split} rows: {n} (expect 9275 / 2001)")
    for split in ("train", "test"):
        for dom in ("news", "answers"):
            c = counts[split][dom]
            print(f"  pavlick {split} {dom:>8}: n={c['n']:>5} formal(>=+1)={c['formal']:>4} informal(<=-1)={c['informal']:>4}")

    x = data_dir / "xnli/validation.parquet"
    table = pq.read_table(x)
    names = table.schema.names
    print(f"  xnli validation rows: {table.num_rows} (expect 2490); columns: {names}")
    if "language" in names:
        import pyarrow.compute as pc

        langs = table.column("language").to_pylist()
        from collections import Counter

        print(f"  xnli language counts: {dict(Counter(langs))}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/stage1")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--run", action="store_true", help="actually run the downloads")
    parser.add_argument("--verify", action="store_true", help="verify local files only")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    if args.verify:
        verify(data_dir)
        return
    if not args.run:
        print_commands(data_dir, model_dir)
        return
    print(f"Downloading Stage 1 data into {data_dir} ...")
    for rel, url in FILES:
        curl_download(url, data_dir / rel)
    print("\nPlease download gpt2 yourself (see --run-less instructions):")
    print_commands(data_dir, model_dir)
    verify(data_dir)
    print("\nDone.")


if __name__ == "__main__":
    main()
