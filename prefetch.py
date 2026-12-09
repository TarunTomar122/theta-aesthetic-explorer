"""Download everything a GPU job needs, on a networked host (laptop or the mlp login node).

Afterwards jobs run with HF_HUB_OFFLINE=1: generator, judge, Theta (+ its bundled LAPE store),
p5.min.js and (optionally) Qwen3-Embedding-8B for LAPE keys missing from Theta's store.

    HF_HOME=~/theta-p5/hf uv run python prefetch.py --theta theta-200M,theta-1B
"""

from __future__ import annotations

import argparse
import os

from huggingface_hub import snapshot_download

from renderer import ensure_p5
from theta_codec import THETA_MODELS

WEIGHTS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py", "tokenizer*", "merges.txt", "vocab.json"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--judge", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--theta", default="theta-200M", help="comma list of theta-200M,theta-1B,theta-3B")
    ap.add_argument("--with-embedder", action="store_true", help="also fetch Qwen/Qwen3-Embedding-8B (~16 GB)")
    ap.add_argument("--extra", default="", help="comma list of extra repos (e.g. LiquidAI/LFM2-1.2B)")
    a = ap.parse_args()
    os.environ["P5_ALLOW_DOWNLOAD"] = "1"
    print("p5.js:", ensure_p5(), flush=True)
    repos = [a.generator, a.judge] + [THETA_MODELS.get(t.strip(), t.strip()) for t in a.theta.split(",") if t.strip()]
    repos += [r.strip() for r in a.extra.split(",") if r.strip()]
    if a.with_embedder:
        from theta.lape import LAPE_CONFIG

        print("embedder:", snapshot_download("Qwen/Qwen3-Embedding-8B", allow_patterns=WEIGHTS), flush=True)
        snapshot_download("Qwen/Qwen3-Embedding-8B", revision=LAPE_CONFIG["tokenizer_revision"], allow_patterns=["tokenizer*", "*.json", "*.txt"])
    for repo in repos:
        print(repo, "->", snapshot_download(repo, allow_patterns=WEIGHTS + ["model/*", "preprocessing/*"]), flush=True)
    print("HF_HOME =", os.environ.get("HF_HOME", "~/.cache/huggingface"))


if __name__ == "__main__":
    main()
