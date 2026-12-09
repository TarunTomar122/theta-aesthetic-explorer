"""Qwen3-Embedding-8B vectors for LAPE keys missing from Theta's store and for description text.

Theta's LAPE config (theta.lape.LAPE_CONFIG) pins the producer: ``Qwen/Qwen3-Embedding-8B``
(4096-d, Theta keeps/normalises the first 512), prompt ``LAYER_PROMPT + "name: <key>, shape: <shape>"``,
raw (unnormalised) last-token-pooled embeddings, exactly what the quickstart obtains from
``InferenceClient.feature_extraction(..., normalize=False)``.

Backends:
* ``local``: transformers AutoModel in bf16 on the GPU, last-token pooling with left padding (~16 GB, loaded
  once, freed right after).
* ``hf``: Hugging Face Inference API (needs HF_TOKEN and network).
Results are cached on disk (one .pt per text hash), so the cluster job can run offline once primed.
"""

from __future__ import annotations

import gc
import hashlib
import os
from pathlib import Path

import torch

EMBED_MODEL = "Qwen/Qwen3-Embedding-8B"


def _key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:24]


class LapeEmbedder:
    def __init__(self, backend: str, cache_dir: str | Path, device: str = "cuda") -> None:
        if backend not in ("local", "hf"):
            raise ValueError(backend)
        self.backend = backend
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.device = device

    def embed(self, texts: list[str], batch_size: int = 16) -> list[torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        todo = []
        for t in texts:
            p = self.cache / f"{_key(t)}.pt"
            if p.exists():
                out[t] = torch.load(p)
            else:
                todo.append(t)
        if todo:
            fresh = self._embed_local(todo, batch_size) if self.backend == "local" else self._embed_hf(todo)
            for t, v in zip(todo, fresh, strict=True):
                torch.save(v, self.cache / f"{_key(t)}.pt")
                out[t] = v
        return [out[t] for t in texts]

    def _embed_hf(self, texts: list[str]) -> list[torch.Tensor]:
        from huggingface_hub import InferenceClient

        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN is required for --lape-backend hf")
        client = InferenceClient(model=EMBED_MODEL, provider="hf-inference", api_key=token)
        vecs = []
        for i in range(0, len(texts), 32):
            res = client.feature_extraction(texts[i : i + 32], normalize=False)
            vecs.extend(torch.from_numpy(r).float() for r in res)
        return vecs

    @torch.inference_mode()
    def _embed_local(self, texts: list[str], batch_size: int) -> list[torch.Tensor]:
        from transformers import AutoModel, AutoTokenizer

        from theta.lape import LAPE_CONFIG

        rev = LAPE_CONFIG.get("tokenizer_revision")
        offline = os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true")
        tok = AutoTokenizer.from_pretrained(EMBED_MODEL, revision=rev, padding_side="left", local_files_only=offline)
        model = AutoModel.from_pretrained(EMBED_MODEL, revision=rev, dtype=torch.bfloat16, local_files_only=offline)
        model.to(self.device).eval()
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=8192, return_tensors="pt").to(self.device)
            hidden = model(**batch).last_hidden_state
            vecs.extend(hidden[:, -1].float().cpu().unbind(0))  # left padding -> last token
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return vecs
