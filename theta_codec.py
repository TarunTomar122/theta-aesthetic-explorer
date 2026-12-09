"""Theta weight-space codec for a LoRA adapter (weightspacelabs/theta, ``pip install wsl-theta``).

Wiring to the real Theta API (src/theta in github.com/weightspacelabs/theta):

* ``WeightSpacePipeline.from_pretrained("weightspacelabs/theta-{200M,1B,3B}")`` loads the
  model plus the bundled LAPE store (``preprocessing/lape_index.json`` + ``lape.safetensors``,
  identical across the three checkpoints, ~1.59M "name: <key>, shape: <shape>" strings).
* ``pipeline.prepare_state(state_dict, lape, description)`` tokenizes the adapter's state dict
  with ``ThetaTokenizer`` (256-value tokens; a row of width w>2 becomes ceil(w/256) tokens,
  width<=2 tensors are packed), cuts it into padded 2048-token ``Window``s and attaches the
  per-token ``lape`` (resolved from the store by exact key+shape, or supplied) and the
  ``description`` signal (zeros -> Theta's learned null description).
* ``pipeline.model.encode(tokens, positions, signals=...)`` -> per-window latents (2048, 128)
  (posterior mean of the VAE). ``pipeline.model.decode(latents, positions, signals=...)``
  -> (n_windows, 2048, 256) weight tokens.

PEFT adapters are first-class citizens of Theta's training set: the LAPE store contains
``base_model.model.model.layers.{i}.self_attn.{q,k,v,o}_proj.lora_{A,B}.weight`` (and MLP)
strings for Qwen2.5-3B shapes at r in {8, 16, 32} for all 36 layers, so no external
embedding call is needed for the default generator.

Residual decoding (Theta latent-optimization recipe, notebooks/train.ipynb):
    w(z) = w_0 + dec(z) - dec(z_0)
``dec(z_0)`` is cached once; decoding a population is one batched decoder pass whose
outputs are gathered straight into flat LoRA vectors with a precomputed index (built by
tokenizing an index-valued state dict through the very same ThetaTokenizer, so it is
exact by construction and verified against ``windowing.to_state_dict`` in the tests).
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
from collections import OrderedDict
from pathlib import Path

import torch
from theta import ThetaConfig, ThetaModel, WeightSpacePipeline
from theta.lape import LAYER_PROMPT, layer_string
from theta.pipeline_weight_space import PIPELINE_CONFIG
from theta.windowing import make_windows

THETA_MODELS = {
    "theta-200M": "weightspacelabs/theta-200M",
    "theta-1B": "weightspacelabs/theta-1B",
    "theta-3B": "weightspacelabs/theta-3B",
}

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0").lower() in ("1", "true", "yes")


def load_theta_pipeline(name: str, device: str | torch.device, dtype: str = "bf16") -> WeightSpacePipeline:
    repo = THETA_MODELS.get(name, name)
    pipe = WeightSpacePipeline.from_pretrained(repo, local_files_only=_offline())
    pipe.model.to(device=torch.device(device), dtype=DTYPES[dtype]).eval().requires_grad_(False)
    return pipe


def random_theta_pipeline(d_model: int = 128, num_layers: int = 2, seed: int = 0) -> WeightSpacePipeline:
    """A real (randomly initialised) Theta pipeline, used for CPU dry runs and tests."""
    torch.manual_seed(seed)
    model = ThetaModel(ThetaConfig(d_model=d_model, num_layers=num_layers)).eval().requires_grad_(False)
    return WeightSpacePipeline(model=model, **PIPELINE_CONFIG, use_amp=False)


def random_lape(state_dict: dict[str, torch.Tensor], dim: int = 512) -> dict[str, torch.Tensor]:
    """Deterministic pseudo-LAPE vectors keyed by the exact LAPE layer string (dry runs only)."""
    out = {}
    for key, value in state_dict.items():
        text = layer_string(key, tuple(value.shape))
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
        out[key] = torch.randn(dim, generator=torch.Generator().manual_seed(seed))
    return out


def missing_lape_keys(pipe: WeightSpacePipeline, state_dict: dict[str, torch.Tensor]) -> list[str]:
    strings = {k: layer_string(k, tuple(v.shape)) for k, v in state_dict.items() if v.is_floating_point() and v.numel()}
    store = pipe.lape_resolver.store
    found = store.lookup(sorted(set(strings.values()))) if store is not None else {}
    return [k for k, s in strings.items() if s not in found]


def lape_prompts(state_dict: dict[str, torch.Tensor], keys: list[str]) -> list[str]:
    return [LAYER_PROMPT + layer_string(k, tuple(state_dict[k].shape)) for k in keys]


class ThetaLoRACodec:
    """Encode a flat LoRA vector into Theta latents and residual-decode populations of latents."""

    def __init__(
        self,
        pipeline: WeightSpacePipeline,
        ref_state_dict: "OrderedDict[str, torch.Tensor]",
        device: str | torch.device,
        lape: dict[str, torch.Tensor] | None = None,
        description: torch.Tensor | None = None,
        decode_batch: int = 32,
        encode_batch: int = 32,
        model_name: str = "theta",
    ) -> None:
        self.pipeline = pipeline
        self.device = torch.device(device)
        self.decode_batch = decode_batch
        self.model_name = model_name
        self.ref_sd = OrderedDict((k, v.detach().float().cpu()) for k, v in ref_state_dict.items())
        self.keys = list(self.ref_sd)
        self.shapes = [tuple(v.shape) for v in self.ref_sd.values()]
        self.numels = [v.numel() for v in self.ref_sd.values()]
        self.n_params = sum(self.numels)

        windows = pipeline.prepare_state(self.ref_sd, lape, description)
        self.n_windows = len(windows)
        self.window_size = windows[0].tokens.shape[0]
        self.positions = torch.stack([w.pos for w in windows]).to(self.device)
        self.signals = {n: torch.stack([w.signals[n] for w in windows]).to(self.device) for n in windows[0].signals}
        mask = torch.stack([w.mask for w in windows])
        self.valid = mask.any(-1).to(self.device)  # (W, T)
        self.n_tokens = int(self.valid.sum())
        self.gather_idx = self._build_gather_index(mask).to(self.device)

        with torch.inference_mode(), self._amp():
            latents = pipeline.model.encode(
                [w.tokens for w in windows],
                [w.pos for w in windows],
                signals=[w.signals for w in windows],
                batch_size=encode_batch,
            )
        self.z0_full = torch.stack(latents).float().to(self.device)  # (W, T, C)
        self.latent_dim = self.z0_full.shape[-1]
        self.x0 = self.z0_full[self.valid].reshape(-1).clone()  # (D,) valid-token latents
        self.dim = self.x0.numel()
        self.w0 = torch.cat([v.reshape(-1) for v in self.ref_sd.values()]).to(self.device)
        self.dec0 = self.decode_x(self.x0[None])[0]
        self.anchor_mode = "none"
        # The bundled LAPE matrix (~1.6 GB fp16) is only needed while resolving; free it.
        store = pipeline.lape_resolver.store
        if store is not None:
            store.__dict__.pop("embeddings", None)

    # ------------------------------------------------------------ internals
    def _amp(self):
        cfg = self.pipeline.config
        if not cfg["use_amp"]:
            return contextlib.nullcontext()
        return torch.autocast(self.device.type, dtype=getattr(torch, cfg["amp_dtype"]))

    def _build_gather_index(self, mask: torch.Tensor) -> torch.Tensor:
        """gather_idx[g] = position of flat LoRA coordinate g in the flattened (W, T, 256) token grid."""
        split = 4096  # hi/lo halves stay exactly representable in the tokenizer's float32
        g = torch.arange(self.n_params, dtype=torch.long)
        sd_hi, sd_lo, off = OrderedDict(), OrderedDict(), 0
        for k, shape, n in zip(self.keys, self.shapes, self.numels, strict=True):
            seg = g[off : off + n]
            sd_hi[k] = (seg // split).float().reshape(shape)
            sd_lo[k] = (seg % split).float().reshape(shape)
            off += n
        tok = self.pipeline.tokenizer
        ws = self.window_size
        hi = torch.stack([w.tokens for w in make_windows(sd_hi, tok, ws)]).reshape(-1)
        lo = torch.stack([w.tokens for w in make_windows(sd_lo, tok, ws)]).reshape(-1)
        flat_mask = mask.reshape(-1)
        pos = flat_mask.nonzero().squeeze(1)
        gidx = hi[pos].long() * split + lo[pos].long()
        if gidx.numel() != self.n_params or not torch.equal(torch.sort(gidx).values, g):
            raise RuntimeError("Theta token layout does not cover the LoRA vector exactly once")
        out = torch.empty(self.n_params, dtype=torch.long)
        out[gidx] = pos
        return out

    # --------------------------------------------------------------- decode
    def to_full(self, X: torch.Tensor) -> torch.Tensor:
        """(K, D) valid-token latents -> (K, W, T, C) full window latents (padding = z0)."""
        K = X.shape[0]
        Z = self.z0_full.unsqueeze(0).repeat(K, 1, 1, 1)
        Z[:, self.valid] = X.reshape(K, -1, self.latent_dim).to(Z.dtype)
        return Z

    @torch.inference_mode()
    def decode_full(self, Z: torch.Tensor) -> torch.Tensor:
        """(K, W, T, C) latents -> (K, n_params) raw decoded LoRA vectors dec(z) (float32)."""
        K, W = Z.shape[:2]
        flatZ = Z.reshape(K * W, *Z.shape[2:])
        out = torch.empty(K, self.n_params, device=self.device)
        per = max(1, self.decode_batch // W)
        for s in range(0, K, per):
            k = min(per, K - s)
            with self._amp():
                dec = self.pipeline.model.decode(
                    flatZ[s * W : (s + k) * W],
                    self.positions.repeat(k, 1, 1),
                    signals={n: v.repeat(k, 1, 1) for n, v in self.signals.items()},
                    batch_size=self.decode_batch,
                )
            dec = dec.to(self.device).float().reshape(k, -1)
            out[s : s + k] = dec.index_select(1, self.gather_idx)
        return out

    def decode_x(self, X: torch.Tensor) -> torch.Tensor:
        return self.decode_full(self.to_full(X))

    def weights(self, X: torch.Tensor) -> torch.Tensor:
        """Residual decoding w_i = w_0 + dec(z_i) - dec(z_0) for a batch (K, D) -> (K, n_params)."""
        return self.w0 + self.decode_x(X) - self.dec0

    # ----------------------------------------------------------- constraints
    @property
    def prior_radius(self) -> float:
        return math.sqrt(self.latent_dim)  # E||z|| for z ~ N(0, I_128) ~ sqrt(128)

    def project(self, X: torch.Tensor, mode: str = "none", clip_mult: float = 1.5) -> torch.Tensor:
        if mode == "none":
            return X
        T = X.reshape(X.shape[0], -1, self.latent_dim)
        n = T.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        if mode == "clip":
            T = T * (clip_mult * self.prior_radius / n).clamp(max=1.0)
        elif mode == "shell":
            T = T * (self.prior_radius / n)
        else:
            raise ValueError(f"unknown latent constraint {mode!r}")
        return T.reshape(X.shape)

    def set_anchor(self, mode: str, clip_mult: float = 1.5) -> None:
        """Re-anchor on the constraint set (train.ipynb 'shell' recipe: base = w0 - dec(shell(z0))).

        x0 <- P(x0), dec0 <- dec(P(x0)), so the projected centre still decodes to exactly w0.
        A no-op when P(x0) == x0 (e.g. 'clip' with every token already inside the ball).
        """
        self.anchor_mode = mode
        if mode == "none":
            return
        projected = self.project(self.x0[None], mode, clip_mult)[0]
        if not torch.equal(projected, self.x0):
            self.x0 = projected
            self.dec0 = self.decode_x(self.x0[None])[0]

    # ----------------------------------------------------------- diagnostics
    def token_norm_stats(self, X: torch.Tensor | None = None) -> dict[str, float]:
        X = self.x0 if X is None else X
        n = X.reshape(-1, self.latent_dim).norm(dim=-1)
        return {
            "mean": float(n.mean()), "std": float(n.std()), "min": float(n.min()), "max": float(n.max()),
            "prior_radius": self.prior_radius,
        }

    def reconstruction_report(self) -> dict[str, dict[str, float]]:
        out, off = {}, 0
        for k, n in zip(self.keys, self.numels, strict=True):
            w, d = self.w0[off : off + n], self.dec0[off : off + n]
            err = (d - w).pow(2).sum()
            var = (w - w.mean()).pow(2).sum()
            out[k] = {
                "rel_err": float(err.sqrt() / w.norm().clamp_min(1e-12)),
                "r2": float(1 - err / var) if var > 0 else float("nan"),
                "w0_rms": float(w.pow(2).mean().sqrt()),
                "dec0_rms": float(d.pow(2).mean().sqrt()),
            }
            off += n
        return out

    @torch.inference_mode()
    def induced_delta_rms(self, sigma: float, n_probe: int = 4, seed: int = 1234, constraint: str = "none", clip_mult: float = 1.5) -> torch.Tensor:
        """Per-coordinate RMS (constant within each tensor) of w(z0 + sigma*eps) - w0 over probes.

        This is the scale-matching rule for the raw-space control: raw ES noise for every
        coordinate of tensor k is drawn with std equal to the RMS weight change Theta-space
        noise of the same sigma induces in tensor k.
        """
        g = torch.Generator(device=self.device).manual_seed(seed)
        eps = torch.randn(n_probe, self.dim, generator=g, device=self.device)
        X = self.project(self.x0[None] + sigma * eps, constraint, clip_mult)
        dW = self.weights(X) - self.w0
        scale = torch.empty(self.n_params, device=self.device)
        off = 0
        for n in self.numels:
            scale[off : off + n] = dW[:, off : off + n].pow(2).mean().sqrt()
            off += n
        return scale

    # ------------------------------------------------------------ delta I/O
    def x0_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.x0.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    def save_delta(self, path: str | Path, X: torch.Tensor, meta: dict | None = None) -> None:
        torch.save(
            {
                "format": "theta-p5-delta-z/v1",
                "space": "theta",
                "delta": (X.reshape(-1) - self.x0).float().cpu(),
                "x0_fingerprint": self.x0_fingerprint(),
                "n_tokens": self.n_tokens,
                "latent_dim": self.latent_dim,
                "anchor_mode": self.anchor_mode,
                "theta_model": self.model_name,
                "keys": self.keys,
                "shapes": self.shapes,
                **(meta or {}),
            },
            path,
        )

    def load_delta(self, path: str | Path) -> torch.Tensor:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("space") != "theta":
            raise ValueError(f"{path} is a {blob.get('space')!r}-space delta")
        if blob["n_tokens"] != self.n_tokens or blob["keys"] != self.keys:
            raise ValueError("delta was produced for a different LoRA layout")
        if blob["x0_fingerprint"] != self.x0_fingerprint():
            print(f"[theta_codec] warning: z0 fingerprint differs ({blob['x0_fingerprint']} vs {self.x0_fingerprint()}); "
                  "a different w0/Theta checkpoint was used")
        return blob["delta"].to(self.device)

    def weights_at_alpha(self, delta: torch.Tensor, alphas: list[float], constraint: str = "none", clip_mult: float = 1.5) -> torch.Tensor:
        """Aesthetic dial: w(z0 + alpha * dz) for each alpha -> (len(alphas), n_params)."""
        a = torch.tensor(alphas, device=self.device, dtype=torch.float32)[:, None]
        X = self.project(self.x0[None] + a * delta[None], constraint, clip_mult)
        return self.weights(X)

    def latents_at_grid(self, delta_a: torch.Tensor, delta_b: torch.Tensor, coords: list[tuple[float, float]]) -> torch.Tensor:
        """2D latent plane z(α, β) = z0 + α·Δz_A + β·Δz_B for each (α, β) -> (len(coords), D)."""
        return latent_plane(self.x0, delta_a.to(self.device), delta_b.to(self.device), coords)

    def weights_at_grid(self, delta_a: torch.Tensor, delta_b: torch.Tensor, coords: list[tuple[float, float]],
                        constraint: str = "none", clip_mult: float = 1.5, chunk: int = 64) -> torch.Tensor:
        """Residual-decoded weights on the 2D latent plane: w(z(α, β)) -> (len(coords), n_params)."""
        out = []
        for s in range(0, len(coords), chunk):
            X = self.project(self.latents_at_grid(delta_a, delta_b, coords[s : s + chunk]), constraint, clip_mult)
            out.append(self.weights(X))
        return torch.cat(out)


def latent_plane(x0: torch.Tensor, delta_a: torch.Tensor, delta_b: torch.Tensor, coords: list[tuple[float, float]]) -> torch.Tensor:
    """x0 + α·Δ_A + β·Δ_B per coordinate pair (works for Theta latents and raw LoRA vectors alike)."""
    c = torch.tensor(coords, device=x0.device, dtype=x0.dtype).reshape(-1, 2)
    return x0[None] + c[:, :1] * delta_a.reshape(1, -1).to(x0.dtype) + c[:, 1:] * delta_b.reshape(1, -1).to(x0.dtype)
