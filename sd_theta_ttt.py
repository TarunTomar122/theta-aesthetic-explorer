"""SD-Turbo + Theta: zero-backprop weight-space aesthetic evolution of a UNet LoRA, judged by CLIP.

    generator  stabilityai/sd-turbo (bf16), 1 step, guidance 0, 512x512, the SAME prompt ("a flower") and the
               SAME initial latent noise for every candidate (common random numbers): every visual
               difference between candidates comes from the LoRA weights alone.
    weights    a PEFT LoRA (r=4, alpha=8) on to_q/to_k/to_v/to_out.0 of the UNet attention layers. Its
               parameters are re-pointed into one flat fp32 buffer, so loading a candidate is a single
               ``flat.copy_(w)``; PEFT is never re-instantiated.
    theta      w_i = w0 + dec(z_i) - dec(z0)   (theta_codec.ThetaLoRACodec, residual decoding)
    judge      openai/clip-vit-large-patch14, continuous and deterministic:
               score = 100 * (cos(img, style) - 0.35 cos(img, anti) + 0.30 cos(img, subject))
    search     es.AntitheticES (8 pairs = 16 candidates + the centre per round), elitist pull + rollback,
               best centre saved as delta_z.pt (theta) / delta_w.pt (raw).

--space raw runs the same loop directly on the LoRA vector, with per-tensor noise matched to the weight
change Theta noise induces and then rescaled to the same image shift (the matched control).

LoRA scope (--lora-scope): Theta tokenizes a (d_out, 4) lora_B as d_out tokens, so the token count is
dominated by output widths. 'all' (every attention projection, 830k params) is ~50 Theta windows and
~9 s of decoding per round; the default 'up-cross' (decoder-side cross-attention, 235k params) is ~13
windows; 'cross' (all cross-attention) is ~25. A custom module regex is accepted too.

    python sd_theta_ttt.py --style indian --space theta --run-dir runs/sd-indian-theta
    python sd_theta_ttt.py --dry-run --style japanese --rounds 4 --run-dir runs/dry-sd-japanese   # CPU, tiny models
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from es import AntitheticES, ESConfig

EXIT_TIME_BUDGET = 3
SD_MODEL = "stabilityai/sd-turbo"
CLIP_MODEL = "openai/clip-vit-large-patch14"
PROMPT = "a flower"
SUBJECT_PROMPT = "a flower"
ANTI_PROMPT = "plain 3d render, blurry photograph, generic stock photo"
STYLES = {
    "indian": {
        "name": "Indian Kalamkari Block-Print", "short": "Indian",
        "prompt": "traditional Indian Kalamkari block-print textile art of a lotus flower, warm aged cream khadi cotton, "
                  "deep terracotta red, indigo blue, turmeric ochre, ornate mandala border",
    },
    "japanese": {
        "name": "Japanese Sumi-e Ink Wash", "short": "Japanese",
        "prompt": "traditional Japanese sumi-e ink-wash painting of a flower on warm rice paper, expressive black "
                  "calligraphic brush strokes, minimal negative space, small vermilion red hanko seal",
    },
    "sumie": {
        "name": "Japanese Sumi-e Ink", "short": "Japanese",
        "prompt": "traditional Japanese sumi-e painting of a flowering plum branch, bold black ink brush strokes on plain "
                  "white rice paper, lots of empty white space, a few pale pink blossoms, small red hanko seal",
    },
    "ukiyoe": {
        "name": "Japanese Ukiyo-e Woodblock", "short": "Japanese",
        "prompt": "traditional Japanese ukiyo-e woodblock print of a flower by Hokusai and Hiroshige, crisp Prussian blue "
                  "and warm ivory paper, bold black ink outlines, flat woodblock color blocks, delicate cherry blossoms",
    },
    "anime": {
        "name": "Japanese Anime · Studio Ghibli", "short": "Anime",
        "prompt": "Japanese anime illustration of a flower in Studio Ghibli and Makoto Shinkai style, vibrant cel-shaded "
                  "colors, crisp clean anime lineart, luminous bright sky blue background, glowing sakura petals",
    },
    "moroccan": {
        "name": "Moroccan Zellige Mosaic", "short": "Moroccan",
        "prompt": "Moroccan Zellige geometric mosaic tilework of a flower, intricate 8-pointed star patterns, cobalt blue, "
                  "turquoise, terracotta, saffron gold, crisp white grout lines",
    },
    "dutch": {
        "name": "Dutch Delft Blue Porcelain", "short": "Dutch",
        "prompt": "traditional Dutch Delft Blue porcelain painting of a flower, pure white ceramic glaze with deep cobalt "
                  "blue fine brushwork and ornate floral border",
    },
}
LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")
LORA_SCOPES = {"all": None, "cross": r".*attn2", "up-cross": r"up_blocks\..*attn2"}
EVOLUTION_ROUNDS = (0, 25, 50, 75, 100, 150, 200)
# Config fields that define the generator, the LoRA layout, w0 and z0: runs can only be combined if they agree.
SAME = ("model", "size", "lora_r", "lora_alpha", "lora_scope", "lora_seed", "theta_model", "latent_constraint",
        "clip_mult", "dry_run")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "0").lower() in ("1", "true", "yes")


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def fingerprint(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------------------ LoRA packing
def lora_target_modules(scope: str) -> list[str] | str:
    """PEFT target_modules for a scope: the plain suffix list for 'all', else a full-match module regex."""
    if scope == "all":
        return list(LORA_TARGETS)
    prefix = LORA_SCOPES.get(scope, scope)
    return rf"{prefix}\.(to_q|to_k|to_v|to_out\.0)"


def canonical_key(name: str, adapter: str = "default") -> str:
    """'...to_q.lora_A.default.weight' -> '...to_q.lora_A.weight' (PEFT saved-adapter naming)."""
    return name.replace(f".{adapter}.", ".")


class UNetLoRA:
    """A PEFT LoRA on a diffusers UNet whose parameters are views into one flat fp32 buffer.

    ``load(w)`` is a single in-place copy into that buffer, so a population is evaluated by swapping
    vectors, never by re-creating or re-merging adapters. w0 is PEFT's default init drawn from a CPU
    generator (A ~ kaiming_uniform(a=sqrt(5)) = U(+-1/sqrt(in)), B = 0), identical across runs and devices,
    so base images are exactly the untouched model and every run of the same config shares z0.
    """

    def __init__(self, unet: torch.nn.Module, r: int = 4, alpha: float = 8.0, scope: str = "up-cross",
                 seed: int = 0, adapter: str = "default") -> None:
        from peft import LoraConfig

        unet.add_adapter(LoraConfig(r=r, lora_alpha=alpha, target_modules=lora_target_modules(scope),
                                    init_lora_weights=True), adapter_name=adapter)
        unet.requires_grad_(False)
        named = [(canonical_key(n, adapter), p) for n, p in unet.named_parameters()
                 if ".lora_" in n and f".{adapter}." in n]
        if not named:
            raise ValueError(f"LoRA scope {scope!r} matched no UNet attention projection")
        self.keys = [k for k, _ in named]
        self.shapes = [tuple(p.shape) for _, p in named]
        self.numels = [p.numel() for _, p in named]
        self.n_params = sum(self.numels)
        self.n_modules = len(named) // 2
        device = named[0][1].device
        g = torch.Generator().manual_seed(seed)
        init = []
        for k, shape in zip(self.keys, self.shapes, strict=True):
            if ".lora_A." in k:
                init.append((torch.rand(shape, generator=g) * 2 - 1).reshape(-1) / math.sqrt(shape[1]))
            else:
                init.append(torch.zeros(math.prod(shape)))
        self.flat = torch.cat(init).to(device)
        self.params = [p for _, p in named]
        off = 0
        for p, n in zip(self.params, self.numels, strict=True):
            p.data = self.flat[off : off + n].view(p.shape)
            off += n
        self.w0 = self.flat.clone()

    def check_bound(self) -> None:
        """Every LoRA parameter must still be a view of ``flat`` (a later ``module.to(...)`` would silently copy)."""
        lo = self.flat.data_ptr()
        hi = lo + self.flat.numel() * self.flat.element_size()
        if not all(lo <= p.data_ptr() < hi and p.dtype == self.flat.dtype for p in self.params):
            raise RuntimeError("UNet LoRA parameters were re-allocated (module.to() after UNetLoRA?); rebuild UNetLoRA")

    def load(self, w: torch.Tensor) -> None:
        self.flat.copy_(w.reshape(-1))

    def state_dict(self, w: torch.Tensor | None = None) -> OrderedDict[str, torch.Tensor]:
        flat = (self.flat if w is None else w).detach().float().cpu()
        out, off = OrderedDict(), 0
        for k, s, n in zip(self.keys, self.shapes, self.numels, strict=True):
            out[k] = flat[off : off + n].view(s).clone()
            off += n
        return out

    def flat_from_state_dict(self, sd: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([sd[k].detach().float().reshape(-1) for k in self.keys])


# ------------------------------------------------------------------------------ generator
class OneStepSD:
    """One-step SD-Turbo sampling with explicit, stateless Euler maths (bit-for-bit what the pipeline does
    for num_inference_steps=1, guidance_scale=0): sigma_next = 0, so the Euler step lands on x0."""

    def __init__(self, unet, vae, scheduler, encode_prompt: Callable[[str], torch.Tensor], lora: UNetLoRA,
                 device: torch.device | str, dtype: torch.dtype, size: int, vae_batch: int = 8, pipe=None) -> None:
        self.unet, self.vae, self.lora, self.pipe = unet, vae, lora, pipe
        self.device, self.dtype = torch.device(device), dtype
        self.vae_batch = vae_batch
        self._encode, self._emb_cache = encode_prompt, {}
        scheduler.set_timesteps(1, device="cpu")
        self.t = scheduler.timesteps[0].item()
        self.sigma = float(scheduler.sigmas[0])
        self.init_sigma = float(scheduler.init_noise_sigma)
        self.prediction_type = scheduler.config.prediction_type
        if self.prediction_type not in ("epsilon", "v_prediction"):
            raise ValueError(f"unsupported prediction_type {self.prediction_type!r}")
        self.vae_scale = 2 ** (len(vae.config.block_out_channels) - 1)
        self.size = size
        self.latent_hw = size // self.vae_scale
        self.latent_ch = unet.config.in_channels
        self.scaling = float(vae.config.scaling_factor)

    # ------------------------------------------------------------ builders
    @classmethod
    def from_pretrained(cls, model_id: str, device: str, size: int = 512, lora_kwargs: dict | None = None,
                        vae_batch: int = 8) -> OneStepSD:
        from diffusers import AutoPipelineForText2Image

        dtype = torch.bfloat16
        kw = {"torch_dtype": dtype, "local_files_only": _offline()}
        try:
            pipe = AutoPipelineForText2Image.from_pretrained(model_id, variant="fp16", **kw)
        except (OSError, ValueError):
            pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kw)
        pipe.to(device)
        pipe.set_progress_bar_config(disable=True)
        lora = UNetLoRA(pipe.unet, **(lora_kwargs or {}))

        @torch.inference_mode()
        def encode(prompt: str) -> torch.Tensor:
            return pipe.encode_prompt(prompt, torch.device(device), 1, False)[0]

        return cls(pipe.unet, pipe.vae, pipe.scheduler, encode, lora, device, dtype, size, vae_batch, pipe=pipe)

    @classmethod
    def tiny(cls, device: str = "cpu", lora_kwargs: dict | None = None, seed: int = 0) -> OneStepSD:
        """Random tiny UNet + VAE with the real diffusers classes (CPU dry runs and tests): 64x64 images."""
        from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel

        torch.manual_seed(seed)
        unet = UNet2DConditionModel(
            sample_size=32, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=32, attention_head_dim=4, norm_num_groups=8,
        ).eval()
        vae = AutoencoderKL(
            in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",) * 2,
            up_block_types=("UpDecoderBlock2D",) * 2, block_out_channels=(16, 32), latent_channels=4,
            norm_num_groups=8, sample_size=64,
        ).eval()
        unet.to(device).requires_grad_(False)
        vae.to(device).requires_grad_(False)
        sched = EulerDiscreteScheduler(timestep_spacing="trailing", prediction_type="epsilon")
        lora = UNetLoRA(unet, **(lora_kwargs or {}))

        def encode(prompt: str) -> torch.Tensor:
            g = torch.Generator().manual_seed(int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16))
            return torch.randn(1, 8, 32, generator=g).to(device)

        return cls(unet, vae, sched, encode, lora, device, torch.float32, size=64, vae_batch=8)

    # ------------------------------------------------------------ sampling
    def embed(self, prompt: str) -> torch.Tensor:
        if prompt not in self._emb_cache:
            self._emb_cache[prompt] = self._encode(prompt).to(self.device, self.dtype)
        return self._emb_cache[prompt]

    def noise(self, seed: int, n: int = 1) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        return torch.randn(n, self.latent_ch, self.latent_hw, self.latent_hw, generator=g).to(self.device)

    def x0(self, model_out: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        s = self.sigma
        if self.prediction_type == "epsilon":
            return latents - s * model_out
        return model_out * (-s / (s * s + 1) ** 0.5) + latents / (s * s + 1)

    @torch.inference_mode()
    def denoise(self, noise: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Current LoRA weights, unit-Gaussian noise (S, C, h, w) -> clean latents x0 (S, C, h, w), float32."""
        lat = noise.float() * self.init_sigma
        inp = (lat / (self.sigma ** 2 + 1) ** 0.5).to(self.dtype)
        out = self.unet(inp, self.t, encoder_hidden_states=emb.expand(noise.shape[0], -1, -1)).sample
        return self.x0(out.float(), lat)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        imgs = []
        vdt = next(self.vae.parameters()).dtype
        for s in range(0, latents.shape[0], self.vae_batch):
            x = self.vae.decode((latents[s : s + self.vae_batch] / self.scaling).to(vdt)).sample
            imgs.append((x.float() / 2 + 0.5).clamp(0, 1))
        return torch.cat(imgs)

    @torch.inference_mode()
    def render(self, W: torch.Tensor, prompt: str, noise: torch.Tensor) -> torch.Tensor:
        """(K, n_params) LoRA vectors -> (K * S, 3, H, W) images in [0, 1], candidate-major, CRN noise."""
        emb = self.embed(prompt)
        self.lora.check_bound()
        lats = []
        for k in range(W.shape[0]):
            self.lora.load(W[k])
            lats.append(self.denoise(noise, emb))
        return self.decode(torch.cat(lats))

    @torch.inference_mode()
    def pipeline_check(self, prompt: str, noise: torch.Tensor) -> float:
        """Max |manual one-step - diffusers pipeline| on the current weights (real models only)."""
        if self.pipe is None:
            return 0.0
        ours = self.decode(self.denoise(noise[:1], self.embed(prompt)))
        ref = self.pipe(prompt_embeds=self.embed(prompt), latents=noise[:1].to(self.dtype), num_inference_steps=1,
                        guidance_scale=0.0, output_type="pt", height=self.size, width=self.size).images
        return float((ours - ref.float().to(ours.device)).abs().max())


# ------------------------------------------------------------------------------ judge
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _features(out) -> torch.Tensor:
    """transformers v5 returns a ModelOutput (pooler_output = projected features); v4 a tensor."""
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class CLIPJudge:
    """score = 100 * (cos(img, style) - w_anti * cos(img, anti) + w_subj * cos(img, subject)), on the GPU."""

    def __init__(self, model, tokenizer, style_prompt: str, device: torch.device | str, anti_prompt: str = ANTI_PROMPT,
                 subject_prompt: str = SUBJECT_PROMPT, w_anti: float = 0.35, w_subj: float = 0.30,
                 image_size: int = 224, batch: int = 32) -> None:
        self.model, self.tokenizer = model, tokenizer
        self.device = torch.device(device)
        self.w_anti, self.w_subj, self.image_size, self.batch = w_anti, w_subj, image_size, batch
        self.dtype = next(model.parameters()).dtype
        self.mean = torch.tensor(CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=self.device).view(1, 3, 1, 1)
        self.prompts = {"style": style_prompt, "anti": anti_prompt, "subject": subject_prompt}
        T = self.embed_text(list(self.prompts.values()))
        self.text = dict(zip(self.prompts, T, strict=True))

    @classmethod
    def from_pretrained(cls, model_id: str, style_prompt: str, device: str, **kw) -> CLIPJudge:
        from transformers import CLIPModel, CLIPTokenizer

        dt = torch.float16 if torch.device(device).type == "cuda" else torch.float32
        model = CLIPModel.from_pretrained(model_id, dtype=dt, local_files_only=_offline()).to(device).eval()
        tok = CLIPTokenizer.from_pretrained(model_id, local_files_only=_offline())
        return cls(model, tok, style_prompt, device, **kw)

    @classmethod
    def toy(cls, style_prompt: str, device: str = "cpu", **kw) -> CLIPJudge:
        return cls(ToyCLIP().to(device), ToyTokenizer(), style_prompt, device, **kw)

    @torch.inference_mode()
    def embed_text(self, texts: list[str]) -> torch.Tensor:
        tok = self.tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        tok = {k: v.to(self.device) for k, v in tok.items()}
        return F.normalize(_features(self.model.get_text_features(**tok)).float(), dim=-1)

    def preprocess(self, imgs: torch.Tensor) -> torch.Tensor:
        """[0, 1] images (B, 3, H, W) -> CLIP pixels: shortest side to 224 (bicubic), centre crop, normalise."""
        H, W = imgs.shape[-2:]
        s = self.image_size / min(H, W)
        x = F.interpolate(imgs.float(), size=(max(self.image_size, round(H * s)), max(self.image_size, round(W * s))),
                          mode="bicubic", align_corners=False, antialias=True)
        h0, w0 = (x.shape[-2] - self.image_size) // 2, (x.shape[-1] - self.image_size) // 2
        x = x[..., h0 : h0 + self.image_size, w0 : w0 + self.image_size].clamp(0, 1)
        return ((x - self.mean) / self.std).to(self.dtype)

    @torch.inference_mode()
    def embed_images(self, imgs: torch.Tensor) -> torch.Tensor:
        out = []
        for s in range(0, imgs.shape[0], self.batch):
            px = self.preprocess(imgs[s : s + self.batch].to(self.device))
            out.append(F.normalize(_features(self.model.get_image_features(pixel_values=px)).float(), dim=-1))
        return torch.cat(out)

    def cosines(self, imgs: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        return self.embed_images(imgs) @ text.T

    def score(self, imgs: torch.Tensor) -> dict[str, torch.Tensor]:
        e = self.embed_images(imgs)
        cs, ca, cj = (e @ self.text[k] for k in ("style", "anti", "subject"))
        return {"score": 100 * (cs - self.w_anti * ca + self.w_subj * cj), "cos_style": cs, "cos_anti": ca, "cos_subject": cj}


class ToyTokenizer:
    """Byte-level stand-in for CLIPTokenizer (dry runs / tests)."""

    def __call__(self, texts, padding=True, truncation=True, max_length=77, return_tensors="pt"):
        ids = [list(t.encode()[:max_length]) or [0] for t in texts]
        L = max(map(len, ids))
        return {"input_ids": torch.tensor([x + [0] * (L - len(x)) for x in ids]),
                "attention_mask": torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids])}


class ToyCLIP(torch.nn.Module):
    """Deterministic random image/text towers with the CLIPModel feature API (dry runs / tests)."""

    def __init__(self, dim: int = 64, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.img = torch.nn.Parameter(torch.randn(dim, 3 * 8 * 8, generator=g) / 8, requires_grad=False)
        self.txt = torch.nn.Parameter(torch.randn(256, dim, generator=g), requires_grad=False)

    def get_image_features(self, pixel_values):
        return F.adaptive_avg_pool2d(pixel_values.float(), 8).flatten(1) @ self.img.T

    def get_text_features(self, input_ids, attention_mask=None):
        m = attention_mask.float() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.float)
        return (self.txt[input_ids] * m[..., None]).sum(1) / m.sum(1, keepdim=True)


# ------------------------------------------------------------------------------ images
def to_pil(img: torch.Tensor):
    from PIL import Image

    arr = (img.detach().float().clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def image_shift(imgs: torch.Tensor, ref: torch.Tensor) -> float:
    """Mean per-image pixel RMSE (in [0, 1] units) between images and a reference image."""
    return float((imgs - ref).pow(2).flatten(1).mean(1).sqrt().mean())


def bisect_log(fn: Callable[[float], float], target: float, lo: float, hi: float, iters: int = 9) -> tuple[float, list]:
    """Geometric bisection for an increasing fn: returns (x with fn(x) ~ target, trace)."""
    a, b, trace = math.log(lo), math.log(hi), []
    for _ in range(iters):
        mid = 0.5 * (a + b)
        v = fn(math.exp(mid))
        trace.append((round(math.exp(mid), 5), v))
        a, b = (mid, b) if v < target else (a, mid)
    return math.exp(0.5 * (a + b)), trace


def contact_sheet(imgs: torch.Tensor, labels: list[str], out: Path, tile: int = 160, cols: int = 9) -> Path:
    from PIL import Image, ImageDraw

    from ood_transfer import _font

    n = imgs.shape[0]
    rows = math.ceil(n / cols)
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 22)), (253, 251, 247))
    d, f = ImageDraw.Draw(sheet), _font(13)
    for k in range(n):
        x, y = (k % cols) * tile, (k // cols) * (tile + 22)
        sheet.paste(to_pil(imgs[k]).resize((tile, tile)), (x, y))
        d.text((x + 4, y + tile + 3), labels[k], font=f, fill=(43, 36, 30))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    return out


def evolution_grid(run: Path, journal: list[dict], best_png: Path | None, out: Path, title: str, tile: int = 300) -> Path | None:
    """Row 1: the evolving centre at the milestone rounds (+ the best centre); row 2: the round's best candidate."""
    from PIL import Image, ImageDraw

    from ood_transfer import EMPTY, INK, MUTED, PAPER, RULE, _center_text, _font

    by_round = {r["round"]: r for r in journal}
    if not by_round:
        return None
    last = max(by_round)
    rounds = [t for t in EVOLUTION_ROUNDS if t <= last]
    if last not in rounds:
        rounds.append(last)
    rounds = [t for t in rounds if t in by_round]
    cols = [(f"Round {t}" + (" · base" if t == 0 else ""), t) for t in rounds]
    if best_png is not None and best_png.exists():
        cols.append(("Best centre", None))
    gap, margin, head, row_lab = 12, 28, 64, 132
    W = 2 * margin + row_lab + len(cols) * tile + (len(cols) - 1) * gap
    H = 2 * margin + head + 2 * (tile + 34) + gap + 40
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    f_t, f_c, f_s, f_r = _font(26, bold=True), _font(19, bold=True), _font(14), _font(19)
    _center_text(d, (margin, 8, W - margin, 8 + 36), title, f_t, INK)
    for j, (lab, t) in enumerate(cols):
        x = margin + row_lab + j * (tile + gap)
        _center_text(d, (x, margin + 22, x + tile, margin + head - 4), lab, f_c, INK)
        for i, (role, key) in enumerate((("center", "center_score"), ("best", "pop_best"))):
            y = margin + head + i * (tile + 34 + gap)
            if t is None and i == 1:
                continue  # the best centre has no "best of round"
            if t is None:
                src, score = (best_png if i == 0 else None), journal[-1].get("best_center_score")
            else:
                src, score = run / "rounds" / f"r{t:03d}" / f"{role}.jpg", by_round[t].get(key)
            if src is not None and src.exists():
                img.paste(Image.open(src).convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y))
                if score is not None:
                    _center_text(d, (x, y + tile + 4, x + tile, y + tile + 28), f"CLIP {score:.1f}", f_s, MUTED)
            else:
                d.rectangle([x, y, x + tile - 1, y + tile - 1], fill=EMPTY)
            d.rectangle([x - 1, y - 1, x + tile, y + tile], outline=RULE, width=1)
    for i, lab in enumerate(("Centre", "Best of round")):
        y = margin + head + i * (tile + 34 + gap)
        _center_text(d, (margin, y, margin + row_lab - 12, y + tile), lab, f_r, INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, optimize=True)
    return out


def plot_scores(journal: list[dict], out: Path, title: str) -> Path | None:
    if not journal:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [r["round"] for r in journal]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=120)
    for ax_ in (ax, bx):
        ax_.set_facecolor("#fdfbf7")
        ax_.grid(alpha=.25)
        for s in ("top", "right"):
            ax_.spines[s].set_visible(False)
    fig.patch.set_facecolor("#fdfbf7")
    ax.plot(t, [r["pop_best"] for r in journal], color="#b09a7e", lw=1, label="population best")
    ax.plot(t, [r["pop_median"] for r in journal], color="#d9cbb5", lw=1, label="population median")
    ax.plot(t, [r["center_score"] for r in journal], color="#c0562b", lw=2, label="centre")
    ax.plot(t, [r["best_center_score"] for r in journal], color="#1a1a1a", lw=1.2, ls="--", label="best centre")
    ax.set_xlabel("round")
    ax.set_ylabel("CLIP aesthetic score")
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    for key, c, lab in (("cos_style", "#c0562b", "style"), ("cos_subject", "#5d7a8a", "subject"), ("cos_anti", "#8b7355", "anti")):
        bx.plot(t, [r["center"][key] for r in journal], color=c, lw=1.6, label=f"cos(centre, {lab})")
    bx.set_xlabel("round")
    bx.set_title("centre CLIP cosines", loc="left", fontsize=11)
    bx.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


# ------------------------------------------------------------------------------ shared setup
def build_generator(cfg: dict, device: torch.device) -> OneStepSD:
    lk = {"r": cfg["lora_r"], "alpha": cfg["lora_alpha"], "scope": cfg["lora_scope"], "seed": cfg["lora_seed"]}
    if cfg["dry_run"]:
        return OneStepSD.tiny(str(device), lora_kwargs=lk, seed=cfg.get("seed", 0))
    log(f"loading generator {cfg['model']} (bf16, 1 step)")
    return OneStepSD.from_pretrained(cfg["model"], str(device), size=cfg["size"], lora_kwargs=lk,
                                     vae_batch=cfg.get("vae_batch", 8))


def build_codec(cfg: dict, lora: UNetLoRA, device: torch.device, cache_root: Path):
    from theta_codec import (
        ThetaLoRACodec,
        lape_prompts,
        load_theta_pipeline,
        missing_lape_keys,
        random_lape,
        random_theta_pipeline,
    )

    ref_sd = lora.state_dict(lora.w0)
    lape = None
    if cfg["dry_run"]:
        pipe, name = random_theta_pipeline(seed=0), "random-theta-d128-L2"
        lape = random_lape(ref_sd)
    else:
        log(f"loading Theta {cfg['theta_model']} ({cfg.get('theta_dtype', 'bf16')})")
        pipe, name = load_theta_pipeline(cfg["theta_model"], device, cfg.get("theta_dtype", "bf16")), cfg["theta_model"]
        missing = missing_lape_keys(pipe, ref_sd)
        if missing:
            if cfg.get("lape_backend", "local") == "store":
                raise SystemExit(f"{len(missing)} UNet LoRA keys have no LAPE vector in Theta's store; use --lape-backend local|hf")
            from lape_embed import LapeEmbedder

            t = time.time()
            emb = LapeEmbedder(cfg.get("lape_backend", "local"), cache_root / ".lape_cache", device=str(device))
            lape = dict(zip(missing, emb.embed(lape_prompts(ref_sd, missing)), strict=True))
            log(f"LAPE: embedded {len(missing)} UNet LoRA keys with Qwen3-Embedding-8B in {time.time() - t:.1f}s (cached)")
        log(f"LAPE: {len(ref_sd) - len(missing)}/{len(ref_sd)} keys from Theta's bundled store")
    codec = ThetaLoRACodec(pipe, ref_sd, device, lape=lape, decode_batch=cfg.get("decode_batch", 64), model_name=name)
    codec.set_anchor(cfg["latent_constraint"], cfg["clip_mult"])
    return codec


def build_judge(cfg: dict, style: str, device: torch.device) -> CLIPJudge:
    kw = {"anti_prompt": cfg.get("anti_prompt", ANTI_PROMPT), "subject_prompt": cfg.get("subject_prompt", SUBJECT_PROMPT),
          "w_anti": cfg.get("w_anti", 0.35), "w_subj": cfg.get("w_subj", 0.30)}
    prompt = STYLES[style]["prompt"] if style in STYLES else style
    if cfg["dry_run"]:
        return CLIPJudge.toy(prompt, str(device), **kw)
    log(f"loading judge {cfg.get('judge_model', CLIP_MODEL)}")
    return CLIPJudge.from_pretrained(cfg.get("judge_model", CLIP_MODEL), prompt, str(device), **kw)


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------ experiment
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", default="indian", help=f"one of {sorted(STYLES)} (or any free-text CLIP style prompt)")
    ap.add_argument("--space", choices=["theta", "raw"], default="theta")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU: tiny random UNet/VAE, random Theta, toy CLIP")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0, help="ES noise seed")
    ap.add_argument("--time-budget-min", type=float, default=None, help="exit 3 (resumable) after this many minutes")
    g = ap.add_argument_group("generator")
    g.add_argument("--model", default=SD_MODEL)
    g.add_argument("--prompt", default=PROMPT)
    g.add_argument("--size", type=int, default=512)
    g.add_argument("--noise-seed", type=int, default=424242, help="the fixed initial latent shared by every candidate")
    g.add_argument("--samples", type=int, default=1, help="fixed noises per candidate (CRN); score = mean")
    g.add_argument("--vae-batch", type=int, default=8)
    g.add_argument("--lora-r", type=int, default=4)
    g.add_argument("--lora-alpha", type=float, default=8.0)
    g.add_argument("--lora-scope", default="up-cross", help="all | cross | up-cross | custom module regex")
    g.add_argument("--lora-seed", type=int, default=0)
    g = ap.add_argument_group("judge")
    g.add_argument("--judge-model", default=CLIP_MODEL)
    g.add_argument("--anti-prompt", default=ANTI_PROMPT)
    g.add_argument("--subject-prompt", default=SUBJECT_PROMPT)
    g.add_argument("--w-anti", type=float, default=0.35)
    g.add_argument("--w-subj", type=float, default=0.30)
    g = ap.add_argument_group("evolution")
    g.add_argument("--rounds", type=int, default=200)
    g.add_argument("--pairs", type=int, default=8)
    g.add_argument("--sigma", default="auto", help="theta latent noise std, or 'auto' = bisect to --target-shift")
    g.add_argument("--target-shift", type=float, default=0.08, help="auto sigma: mean pixel RMSE vs the base image")
    g.add_argument("--lr", type=float, default=0.6)
    g.add_argument("--lr-min-frac", type=float, default=0.25)
    g.add_argument("--sigma-decay", type=float, default=1.0)
    g.add_argument("--momentum", type=float, default=0.0)
    g.add_argument("--shaping", choices=["rank", "zscore"], default="rank")
    g.add_argument("--elitist", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--elite-pull", type=float, default=0.25)
    g.add_argument("--elite-k", type=int, default=2)
    g.add_argument("--rollback", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--rollback-frac", type=float, default=0.9, help="collapse = centre < frac * previous centre (CLIP scale)")
    g.add_argument("--rollback-min-score", type=float, default=10.0)
    g.add_argument("--rollback-damp", type=float, default=0.7)
    g.add_argument("--snapshot-every", type=int, default=25, help="contact sheet + scores.png + evolution grid cadence")
    g = ap.add_argument_group("theta")
    g.add_argument("--theta-model", default="theta-200M")
    g.add_argument("--theta-dtype", choices=["bf16", "fp32"], default="bf16")
    g.add_argument("--decode-batch", type=int, default=64)
    g.add_argument("--lape-backend", choices=["store", "local", "hf"], default="local")
    g.add_argument("--latent-constraint", choices=["none", "clip", "shell"], default="clip")
    g.add_argument("--clip-mult", type=float, default=1.5)
    a = ap.parse_args(argv)
    a.sigma = a.sigma if str(a.sigma) == "auto" else float(a.sigma)
    if a.run_dir is None:
        a.run_dir = f"runs/{'dry-' if a.dry_run else ''}sd-{a.style}-{a.space}"
    return a


class Experiment:
    def __init__(self, args: argparse.Namespace) -> None:
        self.a = args
        self.cfg = vars(args)
        self.t_start = time.time()
        self.run = Path(args.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if args.dry_run and args.device is None:
            self.device = torch.device("cpu")
        torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))))
        self.K = 2 * args.pairs
        self.state_path = self.run / "state.pt"
        self.calib: dict = {}
        self.codec = None
        self.title = f"{STYLES.get(args.style, {}).get('name', args.style)} · {'Theta' if args.space == 'theta' else 'Raw LoRA'}"

    # ----------------------------------------------------------------- setup
    def setup(self) -> None:
        a = self.a
        self.gen = build_generator(self.cfg, self.device)
        self.lora = self.gen.lora
        self.w0 = self.lora.w0.clone()
        self.noise = self.gen.noise(a.noise_seed, a.samples)
        self.calib["lora"] = {"n_params": self.lora.n_params, "n_modules": self.lora.n_modules, "scope": a.lora_scope,
                              "r": a.lora_r, "alpha": a.lora_alpha, "w0_fingerprint": fingerprint(self.w0)}
        log(f"LoRA: {self.lora.n_params:,} params in {self.lora.n_modules} modules (scope {a.lora_scope})")
        self.base_img = self.gen.render(self.w0[None], a.prompt, self.noise)
        if self.gen.pipe is not None:
            diff = self.gen.pipeline_check(a.prompt, self.noise)
            self.calib["pipeline_check_max_abs"] = diff
            log(f"one-step maths vs diffusers pipeline: max |diff| {diff:.4f}" + ("  (WARNING: large)" if diff > 0.05 else ""))
        self.judge = build_judge(self.cfg, a.style, self.device)
        resumed = self.state_path.exists()
        if a.space == "theta" or not resumed:
            self._setup_theta()
            self._resolve_sigma()
        if a.space == "raw":
            if not resumed:
                self._setup_raw_scale()
            self.codec = None
            free_cuda()
        if torch.cuda.is_available():
            log(f"GPU memory allocated: {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    def _setup_theta(self) -> None:
        t = time.time()
        self.codec = build_codec(self.cfg, self.lora, self.device, self.run.parent)
        c = self.codec
        self.calib["theta"] = {"model": c.model_name, "windows": c.n_windows, "tokens": c.n_tokens, "latent_dims": c.dim,
                               "setup_s": round(time.time() - t, 2), "z0_token_norm": c.token_norm_stats()}
        t = time.time()
        c.weights(c.x0[None].repeat(self.K + 1, 1))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.calib["theta"]["decode_population_s"] = round(time.time() - t, 3)
        log(f"Theta: {c.n_windows} windows / {c.n_tokens:,} tokens / {c.dim:,} latent dims; decode of {self.K + 1} "
            f"candidates {self.calib['theta']['decode_population_s']}s")

    def _theta_shift(self, sigma: float, n_probe: int = 4) -> float:
        g = torch.Generator(device=self.device).manual_seed(4321)
        eps = torch.randn(n_probe, self.codec.dim, generator=g, device=self.device)
        X = self.codec.project(self.codec.x0[None] + sigma * eps, self.a.latent_constraint, self.a.clip_mult)
        return image_shift(self.gen.render(self.codec.weights(X), self.a.prompt, self.noise[:1]), self.base_img[:1])

    def _raw_shift(self, mult: float, n_probe: int = 4) -> float:
        g = torch.Generator(device=self.device).manual_seed(4321)
        eps = torch.randn(n_probe, self.lora.n_params, generator=g, device=self.device)
        W = self.w0[None] + mult * self.raw_scale[None] * eps
        return image_shift(self.gen.render(W, self.a.prompt, self.noise[:1]), self.base_img[:1])

    def _resolve_sigma(self) -> None:
        a = self.a
        if self.state_path.exists():
            st = torch.load(self.state_path, map_location="cpu", weights_only=False)
            if st.get("calib", {}).get("sigma") is not None:
                a.sigma = st["calib"]["sigma"]
                self.calib.update({k: st["calib"][k] for k in ("sigma", "sigma_shift") if k in st["calib"]})
                return
        if a.sigma == "auto":
            sigma, trace = bisect_log(self._theta_shift, a.target_shift, 0.02, 8.0)
            a.sigma = round(sigma, 4)
            self.calib["sigma_search"] = trace
        self.calib["sigma"] = a.sigma
        self.calib["sigma_shift"] = self._theta_shift(a.sigma)
        log(f"sigma {a.sigma} -> image shift {self.calib['sigma_shift']:.4f} RMSE (target {a.target_shift})")

    def _setup_raw_scale(self) -> None:
        a = self.a
        self.raw_scale = self.codec.induced_delta_rms(a.sigma, n_probe=4, constraint=a.latent_constraint,
                                                      clip_mult=a.clip_mult).clone()
        target = self.calib["sigma_shift"]
        mult, trace = bisect_log(self._raw_shift, target, 0.02, 50.0, iters=8)
        self.raw_scale *= mult
        s = self.raw_scale
        self.calib["raw_scale"] = {"shift_match": target, "multiplier": mult, "trace": trace, "mean": float(s.mean()),
                                   "min": float(s.min()), "max": float(s.max()), "achieved_shift": self._raw_shift(1.0)}
        log(f"raw noise matched to image shift {target:.4f}: x{mult:.3g}, mean std {float(s.mean()):.2e}")

    # ----------------------------------------------------------------- state
    def init_state(self) -> None:
        a = self.a
        cfg = ESConfig(n_pairs=a.pairs, sigma=a.sigma if a.space == "theta" else 1.0, lr=a.lr, lr_min_frac=a.lr_min_frac,
                       sigma_decay=a.sigma_decay, momentum=a.momentum, shaping=a.shaping, seed=a.seed, rounds=a.rounds,
                       elite_pull=a.elite_pull if a.elitist else 0.0, elite_k=a.elite_k,
                       rollback=bool(a.elitist and a.rollback), rollback_frac=a.rollback_frac,
                       rollback_min_score=a.rollback_min_score, rollback_damp=a.rollback_damp)
        self.start_round = 0
        self.best_center_score = float("-inf")
        if a.space == "theta":
            self.center = self.codec.x0.clone()
            self.es = AntitheticES(cfg, self.codec.dim, self.device)
        else:
            self.center = self.w0.clone()
            self.es = AntitheticES(cfg, self.lora.n_params, self.device, scale=getattr(self, "raw_scale", None))
        self.best_center = self.center.clone()
        self.journal: list[dict] = []
        if self.state_path.exists():
            st = torch.load(self.state_path, map_location="cpu", weights_only=False)
            if st["space"] != a.space or st["style"] != a.style:
                raise SystemExit(f"{self.run} holds a {st['style']}/{st['space']} run; refusing to resume as {a.style}/{a.space}")
            self.start_round = st["round_done"] + 1
            self.center = st["center"].to(self.device)
            self.best_center = st["best_center"].to(self.device)
            self.best_center_score = st["best_center_score"]
            self.es.load_state_dict(st["es"])
            self.calib = {**st.get("calib", {}), **self.calib}
            log(f"resuming {self.run} at round {self.start_round}")
        jp = self.run / "journal.jsonl"
        if jp.exists():
            self.journal = [r for r in map(json.loads, jp.read_text().splitlines()) if r["round"] < self.start_round]
            jp.write_text("".join(json.dumps(r) + "\n" for r in self.journal))
        write_json(self.run / "config.json", {**self.cfg, "style_prompt": self.judge.prompts["style"],
                                              "device": str(self.device), "format": "theta-sd-turbo-run/v1"})

    def save_state(self, t: int) -> None:
        atomic_save({"space": self.a.space, "style": self.a.style, "round_done": t, "calib": self.calib,
                     "center": self.center.cpu(), "best_center": self.best_center.cpu(),
                     "best_center_score": self.best_center_score, "es": self.es.state_dict()}, self.state_path)
        meta = {"round": t, "best_center_score": self.best_center_score, "style": self.a.style,
                "style_prompt": self.judge.prompts["style"], "lora": self.calib["lora"], "model": self.a.model}
        if self.a.space == "theta":
            self.codec.save_delta(self.run / "delta_z.pt", self.best_center, meta=meta)
        else:
            atomic_save({"format": "theta-sd-delta-w/v1", "space": "raw", "delta": (self.best_center - self.w0).cpu(),
                         "keys": self.lora.keys, "w0_fingerprint": fingerprint(self.w0), **meta}, self.run / "delta_w.pt")

    # ----------------------------------------------------------------- round
    def weights(self, X: torch.Tensor) -> torch.Tensor:
        if self.a.space == "theta":
            return self.codec.weights(self.codec.project(X, self.a.latent_constraint, self.a.clip_mult))
        return X

    def run_round(self, t: int) -> dict:
        a, S = self.a, self.a.samples
        tm = {}
        t0 = time.time()
        pop, _labels = self.es.population(self.center, t)
        W = self.weights(torch.cat([self.center[None], pop]))
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        tm["decode"] = time.time() - t0
        t0 = time.time()
        imgs = self.gen.render(W, a.prompt, self.noise)
        tm["generate"] = time.time() - t0
        t0 = time.time()
        js = self.judge.score(imgs)
        per = {k: v.view(1 + self.K, S).mean(1).cpu() for k, v in js.items()}
        tm["judge"] = time.time() - t0
        center_score, cand = float(per["score"][0]), per["score"][1:].tolist()

        # best centre so far: the evaluated centre or any candidate (deterministic CRN scores, no failures)
        k_best = max(range(self.K), key=lambda k: cand[k])
        if max(center_score, cand[k_best]) > self.best_center_score:
            take_center = center_score >= cand[k_best]
            self.best_center_score = center_score if take_center else cand[k_best]
            self.best_center = (self.center if take_center else pop[k_best]).clone()
        self.center, step = self.es.step(self.center, t, cand, center_score=center_score, valid=None,
                                         fallback=self.best_center)

        rdir = self.run / "rounds" / f"r{t:03d}"
        rdir.mkdir(parents=True, exist_ok=True)
        to_pil(imgs[0]).save(rdir / "center.jpg", quality=92)
        to_pil(imgs[(1 + k_best) * S]).save(rdir / "best.jpg", quality=92)
        if t % a.snapshot_every == 0 or t == a.rounds - 1:
            labels = [f"centre {center_score:.1f}"] + [f"{'+-'[k % 2]}{k // 2} {cand[k]:.1f}" for k in range(self.K)]
            contact_sheet(imgs[::S], labels, rdir / "population.jpg")
        srt = sorted(cand)
        summary = {
            "round": t, "space": a.space, "style": a.style, "center_score": center_score,
            "center": {k: float(per[k][0]) for k in ("cos_style", "cos_anti", "cos_subject")},
            "best_center_score": self.best_center_score, "pop_best": srt[-1], "pop_median": srt[len(srt) // 2],
            "pop_mean": sum(srt) / len(srt), "pop_scores": cand, "best_cand": k_best,
            "shift_center": image_shift(imgs[:S], self.base_img), "es": asdict(step),
            "timings": {k: round(v, 3) for k, v in tm.items()},
            "elapsed_total_min": round((time.time() - self.t_start) / 60, 2),
        }
        self.journal.append(summary)
        with open(self.run / "journal.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        return summary

    # ----------------------------------------------------------------- outputs
    def snapshot(self, final: bool = False) -> None:
        plot_scores(self.journal, self.run / "scores.png", self.title)
        best_png = self.run / "best.png"
        if final:
            img = self.gen.render(self.weights(self.best_center[None]), self.a.prompt, self.noise[:1])
            to_pil(img[0]).save(best_png)
            to_pil(self.base_img[0]).save(self.run / "base.png")
        evolution_grid(self.run, self.journal, best_png if best_png.exists() else None,
                       self.run / "evolution_grid.png", f"{self.title} · prompt “{self.a.prompt}” · same noise")

    def main(self) -> int:
        a = self.a
        if self.state_path.exists() and (self.run / "best.png").exists():
            st = torch.load(self.state_path, map_location="cpu", weights_only=False)
            if st["round_done"] >= a.rounds - 1:
                log(f"{self.run} already has {a.rounds} rounds; nothing to do")
                return 0
        self.setup()
        self.init_state()
        write_json(self.run / "calibration.json", self.calib)
        for t in range(self.start_round, a.rounds):
            if a.time_budget_min and (time.time() - self.t_start) / 60 > a.time_budget_min:
                log(f"time budget reached before round {t}; state saved, exit {EXIT_TIME_BUDGET} to resume")
                self.snapshot()
                return EXIT_TIME_BUDGET
            s = self.run_round(t)
            self.save_state(t)
            es = s["es"]
            log(f"round {t:3d} | centre {s['center_score']:6.2f} (style {s['center']['cos_style']:.3f}) | "
                f"pop best {s['pop_best']:6.2f} med {s['pop_median']:6.2f} | best centre {s['best_center_score']:6.2f} | "
                f"shift {s['shift_center']:.3f} | step {es['step_norm']:.3g}"
                + (f" elite {es['n_elite']}" if es["n_elite"] else "")
                + (f" | ROLLBACK lr x{es['lr_mult']:.2f}" if es["rolled_back"] else "") + " | "
                + " ".join(f"{k} {v:.2f}s" for k, v in s["timings"].items()))
            if (t + 1) % a.snapshot_every == 0:
                with contextlib.suppress(Exception):
                    self.snapshot()
        self.snapshot(final=True)
        log(f"done: {self.run / 'evolution_grid.png'}  best centre {self.best_center_score:.2f}")
        return 0


def main(argv=None) -> int:
    return Experiment(parse_args(argv)).main()


if __name__ == "__main__":
    sys.exit(main())
