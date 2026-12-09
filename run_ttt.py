"""Zero-backprop test-time latent evolution of a code SLM's LoRA for p5.js art.

    --space theta      antithetic ES on Theta latents z of the LoRA, w = w0 + dec(z) - dec(z0)
    --space raw        antithetic ES directly on the raw LoRA vector, per-tensor noise scale matched
                       to the weight change Theta-space noise induces (or matched by functional KL)
    --space best_of_n  frozen base model, same number of judged samples per round

Each round: build 2P perturbed adapters (+ the current centre) -> one batched generate
-> extract + render every sketch in one persistent Chromium page -> VLM judge -> rank-shaped
antithetic ES update. Everything is journaled per round; rerunning the same command resumes.

--elitist (default on) adds a gentle pull toward the round's top valid candidates that beat the centre
(--elite-pull, --elite-k) and a rollback guard that restores the best centre seen so far when the
centre's score collapses (--rollback-frac, --rollback-min-score, --rollback-damp). --no-elitist = plain ES.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
from PIL import Image

from es import AntitheticES, ESConfig
from judge import AESTHETICS
from lora_bank import LoRASpec, theta_token_count
from prompts import PROMPTS
from renderer import P5Renderer, extract_code

EXIT_TIME_BUDGET = 3


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", choices=["theta", "raw", "best_of_n"], default="theta")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU: real Theta code (random tiny model), procedural generator, heuristic judge")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--time-budget-min", type=float, default=None, help="exit with code 3 (resumable) after this many minutes")
    # ES
    g = ap.add_argument_group("evolution")
    g.add_argument("--rounds", type=int, default=12)
    g.add_argument("--pairs", type=int, default=8, help="antithetic pairs per round (K = 2P candidates)")
    g.add_argument("--samples", type=int, default=1, help="CRN samples per candidate")
    g.add_argument("--center-samples", type=int, default=2, help="samples of the current centre per round (learning curve)")
    g.add_argument("--sigma", default="auto", help="theta latent noise std (prior std = 1), or 'auto' = bisect to --target-kl")
    g.add_argument("--target-kl", type=float, default=0.05, help="--sigma auto: mean per-token KL(base||perturbed) on the prompt+base answer")
    g.add_argument("--lr", type=float, default=0.6, help="step in units of sigma along the normalised ES direction")
    g.add_argument("--lr-min-frac", type=float, default=0.25)
    g.add_argument("--sigma-decay", type=float, default=1.0)
    g.add_argument("--momentum", type=float, default=0.0)
    g.add_argument("--shaping", choices=["rank", "zscore"], default="rank")
    g.add_argument("--latent-constraint", choices=["none", "clip", "shell"], default="clip")
    g.add_argument("--clip-mult", type=float, default=1.5, help="clip per-token latent norm at clip_mult * sqrt(128)")
    g.add_argument("--raw-match", choices=["rms", "kl", "fixed"], default="kl",
                   help="raw noise: per-tensor RMS of theta-induced weight change (rms), then rescaled to the same functional KL (kl)")
    g.add_argument("--raw-sigma", type=float, default=None, help="--raw-match fixed: uniform raw noise std")
    g.add_argument("--fail-score", type=float, default=0.0)
    g.add_argument("--elitist", action=argparse.BooleanOptionalAction, default=True,
                   help="elite pull + centre rollback guard (--no-elitist = plain antithetic ES)")
    g.add_argument("--elite-pull", type=float, default=0.25, help="pull fraction toward the mean of the round's elites")
    g.add_argument("--elite-k", type=int, default=2, help="elites = top-k valid candidates scoring above the centre")
    g.add_argument("--rollback", action=argparse.BooleanOptionalAction, default=True,
                   help="restore the best centre when the centre's score collapses (needs --elitist)")
    g.add_argument("--rollback-frac", type=float, default=0.5, help="collapse = centre < frac * previous centre score")
    g.add_argument("--rollback-min-score", type=float, default=1.5, help="guard only arms once the centre scored >= this")
    g.add_argument("--rollback-damp", type=float, default=0.7, help="lr multiplier applied on each rollback")
    # Theta
    g = ap.add_argument_group("theta")
    g.add_argument("--theta-model", default="theta-200M", help="theta-200M | theta-1B | theta-3B | local path")
    g.add_argument("--theta-dtype", choices=["bf16", "fp32"], default="bf16")
    g.add_argument("--decode-batch", type=int, default=32, help="Theta windows per decoder call")
    g.add_argument("--lape-backend", choices=["store", "local", "hf"], default="store",
                   help="store: Theta's bundled LAPE only; local/hf: embed missing keys with Qwen3-Embedding-8B")
    g.add_argument("--theta-description", default=None, help="optional decoder description text (needs local/hf backend)")
    # generator
    g = ap.add_argument_group("generator")
    g.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    g.add_argument("--lora-r", type=int, default=16)
    g.add_argument("--lora-alpha", type=float, default=32.0)
    g.add_argument("--lora-targets", default="k_proj,v_proj")
    g.add_argument("--lora-layers", default="all")
    g.add_argument("--lora-seed", type=int, default=0)
    g.add_argument("--init-adapter", default=None, help="start from an existing PEFT adapter directory")
    g.add_argument("--prompt-preset", choices=sorted(PROMPTS), default="botanical")
    g.add_argument("--prompt", default=None)
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--top-p", type=float, default=0.95)
    g.add_argument("--max-new-tokens", type=int, default=1536)
    g.add_argument("--gen-batch", type=int, default=64)
    # judge / render
    g = ap.add_argument_group("judge")
    g.add_argument("--judge", choices=["vlm", "heuristic"], default="vlm")
    g.add_argument("--judge-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    g.add_argument("--aesthetic", choices=sorted(AESTHETICS), default="botanical")
    g.add_argument("--judge-batch", type=int, default=8)
    g.add_argument("--json-weight", type=float, default=0.5)
    g.add_argument("--frames", type=int, default=60)
    g.add_argument("--render-timeout", type=float, default=8.0)
    a = ap.parse_args(argv)
    a.sigma = a.sigma if str(a.sigma) == "auto" else float(a.sigma)
    if a.dry_run:
        dflt = {"rounds": 12, "pairs": 8, "center_samples": 2, "frames": 60}
        small = {"rounds": 4, "pairs": 4, "center_samples": 1, "frames": 5}
        for k, v in small.items():
            if getattr(a, k) == dflt[k]:
                setattr(a, k, v)
        a.judge = "heuristic"
    if a.run_dir is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        a.run_dir = f"runs/{'dry-' if a.dry_run else ''}{a.space}-{a.aesthetic}-{stamp}"
    return a


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


class Experiment:
    def __init__(self, args: argparse.Namespace) -> None:
        self.a = args
        self.t_start = time.time()
        self.run = Path(args.run_dir)
        self.run.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.set_num_threads(max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))))
        self.prompt = args.prompt or PROMPTS[args.prompt_preset]
        self.K = 2 * args.pairs
        self.n_slots = 1 + self.K
        self.state_path = self.run / "state.pt"
        self.codec = None
        self.calib: dict = {}

    # ----------------------------------------------------------------- setup
    def setup(self) -> None:
        a = self.a
        spec = LoRASpec(r=a.lora_r, alpha=a.lora_alpha, targets=tuple(t.strip() for t in a.lora_targets.split(",")),
                        layers=LoRASpec.parse_layers(a.lora_layers))
        if a.dry_run:
            from generator import ProceduralGenerator

            spec = LoRASpec(r=4, alpha=8.0, targets=spec.targets, layers=None)
            self.gen = ProceduralGenerator(spec, self.n_slots, device="cpu", temperature=a.temperature, seed=a.seed)
        else:
            from generator import CodeGenerator

            log(f"loading generator {a.base_model}")
            self.gen = CodeGenerator(a.base_model, spec, self.n_slots, device=str(self.device),
                                     max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_p=a.top_p,
                                     gen_batch=a.gen_batch)
        bank = self.gen.bank
        self.w0 = (bank.load_peft_adapter(a.init_adapter) if a.init_adapter else bank.peft_init(a.lora_seed)).to(self.device)
        if hasattr(self.gen, "w_ref"):
            self.gen.w_ref = self.w0.float().cpu()
        self.calib["lora"] = {"n_params": bank.n_params, "n_modules": len(bank.entries), "r": spec.r,
                              "targets": list(spec.targets), "theta_tokens": theta_token_count(bank.shapes())}
        log(f"LoRA: {bank.n_params:,} params in {len(bank.entries)} modules -> {self.calib['lora']['theta_tokens']:,} Theta tokens")

        if a.space == "theta" or (a.space == "raw" and not self.state_path.exists()):
            self._setup_theta(spec)  # raw space needs Theta only to calibrate its matched noise scale
            self._resolve_sigma()
        if a.space == "raw":
            self._setup_raw_scale()
            self._free_theta()

        log("starting renderer")
        self.renderer = P5Renderer(frames=a.frames, timeout_s=a.render_timeout, soft_timeout_s=min(4.0, a.render_timeout / 2))
        self.renderer.start()
        if a.judge == "vlm":
            from judge import VLMJudge

            log(f"loading judge {a.judge_model}")
            self.judge = VLMJudge(a.judge_model, device=str(self.device), aesthetic=a.aesthetic,
                                  batch_size=a.judge_batch, json_weight=a.json_weight)
        else:
            from judge import HeuristicJudge

            self.judge = HeuristicJudge(aesthetic=a.aesthetic)
        if torch.cuda.is_available():
            log(f"GPU memory allocated: {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    def _setup_theta(self, spec: LoRASpec) -> None:
        from theta_codec import (ThetaLoRACodec, lape_prompts, load_theta_pipeline, missing_lape_keys,
                                 random_lape, random_theta_pipeline)

        a = self.a
        bank = self.gen.bank
        ref_sd = bank.state_dict_from_flat(self.w0)
        lape, description = None, None
        if a.dry_run:
            pipe = random_theta_pipeline(seed=a.seed)
            lape = random_lape(ref_sd)
            name = "random-theta-d128-L2"
        else:
            log(f"loading Theta {a.theta_model} ({a.theta_dtype})")
            pipe = load_theta_pipeline(a.theta_model, self.device, a.theta_dtype)
            name = a.theta_model
            missing = missing_lape_keys(pipe, ref_sd)
            embedder = None
            if missing or a.theta_description:
                if a.lape_backend == "store":
                    raise SystemExit(f"{len(missing)} LoRA keys have no LAPE vector in Theta's store "
                                     f"(e.g. {missing[:2]}); rerun with --lape-backend local|hf, or a "
                                     "description needs a backend too")
                from lape_embed import LapeEmbedder

                embedder = LapeEmbedder(a.lape_backend, self.run.parent / ".lape_cache", device=str(self.device))
            if missing:
                log(f"embedding {len(missing)} missing LAPE keys with Qwen3-Embedding-8B ({a.lape_backend})")
                lape = dict(zip(missing, embedder.embed(lape_prompts(ref_sd, missing)), strict=True))
            if a.theta_description:
                description = embedder.embed([a.theta_description])[0]
            log(f"LAPE: {len(ref_sd) - len(missing)}/{len(ref_sd)} keys resolved from Theta's bundled store")
        t = time.time()
        self.codec = ThetaLoRACodec(pipe, ref_sd, self.device, lape=lape, description=description,
                                    decode_batch=a.decode_batch, model_name=name)
        self.codec.set_anchor(a.latent_constraint, a.clip_mult)
        rec = self.codec.reconstruction_report()
        a_keys = [v["rel_err"] for k, v in rec.items() if k.endswith("lora_A.weight")]
        self.calib["theta"] = {
            "model": name, "windows": self.codec.n_windows, "tokens": self.codec.n_tokens, "latent_dims": self.codec.dim,
            "encode_s": round(time.time() - t, 2), "z0_token_norm": self.codec.token_norm_stats(),
            "recon_rel_err_lora_A_mean": sum(a_keys) / max(1, len(a_keys)),
        }
        t = time.time()
        X = self.codec.x0[None].repeat(self.K, 1)
        self.codec.weights(X)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.calib["theta"]["decode_population_s"] = round(time.time() - t, 3)
        log(f"Theta: {self.codec.n_windows} windows / {self.codec.n_tokens:,} tokens / {self.codec.dim:,} latent dims; "
            f"decode of {self.K} candidates {self.calib['theta']['decode_population_s']}s; "
            f"|z0| per token {self.calib['theta']['z0_token_norm']['mean']:.2f} (prior {self.codec.prior_radius:.2f})")

    def _theta_probe_kl(self, sigma: float | None = None, n_probe: int = 4) -> float:
        a = self.a
        sigma = a.sigma if sigma is None else sigma
        g = torch.Generator(device=self.device).manual_seed(4321)
        eps = torch.randn(n_probe, self.codec.dim, generator=g, device=self.device)
        X = self.codec.project(self.codec.x0[None] + sigma * eps, a.latent_constraint, a.clip_mult)
        self.gen.bank.set_slots(self.codec.weights(X), start=1)
        return float(sum(self.gen.kl_to_base(self._kl_text(), list(range(1, n_probe + 1)))) / n_probe)

    def _resolve_sigma(self) -> None:
        """--sigma auto: geometric bisection of the theta noise scale to a target functional KL."""
        a = self.a
        if self.state_path.exists():
            st = torch.load(self.state_path, map_location="cpu", weights_only=False)
            if st.get("calib", {}).get("sigma") is not None:
                a.sigma = st["calib"]["sigma"]
                return
        if a.sigma != "auto":
            self.calib["sigma"] = a.sigma
            self.calib["sigma_kl"] = self._theta_probe_kl(a.sigma)
            return
        lo, hi, trace = math.log(0.02), math.log(8.0), []
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            kl = self._theta_probe_kl(math.exp(mid))
            trace.append((round(math.exp(mid), 4), kl))
            lo, hi = (mid, hi) if kl < a.target_kl else (lo, mid)
        a.sigma = round(math.exp(0.5 * (lo + hi)), 4)
        self.calib["sigma"] = a.sigma
        self.calib["sigma_kl"] = self._theta_probe_kl(a.sigma)
        self.calib["sigma_search"] = trace
        log(f"sigma auto -> {a.sigma} (KL {self.calib['sigma_kl']:.4f} nats/token, target {a.target_kl})")

    def _kl_text(self) -> str:
        if not hasattr(self, "_kl_text_cache"):
            if hasattr(self.gen, "chat"):
                base = self.gen.generate(self.prompt, [None], [12345], max_new_tokens=192)[0]
                self._kl_text_cache = self.gen.chat(self.prompt) + base
            else:
                self._kl_text_cache = self.prompt
        return self._kl_text_cache

    def _setup_raw_scale(self) -> None:
        a = self.a
        if self.state_path.exists():
            return  # scale restored from state
        if a.raw_match == "fixed":
            if a.raw_sigma is None:
                raise SystemExit("--raw-match fixed needs --raw-sigma")
            self.raw_scale = torch.full((self.gen.bank.n_params,), a.raw_sigma, device=self.device)
        else:
            self.raw_scale = self.codec.induced_delta_rms(a.sigma, n_probe=4, constraint=a.latent_constraint, clip_mult=a.clip_mult).clone()
            if a.raw_match == "kl":
                target = self.calib["sigma_kl"]
                lo, hi = math.log(0.05), math.log(20.0)
                for _ in range(8):
                    mid = 0.5 * (lo + hi)
                    kl = self._raw_probe_kl(math.exp(mid))
                    lo, hi = (mid, hi) if kl < target else (lo, mid)
                c = math.exp(0.5 * (lo + hi))
                self.raw_scale *= c
                self.calib["raw_kl_match"] = {"theta_kl": target, "multiplier": c}
        s = self.raw_scale
        self.calib["raw_scale"] = {"mode": a.raw_match, "mean": float(s.mean()), "min": float(s.min()), "max": float(s.max())}
        log(f"raw-space noise scale ({a.raw_match}): mean {float(s.mean()):.2e} [{float(s.min()):.2e}, {float(s.max()):.2e}]")

    def _raw_probe_kl(self, mult: float, n_probe: int = 4) -> float:
        g = torch.Generator(device=self.device).manual_seed(4321)
        eps = torch.randn(n_probe, self.gen.bank.n_params, generator=g, device=self.device)
        self.gen.bank.set_slots(self.w0 + mult * self.raw_scale * eps, start=1)
        return float(sum(self.gen.kl_to_base(self._kl_text(), list(range(1, n_probe + 1)))) / n_probe)

    def _free_theta(self) -> None:
        self.codec = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------- state
    def init_state(self) -> None:
        a = self.a
        cfg = ESConfig(n_pairs=a.pairs, sigma=a.sigma if a.space == "theta" else 1.0, lr=a.lr,
                       lr_min_frac=a.lr_min_frac, sigma_decay=a.sigma_decay, momentum=a.momentum,
                       shaping=a.shaping, seed=a.seed, rounds=a.rounds,
                       elite_pull=a.elite_pull if a.elitist else 0.0, elite_k=a.elite_k,
                       rollback=bool(a.elitist and a.rollback), rollback_frac=a.rollback_frac,
                       rollback_min_score=a.rollback_min_score, rollback_damp=a.rollback_damp)
        self.start_round = 0
        self.best = {"score": -1.0}
        self.best_center = None
        self.best_center_score = float("-inf")  # evaluated score of best_center (centre mean or candidate mean)
        if a.space == "theta":
            self.center = self.codec.x0.clone()
            self.best_center = self.center.clone()
            self.es = AntitheticES(cfg, self.codec.dim, self.device)
        elif a.space == "raw":
            self.center = self.w0.clone()
            self.best_center = self.center.clone()
            self.es = AntitheticES(cfg, self.gen.bank.n_params, self.device, scale=getattr(self, "raw_scale", None))
        else:
            self.center, self.es = None, None
        if self.state_path.exists():
            st = torch.load(self.state_path, map_location="cpu", weights_only=False)
            if st["space"] != a.space:
                raise SystemExit(f"{self.run} holds a {st['space']} run; refusing to resume as {a.space}")
            self.start_round = st["round_done"] + 1
            self.best = st["best"]
            if self.es is not None:
                self.center = st["center"].to(self.device)
                bc = st.get("best_center")
                self.best_center = (bc if bc is not None else st["center"]).to(self.device)
                self.best_center_score = st.get("best_center_score", st["best"].get("score", float("-inf")))
                self.es.load_state_dict(st["es"])
            self.calib = st.get("calib", self.calib)
            log(f"resuming {self.run} at round {self.start_round}")
        write_json(self.run / "config.json", {**vars(a), "prompt_text": self.prompt, "device": str(self.device),
                                              "generator_name": getattr(self.gen, "model_name", a.base_model)})

    def save_state(self, t: int) -> None:
        atomic_save({
            "space": self.a.space, "round_done": t, "best": self.best, "calib": self.calib,
            "center": None if self.center is None else self.center.cpu(),
            "best_center": None if self.best_center is None else self.best_center.cpu(),
            "best_center_score": self.best_center_score,
            "es": None if self.es is None else self.es.state_dict(),
        }, self.state_path)
        save_x = self.best_center if self.best_center is not None else self.center
        if self.a.space == "theta":
            self.codec.save_delta(self.run / "delta_z.pt", save_x,
                                  meta={"round": t, "best_score": self.best.get("score"),
                                        "best_center_score": self.best_center_score, "lora": self.calib["lora"],
                                        "base_model": self.a.base_model,
                                        "w0_source": self.a.init_adapter or f"peft_init(seed={self.a.lora_seed})"})
        elif self.a.space == "raw":
            torch.save({"format": "theta-p5-delta-w/v1", "space": "raw", "delta": (save_x - self.w0).cpu(),
                        "keys": self.gen.bank.keys(), "round": t, "best_score": self.best.get("score"),
                        "best_center_score": self.best_center_score},
                       self.run / "delta_w.pt")

    # ------------------------------------------------------------- weights
    def center_weights(self, x: torch.Tensor | None = None) -> torch.Tensor:
        src = self.center if x is None else x
        if self.a.space == "theta":
            return self.codec.weights(self.codec.project(src[None], self.a.latent_constraint, self.a.clip_mult))[0]
        return src

    def population_weights(self, t: int) -> tuple[torch.Tensor, list[tuple[int, int]], dict]:
        a = self.a
        tm = {}
        pop, labels = self.es.population(self.center, t)
        t0 = time.time()
        if a.space == "theta":
            X = self.codec.project(torch.cat([self.center[None], pop]), a.latent_constraint, a.clip_mult)
            W = self.codec.weights(X)
        else:
            W = torch.cat([self.center[None], pop])
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        tm["decode"] = time.time() - t0
        dW = (W[1:] - W[:1]).norm(dim=1)
        tm["dW_norm_mean"] = float(dW.mean())
        tm["dW_center_norm"] = float((W[0] - self.w0).norm())
        return W, labels, tm

    def evaluate(self, rows: list, seeds: list[int], meta: list[dict], rdir: Path, tm: dict, round_idx: int = -1) -> list[dict]:
        """Generate (one batched call) -> extract -> render -> judge. Slots must already hold the weights."""
        a = self.a
        rdir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        texts = self.gen.generate(self.prompt, rows, seeds)
        tm["generate"] = time.time() - t0

        t0 = time.time()
        recs = []
        for text, seed, m in zip(texts, seeds, meta, strict=True):
            name = m.get("name") or f"{m['role']}{m['cand'] if m['cand'] >= 0 else ''}_s{m['sample']}"
            (rdir / f"{name}.txt").write_text(text)
            ex = extract_code(text)
            (rdir / f"{name}.js").write_text(ex.code)
            if not ex.ok:
                rr = {"ok": False, "failure": "no_code", "png": None, "errors": [], "stats": {}, "frames": 0, "elapsed": 0.0}
            else:
                rr = self.renderer.render(ex.code, rdir / f"{name}.png", seed=seed, extract_method=ex.method).to_json()
            recs.append({"round": round_idx, "name": name, "seed": seed, **m, "extract": ex.method, "render": rr,
                         "js": str((rdir / f"{name}.js").relative_to(self.run)),
                         "png": str(Path(rr["png"]).relative_to(self.run)) if rr.get("png") else None,
                         "n_chars": len(text)})
        tm["render"] = time.time() - t0

        t0 = time.time()
        ok_idx = [i for i, r in enumerate(recs) if r["render"]["ok"]]
        if ok_idx:
            imgs = [Image.open(self.run / recs[i]["png"]) for i in ok_idx]
            results = self.judge.score(imgs)
            for i, jr in zip(ok_idx, results, strict=True):
                recs[i].update(score=jr.score, criteria=jr.criteria, rationale=jr.rationale,
                               expected_overall=jr.expected_overall, judge_raw=jr.raw, parse_ok=jr.parse_ok)
        for r in recs:
            if "score" not in r:
                r.update(score=a.fail_score, failure=r["render"]["failure"] or "render_failed")
            else:
                r["failure"] = None
        tm["judge"] = time.time() - t0
        return recs

    # --------------------------------------------------------------- round
    def run_round(self, t: int) -> dict:
        a = self.a
        rdir = self.run / "rounds" / f"r{t:03d}"
        rdir.mkdir(parents=True, exist_ok=True)
        rows, seeds, meta = [], [], []
        tm: dict[str, float] = {}
        if a.space == "best_of_n":
            for k in range(self.K):
                for s in range(a.samples):
                    rows.append(None)
                    seeds.append(a.seed * 1_000_003 + t * 1009 + 101 + k * a.samples + s)
                    meta.append({"role": "cand", "cand": k, "pair": k // 2, "sign": 0, "sample": s})
        else:
            W, labels, tm = self.population_weights(t)
            self.gen.bank.set_slots(W)
            for s in range(a.center_samples):
                rows.append(0)
                seeds.append(a.seed * 1_000_003 + t * 1009 + s)
                meta.append({"role": "center", "cand": -1, "pair": -1, "sign": 0, "sample": s})
            for k, (pair, sign) in enumerate(labels):
                for s in range(a.samples):
                    rows.append(1 + k)
                    seeds.append(a.seed * 1_000_003 + t * 1009 + s)  # CRN across candidates
                    meta.append({"role": "cand", "cand": k, "pair": pair, "sign": sign, "sample": s})

        recs = self.evaluate(rows, seeds, meta, rdir, tm, round_idx=t)

        cand_scores = [0.0] * self.K
        for k in range(self.K):
            ss = [r["score"] for r in recs if r["role"] == "cand" and r["cand"] == k]
            cand_scores[k] = sum(ss) / len(ss)
        cand_valid = [all(not r["failure"] for r in recs if r["role"] == "cand" and r["cand"] == k) for k in range(self.K)]
        center_scores = [r["score"] for r in recs if r["role"] == "center"]
        center_score = sum(center_scores) / len(center_scores) if center_scores else None

        step = None
        best_rec = max(recs, key=lambda r: r["score"])
        if best_rec["score"] > self.best["score"]:  # best single sketch (report)
            self.best = {"score": best_rec["score"], "round": t, "name": best_rec["name"], "png": best_rec["png"], "js": best_rec["js"]}
        if self.es is not None:
            self._update_best_center(t, cand_scores, cand_valid, center_score)
            self.center, step = self.es.step(self.center, t, cand_scores, center_score=center_score,
                                             valid=cand_valid, fallback=self.best_center)

        srt = sorted(cand_scores)
        summary = {
            "round": t, "space": a.space,
            "center_score": center_score,
            "best_center_score": None if self.es is None or self.best_center_score == float("-inf") else self.best_center_score,
            "pop_best": srt[-1], "pop_median": srt[len(srt) // 2], "pop_mean": sum(srt) / len(srt),
            "pop_scores": cand_scores,
            "fail_rate": sum(1 for r in recs if r["failure"]) / len(recs),
            "failures": {f: sum(1 for r in recs if r["failure"] == f) for f in {r["failure"] for r in recs if r["failure"]}},
            "best_so_far": self.best["score"],
            "es": asdict(step) if step else None,
            "timings": {k: round(v, 3) if isinstance(v, float) else v for k, v in tm.items()},
            "elapsed_total_min": round((time.time() - self.t_start) / 60, 2),
        }
        write_json(rdir / "records.json", recs)
        with open(self.run / "journal.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        return summary

    def _update_best_center(self, t: int, cand_scores: list[float], cand_valid: list[bool], center_score: float | None) -> None:
        """best_center = whichever latent scored highest so far: the evaluated centre (mean over its samples)
        or a valid candidate (mean over its CRN samples). This is what delta_z.pt / adapter_final save."""
        options = []
        if center_score is not None:
            options.append((center_score, None))
        options += [(cand_scores[k], k) for k in range(self.K) if cand_valid[k]]
        if not options:
            return
        score, k = max(options, key=lambda o: o[0])
        if score > self.best_center_score:
            self.best_center_score = float(score)
            self.best_center = self.center.clone() if k is None else self.es.population(self.center, t)[0][k].clone()

    # ----------------------------------------------------------------- main
    def finish(self) -> None:
        import report

        if self.es is not None:
            w = self.center_weights(self.best_center if self.best_center is not None else self.center)
            self.gen.bank.save_peft_adapter(w, self.run / "adapter_final", self.a.base_model,
                                            extra={"space": self.a.space, "rounds": self.a.rounds, "calib": self.calib})
        report.build(self.run)
        log(f"report: {self.run / 'report.html'}")

    def main(self) -> int:
        try:
            return self._main()
        finally:
            if getattr(self, "renderer", None) is not None:
                self.renderer.close()

    def _already_complete(self) -> bool:
        if not self.state_path.exists() or not (self.run / "report.html").exists():
            return False
        st = torch.load(self.state_path, map_location="cpu", weights_only=False)
        return st["space"] == self.a.space and st["round_done"] >= self.a.rounds - 1

    def _main(self) -> int:
        if self._already_complete():
            log(f"{self.run} already has {self.a.rounds} rounds; nothing to do")
            return 0
        self.setup()
        self.init_state()
        write_json(self.run / "calibration.json", self.calib)
        import report

        for t in range(self.start_round, self.a.rounds):
            if self.a.time_budget_min and (time.time() - self.t_start) / 60 > self.a.time_budget_min:
                log(f"time budget reached before round {t}; state saved, exit {EXIT_TIME_BUDGET} to resume")
                return EXIT_TIME_BUDGET
            s = self.run_round(t)
            self.save_state(t)
            es = s["es"] or {}
            log(f"round {t:3d} | centre {s['center_score'] if s['center_score'] is not None else float('nan'):5.2f} | "
                f"pop best {s['pop_best']:5.2f} med {s['pop_median']:5.2f} | fail {s['fail_rate']:.0%} | "
                f"|a| {es.get('grad_signal', 0):.2f} step {es.get('step_norm', 0):.3g} | "
                + (f"elite {es['n_elite']} | " if es.get("n_elite") else "")
                + (f"ROLLBACK -> best centre ({s['best_center_score']:.2f}), lr x{es['lr_mult']:.2f} | " if es.get("rolled_back") else "")
                + " ".join(f"{k} {v:.1f}s" for k, v in s["timings"].items() if k in ("decode", "generate", "render", "judge")))
            try:
                report.build(self.run)
            except Exception as e:  # report is cosmetic; never kill a run over it
                log(f"report failed: {e!r}")
        self.finish()
        return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    return Experiment(args).main()


if __name__ == "__main__":
    sys.exit(main())
