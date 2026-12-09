"""2D latent grid sweep: z(α, β) = z0 + α·Δz_A + β·Δz_B  ->  latent_grid.json + explorer.html

Two evolved deltas span a plane. Every grid point is residual-decoded by Theta
(w = w0 + dec(z) - dec(z0)), loaded into one LoRA-bank slot, and the whole grid is generated
in one batched greedy ``generate`` on the neutral prompt, so every visual change comes from
the weights. The same (α, β) can also be swept in raw LoRA space (w = w0 + α·Δw_A + β·Δw_B).
Every point is rendered headlessly; PNG + JPEG thumbnail + JS + metadata go to
``latent_grid.json``, and ``explorer.html`` is built next to it.

    # two prompt-blind runs (see theta-p5-sweep.sbatch), then:
    python sweep_2d.py --delta-a runs/T-sumie-theta --delta-b runs/T-crt-theta \
        --raw-a runs/T-sumie-raw --raw-b runs/T-crt-raw --out runs/T-explorer

    # CPU demo in seconds: real tiny Theta + LoRA bank, procedural sketch family, real Chromium
    python sweep_2d.py --dry-run --out runs/dryrun-explorer
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from PIL import Image

FORMAT = "theta-p5-latent-grid/v1"
DEFAULT_AXIS = "0,0.25,0.5,0.75,1,1.25"
NEUTRAL_PROMPT = "Write a p5.js sketch that draws a flower."
RENDER_SEED = 424242
STYLE_NAMES = {
    "sumie": ("Japanese Sumi-e Ink Wash", "Sumi-e"),
    "crt": ("Retro Neon CRT Wireframe", "Neon CRT"),
    "stained_glass": ("Cathedral Stained Glass", "Stained glass"),
    "risograph": ("Risograph Print", "Risograph"),
    "botanical": ("Botanical Study", "Botanical"),
    "indian": ("Indian Block-Print & Kalamkari", "Indian"),
    "japanese": ("Japanese Sumi-e Ink Wash", "Japanese"),
    "moroccan": ("Moroccan Zellige Mosaic", "Moroccan"),
    "dutch": ("Dutch Delft Blue Porcelain", "Dutch"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------ grid math
def parse_axis(text: str) -> list[float]:
    """'0,0.25,0.5' or 'lo:hi:n' (n evenly spaced, inclusive) -> sorted unique floats."""
    text = str(text).strip()
    if ":" in text:
        lo, hi, n = text.split(":")
        lo, hi, n = float(lo), float(hi), int(n)
        if n < 2:
            raise ValueError("an axis needs at least 2 points")
        vals = [round(lo + (hi - lo) * k / (n - 1), 6) for k in range(n)]
    else:
        vals = [float(x) for x in text.split(",") if x.strip()]
    vals = sorted(set(vals))
    if len(vals) < 2:
        raise ValueError(f"axis {text!r} needs at least 2 distinct values")
    return vals


def grid_points(alphas: list[float], betas: list[float]) -> list[dict]:
    """β-major list of grid points; i indexes α, j indexes β, index = j * len(alphas) + i."""
    return [{"i": i, "j": j, "alpha": float(a), "beta": float(b), "name": f"a{i}_b{j}"}
            for j, b in enumerate(betas) for i, a in enumerate(alphas)]


def grid_index(alphas: list[float], i: int, j: int) -> int:
    return j * len(alphas) + i


def nearest_cell(alphas: list[float], betas: list[float], a: float, b: float) -> tuple[int, int]:
    return (min(range(len(alphas)), key=lambda k: abs(alphas[k] - a)),
            min(range(len(betas)), key=lambda k: abs(betas[k] - b)))


def anchor_cells(alphas: list[float], betas: list[float]) -> dict[str, tuple[int, int]]:
    """Named anchors that lie exactly on the grid (Base, Style A, Style B, Hybrid, Extrapolate)."""
    out = {}
    want = {"base": (0.0, 0.0), "style_a": (1.0, 0.0), "style_b": (0.0, 1.0), "hybrid": (1.0, 1.0)}
    for name, (a, b) in want.items():
        if a in alphas and b in betas:
            out[name] = (alphas.index(a), betas.index(b))
    if max(alphas) > 1 or max(betas) > 1:
        out["extrapolate"] = (len(alphas) - 1, len(betas) - 1)
    return out


def plane_coefficients(dW: torch.Tensor, dA: torch.Tensor, dB: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Least-squares (a, b) with dW ≈ a·dA + b·dB per row, and the relative off-plane residual."""
    M = torch.stack([dA, dB]).double()  # (2, n)
    G = M @ M.T
    coef = torch.linalg.solve(G, M @ dW.double().T).T  # (K, 2)
    resid = dW.double() - coef @ M
    n = dW.double().norm(dim=1)
    off = torch.where(n > 1e-9, resid.norm(dim=1) / n.clamp_min(1e-12), torch.zeros_like(n))
    return coef.float(), off.float()


def product_nonlinearity(segments, W: torch.Tensor, w0: torch.Tensor, wA: torch.Tensor, wB: torch.Tensor,
                         coords: list[tuple[float, float]]) -> torch.Tensor:
    """Relative deviation of the *effective* adapter ΔW = B·A from the linear blend of the endpoints.

    For each LoRA module, E(w) = B(w) A(w) - B0 A0 and lin = α·E(w_A) + β·E(w_B);
    returns sqrt(Σ‖E(w) - lin‖²) / max(sqrt(Σ‖E(w)‖²), sqrt(Σ‖lin‖²)) per row.
    """
    c = torch.tensor(coords, dtype=torch.float32, device=W.device)
    num = torch.zeros(W.shape[0], device=W.device)
    den_e = torch.zeros_like(num)
    den_l = torch.zeros_like(num)
    segs = list(segments)
    for (ka, oa, na, sa), (kb, ob, nb, sb) in zip(segs[0::2], segs[1::2], strict=True):
        assert ka.endswith("lora_A.weight") and kb.endswith("lora_B.weight")

        def prod(V):
            V = V.reshape(-1, V.shape[-1]) if V.dim() > 1 else V[None]
            A = V[:, oa : oa + na].reshape(-1, *sa)
            Bm = V[:, ob : ob + nb].reshape(-1, *sb)
            return torch.bmm(Bm, A)

        P0 = prod(w0)[0]
        E = prod(W) - P0
        EA, EB = prod(wA)[0] - P0, prod(wB)[0] - P0
        lin = c[:, 0, None, None] * EA + c[:, 1, None, None] * EB
        num += (E - lin).pow(2).sum((1, 2))
        den_e += E.pow(2).sum((1, 2))
        den_l += lin.pow(2).sum((1, 2))
    den = torch.maximum(den_e, den_l).sqrt().clamp_min(1e-12)
    out = num.sqrt() / den
    return torch.where(den_e.sqrt() + den_l.sqrt() > 1e-9, out, torch.zeros_like(out))


# ------------------------------------------------------------------------------ rendering
def make_thumb(png: Path, out: Path, size: int = 384) -> Path:
    im = Image.open(png).convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, "JPEG", quality=86, optimize=True)
    return out


def _render_jobs(jobs: list[tuple[str, str, int]], frames: int, timeout_s: float) -> list[dict]:
    from renderer import P5Renderer

    out = []
    with P5Renderer(frames=frames, timeout_s=timeout_s, soft_timeout_s=min(6.0, timeout_s / 2)) as r:
        for code, png, seed in jobs:
            out.append(r.render(code, png, seed=seed).to_json())
    return out


def render_parallel(jobs: list[tuple[str, str, int]], workers: int, frames: int = 60, timeout_s: float = 12.0) -> list[dict]:
    """Render (code, png, seed) jobs with up to ``workers`` independent Chromium processes."""
    workers = max(1, min(workers, len(jobs)))
    if workers == 1:
        return _render_jobs(jobs, frames, timeout_s)
    chunks = [jobs[k::workers] for k in range(workers)]
    import multiprocessing as mp

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:
        parts = list(ex.map(_render_jobs, chunks, [frames] * workers, [timeout_s] * workers))
    res: list[dict] = [None] * len(jobs)  # type: ignore[list-item]
    for k, part in enumerate(parts):
        for n, rr in enumerate(part):
            res[k + n * workers] = rr
    return res


# ------------------------------------------------------------------------------ manifest
def style_meta(key: str | None, name: str | None = None, source: str | None = None) -> dict:
    full, short = STYLE_NAMES.get(key or "", (key or "Style", key or "Style"))
    return {"key": key, "name": name or full, "short": short if not name else name.split(" ")[0], "source": source}


def validate_manifest(m: dict) -> None:
    """Raise ValueError if ``m`` is not a well-formed latent_grid manifest."""
    errs = []
    if m.get("format") != FORMAT:
        errs.append(f"format must be {FORMAT}")
    for k in ("alphas", "betas", "spaces", "points", "styles", "prompt", "decoding"):
        if k not in m:
            errs.append(f"missing key {k}")
    if errs:
        raise ValueError("; ".join(errs))
    A, B = m["alphas"], m["betas"]
    if A != sorted(A) or B != sorted(B) or len(set(A)) != len(A) or len(set(B)) != len(B):
        errs.append("axes must be strictly increasing")
    if not m["spaces"] or any(s not in ("theta", "raw") for s in m["spaces"]):
        errs.append(f"bad spaces {m['spaces']}")
    for ab in ("a", "b"):
        if "name" not in m["styles"].get(ab, {}):
            errs.append(f"styles.{ab}.name missing")
    for sp in m["spaces"]:
        pts = m["points"].get(sp)
        if pts is None:
            errs.append(f"no points for space {sp}")
            continue
        if len(pts) != len(A) * len(B):
            errs.append(f"{sp}: {len(pts)} points for a {len(A)}x{len(B)} grid")
        seen = set()
        for p in pts:
            for k in ("i", "j", "alpha", "beta", "code", "ok", "seed"):
                if k not in p:
                    errs.append(f"{sp} point missing {k}")
                    break
            else:
                if A[p["i"]] != p["alpha"] or B[p["j"]] != p["beta"]:
                    errs.append(f"{sp} point ({p['i']},{p['j']}) coordinates do not match the axes")
                seen.add((p["i"], p["j"]))
        if len(seen) != len(pts):
            errs.append(f"{sp}: duplicate grid cells")
    if errs:
        raise ValueError("; ".join(errs[:10]))


def write_outputs(manifest: dict, out: Path, p5_mode: str = "inline") -> tuple[Path, Path]:
    import explorer

    validate_manifest(manifest)
    mp = out / "latent_grid.json"
    mp.write_text(json.dumps(manifest, indent=1))
    html = explorer.build(mp, out / "explorer.html", p5_mode=p5_mode)
    return mp, html


def _point_record(p: dict, space: str, code: str, rr: dict, out: Path, png: Path, seed: int, **extra) -> dict:
    thumb = None
    if rr.get("png"):
        thumb = make_thumb(png, out / "thumbs" / f"{space}_{p['name']}.jpg").relative_to(out).as_posix()
    return {**p, "seed": seed, "code": code, "ok": bool(rr.get("ok")), "failure": rr.get("failure"),
            "errors": (rr.get("errors") or [])[:3], "png": png.relative_to(out).as_posix() if rr.get("png") else None,
            "thumb": thumb, "js": f"{space}/{p['name']}.js", **extra}


# ------------------------------------------------------------------------------ dry run
def dry_run(a: argparse.Namespace) -> dict:
    """Real tiny Theta + LoRA bank math on CPU; sketches from the procedural style family."""
    from dry_styles import StyleMix, flower_sketch
    from generator import tiny_causal_lm
    from judge import HeuristicJudge
    from lora_bank import LoRABank, LoRASpec
    from theta_codec import ThetaLoRACodec, latent_plane, random_lape, random_theta_pipeline

    out = Path(a.out)
    alphas, betas = parse_axis(a.alphas), parse_axis(a.betas)
    pts = grid_points(alphas, betas)
    C = [(p["alpha"], p["beta"]) for p in pts]
    torch.manual_seed(a.seed)

    bank = LoRABank(tiny_causal_lm(a.seed), LoRASpec(r=4, alpha=8.0), n_slots=len(pts), dtype=torch.float32)
    w0 = bank.peft_init(a.seed)
    ref_sd = bank.state_dict_from_flat(w0)
    codec = ThetaLoRACodec(random_theta_pipeline(seed=a.seed), ref_sd, "cpu", lape=random_lape(ref_sd),
                           model_name="random-theta-d128-L2")
    g = torch.Generator().manual_seed(a.seed + 11)
    dzA, dzB = 0.5 * torch.randn(codec.dim, generator=g), 0.5 * torch.randn(codec.dim, generator=g)
    log(f"dry run: tiny Qwen2 LoRA bank {bank.n_params:,} params -> random Theta {codec.n_tokens} tokens / {codec.dim:,} latent dims")

    # Theta plane: residual decode of z(α, β), written through the LoRA bank.
    t0 = time.time()
    bank.set_slots(codec.weights_at_grid(dzA, dzB, C))
    W_theta = bank.buf.float().clone()
    wA, wB = codec.weights_at_grid(dzA, dzB, [(1.0, 0.0), (0.0, 1.0)])
    dwA, dwB = wA - w0, wB - w0
    log(f"decoded {len(C)} latent grid points in {time.time() - t0:.2f}s")

    # Raw plane: endpoint deltas as raw ES would find them (same functional endpoint + the isotropic
    # noise raw-space search accumulates), blended linearly in raw LoRA coordinates.
    g = torch.Generator().manual_seed(a.seed + 23)
    nA, nB = torch.randn(bank.n_params, generator=g), torch.randn(bank.n_params, generator=g)
    rawA = dwA + a.raw_noise * dwA.norm() * nA / nA.norm()
    rawB = dwB + a.raw_noise * dwB.norm() * nB / nB.norm()
    bank.set_slots(latent_plane(w0, rawA, rawB, C))
    W_raw = bank.buf.float().clone()

    tracks = {}
    for space, W, eA, eB in (("theta", W_theta, wA, wB), ("raw", W_raw, w0 + rawA, w0 + rawB)):
        coef, off = plane_coefficients(W - w0, dwA, dwB)
        nonlin = product_nonlinearity(bank.segments(), W, w0, eA, eB, C)
        tracks[space] = (W, coef, off, nonlin)

    def mix_for(space: str, k: int, p: dict) -> StyleMix:
        W, coef, off, nonlin = tracks[space]
        ink, neon = (float(x) for x in coef[k].clamp(-0.2, 1.6))
        if space == "theta":
            glitch = 0.0  # dry-run assumption: Theta decodes stay on the weight manifold
        else:  # synthetic brittleness: off-plane energy grows with distance, plus ΔW cross terms
            reach = max(abs(p["alpha"]), abs(p["beta"]))
            glitch = min(1.0, float(off[k]) * 0.5 * reach ** 1.6 + 0.4 * float(nonlin[k]) * reach)
            glitch = 0.0 if reach == 0 else glitch
        return StyleMix(ink, neon, glitch, seed=7,
                        label=f"z(α={p['alpha']:.2f}, β={p['beta']:.2f}) · {'Theta latent' if space == 'theta' else 'raw LoRA'}")

    jobs, meta = [], []
    for space in ("theta", "raw"):
        (out / space).mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(pts):
            m = mix_for(space, k, p)
            code = flower_sketch(m)
            (out / space / f"{p['name']}.js").write_text(code)
            jobs.append((code, str(out / space / f"{p['name']}.png"), RENDER_SEED))
            meta.append((space, k, p, m))
    t0 = time.time()
    log(f"rendering {len(jobs)} sketches with {a.workers} Chromium workers")
    results = render_parallel(jobs, a.workers, frames=a.frames)
    log(f"rendered in {time.time() - t0:.1f}s ({sum(r['ok'] for r in results)}/{len(results)} ok)")

    judge = HeuristicJudge()
    points: dict[str, list[dict]] = {"theta": [], "raw": []}
    for (code, png, seed), rr, (space, k, p, m) in zip(jobs, results, meta, strict=True):
        W, coef, off, nonlin = tracks[space]
        score = judge.score([Image.open(png)])[0].score if rr.get("png") else None
        dnorm = float((p["alpha"] * dzA + p["beta"] * dzB).norm()) if space == "theta" else float((p["alpha"] * rawA + p["beta"] * rawB).norm())
        points[space].append(_point_record(
            p, space, code, rr, out, Path(png), seed,
            score=None if score is None else round(score, 3), delta_norm=round(dnorm, 4),
            dw_norm=round(float((W[k] - w0).norm()), 5), nonlinearity=round(float(nonlin[k]), 4),
            off_plane=round(float(off[k]), 4),
            mix={"ink": round(m.ink, 3), "neon": round(m.neon, 3), "glitch": round(m.glitch, 3)}))

    return {
        "format": FORMAT, "created": time.strftime("%Y-%m-%d %H:%M"), "dry_run": True,
        "prompt": NEUTRAL_PROMPT,
        "decoding": {"greedy": True, "temperature": 0, "seed": RENDER_SEED},
        "alphas": alphas, "betas": betas, "spaces": ["theta", "raw"],
        "styles": {"a": style_meta("sumie", source="synthetic Δz_A"), "b": style_meta("crt", source="synthetic Δz_B")},
        "anchors": {k: list(v) for k, v in anchor_cells(alphas, betas).items()},
        "models": {"generator": "procedural dry-run family (tiny Qwen2 LoRA bank)", "theta": codec.model_name},
        "notes": ("Dry run: real Theta residual decoding and LoRA-bank routing on a random tiny Theta + Qwen2; the sketch "
                  "is a procedural function of the decoded weights' coordinates in the (Δw_A, Δw_B) plane. Raw-track "
                  "glitch is synthetic (off-plane noise energy and B·A cross terms)."),
        "points": points,
    }


# ------------------------------------------------------------------------------ real sweep
def _resolve(path: str | None, fname: str) -> tuple[Path, dict] | None:
    if not path:
        return None
    p = Path(path)
    f = p / fname if p.is_dir() else p
    if not f.exists():
        raise SystemExit(f"{f} not found")
    cfg_path = f.parent / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    return f, cfg


_SAME = ("base_model", "lora_r", "lora_alpha", "lora_targets", "lora_layers", "lora_seed", "init_adapter", "dry_run")


def real_sweep(a: argparse.Namespace) -> dict:
    from run_ttt import Experiment, parse_args
    from theta_codec import latent_plane

    srcs = {k: _resolve(getattr(a, k), "delta_z.pt" if k.startswith("delta") else "delta_w.pt")
            for k in ("delta_a", "delta_b", "raw_a", "raw_b")}
    spaces = []
    if srcs["delta_a"] and srcs["delta_b"]:
        spaces.append("theta")
    if srcs["raw_a"] and srcs["raw_b"]:
        spaces.append("raw")
    if not spaces:
        raise SystemExit("need --delta-a/--delta-b (Theta) and/or --raw-a/--raw-b (raw LoRA)")
    cfgs = {k: v[1] for k, v in srcs.items() if v}
    ref_key = "delta_a" if "theta" in spaces else "raw_a"
    cfg = cfgs[ref_key]
    for k, c in cfgs.items():
        bad = [f for f in _SAME if f in c and f in cfg and c[f] != cfg[f]]
        if bad:
            raise SystemExit(f"{k} was evolved with a different generator/LoRA layout ({bad}); the plane is undefined")

    alphas, betas = parse_axis(a.alphas), parse_axis(a.betas)
    pts = grid_points(alphas, betas)
    C = [(p["alpha"], p["beta"]) for p in pts]
    out = Path(a.out)

    argv = ["--space", "theta" if "theta" in spaces else "raw", "--run-dir", str(out), "--seed", str(cfg.get("seed", 0))]
    if cfg.get("dry_run"):
        argv.append("--dry-run")
    args = parse_args(argv)
    skip = {"run_dir", "space", "dry_run", "device", "time_budget_min", "judge", "pairs", "temperature", "prompt_preset", "prompt"}
    for k, v in cfg.items():
        if hasattr(args, k) and k not in skip:
            setattr(args, k, v)
    args.temperature = 0.0  # greedy: the weights are the only source of variation
    args.prompt = a.prompt or cfg.get("prompt_text") or NEUTRAL_PROMPT
    args.judge = "heuristic"
    args.frames = a.frames
    args.pairs = max(1, math.ceil(len(pts) / 2))  # 1 + 2P >= grid points -> one slot per point
    if a.device:
        args.device = a.device
    need_theta = "theta" in spaces

    class SweepExperiment(Experiment):
        def _setup_theta(self, spec):
            if need_theta:
                super()._setup_theta(spec)

        def _resolve_sigma(self):  # no ES here: nothing to calibrate
            pass

        def _setup_raw_scale(self):
            pass

        def _free_theta(self):
            pass

    exp = SweepExperiment(args)
    exp.state_path = out / "__sweep_has_no_state__.pt"
    exp.setup()
    exp.prompt = args.prompt
    bank, w0 = exp.gen.bank, exp.w0
    log(f"sweeping {len(pts)} points × {spaces} | prompt {args.prompt!r} | greedy")

    points: dict[str, list[dict]] = {}
    try:
        for space in spaces:
            (out / space).mkdir(parents=True, exist_ok=True)
            if space == "theta":
                dA, dB = exp.codec.load_delta(srcs["delta_a"][0]), exp.codec.load_delta(srcs["delta_b"][0])
                t0 = time.time()
                W = exp.codec.weights_at_grid(dA, dB, C, args.latent_constraint, args.clip_mult)
                eA, eB = exp.codec.weights_at_grid(dA, dB, [(1.0, 0.0), (0.0, 1.0)], args.latent_constraint, args.clip_mult)
                dnorms = [float((al * dA + be * dB).norm()) for al, be in C]
                log(f"theta: decoded {len(C)} grid points in {time.time() - t0:.2f}s")
            else:
                blobs = [torch.load(srcs[k][0], map_location="cpu", weights_only=False) for k in ("raw_a", "raw_b")]
                for b in blobs:
                    if b.get("keys") and b["keys"] != bank.keys():
                        raise SystemExit("raw delta was saved for a different LoRA layout")
                dA, dB = (b["delta"].to(exp.device).float() for b in blobs)
                W = latent_plane(w0.float(), dA, dB, C)
                eA, eB = w0 + dA, w0 + dB
                dnorms = [float((al * dA + be * dB).norm()) for al, be in C]
            nonlin = product_nonlinearity(bank.segments(), W.float(), w0.float(), eA.float(), eB.float(), C)
            bank.set_slots(W)
            rows = list(range(len(pts)))
            seeds = [RENDER_SEED] * len(pts)
            meta = [{"role": "grid", "cand": k, "pair": -1, "sign": 0, "sample": 0, "name": f"{space}/{p['name']}",
                     "alpha": p["alpha"], "beta": p["beta"]} for k, p in enumerate(pts)]
            tm: dict = {}
            recs = exp.evaluate(rows, seeds, meta, out, tm)
            log(f"{space}: generate {tm['generate']:.1f}s render {tm['render']:.1f}s | "
                f"{sum(r['render']['ok'] for r in recs)}/{len(recs)} rendered ok")
            points[space] = []
            for k, (p, r) in enumerate(zip(pts, recs, strict=True)):
                code = (out / r["js"]).read_text()
                rr = {**r["render"], "png": str(out / r["png"]) if r.get("png") else None}
                points[space].append(_point_record(
                    p, space, code, rr, out, out / (r["png"] or f"{space}/{p['name']}.png"), RENDER_SEED,
                    score=round(r["score"], 3) if r.get("failure") is None else None, extract=r["extract"],
                    n_chars=r["n_chars"], delta_norm=round(dnorms[k], 4),
                    dw_norm=round(float((W[k].float() - w0.float()).norm()), 5), nonlinearity=round(float(nonlin[k]), 4)))
    finally:
        exp.renderer.close()

    ka = cfgs.get("delta_a", cfgs.get("raw_a", {})).get("aesthetic")
    kb = cfgs.get("delta_b", cfgs.get("raw_b", {})).get("aesthetic")
    return {
        "format": FORMAT, "created": time.strftime("%Y-%m-%d %H:%M"), "dry_run": bool(cfg.get("dry_run")),
        "prompt": args.prompt,
        "decoding": {"greedy": True, "temperature": 0, "seed": RENDER_SEED, "max_new_tokens": args.max_new_tokens},
        "alphas": alphas, "betas": betas, "spaces": spaces,
        "styles": {"a": style_meta(ka, a.name_a, str(srcs["delta_a" if "theta" in spaces else "raw_a"][0])),
                   "b": style_meta(kb, a.name_b, str(srcs["delta_b" if "theta" in spaces else "raw_b"][0]))},
        "anchors": {k: list(v) for k, v in anchor_cells(alphas, betas).items()},
        "models": {"generator": getattr(exp.gen, "model_name", args.base_model),
                   "theta": args.theta_model if need_theta else None},
        "sources": {k: str(v[0]) for k, v in srcs.items() if v},
        "points": points,
    }


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delta-a", help="Style A Theta run dir (or its delta_z.pt)")
    ap.add_argument("--delta-b", help="Style B Theta run dir (or its delta_z.pt)")
    ap.add_argument("--raw-a", help="Style A raw-space run dir (or its delta_w.pt), for the comparison track")
    ap.add_argument("--raw-b", help="Style B raw-space run dir (or its delta_w.pt)")
    ap.add_argument("--alphas", default=DEFAULT_AXIS, help="comma list or lo:hi:n")
    ap.add_argument("--betas", default=DEFAULT_AXIS, help="comma list or lo:hi:n")
    ap.add_argument("--prompt", default=None, help=f"generator prompt (default: the neutral {NEUTRAL_PROMPT!r})")
    ap.add_argument("--name-a", default=None, help="display name for style A (default: from the run's --aesthetic)")
    ap.add_argument("--name-b", default=None)
    ap.add_argument("--out", default=None, help="output dir (default runs/explorer-<stamp> or runs/dryrun-explorer)")
    ap.add_argument("--frames", type=int, default=60, help="p5 frames before the thumbnail is captured")
    ap.add_argument("--device", default=None)
    ap.add_argument("--p5", choices=["inline", "relative"], default="inline", help="embed p5.min.js or reference assets/")
    ap.add_argument("--dry-run", action="store_true", help="CPU demo: tiny real Theta + bank, procedural sketches")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1), help="dry run: parallel Chromium renderers")
    ap.add_argument("--raw-noise", type=float, default=0.8, help="dry run: synthetic raw-ES noise (relative to |Δw|)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = "runs/dryrun-explorer" if a.dry_run else f"runs/explorer-{time.strftime('%Y%m%d-%H%M%S')}"
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    manifest = dry_run(a) if a.dry_run else real_sweep(a)
    mp, html = write_outputs(manifest, out, a.p5)
    n = sum(len(v) for v in manifest["points"].values())
    ok = sum(p["ok"] for v in manifest["points"].values() for p in v)
    log(f"{ok}/{n} grid points rendered cleanly in {time.time() - t0:.1f}s")
    log(f"manifest: {mp}")
    log(f"explorer: {html.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
