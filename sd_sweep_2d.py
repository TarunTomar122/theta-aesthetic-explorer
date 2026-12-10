"""SD-Turbo 2D weight-space explorer + zero-shot OOD transfer for evolved Theta (and raw LoRA) deltas.

For every style pair (A, B) and every space:
    theta  w(α, β) = w0 + dec(z0 + α·Δz_A + β·Δz_B) - dec(z0)
    raw    w(α, β) = w0 + α·Δw_A + β·Δw_B
on an α × β grid (default 6 × 6 over 0 … 1.25), each rendered by one-step SD-Turbo from the SAME prompt
("a flower") and the SAME fixed latent noise, so every visual change comes from the weights. Each point is
saved as a 512×512 PNG + JPEG + thumbnail and scored by CLIP against both styles.

Zero-shot OOD transfer: the deltas evolved ONLY on flowers are applied to unseen subjects ("a bird",
"a house", "a mountain landscape", "a teapot") -> ood_grid.png (rows = subjects, columns = Default + cultures).

Everything lands in one standalone explorer.html (warm parchment editorial UI shared with explorer.py):
drag over the thumbnail map, Theta / Raw LoRA / Side-by-Side / Auto Walk, a style-pair switcher, the
evolution grids of every run and the OOD grid.

    python sd_sweep_2d.py --runs indian=runs/sd-indian-theta japanese=runs/sd-japanese-theta \
        --raw-runs indian=runs/sd-indian-raw japanese=runs/sd-japanese-raw --out runs/sd-explorer

    python sd_sweep_2d.py --dry-run --out runs/dry-sd-explorer      # CPU: evolves two tiny styles first
"""

from __future__ import annotations

import argparse
import html
import json
import sys
import time
from pathlib import Path

import torch

import sd_theta_ttt as sd
from explorer import TEMPLATE as P5_TEMPLATE
from explorer import _data_uri, _json_for_script, pairbar_html
from sweep_2d import parse_axis

FORMAT = "theta-sd-grid/v1"
DEFAULT_AXIS = "0,0.25,0.5,0.75,1,1.25"
OOD_SUBJECTS = {"bird": "a bird", "house": "a house", "mountain": "a mountain landscape", "teapot": "a teapot"}
SPACE_LABELS = {"theta": "Theta", "raw": "Raw LoRA"}
THUMB = 168


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------ inputs
def parse_labeled(items: list[str] | None) -> list[tuple[str | None, Path]]:
    out = []
    for it in items or []:
        label, sep, path = it.partition("=")
        out.append((label.strip(), Path(path)) if sep else (None, Path(it)))
    return out


def style_meta(key: str) -> dict:
    s = sd.STYLES.get(key)
    return {"key": key, "name": s["name"] if s else key, "short": s["short"] if s else key.title()}


def load_run(label: str | None, path: Path, space: str) -> dict:
    cfg = json.loads((path / "config.json").read_text())
    if cfg.get("space") != space:
        raise SystemExit(f"{path} is a {cfg.get('space')!r} run, expected {space!r}")
    fname = "delta_z.pt" if space == "theta" else "delta_w.pt"
    if not (path / fname).exists():
        raise SystemExit(f"{path} has no {fname} yet")
    return {"label": label or cfg["style"], "dir": path, "cfg": cfg, "space": space, "delta_path": path / fname}


def check_compatible(runs: list[dict]) -> None:
    ref = runs[0]
    for r in runs[1:]:
        bad = [k for k in sd.SAME if r["cfg"].get(k) != ref["cfg"].get(k)]
        if bad:
            raise SystemExit(f"{r['dir']} differs from {ref['dir']} in {bad}: deltas live in different weight spaces")


def default_pairs(labels: list[str]) -> list[tuple[str, str]]:
    """(0,1), (2,3), …; an odd last label pairs with the first."""
    pairs = [(labels[k], labels[k + 1]) for k in range(0, len(labels) - 1, 2)]
    if len(labels) % 2 and len(labels) > 1:
        pairs.append((labels[-1], labels[0]))
    return pairs


def parse_pairs(text: str | None, labels: list[str]) -> list[tuple[str, str]]:
    if not text:
        return default_pairs(labels)
    pairs = []
    for item in text.split(","):
        a, _, b = item.strip().partition(":")
        if a not in labels or b not in labels or a == b:
            raise SystemExit(f"bad pair {item!r}; known styles: {labels}")
        pairs.append((a, b))
    return pairs


def resolve_subjects(text: str) -> list[dict]:
    out = []
    for item in text.split(","):
        key, sep, prompt = item.strip().partition("=")
        if not key:
            continue
        out.append({"key": key, "label": key.title(), "prompt": prompt if sep else OOD_SUBJECTS.get(key, f"a {key}")})
    return out


# ------------------------------------------------------------------------------ rendering
def save_point(img: torch.Tensor, base: Path) -> dict:
    """512 PNG (archive) + JPEG (page) + thumbnail (map tile); paths relative to the output dir."""
    from PIL import Image

    base.parent.mkdir(parents=True, exist_ok=True)
    pil = sd.to_pil(img)
    pil.save(base.with_suffix(".png"))
    pil.save(base.with_suffix(".jpg"), quality=90)
    pil.resize((THUMB, THUMB), Image.LANCZOS).save(base.parent / f"{base.name}_t.jpg", quality=84)
    return {"png": base.with_suffix(".png"), "jpg": base.with_suffix(".jpg"), "thumb": base.parent / f"{base.name}_t.jpg"}


def style_scores(judge: sd.CLIPJudge, imgs: torch.Tensor, style_text: torch.Tensor) -> torch.Tensor:
    """(N, n_styles) CLIP aesthetic score of each image against each style, same formula as the ES judge."""
    e = judge.embed_images(imgs)
    base = -judge.w_anti * (e @ judge.text["anti"]) + judge.w_subj * (e @ judge.text["subject"])
    return 100 * (e @ style_text.T + base[:, None])


def render_chunks(gen: sd.OneStepSD, W: torch.Tensor, prompt: str, noise: torch.Tensor, chunk: int = 12) -> torch.Tensor:
    return torch.cat([gen.render(W[s : s + chunk], prompt, noise) for s in range(0, W.shape[0], chunk)])


# ------------------------------------------------------------------------------ sweep
def run(a: argparse.Namespace) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    theta_runs = [load_run(lab, p, "theta") for lab, p in parse_labeled(a.runs)]
    raw_runs = [load_run(lab, p, "raw") for lab, p in parse_labeled(a.raw_runs)]
    if not theta_runs and not raw_runs:
        raise SystemExit("need --runs (theta) and/or --raw-runs")
    allr = theta_runs + raw_runs
    check_compatible(allr)
    cfg = allr[0]["cfg"]
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() and not cfg["dry_run"] else "cpu"))
    T = {r["label"]: r for r in theta_runs}
    R = {r["label"]: r for r in raw_runs}
    labels = list(dict.fromkeys([r["label"] for r in allr]))
    pairs = parse_pairs(a.pairs, labels)
    alphas, betas = parse_axis(a.alphas), parse_axis(a.betas)
    coords = [(al, be) for be in betas for al in alphas]  # β-major, index = j * len(alphas) + i

    gen = sd.build_generator(cfg, device)
    lora, w0 = gen.lora, gen.lora.w0.clone()
    w0_fp = sd.fingerprint(w0)
    noise = gen.noise(cfg["noise_seed"], 1)
    prompt = cfg["prompt"]
    codec = sd.build_codec(cfg, lora, device, allr[0]["dir"].parent) if theta_runs else None
    dz = {k: codec.load_delta(r["delta_path"]) for k, r in T.items()}
    dw = {}
    for k, r in R.items():
        blob = torch.load(r["delta_path"], map_location="cpu", weights_only=False)
        if blob["keys"] != lora.keys or blob["w0_fingerprint"] != w0_fp:
            raise SystemExit(f"{r['delta_path']} was produced for a different LoRA layout / w0")
        dw[k] = blob["delta"].to(device)

    judge = None if a.no_judge else sd.build_judge(cfg, labels[0], device)
    style_text = None
    if judge is not None:
        style_text = judge.embed_text([sd.STYLES[k]["prompt"] if k in sd.STYLES else T.get(k, R.get(k))["cfg"]["style_prompt"]
                                       for k in labels])

    def weights(space: str, A: str, B: str, cs: list[tuple[float, float]]) -> torch.Tensor:
        if space == "theta":
            return codec.weights_at_grid(dz[A], dz[B], cs, cfg["latent_constraint"], cfg["clip_mult"])
        c = torch.tensor(cs, device=device, dtype=torch.float32)
        return w0[None] + c[:, :1] * dw[A][None] + c[:, 1:] * dw[B][None]

    rel = lambda p: Path(p).relative_to(out).as_posix()
    manifest = {"format": FORMAT, "prompt": prompt, "model": cfg["model"], "noise_seed": cfg["noise_seed"],
                "size": cfg["size"], "alphas": alphas, "betas": betas, "dry_run": bool(cfg["dry_run"]),
                "lora": {k: cfg[k] for k in ("lora_r", "lora_alpha", "lora_scope")}, "theta_model": cfg["theta_model"],
                "styles": {k: style_meta(k) for k in labels}, "pairs": [], "evolution": [], "ood": None}

    for A, B in pairs:
        spaces = [s for s, D in (("theta", T), ("raw", R)) if A in D and B in D]
        if not spaces:
            log(f"skip {A} × {B}: no space has both runs")
            continue
        entry = {"key": f"{A}-{B}", "label": f"{style_meta(A)['short']} × {style_meta(B)['short']}",
                 "styles": {"a": style_meta(A), "b": style_meta(B)}, "spaces": spaces, "points": {}}
        for space in spaces:
            t0 = time.time()
            imgs = render_chunks(gen, weights(space, A, B, coords), prompt, noise)
            sc = style_scores(judge, imgs, style_text).cpu() if judge is not None else None
            pts = []
            for idx, (al, be) in enumerate(coords):
                i, j = alphas.index(al), betas.index(be)
                files = save_point(imgs[idx], out / entry["key"] / space / f"a{i}_b{j}")
                p = {"i": i, "j": j, "alpha": al, "beta": be, **{k: rel(v) for k, v in files.items()}}
                if sc is not None:
                    p["scores"] = {"a": round(float(sc[idx, labels.index(A)]), 2), "b": round(float(sc[idx, labels.index(B)]), 2)}
                pts.append(p)
            entry["points"][space] = pts
            log(f"{entry['label']} · {space}: {len(pts)} points in {time.time() - t0:.1f}s")
        manifest["pairs"].append(entry)

    # evolution grids of every run (JPEG copies so the page stays small)
    from PIL import Image

    for r in allr:
        src = r["dir"] / "evolution_grid.png"
        if src.exists():
            dst = out / "evolution" / f"{r['label']}-{r['space']}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            im = Image.open(src).convert("RGB")
            if im.width > 1600:
                im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
            im.save(dst, quality=86)
            manifest["evolution"].append({"label": f"{style_meta(r['label'])['short']} · {SPACE_LABELS[r['space']]}",
                                          "jpg": rel(dst)})

    if not a.no_ood and (theta_runs or raw_runs):
        manifest["ood"] = ood_transfer(a, out, gen, codec, cfg, w0, dz, dw, labels, noise, judge, style_text)
    write_json(out / "sd_grid.json", manifest)
    html_path = build_explorer(manifest, out, out / "explorer.html", assets=a.assets, repo_url=a.repo_url)
    log(f"explorer: {html_path}")
    return manifest


def ood_transfer(a, out: Path, gen, codec, cfg, w0, dz, dw, labels, noise, judge, style_text) -> dict:
    from ood_transfer import build_grid

    cols = [("default", "Default", w0)]
    if dz:
        D = torch.stack([dz[k] for k in labels if k in dz])
        Wt = codec.weights(codec.project(codec.x0[None] + D, cfg["latent_constraint"], cfg["clip_mult"]))
        cols += [(k, style_meta(k)["short"], Wt[n]) for n, k in enumerate([k for k in labels if k in dz])]
    if dw and (a.ood_raw or not dz):
        cols += [(f"{k}-raw", f"{style_meta(k)['short']} (raw)", w0 + dw[k]) for k in labels if k in dw]
    W = torch.stack([c[2] for c in cols])
    subjects = resolve_subjects(a.subjects)
    cells = []
    for s in subjects:
        imgs = gen.render(W, s["prompt"], noise)
        sc = style_scores(judge, imgs, style_text).cpu() if judge is not None else None
        for n, (key, _lab, _w) in enumerate(cols):
            png = out / "ood" / f"{s['key']}_{key}.png"
            png.parent.mkdir(parents=True, exist_ok=True)
            sd.to_pil(imgs[n]).save(png)
            cell = {"subject": s["key"], "column": key, "png": png.relative_to(out).as_posix()}
            if sc is not None:
                cell["scores"] = {lab: round(float(sc[n, i]), 2) for i, lab in enumerate(labels)}
            cells.append(cell)
    m = {"format": "theta-sd-ood/v1", "subjects": subjects, "columns": [{"key": k, "label": lab} for k, lab, _ in cols],
         "cells": cells, "decoding": {"prompt_template": "{subject}", "noise_seed": cfg["noise_seed"], "steps": 1}}
    write_json(out / "ood_manifest.json", m)
    grid = build_grid(m, out, out / "ood_grid.png", tile=360)
    from PIL import Image

    Image.open(grid).convert("RGB").save(out / "ood_grid.jpg", quality=88)  # page copy (the PNG is the archive)
    log(f"OOD grid: {grid}")
    return {"png": "ood_grid.png", "jpg": "ood_grid.jpg", "manifest": "ood_manifest.json", "subjects": [s["key"] for s in subjects],
            "columns": [c["key"] for c in m["columns"]]}


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str))


def validate_manifest(m: dict) -> None:
    errs = []
    if m.get("format") != FORMAT:
        errs.append(f"format must be {FORMAT}")
    n = len(m.get("alphas", [])) * len(m.get("betas", []))
    for p in m.get("pairs", []):
        for sp in p["spaces"]:
            pts = p["points"].get(sp, [])
            if len(pts) != n or len({(q["i"], q["j"]) for q in pts}) != n:
                errs.append(f"{p['key']}/{sp}: expected {n} unique grid points, got {len(pts)}")
    if errs:
        raise ValueError("; ".join(errs))


# ------------------------------------------------------------------------------ explorer.html
EXPLORER_CSS = P5_TEMPLATE.split("<style>", 1)[1].split("</style>", 1)[0]


def page_data(m: dict, root: Path, assets: str) -> dict:
    src = (lambda p: _data_uri(root / p)) if assets == "inline" else (lambda p: p)
    pairs = []
    for p in m["pairs"]:
        q = {k: p[k] for k in ("key", "label", "styles", "spaces")}
        q["alphas"], q["betas"] = m["alphas"], m["betas"]
        q["points"] = {sp: [{"i": x["i"], "j": x["j"], "alpha": x["alpha"], "beta": x["beta"], "scores": x.get("scores"),
                             "img": src(x["jpg"]), "thumb": src(x["thumb"])} for x in pts]
                       for sp, pts in p["points"].items()}
        pairs.append(q)
    return {"prompt": m["prompt"], "dry_run": m.get("dry_run", False), "space_labels": SPACE_LABELS, "pairs": pairs,
            "evolution": [{"label": e["label"], "img": src(e["jpg"])} for e in m.get("evolution", [])],
            "ood": src(m["ood"].get("jpg") or m["ood"]["png"]) if m.get("ood") else None}


def build_explorer(m: dict, root: Path, out_html: Path, assets: str = "inline", repo_url: str | None = None) -> Path:
    if not m["pairs"]:
        raise ValueError("manifest has no style pairs")
    data = page_data(m, root, assets)
    first = m["pairs"][0]
    a_name, b_name = first["styles"]["a"]["short"], first["styles"]["b"]["short"]
    repo = (f'<a class="link-pill" href="{html.escape(repo_url, quote=True)}" rel="noopener">Code on GitHub</a>'
            if repo_url else "")
    page = (SD_TEMPLATE.replace("__CSS__", EXPLORER_CSS)
            .replace("__TITLE__", html.escape(f"Diffusion Aesthetics in Weight Space · {first['label']}"))
            .replace("__REPO_LINK__", repo)
            .replace("__PAIRBAR__", pairbar_html([p["label"] for p in m["pairs"]]))
            .replace("__PROMPT__", html.escape(m["prompt"]))
            .replace("__A_NAME__", html.escape(a_name))
            .replace("__B_NAME__", html.escape(b_name))
            .replace("__N_STYLES__", str(len(m["styles"])))
            .replace("__DATA__", _json_for_script(data)))
    out_html.write_text(page, encoding="utf-8")
    return out_html


SD_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;1,400&family=Crimson+Pro:ital,wght@0,400;1,400&family=JetBrains+Mono:wght@400;500&family=Source+Sans+3:wght@400;500;600&display=swap" rel="stylesheet">
<style>
__CSS__
/* diffusion explorer: crisp 512×512 paintings instead of live p5.js canvases */
.view { background: #efe9df; }
.view img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block;
            transition: opacity .16s ease; }
.scores { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 10px; }
.score { font-family: var(--sans); font-size: 12.5px; color: var(--muted); background: rgba(253, 251, 247, .9);
         border: 1px solid var(--border); border-radius: 999px; padding: 2px 11px; }
.score b { font-family: var(--mono); font-weight: 500; color: var(--ink); }
.plate { margin: 22px auto 0; max-width: 1080px; }
.plate img { display: block; width: 100%; height: auto; border: 1px solid var(--border); border-radius: 6px; background: #fff; }
.plate .tabs { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-bottom: 14px; }
.plate figcaption { margin-top: 10px; text-align: center; font-size: 15.5px; font-style: italic; color: var(--muted); }
ol.steps { padding-left: 1.2em; margin: 22px 0 0; }
ol.steps li { margin-bottom: 12px; padding-left: 4px; }
ol.steps li::marker { font-family: var(--display); font-style: italic; color: var(--hl); }
</style>
</head>
<body>
<div class="page">
  <header class="top">
    <h1>Steering <em>Diffusion</em> Aesthetics in Weight Space</h1>
    <p class="subtitle">One prompt, one fixed noise, one step of SD-Turbo. Only the weights move, and the flower changes culture.</p>
    <nav class="links" aria-label="Page links">
      <a class="link-pill" href="#demo">Try the demo</a>
      <a class="link-pill" href="#evolution">Watch it evolve</a>
      <a class="link-pill" href="#ood">Beyond flowers</a>
      <a class="link-pill" href="#how">How it works</a>
      __REPO_LINK__
    </nav>
    <div id="badge-wrap"></div>
  </header>

  <div class="prose intro">
    <p>Every painting on this page was made from the same five-word recipe: the prompt <q>__PROMPT__</q>, the same starting noise, and a single denoising step. Normally the only way to get Kalamkari or sumi-e out of a diffusion model is to ask for it. Here nobody asks. The prompt never mentions a culture, a medium or a colour.</p>
    <p>Instead, a tiny LoRA on SD-Turbo’s cross-attention was evolved in Theta’s weight-space latent until a CLIP judge saw <em class="name-a">__A_NAME__</em> or <em class="name-b">__B_NAME__</em> art. The map below is the plane those evolved directions span: slide between styles, blend them, push past them.</p>
  </div>

  <section id="demo">
    <div class="prose">
      <h2>Drag through weight space</h2>
      <p class="lede">Each tile is the painting the model makes at that point in weight space. Drag across the map or use the arrow keys.</p>
    </div>
  <div class="figure">
  __PAIRBAR__
  <div class="toolbar" role="group" aria-label="Controls">
    <button class="pill" data-space="theta" aria-pressed="true">Theta</button>
    <button class="pill" data-space="raw" aria-pressed="false">Raw LoRA</button>
    <button class="pill" id="compare" aria-pressed="false">Side-by-Side</button>
    <span class="sep"></span>
    <button class="pill walk" id="walk" aria-pressed="false">Auto Walk</button>
  </div>

  <div class="stage" id="stage">
    <div>
      <div class="label">Style map <span>drag or click</span></div>
      <div class="pad" id="pad" tabindex="0" role="slider" aria-label="2D style map">
        <div class="pad-grid" id="pad-grid"></div>
        <div class="corner bl">Default</div>
        <div class="corner br" id="corner-a">__A_NAME__</div>
        <div class="corner tl" id="corner-b">__B_NAME__</div>
        <div class="corner tr">Blend</div>
        <div class="cursor" id="cursor"></div>
      </div>
    </div>

    <div>
      <div class="label">The painting <span id="status"></span></div>
      <div class="canvases">
        <div class="card">
          <div class="card-tag" id="tag-a">Theta</div>
          <div class="view" id="view-a"><img alt="" style="opacity:1"><img alt="" style="opacity:0"></div>
        </div>
        <div class="card" id="card-b" hidden>
          <div class="card-tag" id="tag-b">Raw LoRA</div>
          <div class="view" id="view-b"><img alt="" style="opacity:1"><img alt="" style="opacity:0"></div>
        </div>
      </div>
      <div class="caption" id="caption"></div>
      <div class="scores" id="scores"></div>
    </div>
  </div>
  </div>
  </section>

  <section id="evolution">
    <div class="prose">
      <h2>Watching a style evolve</h2>
      <p class="lede">Top row: the evolving centre of the search at milestone rounds, from the untouched model to the best weights found. Bottom row: the best of the 16 candidates tried that round. Same prompt, same noise throughout.</p>
    </div>
    <figure class="plate" id="evo-plate">
      <div class="tabs" id="evo-tabs" role="group" aria-label="Evolution run"></div>
      <img id="evo-img" alt="Evolution grid">
    </figure>
  </section>

  <section id="ood">
    <div class="prose">
      <h2>Beyond flowers</h2>
      <p class="lede">The deltas were evolved only on <q>__PROMPT__</q>. Here they are applied, unchanged, to subjects they never saw. Column one is the untouched model.</p>
    </div>
    <figure class="plate"><img id="ood-img" alt="Zero-shot transfer grid"></figure>
  </section>

  <section id="how">
    <div class="prose">
      <h2>How it works</h2>
      <ol class="steps">
        <li><b>One-step diffusion.</b> SD-Turbo turns the fixed noise and the prompt <q>__PROMPT__</q> into a 512×512 image in a single UNet pass.</li>
        <li><b>A LoRA, compressed by Theta.</b> A rank-4 LoRA on the UNet’s attention is encoded into Theta’s latent space; any latent point decodes back to weights as <code class="inline">w = w₀ + dec(z) − dec(z₀)</code>.</li>
        <li><b>Guess and check, no gradients.</b> Each round, 16 nudged latents are decoded, painted with the same noise, and scored by CLIP against a written description of the target culture. Evolution Strategies step toward the winners, with an elite pull and a rollback guard.</li>
        <li><b>Explore the plane.</b> Two evolved directions span the map above: <code class="inline">z(α, β) = z₀ + α·Δz_A + β·Δz_B</code>. Flip to <em>Raw LoRA</em> to see the same blend done on raw weights instead.</li>
      </ol>
      <p class="lede" style="margin-top:18px">Only the judge reads the culture descriptions. The image model sees nothing but <q>__PROMPT__</q>.</p>
    </div>
  </section>

  <footer class="foot">Built with Stability AI’s <em>SD-Turbo</em>, OpenAI’s CLIP and WeightSpace Labs’ <em>Theta</em> weight-space codec.</footer>
</div>

<script type="application/json" id="grid-data">__DATA__</script>
<script>
(() => {
'use strict';
const ROOT = JSON.parse(document.getElementById('grid-data').textContent);
const PAIRS = ROOT.pairs;
const $ = (id) => document.getElementById(id);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const nearestIdx = (arr, v) => arr.reduce((best, x, k) => Math.abs(x - v) < Math.abs(arr[best] - v) ? k : best, 0);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

let DATA, AL, BE, SPACES, SHORT, amin, amax, bmin, bmax, loop;
const grid = {};
function loadPair(k) {
  DATA = PAIRS[k];
  AL = DATA.alphas; BE = DATA.betas; SPACES = DATA.spaces;
  SHORT = { a: DATA.styles.a.short, b: DATA.styles.b.short };
  amin = Math.min(...AL); amax = Math.max(...AL); bmin = Math.min(...BE); bmax = Math.max(...BE);
  for (const sp of Object.keys(grid)) delete grid[sp];
  for (const sp of SPACES) {
    grid[sp] = AL.map(() => BE.map(() => null));
    for (const p of DATA.points[sp]) grid[sp][p.i][p.j] = p;
  }
  loop = [[0, 0], [Math.min(1, amax), 0], [Math.min(1, amax), Math.min(1, bmax)], [0, Math.min(1, bmax)]];
  $('corner-a').textContent = SHORT.a; $('corner-b').textContent = SHORT.b;
  document.querySelectorAll('.name-a').forEach((e) => { e.textContent = SHORT.a; });
  document.querySelectorAll('.name-b').forEach((e) => { e.textContent = SHORT.b; });
}
loadPair(0);
if (ROOT.dry_run) $('badge-wrap').innerHTML = '<span class="badge">dry-run preview</span>';

const state = { pair: 0, space: SPACES[0], compare: false, a: 0, b: 0, cell: [nearestIdx(AL, 0), nearestIdx(BE, 0)], walking: false };
const point = (sp = state.space, c = state.cell) => grid[sp] && grid[sp][c[0]][c[1]];

// ------------------------------------------------------------------ thumbnail map
const pad = $('pad'), padGrid = $('pad-grid'), cursorEl = $('cursor');
let tiles = [];
function buildPadGrid() {
  const sp = state.compare ? SPACES[0] : state.space;
  padGrid.style.gridTemplateColumns = `repeat(${AL.length}, 1fr)`;
  padGrid.style.gridTemplateRows = `repeat(${BE.length}, 1fr)`;
  padGrid.innerHTML = '';
  tiles = AL.map(() => BE.map(() => null));
  for (let j = BE.length - 1; j >= 0; j--) {
    for (let i = 0; i < AL.length; i++) {
      const p = grid[sp][i][j], d = document.createElement('div');
      d.className = 'pad-tile';
      if (p && p.thumb) { const im = document.createElement('img'); im.src = p.thumb; im.alt = ''; d.appendChild(im); }
      padGrid.appendChild(d);
      tiles[i][j] = d;
    }
  }
  refreshSel();
}
function refreshSel() {
  tiles.forEach((col, i) => col.forEach((t, j) => t && t.classList.toggle('sel', i === state.cell[0] && j === state.cell[1])));
}
const toPctX = (a) => AL.length <= 1 ? 50 : ((a - amin) / (amax - amin) * (AL.length - 1) + 0.5) / AL.length * 100;
const toPctY = (b) => BE.length <= 1 ? 50 : (1 - ((b - bmin) / (bmax - bmin) * (BE.length - 1) + 0.5) / BE.length) * 100;
const fromClient = (ev) => {
  const r = pad.getBoundingClientRect();
  const u = clamp((ev.clientX - r.left) / r.width, 0, 1), v = clamp(1 - (ev.clientY - r.top) / r.height, 0, 1);
  const a = AL.length <= 1 ? amin : amin + clamp((u * AL.length - 0.5) / (AL.length - 1), 0, 1) * (amax - amin);
  const b = BE.length <= 1 ? bmin : bmin + clamp((v * BE.length - 0.5) / (BE.length - 1), 0, 1) * (bmax - bmin);
  return [a, b];
};

// ------------------------------------------------------------------ painting views (cross-fading pair of <img>)
function setImg(view, src) {
  const imgs = view.querySelectorAll('img'), k = Number(view.dataset.front || 0);
  const front = imgs[k], back = imgs[1 - k];
  if (!src || front.getAttribute('src') === src) return;
  back.src = src; back.style.opacity = '1'; front.style.opacity = '0';
  view.dataset.front = String(1 - k);
}
function describeMix(a, b) {
  const pa = Math.round(a * 100), pb = Math.round(b * 100);
  if (pa === 0 && pb === 0) return 'Default model';
  const parts = [];
  if (pa) parts.push(`${pa}% ${esc(SHORT.a)}`);
  if (pb) parts.push(`${pb}% ${esc(SHORT.b)}`);
  return parts.join(' + ');
}
function render() {
  const sp = state.compare ? SPACES[0] : state.space, p = point(sp);
  if (p) setImg($('view-a'), p.img);
  if (state.compare) { const q = point(SPACES[1]); if (q) setImg($('view-b'), q.img); }
  $('caption').innerHTML = `Prompt: <b>“${esc(ROOT.prompt)}”</b> &nbsp;·&nbsp; Weights: <span class="mix">${p ? describeMix(p.alpha, p.beta) : ''}</span>`;
  $('status').textContent = state.compare ? 'side by side' : ROOT.space_labels[sp];
  const sc = [];
  for (const s of (state.compare ? SPACES : [sp])) {
    const q = point(s);
    if (q && q.scores) sc.push(`<span class="score">${state.compare ? esc(ROOT.space_labels[s]) + ' · ' : ''}CLIP ${esc(SHORT.a)} <b>${q.scores.a.toFixed(1)}</b> · ${esc(SHORT.b)} <b>${q.scores.b.toFixed(1)}</b></span>`);
  }
  $('scores').innerHTML = sc.join('');
}
function setCursor(a, b) {
  state.a = clamp(a, amin, amax); state.b = clamp(b, bmin, bmax);
  cursorEl.style.left = `${toPctX(state.a)}%`; cursorEl.style.top = `${toPctY(state.b)}%`;
  const cell = [nearestIdx(AL, state.a), nearestIdx(BE, state.b)];
  if (cell[0] !== state.cell[0] || cell[1] !== state.cell[1]) { state.cell = cell; refreshSel(); render(); }
}
let tween = null;
function glideTo(a, b, ms = 360) {
  stopWalk(); cancelAnimationFrame(tween);
  const a0 = state.a, b0 = state.b, t0 = performance.now();
  const step = (now) => {
    const u = Math.min(1, (now - t0) / ms), e = u < .5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    setCursor(a0 + (a - a0) * e, b0 + (b - b0) * e);
    if (u < 1) tween = requestAnimationFrame(step);
  };
  tween = requestAnimationFrame(step);
}
let dragging = false;
pad.addEventListener('pointerdown', (ev) => { stopWalk(); cancelAnimationFrame(tween); dragging = true; pad.setPointerCapture(ev.pointerId); setCursor(...fromClient(ev)); });
pad.addEventListener('pointermove', (ev) => { if (dragging) setCursor(...fromClient(ev)); });
const endDrag = () => { if (!dragging) return; dragging = false; glideTo(AL[state.cell[0]], BE[state.cell[1]], 180); };
pad.addEventListener('pointerup', endDrag);
pad.addEventListener('pointercancel', endDrag);
pad.addEventListener('keydown', (ev) => {
  const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[ev.key];
  if (!d) return; ev.preventDefault();
  glideTo(AL[clamp(state.cell[0] + d[0], 0, AL.length - 1)], BE[clamp(state.cell[1] + d[1], 0, BE.length - 1)], 160);
});

// ------------------------------------------------------------------ toolbar
function updateToolbar() {
  document.querySelectorAll('[data-space]').forEach((b) => {
    b.hidden = !SPACES.includes(b.dataset.space);
    b.setAttribute('aria-pressed', String(!state.compare && state.space === b.dataset.space));
  });
  $('compare').hidden = SPACES.length < 2;
  $('compare').setAttribute('aria-pressed', String(state.compare));
  $('stage').classList.toggle('compare', state.compare);
  $('card-b').hidden = !state.compare;
  if (state.compare) { $('tag-a').textContent = ROOT.space_labels[SPACES[0]]; $('tag-b').textContent = ROOT.space_labels[SPACES[1]]; }
}
function refresh() { updateToolbar(); buildPadGrid(); render(); }
document.querySelectorAll('[data-space]').forEach((b) => b.addEventListener('click', () => { if (SPACES.includes(b.dataset.space)) { state.space = b.dataset.space; state.compare = false; refresh(); } }));
$('compare').addEventListener('click', () => { if (SPACES.length >= 2) { state.compare = !state.compare; refresh(); } });
document.querySelectorAll('#pairbar [data-pair]').forEach((b) => b.addEventListener('click', () => {
  const k = Number(b.dataset.pair);
  if (k === state.pair) return;
  stopWalk(); state.pair = k; loadPair(k);
  document.querySelectorAll('#pairbar [data-pair]').forEach((x) => x.setAttribute('aria-pressed', String(Number(x.dataset.pair) === k)));
  if (!SPACES.includes(state.space)) state.space = SPACES[0];
  if (SPACES.length < 2) state.compare = false;
  state.cell = [-1, -1]; refresh(); setCursor(state.a, state.b);
}));

let walkRaf = null, walkT0 = 0;
function walkAt(u) {
  const n = loop.length, s = u * n, k = Math.floor(s), t = s - k, P = (m) => loop[((m % n) + n) % n];
  const p0 = P(k - 1), p1 = P(k), p2 = P(k + 1), p3 = P(k + 2);
  const cr = (a, b, c, d) => 0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t * t * t);
  return [cr(p0[0], p1[0], p2[0], p3[0]), cr(p0[1], p1[1], p2[1], p3[1])];
}
function startWalk() {
  state.walking = true; $('walk').setAttribute('aria-pressed', 'true'); $('walk').textContent = 'Stop';
  walkT0 = performance.now();
  const step = (now) => { if (!state.walking) return; setCursor(...walkAt(((now - walkT0) / 14000) % 1)); walkRaf = requestAnimationFrame(step); };
  walkRaf = requestAnimationFrame(step);
}
function stopWalk() {
  if (!state.walking) return;
  state.walking = false; cancelAnimationFrame(walkRaf);
  $('walk').setAttribute('aria-pressed', 'false'); $('walk').textContent = 'Auto Walk';
}
$('walk').addEventListener('click', () => state.walking ? stopWalk() : (cancelAnimationFrame(tween), startWalk()));

// ------------------------------------------------------------------ evolution + OOD plates
const EVO = ROOT.evolution || [];
if (!EVO.length) $('evolution').hidden = true;
else {
  const tabs = $('evo-tabs');
  const show = (k) => { $('evo-img').src = EVO[k].img; tabs.querySelectorAll('button').forEach((b, n) => b.setAttribute('aria-pressed', String(n === k))); };
  if (EVO.length > 1) EVO.forEach((e, k) => { const b = document.createElement('button'); b.className = 'pill small'; b.textContent = e.label; b.addEventListener('click', () => show(k)); tabs.appendChild(b); });
  show(0);
}
if (ROOT.ood) $('ood-img').src = ROOT.ood; else $('ood').hidden = true;

refresh();
setCursor(0, 0);
render();
})();
</script>
</body>
</html>
"""


# ------------------------------------------------------------------------------ cli
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, metavar="LABEL=RUN_DIR", help="evolved Theta runs")
    ap.add_argument("--raw-runs", nargs="*", default=None, metavar="LABEL=RUN_DIR", help="evolved raw-LoRA runs (control)")
    ap.add_argument("--pairs", default=None, help="'indian:japanese,moroccan:dutch' (default: consecutive labels)")
    ap.add_argument("--alphas", default=DEFAULT_AXIS)
    ap.add_argument("--betas", default=DEFAULT_AXIS)
    ap.add_argument("--subjects", default="bird,house,mountain,teapot", help="OOD subjects (key or key=prompt)")
    ap.add_argument("--ood-raw", action="store_true", help="also add raw-LoRA columns to the OOD grid")
    ap.add_argument("--no-ood", action="store_true")
    ap.add_argument("--no-judge", action="store_true", help="skip the CLIP score badges")
    ap.add_argument("--assets", choices=["inline", "relative"], default="inline",
                    help="inline: one self-contained HTML; relative: reference the JPEGs next to it")
    ap.add_argument("--repo-url", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU: evolve two tiny styles (theta + raw) first if no --runs")
    ap.add_argument("--dry-rounds", type=int, default=3)
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = "runs/dry-sd-explorer" if a.dry_run else "runs/sd-explorer"
    return a


def dry_runs(a: argparse.Namespace) -> None:
    root = Path(a.out) / "_runs"
    a.runs, a.raw_runs = [], []
    for space in ("theta", "raw"):
        for style in ("indian", "japanese"):
            d = root / f"{style}-{space}"
            rc = sd.main(["--dry-run", "--style", style, "--space", space, "--rounds", str(a.dry_rounds), "--pairs", "3",
                          "--snapshot-every", "1", "--run-dir", str(d)])
            if rc != 0:
                raise SystemExit(f"dry evolution {style}/{space} exited {rc}")
            (a.runs if space == "theta" else a.raw_runs).append(f"{style}={d}")


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.dry_run and not a.runs and not a.raw_runs:
        dry_runs(a)
    m = run(a)
    validate_manifest(m)
    n = sum(len(p) for e in m["pairs"] for p in e["points"].values())
    log(f"{len(m['pairs'])} style pair(s), {n} grid paintings, OOD {'yes' if m['ood'] else 'no'} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
