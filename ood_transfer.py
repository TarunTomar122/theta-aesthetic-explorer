"""Out-of-distribution transfer: do aesthetics evolved ONLY on flowers carry over to unseen subjects?

Column 0 is the untouched base adapter (z0, i.e. w0); every other column is one evolved culture,
residual-decoded by Theta into its own LoRA-bank slot:

    w_c = w0 + dec(z0 + Δz_c) - dec(z0)

Each subject prompt (bird / house / mountain / teapot by default; none of them seen during evolution)
is generated for all columns in one batched greedy ``generate`` (temperature 0, fixed seed), so every
difference along a row comes from the weights alone. Every sketch is rendered at 512×512 and collected
into ``ood_grid.png`` (rows = subjects, columns = Default + cultures) and ``ood_manifest.json``.

    python ood_transfer.py --runs indian=runs/culture3-indian-theta japanese=runs/culture3-japanese-theta \
        moroccan=runs/culture4-moroccan-theta dutch=runs/culture4-dutch-theta --out runs/ood-transfer

    # CPU smoke test: real tiny random Theta + LoRA bank, procedural generator, synthetic Δz per culture
    python ood_transfer.py --dry-run --out runs/dry-ood-transfer
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

FORMAT = "theta-p5-ood-transfer/v1"
SEED = 424242
TEMPLATE = ("Create a detailed, gallery-grade 512x512 p5.js generative art composition of {}, "
            "rich background texture, fine linework, and decorative framing.")
SUBJECTS = {
    "bird": TEMPLATE.format("a bird perched on a branch with intricate feathers"),
    "house": TEMPLATE.format("a house with intricate architecture"),
    "mountain": TEMPLATE.format("a mountain landscape with layered peaks, sky"),
    "teapot": TEMPLATE.format("a teapot with ornate curves"),
}
DEFAULT_SUBJECTS = "bird,house,mountain,teapot"
DRY_CULTURES = ("indian", "japanese", "moroccan", "dutch")
# Fields that must agree across runs: they define the generator, the LoRA layout, w0 and z0.
SAME = ("space", "base_model", "lora_r", "lora_alpha", "lora_targets", "lora_layers", "lora_seed", "init_adapter",
        "theta_model", "latent_constraint", "clip_mult", "dry_run")

PAPER = (253, 251, 247)  # #fdfbf7
INK, MUTED, RULE, EMPTY = (43, 36, 30), (139, 115, 85), (226, 218, 204), (240, 234, 222)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------ inputs
def parse_runs(items: list[str]) -> list[tuple[str | None, Path]]:
    """['indian=runs/x', 'runs/y'] -> [('indian', runs/x), (None, runs/y)]; the label defaults to the run's aesthetic."""
    out = []
    for it in items:
        label, sep, path = it.partition("=")
        if not sep:
            label, path = None, it
        label = (label or "").strip() or None
        if label and label.lower() == "default":
            raise SystemExit("'default' is reserved for the base-model column")
        out.append((label, Path(path.strip())))
    return out


def resolve_subjects(text: str) -> list[dict]:
    """'bird,house' or 'bird,lighthouse=<prompt>' -> [{key, label, prompt}]; unknown keys get the house template."""
    subs = []
    for it in (s.strip() for s in text.split(",")):
        if not it:
            continue
        key, sep, prompt = it.partition("=")
        key = key.strip()
        prompt = prompt.strip() if sep else SUBJECTS.get(key.lower()) or TEMPLATE.format(f"a {key}")
        subs.append({"key": key.lower().replace(" ", "_"), "label": key.replace("_", " ").title(), "prompt": prompt})
    if not subs:
        raise SystemExit("--subjects is empty")
    if len({s["key"] for s in subs}) != len(subs):
        raise SystemExit("duplicate --subjects")
    return subs


def display_name(key: str) -> str:
    from sweep_2d import STYLE_NAMES

    return STYLE_NAMES.get(key.lower(), (None, key.replace("_", " ").title()))[1]


def load_columns(runs: list[tuple[str | None, Path]]) -> tuple[list[dict], dict]:
    """Read every run's config + delta_z.pt path; check they share one generator/LoRA/Theta layout."""
    cols, cfg0 = [], None
    for label, run in runs:
        f = run / "delta_z.pt" if run.is_dir() else run
        run_dir = f.parent
        if not f.exists():
            raise SystemExit(f"{f} not found (need a Theta-space run with delta_z.pt)")
        cfg_path = run_dir / "config.json"
        if not cfg_path.exists():
            raise SystemExit(f"{cfg_path} not found")
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("space") != "theta":
            raise SystemExit(f"{run_dir} is a {cfg.get('space')!r}-space run; OOD transfer needs Theta deltas")
        if cfg0 is None:
            cfg0 = cfg
        bad = [k for k in SAME if cfg.get(k) != cfg0.get(k)]
        if bad:
            raise SystemExit(f"{run_dir} differs from {runs[0][1]} in {bad}; columns would not share one base model")
        key = (label or cfg.get("aesthetic") or run_dir.name).lower()
        cols.append({"key": key, "label": display_name(key), "aesthetic": cfg.get("aesthetic"),
                     "source": str(f), "train_prompt": cfg.get("prompt_text")})
    keys = [c["key"] for c in cols]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"duplicate column labels {keys}; name them with label=run_dir")
    return cols, cfg0


# ------------------------------------------------------------------------------ experiment
def build_experiment(cfg: dict, n_cols: int, out: Path, frames: int, device: str | None):
    """Rebuild the evolution's generator + LoRA bank + w0 + Theta codec from its config (no ES, no VLM)."""
    from run_ttt import Experiment, parse_args

    argv = ["--space", "theta", "--run-dir", str(out), "--seed", str(cfg.get("seed", 0))]
    if cfg.get("dry_run"):
        argv.append("--dry-run")
    args = parse_args(argv)
    skip = {"run_dir", "space", "dry_run", "device", "time_budget_min", "judge", "pairs", "temperature",
            "prompt_preset", "prompt", "frames", "aesthetic"}
    for k, v in cfg.items():
        if hasattr(args, k) and k not in skip:
            setattr(args, k, v)
    args.temperature = 0.0  # greedy: the weights are the only source of variation along a row
    args.judge = "heuristic"  # no VLM: this script only renders; the heuristic score is a free sanity signal
    args.frames = frames
    args.pairs = max(1, math.ceil((n_cols - 1) / 2))  # 1 + 2P slots >= one slot per column
    if device:
        args.device = device

    class OODExperiment(Experiment):
        def _resolve_sigma(self):  # no ES: nothing to calibrate
            pass

    exp = OODExperiment(args)
    exp.state_path = out / "__ood_has_no_state__.pt"
    exp.setup()
    return exp, args


def decode_columns(exp, args, deltas: list) -> "torch.Tensor":  # noqa: F821
    """Rows: [z0, z0+Δz_1, ...] -> projected -> residual decoded -> (n_cols, n_params). Row 0 is exactly w0."""
    import torch

    codec = exp.codec
    X = torch.stack([codec.x0] + [codec.x0 + d.to(codec.x0) for d in deltas])
    return codec.weights(codec.project(X, args.latent_constraint, args.clip_mult))


def run(a: argparse.Namespace) -> dict:
    import torch

    out = Path(a.out)
    subjects = resolve_subjects(a.subjects)
    if a.runs:
        cultures, cfg = load_columns(parse_runs(a.runs))
    elif a.dry_run:
        cultures = [{"key": k, "label": display_name(k), "aesthetic": k, "source": "synthetic Δz (dry run)",
                     "train_prompt": None} for k in DRY_CULTURES]
        cfg = {"dry_run": True, "seed": a.seed, "space": "theta"}
    else:
        raise SystemExit("need --runs label=run_dir ... (or --dry-run)")
    cols = [{"key": "default", "label": "Default", "aesthetic": None, "source": "z0 (base adapter)",
             "train_prompt": None}] + cultures

    exp, args = build_experiment(cfg, len(cols), out, a.frames, a.device)
    try:
        codec, bank = exp.codec, exp.gen.bank
        if a.runs:
            deltas = [codec.load_delta(c["source"]) for c in cultures]
        else:
            g = torch.Generator().manual_seed(a.seed + 11)
            deltas = [0.5 * torch.randn(codec.dim, generator=g).to(codec.x0) for _ in cultures]
        t0 = time.time()
        W = decode_columns(exp, args, deltas)
        bank.set_slots(W)
        w0 = exp.w0.float()
        for c, d, w in zip(cols, [None] + deltas, W, strict=True):
            c["delta_norm"] = 0.0 if d is None else round(float(d.norm()), 4)
            c["dw_norm"] = round(float((w.float() - w0).norm()), 6)
        log(f"decoded {len(cols)} columns in {time.time() - t0:.2f}s | {codec.n_tokens:,} Theta tokens | "
            f"|Δw| " + ", ".join(f"{c['key']} {c['dw_norm']:.4g}" for c in cols))

        rows = list(range(len(cols)))
        cells = []
        for s in subjects:
            exp.prompt = s["prompt"]
            (out / s["key"]).mkdir(parents=True, exist_ok=True)
            meta = [{"role": "ood", "cand": k, "pair": -1, "sign": 0, "sample": 0, "name": f"{s['key']}/{c['key']}",
                     "subject": s["key"], "column": c["key"]} for k, c in enumerate(cols)]
            tm: dict = {}
            recs = exp.evaluate(rows, [SEED] * len(cols), meta, out, tm)
            log(f"{s['key']}: generate {tm['generate']:.1f}s render {tm['render']:.1f}s | "
                f"{sum(r['render']['ok'] for r in recs)}/{len(recs)} rendered ok")
            for r in recs:
                cells.append({"subject": r["subject"], "column": r["column"], "ok": bool(r["render"]["ok"]),
                              "failure": r.get("failure"), "errors": (r["render"].get("errors") or [])[:3],
                              "png": r["png"], "js": r["js"], "extract": r["extract"], "n_chars": r["n_chars"],
                              "heuristic_score": round(r["score"], 3) if r.get("failure") is None else None})
    finally:
        exp.renderer.close()

    return {
        "format": FORMAT, "created": time.strftime("%Y-%m-%d %H:%M"), "dry_run": bool(cfg.get("dry_run")),
        "question": "Do aesthetics evolved only on flower prompts transfer zero-shot to unseen subjects?",
        "train_prompt": cultures[0].get("train_prompt"),
        "decoding": {"greedy": True, "temperature": 0, "seed": SEED, "max_new_tokens": args.max_new_tokens},
        "models": {"generator": getattr(exp.gen, "model_name", args.base_model), "theta": codec.model_name,
                   "lora": {"r": args.lora_r, "alpha": args.lora_alpha, "targets": args.lora_targets},
                   "latent_constraint": args.latent_constraint, "clip_mult": args.clip_mult},
        "notes": ("Dry run: real tiny Theta residual decoding + LoRA-bank routing; the procedural stand-in generator "
                  "ignores the prompt, so rows only differ with a real SLM.") if cfg.get("dry_run") else None,
        "subjects": subjects, "columns": cols, "cells": cells, "grid": "ood_grid.png",
    }


# ------------------------------------------------------------------------------ manifest
def validate_manifest(m: dict) -> None:
    errs = []
    if m.get("format") != FORMAT:
        errs.append(f"format must be {FORMAT}")
    for k in ("subjects", "columns", "cells", "decoding"):
        if k not in m:
            errs.append(f"missing key {k}")
    if errs:
        raise ValueError("; ".join(errs))
    S, C = [s["key"] for s in m["subjects"]], [c["key"] for c in m["columns"]]
    if not C or C[0] != "default":
        errs.append("column 0 must be the default (z0) base model")
    if len(set(S)) != len(S) or len(set(C)) != len(C):
        errs.append("duplicate subject or column keys")
    seen = {(c.get("subject"), c.get("column")) for c in m["cells"]}
    if len(m["cells"]) != len(S) * len(C) or seen != {(s, c) for s in S for c in C}:
        errs.append(f"cells must cover the {len(S)}x{len(C)} subject x column grid exactly once")
    if errs:
        raise ValueError("; ".join(errs))


# ------------------------------------------------------------------------------ grid image
def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    names = (["Georgia Bold.ttf", "DejaVuSerif-Bold.ttf"] if bold else ["Georgia.ttf", "DejaVuSerif.ttf"])
    dirs = ["/System/Library/Fonts/Supplemental", "/Library/Fonts", "/usr/share/fonts/truetype/dejavu"]
    try:
        import matplotlib

        dirs.append(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf"))
    except ImportError:
        pass
    for name in names:
        for d in dirs:
            p = Path(d) / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _center_text(draw, box: tuple[int, int, int, int], text: str, font, fill) -> None:
    x0, y0, x1, y1 = box
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    draw.text((x0 + (x1 - x0 - (r - l)) / 2 - l, y0 + (y1 - y0 - (b - t)) / 2 - t), text, font=font, fill=fill)


def build_grid(m: dict, root: Path, out: Path, tile: int = 360) -> Path:
    """Rows = subjects, columns = Default + cultures, on warm parchment with clean serif headers."""
    from PIL import Image, ImageDraw

    S, C = m["subjects"], m["columns"]
    by = {(c["subject"], c["column"]): c for c in m["cells"]}
    k = tile / 360
    gap, margin = round(16 * k), round(36 * k)
    row_w, head_h = round(150 * k), round(78 * k)
    W = 2 * margin + row_w + len(C) * tile + (len(C) - 1) * gap
    H = 2 * margin + head_h + len(S) * tile + (len(S) - 1) * gap
    img = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(img)
    f_col, f_sub, f_row = _font(round(30 * k), bold=True), _font(round(15 * k)), _font(round(28 * k))
    f_fail = _font(round(17 * k))
    x_of = lambda j: margin + row_w + j * (tile + gap)  # noqa: E731
    y_of = lambda i: margin + head_h + i * (tile + gap)  # noqa: E731

    for j, c in enumerate(C):
        x = x_of(j)
        _center_text(d, (x, margin, x + tile, margin + round(44 * k)), c["label"], f_col, INK)
        sub = "untouched base model" if j == 0 else "Δz · flowers only"
        _center_text(d, (x, margin + round(44 * k), x + tile, margin + round(66 * k)), sub, f_sub, MUTED)
    if len(C) > 1:  # hairline between the base model and the evolved columns
        xs = x_of(1) - gap // 2
        d.line([(xs, margin + round(8 * k)), (xs, H - margin)], fill=RULE, width=max(1, round(2 * k)))

    for i, s in enumerate(S):
        y = y_of(i)
        _center_text(d, (margin, y, margin + row_w - round(14 * k), y + tile), s["label"], f_row, INK)
        for j, c in enumerate(C):
            x, cell = x_of(j), by.get((s["key"], c["key"]))
            png = root / cell["png"] if cell and cell.get("png") else None
            if png is not None and png.exists():
                img.paste(Image.open(png).convert("RGB").resize((tile, tile), Image.LANCZOS), (x, y))
            else:
                d.rectangle([x, y, x + tile - 1, y + tile - 1], fill=EMPTY)
                why = (cell or {}).get("failure") or "missing"
                _center_text(d, (x, y, x + tile, y + tile), f"✗ {why.replace('_', ' ')}", f_fail, MUTED)
            d.rectangle([x - 1, y - 1, x + tile, y + tile], outline=RULE, width=1)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out, optimize=True)
    return out


# ------------------------------------------------------------------------------ cli
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=None, metavar="LABEL=RUN_DIR",
                    help="evolved Theta runs (dir or delta_z.pt), one column each; the base model is always column 0")
    ap.add_argument("--subjects", default=DEFAULT_SUBJECTS,
                    help="comma list of unseen subjects (built-in: bird, house, mountain, teapot; 'key=prompt' for custom)")
    ap.add_argument("--out", default=None, help="output dir (default runs/ood-transfer, or runs/dry-ood-transfer)")
    ap.add_argument("--frames", type=int, default=60, help="p5 frames before the PNG is captured")
    ap.add_argument("--tile", type=int, default=360, help="tile size in ood_grid.png (px)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true", help="CPU: tiny random Theta + LoRA bank, synthetic Δz per culture")
    ap.add_argument("--seed", type=int, default=0, help="dry run: synthetic Δz seed")
    a = ap.parse_args(argv)
    if a.out is None:
        a.out = "runs/dry-ood-transfer" if a.dry_run and not a.runs else "runs/ood-transfer"
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    m = run(a)
    validate_manifest(m)
    (out / "ood_manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))
    grid = build_grid(m, out, out / m["grid"], tile=a.tile)
    ok = sum(c["ok"] for c in m["cells"])
    log(f"{ok}/{len(m['cells'])} cells rendered cleanly in {time.time() - t0:.1f}s")
    log(f"manifest: {out / 'ood_manifest.json'}")
    log(f"grid:     {grid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
