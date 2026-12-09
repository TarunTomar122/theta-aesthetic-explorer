"""Aesthetic dial: replay an evolved delta at scales alpha and render what the model draws.

    theta run:  w(alpha) = w0 + dec(z0 + alpha * dz) - dec(z0)      (delta_z.pt)
    raw run:    w(alpha) = w0 + alpha * dw                            (delta_w.pt)

All alphas share the same CRN sample seeds, so the strip isolates the weight-space move.
Example:
    python dial.py --run runs/theta-botanical-... --alphas=-1,0,0.5,1,1.5,2,3 --samples 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

import report
from run_ttt import Experiment, parse_args, write_json


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--alphas", default="-1,0,0.5,1,1.5,2,3")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=None, help="override (0 = greedy)")
    ap.add_argument("--out", default=None, help="output dir (default <run>/dial)")
    a = ap.parse_args(argv)

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    alphas = [float(x) for x in a.alphas.split(",")]
    space = cfg["space"]
    if space == "best_of_n":
        raise SystemExit("best_of_n runs have no delta to dial")

    # Rebuild the exact experiment (generator + LoRA layout + w0 + Theta) from the saved config.
    argv2 = ["--space", space, "--run-dir", str(run), "--seed", str(cfg["seed"])]
    if cfg.get("dry_run"):
        argv2.append("--dry-run")
    args = parse_args(argv2)
    skip = {"run_dir", "space", "dry_run", "device", "time_budget_min"}
    for k, v in cfg.items():
        if hasattr(args, k) and k not in skip:
            setattr(args, k, v)
    if a.temperature is not None:
        args.temperature = a.temperature
    args.pairs = max(args.pairs, (len(alphas) + 1) // 2)  # enough LoRA slots for every alpha
    exp = Experiment(args)
    exp.state_path = run / "__no_state__.pt"  # make raw-mode setup calibrate nothing / never resume
    if space == "raw":
        exp.state_path = run / "state.pt"
    exp.setup()

    if space == "theta":
        delta = exp.codec.load_delta(run / "delta_z.pt")
        W = exp.codec.weights_at_alpha(delta, alphas, args.latent_constraint, args.clip_mult)
    else:
        blob = torch.load(run / "delta_w.pt", map_location="cpu", weights_only=False)
        dw = blob["delta"].to(exp.device)
        W = torch.stack([exp.w0 + al * dw for al in alphas])
    exp.gen.bank.set_slots(W)

    out = Path(a.out) if a.out else run / "dial"
    rows, seeds, meta = [], [], []
    for i, al in enumerate(alphas):
        for s in range(a.samples):
            rows.append(i)
            seeds.append(424242 + s)
            meta.append({"role": "alpha", "cand": i, "alpha": al, "pair": -1, "sign": 0, "sample": s,
                         "name": f"alpha{al:+.2f}_s{s}".replace(".", "p")})
    tm: dict = {}
    try:
        recs = exp.evaluate(rows, seeds, meta, out, tm)
    finally:
        exp.renderer.close()
    write_json(out / "dial.json", {"alphas": alphas, "records": recs, "timings": tm})

    # strip: one column per alpha, one row per sample
    T = report.TILE
    strip = Image.new("RGB", (len(alphas) * (T + 8) + 8, a.samples * (T + 26) + 40), report.PAPER)
    d = ImageDraw.Draw(strip)
    d.text((8, 8), f"{space} dial · {cfg.get('aesthetic')} · w(α)", fill=report.INK, font=report._font(18))
    for r in recs:
        x = 8 + r["cand"] * (T + 8)
        y = 40 + r["sample"] * (T + 26)
        strip.paste(report._tile(run, r), (x, y))
        d.text((x + 2, y + T + 3), f"α={r['alpha']:+.2f}  {r['score']:.2f}", fill=report.INK, font=report._font(14))
    strip.save(out / "dial_strip.png")
    means = {al: sum(r["score"] for r in recs if r["alpha"] == al) / a.samples for al in alphas}
    print(json.dumps({"dial_strip": str(out / "dial_strip.png"), "mean_score_by_alpha": means}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
