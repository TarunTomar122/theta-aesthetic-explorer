"""Overlay theta / raw / best_of_n runs: comparison.png + comparison.html.

    python compare_runs.py runs/theta-... runs/raw-... runs/best_of_n-... --out runs/compare
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

from report import CSS, load_run

COLORS = {"theta": "#c0562b", "raw": "#3b6e8f", "best_of_n": "#8b7355"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="runs/compare")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=130)
    rows = []
    for rp in a.runs:
        run = Path(rp)
        d = load_run(run)
        j, cfg = d["journal"], d["config"]
        if not j:
            continue
        space = cfg.get("space", "?")
        c = COLORS.get(space, "#444")
        label = f"{space} · {run.name}"
        calls, n = [], 0
        for x in j:
            n += len(d["rounds"].get(x["round"], [])) or len(x["pop_scores"])
            calls.append(n)
        if any(x["center_score"] is not None for x in j):
            axes[0].plot([x["round"] for x in j], [x["center_score"] for x in j], "-o", ms=3, color=c, label=f"{label} (centre)")
        axes[0].plot([x["round"] for x in j], [x["pop_mean"] for x in j], ":", color=c, alpha=0.8, label=f"{label} (pop mean)")
        axes[1].plot(calls, [x["best_so_far"] for x in j], "-", color=c, label=label)
        first_c = next((x["center_score"] for x in j if x["center_score"] is not None), None)
        rows.append((space, run, j[-1], first_c, d))
    for ax, xl, yl in ((axes[0], "round", "score"), (axes[1], "judged samples", "best single sample so far")):
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "comparison.png")
    plt.close(fig)

    cards = []
    for space, run, last, first_c, d in rows:
        dst = out / f"{run.name}_grid.png"
        if (run / "evolution_grid.png").exists():
            shutil.copy(run / "evolution_grid.png", dst)
        fc = "—" if first_c is None else f"{first_c:.2f}"
        lc = "—" if last["center_score"] is None else f"{last['center_score']:.2f}"
        cards.append(f"<h2>{html.escape(space)} <span class='sub'>{html.escape(run.name)}</span></h2>"
                     f"<p><span class='pill'>centre {fc} → {lc}</span><span class='pill'>best {last['best_so_far']:.2f}</span>"
                     f"<span class='pill'>final pop mean {last['pop_mean']:.2f}</span></p>"
                     f"<figure><img src='{html.escape(dst.name)}' alt=''></figure>")
    (out / "comparison.html").write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Space Comparison</title><style>{CSS}</style></head><body><main><h1>Theta vs raw vs best-of-N</h1>"
        f"<figure><img src='comparison.png' alt='curves'></figure>{''.join(cards)}</main></body></html>")
    print(json.dumps({"png": str(out / "comparison.png"), "html": str(out / "comparison.html")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
