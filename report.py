"""Evolution contact sheet (evolution_grid.png), score curves (scores.png) and report.html for a run dir."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

TILE = 224
PAD = 10
INK, PAPER, ACCENT, MUTED = (43, 36, 30), (253, 251, 247), (192, 86, 43), (139, 115, 85)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def load_run(run: Path) -> dict:
    journal = [json.loads(l) for l in (run / "journal.jsonl").read_text().splitlines() if l.strip()] if (run / "journal.jsonl").exists() else []
    rounds = {}
    for p in sorted((run / "rounds").glob("r*/records.json")):
        recs = json.loads(p.read_text())
        if recs:
            rounds[recs[0]["round"]] = recs
    cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
    cal = json.loads((run / "calibration.json").read_text()) if (run / "calibration.json").exists() else {}
    return {"journal": journal, "rounds": rounds, "config": cfg, "calib": cal}


def _pick_rounds(ids: list[int], n: int = 8) -> list[int]:
    if len(ids) <= n:
        return ids
    step = (len(ids) - 1) / (n - 1)
    return sorted({ids[round(i * step)] for i in range(n)})


def _columns(recs: list[dict], space: str) -> list[tuple[str, dict | None]]:
    cands = sorted([r for r in recs if r["role"] == "cand"], key=lambda r: r["score"], reverse=True)
    center = next((r for r in recs if r["role"] == "center"), None)
    med = cands[len(cands) // 2] if cands else None
    cols = [("centre", center)] if space != "best_of_n" else []
    return cols + [("pop best", cands[0] if cands else None), ("pop median", med)]


def _tile(run: Path, rec: dict | None) -> Image.Image:
    t = Image.new("RGB", (TILE, TILE), (232, 226, 214))
    if rec and rec.get("png") and (run / rec["png"]).exists():
        t = Image.open(run / rec["png"]).convert("RGB").resize((TILE, TILE), Image.LANCZOS)
    elif rec:
        d = ImageDraw.Draw(t)
        d.text((12, TILE // 2 - 10), f"✗ {rec.get('failure') or 'no image'}", fill=ACCENT, font=_font(16))
    return t


def evolution_grid(run: Path, data: dict) -> Path | None:
    rounds = data["rounds"]
    if not rounds:
        return None
    space = data["config"].get("space", "theta")
    ids = _pick_rounds(sorted(rounds))
    ncols = len(_columns(rounds[ids[0]], space))
    label_w, head_h = 92, 64
    W = label_w + ncols * (TILE + PAD) + PAD
    H = head_h + len(ids) * (TILE + PAD + 18) + PAD
    sheet = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(sheet)
    cfg = data["config"]
    d.text((PAD, 10), f"{space.upper()} · {cfg.get('aesthetic', '')} · {cfg.get('generator_name', cfg.get('base_model', ''))}", fill=INK, font=_font(20))
    for j, (name, _r) in enumerate(_columns(rounds[ids[0]], space)):
        d.text((label_w + j * (TILE + PAD) + 4, 40), name, fill=MUTED, font=_font(15))
    for i, rid in enumerate(ids):
        y = head_h + i * (TILE + PAD + 18)
        d.text((PAD, y + TILE // 2 - 10), f"round {rid}", fill=INK, font=_font(16))
        for j, (_name, rec) in enumerate(_columns(rounds[rid], space)):
            x = label_w + j * (TILE + PAD)
            sheet.paste(_tile(run, rec), (x, y))
            if rec:
                d.text((x + 2, y + TILE + 2), f"{rec['score']:.2f}" + (f"  {rec['failure']}" if rec.get("failure") else ""),
                       fill=ACCENT if rec.get("failure") else INK, font=_font(14))
    out = run / "evolution_grid.png"
    sheet.save(out)
    return out


def score_plot(run: Path, data: dict) -> Path | None:
    j = data["journal"]
    if not j:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = [x["round"] for x in j]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    fig.patch.set_facecolor("#fdfbf7")
    ax.set_facecolor("#fdfbf7")
    if any(x["center_score"] is not None for x in j):
        ax.plot(r, [x["center_score"] for x in j], "-o", color="#c0562b", lw=2.2, ms=4, label="centre (evolved model)")
    ax.plot(r, [x["pop_best"] for x in j], "--", color="#2b241e", lw=1.2, label="population best")
    ax.plot(r, [x["pop_mean"] for x in j], ":", color="#8b7355", lw=1.5, label="population mean")
    ax.plot(r, [x["best_so_far"] for x in j], "-", color="#5b7f6a", lw=1, alpha=0.7, label="best so far")
    ax2 = ax.twinx()
    ax2.bar(r, [x["fail_rate"] for x in j], color="#c0562b", alpha=0.12, width=0.8)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("failure rate", color="#8b7355")
    ax.set_xlabel("round")
    ax.set_ylabel("judge score (0-10)")
    for s in ("top",):
        ax.spines[s].set_visible(False)
        ax2.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    out = run / "scores.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


CSS = """
:root{--paper:#fdfbf7;--ink:#2b241e;--muted:#8b7355;--accent:#c0562b;--line:#e6ddd0;--card:#fffdf9}
@media (prefers-color-scheme: dark){:root{--paper:#1b1814;--ink:#eee6da;--muted:#b49c7e;--accent:#e07a4f;--line:#3a332b;--card:#221e19}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 'Crimson Pro',Georgia,serif;
background-image:radial-gradient(var(--line) 1px,transparent 1px);background-size:22px 22px}
main{max-width:1180px;margin:0 auto;padding:40px 16px 80px}
h1,h2,h3{font-family:'Cormorant Garamond',Georgia,serif;font-weight:600;letter-spacing:.01em}
h1{font-size:44px;margin:0 0 4px}h2{font-size:28px;margin:48px 0 12px;border-bottom:1px solid var(--line);padding-bottom:6px}
.sub{color:var(--muted);font-style:italic}.pill{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:2px 12px;margin:2px 6px 2px 0;font:13px 'JetBrains Mono',monospace;background:var(--card)}
figure{margin:18px 0;text-align:center}figure img{max-width:100%;border:1px solid var(--line);border-radius:6px;background:var(--card)}
figcaption{color:var(--muted);font-size:15px;margin-top:6px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}.stat{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.stat b{display:block;font:600 24px 'Cormorant Garamond',serif}.stat span{color:var(--muted);font-size:14px}
.row{display:flex;gap:10px;overflow-x:auto;padding-bottom:8px}.cell{flex:0 0 150px;font-size:13px}.cell img{width:150px;height:150px;object-fit:cover;border-radius:4px;border:1px solid var(--line)}
.cell .s{font:12px 'JetBrains Mono',monospace}.fail{color:var(--accent)}
pre{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:12px;overflow:auto;max-height:520px;font:12.5px/1.45 'JetBrains Mono',monospace}
details summary{cursor:pointer;color:var(--muted)}.best{display:grid;grid-template-columns:minmax(0,420px) minmax(0,1fr);gap:20px;align-items:start}
@media (max-width:820px){.best{grid-template-columns:1fr}}
table{border-collapse:collapse;font:13px 'JetBrains Mono',monospace}td,th{border-bottom:1px solid var(--line);padding:4px 10px;text-align:left}
"""


def _rel(p: str | None) -> str:
    return html.escape(p or "")


def build(run: str | Path) -> Path:
    run = Path(run)
    data = load_run(run)
    evolution_grid(run, data)
    score_plot(run, data)
    cfg, cal, j = data["config"], data["calib"], data["journal"]
    space = cfg.get("space", "?")
    best = max((r for recs in data["rounds"].values() for r in recs), key=lambda r: r["score"], default=None)
    first, last = (j[0], j[-1]) if j else (None, None)

    def stat(v, label):
        return f'<div class="stat"><b>{v}</b><span>{html.escape(label)}</span></div>'

    def fmt(x):
        return "—" if x is None else f"{x:.2f}"

    stats = [stat(len(j), "rounds completed")]
    if first and first.get("center_score") is not None:
        stats.append(stat(f"{fmt(first['center_score'])} → {fmt(last['center_score'])}", "centre score, round 0 → last"))
    if j:
        stats.append(stat(fmt(last["best_so_far"]), "best single sketch"))
        stats.append(stat(f"{100 * sum(x['fail_rate'] for x in j) / len(j):.0f}%", "mean failure rate"))
    lora = cal.get("lora", {})
    th = cal.get("theta", {})
    if lora:
        stats.append(stat(f"{lora.get('n_params', 0):,}", f"LoRA params (r={lora.get('r')}, {','.join(lora.get('targets', []))})"))
    if th:
        stats.append(stat(f"{th.get('tokens', 0):,}", f"Theta tokens · {th.get('windows')} windows · {th.get('model')}"))

    parts = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Latent Evolution Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@500;600&family=Crimson+Pro:ital@0;1&family=JetBrains+Mono&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body><main>
<h1>Test-time latent evolution</h1>
<div class="sub">{html.escape(cfg.get('prompt_text', ''))}</div>
<p><span class="pill">space: {space}</span><span class="pill">aesthetic: {html.escape(str(cfg.get('aesthetic')))}</span>
<span class="pill">{html.escape(str(cfg.get('generator_name', cfg.get('base_model'))))}</span><span class="pill">judge: {html.escape(str(cfg.get('judge_model') if cfg.get('judge') == 'vlm' else cfg.get('judge')))}</span>
<span class="pill">{cfg.get('pairs')}×2 candidates · σ={cfg.get('sigma')} · lr={cfg.get('lr')} · T={cfg.get('temperature')}</span></p>
<div class="stats">{''.join(stats)}</div>
<h2>Evolution</h2>
<figure><img src="evolution_grid.png" alt="evolution contact sheet"><figcaption>Selected rounds: the current centre (the evolved adapter) and the best/median member of each population, with judge scores.</figcaption></figure>
<figure><img src="scores.png" alt="score curves"><figcaption>Judge score per round; bars show the fraction of sketches that failed to render.</figcaption></figure>"""]
    if best:
        code = (run / best["js"]).read_text() if (run / best["js"]).exists() else ""
        crit = "".join(f"<tr><td>{html.escape(k)}</td><td>{v:.1f}</td></tr>" for k, v in (best.get("criteria") or {}).items())
        parts.append(f"""<h2>Best sketch</h2><div class="best"><figure><img src="{_rel(best.get('png'))}" alt="best sketch">
<figcaption>round {best['round']} · {html.escape(best['name'])} · score {best['score']:.2f}<br>{html.escape(best.get('rationale') or '')}</figcaption>
<table>{crit}</table></figure><pre>{html.escape(code)}</pre></div>""")
    parts.append("<h2>Every round</h2>")
    for rid in sorted(data["rounds"], reverse=True):
        recs = sorted(data["rounds"][rid], key=lambda r: (r["role"] != "center", -r["score"]))
        jr = next((x for x in j if x["round"] == rid), {})
        cells = []
        for r in recs:
            img = f'<img src="{_rel(r["png"])}" loading="lazy" alt="">' if r.get("png") else '<div style="width:150px;height:150px;border:1px dashed var(--line)"></div>'
            tag = "centre" if r["role"] == "center" else f"c{r['cand']}{'+' if r['sign'] > 0 else '−' if r['sign'] < 0 else ''}"
            fail = f' <span class="fail">{html.escape(r["failure"])}</span>' if r.get("failure") else ""
            code = (run / r["js"]).read_text()[:6000] if (run / r["js"]).exists() else ""
            cells.append(f'<div class="cell">{img}<div class="s">{tag} · {r["score"]:.2f}{fail}</div>'
                         f'<details><summary>code</summary><pre>{html.escape(code)}</pre></details></div>')
        centre = jr.get("center_score")
        parts.append(f"<h3>Round {rid} <span class='sub'>centre {fmt(centre)} · best {fmt(jr.get('pop_best'))} · "
                     f"median {fmt(jr.get('pop_median'))}</span></h3><div class='row'>{''.join(cells)}</div>")
    parts.append(f"<h2>Calibration</h2><pre>{html.escape(json.dumps(cal, indent=2))}</pre></main></body></html>")
    out = run / "report.html"
    out.write_text("\n".join(parts))
    return out


if __name__ == "__main__":
    print(build(sys.argv[1]))
