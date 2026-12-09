"""Editorial explainer + interactive 2D latent explorer (explorer.html) for a ``latent_grid.json`` manifest.

One self-contained HTML file that opens via ``file://`` with no server: the manifest,
thumbnails, and p5.js (``--p5 inline``, default) are embedded. Dragging over the visual
thumbnail map updates the live p5.js canvas (or side-by-side Theta vs. Raw canvases)
in real time.

    python explorer.py runs/dryrun-explorer/latent_grid.json            # -> explorer.html next to it
    python explorer.py runs/x/latent_grid.json --p5 relative            # reference assets/p5 instead
    python explorer.py runs/x/latent_grid.json --repo-url https://github.com/you/repo
    python explorer.py runs/a/latent_grid.json runs/b/latent_grid.json --out explorer.html   # several style pairs

With more than one manifest, every pair is embedded in the same page and a pill switcher above the
toolbar swaps the thumbnail map, corner labels and live canvases. With one, the page is unchanged.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import os
from pathlib import Path

from renderer import P5_VERSION, ensure_p5

SPACE_LABELS = {"theta": "Theta", "raw": "Raw LoRA"}


def _json_for_script(obj) -> str:
    """JSON that is safe inside <script type=application/json>: every '<' becomes \\u003c."""
    return json.dumps(obj, separators=(",", ":")).replace("<", "\\u003c")


def _data_uri(path: Path) -> str | None:
    if not path.exists():
        return None
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}[path.suffix.lower()]
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def page_data(manifest: dict, base_dir: Path) -> dict:
    """Manifest + embedded thumbnails, trimmed to what the page needs."""
    data = {k: v for k, v in manifest.items() if k != "points"}
    data["points"] = {}
    for space, pts in manifest["points"].items():
        out = []
        for p in pts:
            q = dict(p)
            q["img"] = _data_uri(base_dir / p["thumb"]) if p.get("thumb") else None
            out.append(q)
        data["points"][space] = out
    data["space_labels"] = {s: SPACE_LABELS.get(s, s) for s in manifest["spaces"]}
    return data


def style_names(manifest: dict) -> tuple[str, str]:
    sa, sb = manifest["styles"]["a"], manifest["styles"]["b"]
    return sa.get("short") or sa["name"], sb.get("short") or sb["name"]


def pair_label(manifest: dict) -> str:
    return " \u00d7 ".join(style_names(manifest))


def pairbar_html(labels: list[str]) -> str:
    """Pill switcher between embedded style pairs; empty (no markup at all) for a single pair."""
    if len(labels) < 2:
        return ""
    pills = "".join(f'<button class="pill" data-pair="{k}" aria-pressed="{str(k == 0).lower()}">{html.escape(lab)}</button>'
                    for k, lab in enumerate(labels))
    return f'<div class="pairbar" id="pairbar" role="group" aria-label="Style pair">{pills}</div>'


PIPELINE = [  # key, title, two subtitle lines, fill, stroke
    ("prompt", "Same Prompt", ("\u201cDraw a flower in p5.js\u201d", "never changes"), "#f4ead8", "#b09a7e"),
    ("theta", "Theta Latent Space", ("nudges a small LoRA", "on a smooth manifold"), "#f3dcd0", "#c0562b"),
    ("code", "Code LLM", ("writes a p5.js sketch", "from those weights"), "#dde6ec", "#5d7a8a"),
    ("browser", "Headless Browser", ("runs the JavaScript and", "renders the flower"), "#e0e7d5", "#7d8f5e"),
    ("judge", "VLM Judge", ("scores the style match", "and picks the winners"), "#efe3c8", "#8b7355"),
]
PIPELINE_HINT = "Click any block to see what it does."


def pipeline_captions(prompt: str) -> dict:
    return {
        "prompt": f"Every flower on this page starts from the exact same instruction \u2014 \u201c{prompt}\u201d \u2014 "
                  "so any change in style has to come from somewhere else.",
        "theta": "Instead of editing millions of raw weights directly, we move one point inside Theta\u2019s compact "
                 "latent space, which decodes into a small LoRA adapter for the code model.",
        "code": "The code model reads the unchanged prompt with those adapted weights and writes a complete p5.js "
                "sketch \u2014 the style shows up in the code it chooses to write.",
        "browser": "A headless browser runs each sketch exactly as you see it on this page and snaps a picture "
                   "of the flower it draws.",
        "judge": "A vision-language judge rates each picture against the target style, and the best-scoring nudges "
                 "steer the next step \u2014 a guess-and-check loop with zero backpropagation.",
    }


def pipeline_svg(layout: str, captions: dict) -> str:
    """Clickable 5-step pipeline diagram. ``wide`` = one row (desktop), ``tall`` = one column (phones)."""
    e = html.escape
    wide = layout == "wide"
    W, H = (1040, 250) if wide else (360, 616)
    bw, bh = (172, 104) if wide else (250, 92)
    pos = [(20 + k * 207, 50) for k in range(5)] if wide else [(30, 16 + k * 120) for k in range(5)]
    mk = f"arr-{layout}"
    out = [f'<svg class="pipeline pipeline-{layout}" id="pipeline-{layout}" viewBox="0 0 {W} {H}" '
           f'role="group" aria-label="How it works: five-step pipeline">',
           f'<defs><marker id="{mk}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#6b6b6b"/></marker></defs>']
    for k in range(4):  # forward arrows
        (x0, y0), (x1, y1) = pos[k], pos[k + 1]
        if wide:
            out.append(f'<line class="flow" x1="{x0 + bw + 3}" y1="{y0 + bh / 2}" x2="{x1 - 4}" y2="{y1 + bh / 2}" marker-end="url(#{mk})"/>')
        else:
            out.append(f'<line class="flow" x1="{x0 + bw / 2}" y1="{y0 + bh + 3}" x2="{x1 + bw / 2}" y2="{y1 - 4}" marker-end="url(#{mk})"/>')
    (jx, jy), (tx, ty) = pos[4], pos[1]
    if wide:  # judge -> theta, underneath
        d = f"M{jx + bw / 2},{jy + bh + 3} V{jy + bh + 52} H{tx + bw / 2} V{ty + bh + 5}"
        lab = (f'<text class="loop-label" x="{(jx + tx + bw) / 2}" y="{jy + bh + 76}" text-anchor="middle">'
               "loop: nudge the weights, try again \u00b7 no backprop</text>")
    else:  # judge -> theta, along the right edge
        d = f"M{jx + bw + 3},{jy + bh / 2} H{jx + bw + 36} V{ty + bh / 2} H{tx + bw + 5}"
        cy = (jy + ty + bh) / 2
        lab = (f'<text class="loop-label" x="{jx + bw + 54}" y="{cy}" text-anchor="middle" '
               f'transform="rotate(90 {jx + bw + 54} {cy})">loop \u00b7 no backprop</text>')
    out.append(f'<path class="flow loop" d="{d}" fill="none" marker-end="url(#{mk})"/>{lab}')
    for k, ((key, title, subs, fill, stroke), (x, y)) in enumerate(zip(PIPELINE, pos, strict=True)):
        ty0 = y + (42 if wide else 36)
        out.append(
            f'<g class="node" data-step="{key}" data-caption="{e(captions[key])}" tabindex="0" role="button" '
            f'aria-label="{e(title)}" style="--node-stroke:{stroke}">'
            f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="12" fill="{fill}" stroke="{stroke}"/>'
            f'<text class="node-num" x="{x + 12}" y="{y + 20}">{k + 1}</text>'
            f'<text class="node-title" x="{x + bw / 2}" y="{ty0}" text-anchor="middle">{e(title)}</text>'
            f'<text class="node-sub" x="{x + bw / 2}" y="{ty0 + 22}" text-anchor="middle">{e(subs[0])}</text>'
            f'<text class="node-sub" x="{x + bw / 2}" y="{ty0 + 39}" text-anchor="middle">{e(subs[1])}</text></g>')
    out.append("</svg>")
    return "".join(out)


def render_html(manifest: dict, base_dir: Path, p5_mode: str = "inline", p5_path: str | Path | None = None,
                out_html: Path | None = None, repo_url: str | None = None) -> str:
    return render_pairs([(manifest, Path(base_dir))], p5_mode, p5_path, out_html, repo_url)


def render_pairs(pairs: list[tuple[dict, Path]], p5_mode: str = "inline", p5_path: str | Path | None = None,
                 out_html: Path | None = None, repo_url: str | None = None) -> str:
    """One page for one or more (manifest, base_dir) style pairs; the first pair is shown on load."""
    if not pairs:
        raise ValueError("need at least one manifest")
    manifest, base_dir = pairs[0][0], Path(pairs[0][1])
    if len(pairs) == 1:
        data = page_data(manifest, base_dir)
    else:
        data = {"pairs": [{**page_data(m, Path(d)), "label": pair_label(m)} for m, d in pairs]}
    p5_file = ensure_p5(p5_path)
    if p5_mode == "inline":
        data["p5"] = {"mode": "inline"}
        p5_blob = _json_for_script(p5_file.read_text(encoding="utf-8"))
    elif p5_mode == "relative":
        rel = os.path.relpath(p5_file, (out_html or base_dir / "explorer.html").parent)
        data["p5"] = {"mode": "relative", "src": Path(rel).as_posix()}
        p5_blob = "null"
    else:
        raise ValueError(f"unknown p5 mode {p5_mode!r}")
    sa, sb = manifest["styles"]["a"], manifest["styles"]["b"]
    a_name, b_name = style_names(manifest)
    title = f"Steering AI Aesthetics in Weight Space \u00b7 {a_name} \u00d7 {b_name}"
    repo_link = (f'<a class="link-pill" id="repo-link" href="{html.escape(repo_url, quote=True)}" rel="noopener">Code on GitHub</a>'
                 if repo_url else "")
    caps = pipeline_captions(manifest["prompt"])
    return (TEMPLATE.replace("__TITLE__", html.escape(title))
            .replace("__REPO_LINK__", repo_link)
            .replace("__PAIRBAR__", pairbar_html([pair_label(m) for m, _ in pairs]))
            .replace("__PIPELINE_WIDE__", pipeline_svg("wide", caps))
            .replace("__PIPELINE_TALL__", pipeline_svg("tall", caps))
            .replace("__PIPELINE_HINT__", PIPELINE_HINT)
            .replace("__A_FULL__", html.escape(sa["name"]))
            .replace("__B_FULL__", html.escape(sb["name"]))
            .replace("__A_NAME__", html.escape(a_name))
            .replace("__B_NAME__", html.escape(b_name))
            .replace("__P5_VERSION__", P5_VERSION)
            .replace("__P5_SRC__", p5_blob)
            .replace("__DATA__", _json_for_script(data)))


def build(manifest_path: str | Path | list[str | Path], out_html: str | Path | None = None, p5_mode: str = "inline",
          p5_path: str | Path | None = None, repo_url: str | None = None) -> Path:
    """Build explorer.html from one manifest path, or a list of them (one page with a pair switcher)."""
    paths = [Path(x) for x in manifest_path] if isinstance(manifest_path, (list, tuple)) else [Path(manifest_path)]
    if not paths:
        raise ValueError("need at least one manifest")
    pairs = [(json.loads(mp.read_text()), mp.parent) for mp in paths]
    out = Path(out_html) if out_html else paths[0].parent / "explorer.html"
    out.write_text(render_pairs(pairs, p5_mode, p5_path, out, repo_url), encoding="utf-8")
    return out


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;1,400&family=Crimson+Pro:ital,wght@0,400;1,400&family=JetBrains+Mono:wght@400;500&family=Source+Sans+3:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root {
  --bg: #fdfbf7; --ink: #1a1a1a; --muted: #6b6b6b; --accent: #8b7355; --accent-light: #b09a7e;
  --border: #e8e3dc; --link: #5d7a8a; --hl: #c0562b;
  --display: 'Cormorant Garamond', 'Iowan Old Style', Georgia, serif;
  --serif: 'Crimson Pro', 'Iowan Old Style', Georgia, serif;
  --sans: 'Source Sans 3', -apple-system, 'Segoe UI', sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, monospace;
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; color: var(--ink); background-color: var(--bg);
  background-image: radial-gradient(circle at center, rgba(120, 112, 100, .28) 1px, transparent 1.5px);
  background-size: 29px 29px; font-family: var(--serif); font-size: 18px; line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
.page { max-width: 1120px; margin: 0 auto; padding: 48px 16px 40px; }
header.top { text-align: center; max-width: 860px; margin: 0 auto 40px; }
h1 { font-family: var(--display); font-weight: 300; font-size: clamp(2.3rem, 6vw, 3.6rem); line-height: 1.06;
     letter-spacing: .005em; margin: 0 0 14px; }
h1 em { font-weight: 400; font-style: italic; color: var(--accent); }
.subtitle { font-family: var(--display); font-style: italic; font-size: clamp(1.2rem, 2.6vw, 1.45rem);
            line-height: 1.35; color: var(--muted); margin: 0 auto; max-width: 600px; }
.links { display: flex; flex-wrap: wrap; gap: 10px; justify-content: center; margin-top: 22px; }
a.link-pill { font-family: var(--sans); font-size: 14px; font-weight: 500; color: var(--link); text-decoration: none;
              background: rgba(255, 255, 255, .8); border: 1px solid var(--border); border-radius: 999px;
              padding: 6px 18px; transition: border-color .15s, color .15s; }
a.link-pill:hover { border-color: var(--link); color: var(--ink); }
a:focus-visible, .node:focus-visible { outline: 2px solid var(--link); outline-offset: 2px; }

/* editorial prose */
.prose { max-width: 680px; margin: 0 auto; }
.prose p { margin: 0 0 1.05em; }
.intro { font-size: 20px; line-height: 1.6; }
.intro p:first-child::first-letter { float: left; font-family: var(--display); font-weight: 400; color: var(--accent);
                                     font-size: 4.6em; line-height: .78; padding: .08em .1em 0 0; }
.intro q, .prose q { font-style: italic; }
.prose a { color: var(--link); text-decoration-color: rgba(93, 122, 138, .4); text-underline-offset: 2px; }
section { margin-top: 56px; scroll-margin-top: 20px; }
section h2 { font-family: var(--display); font-style: italic; font-weight: 400; font-size: clamp(1.7rem, 4vw, 2.1rem);
             line-height: 1.15; margin: 0 0 12px; }
section h2::before { content: ''; display: block; width: 56px; border-top: 1px solid var(--accent-light); margin-bottom: 18px; }
.lede { color: var(--muted); }
.figure { margin: 26px 0 0; }

/* pipeline diagram */
.diagram { max-width: 980px; margin: 26px auto 0; }
.pipeline { display: block; width: 100%; height: auto; overflow: visible; }
.pipeline-tall { display: none; max-width: 360px; margin: 0 auto; }
.pipeline .flow { stroke: #6b6b6b; stroke-width: 1.4; }
.pipeline .loop { stroke: var(--hl); stroke-dasharray: 5 4; }
.pipeline .loop-label { font-family: var(--sans); font-size: 12.5px; font-weight: 500; fill: var(--hl); letter-spacing: .02em; }
.node { cursor: pointer; outline: none; }
.node rect { stroke-width: 1.3; transition: stroke-width .15s, filter .15s; }
.node:hover rect { stroke-width: 2.2; }
.node.on rect { stroke-width: 2.8; filter: drop-shadow(0 3px 8px rgba(0, 0, 0, .12)); }
.node-num { font-family: var(--mono); font-size: 11px; fill: var(--muted); }
.node-title { font-family: var(--display); font-style: italic; font-size: 21px; fill: var(--ink); }
.node-sub { font-family: var(--sans); font-size: 12.5px; fill: #55524c; }
.diagram-caption { max-width: 640px; min-height: 3.2em; margin: 16px auto 0; text-align: center; font-size: 17px;
                   font-style: italic; color: var(--muted); }
.diagram-caption.picked { font-style: normal; color: var(--ink); }
.diagram-caption b { font-family: var(--display); font-style: italic; font-weight: 400; color: var(--accent); font-size: 1.15em; }
ul.points { list-style: none; padding: 0; margin: 30px 0 0; }
ul.points li { position: relative; padding-left: 22px; margin-bottom: 14px; }
ul.points li::before { content: ''; position: absolute; left: 2px; top: .68em; width: 8px; height: 1px; background: var(--hl); }
ul.points b { font-weight: 600; }
code.inline { font-family: var(--mono); font-size: .8em; background: rgba(139, 115, 85, .1); padding: 1px 5px; border-radius: 3px; }
footer.foot { max-width: 680px; margin: 64px auto 0; padding-top: 18px; border-top: 1px solid var(--border);
              text-align: center; font-size: 15px; color: var(--muted); }
footer.foot a { color: var(--link); }
.badge { display: inline-block; margin-top: 10px; font-family: var(--sans); font-size: 11px; letter-spacing: .12em;
         text-transform: uppercase; color: var(--hl); border: 1px solid rgba(192, 86, 43, .45); border-radius: 999px;
         padding: 1px 10px; background: rgba(253, 251, 247, .85); }

/* style-pair switcher (only rendered with >1 manifest) */
.pairbar { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-bottom: 12px; }
.pairbar button.pill { font-family: var(--display); font-style: italic; font-size: 16px; padding: 4px 16px; }

/* toolbar */
.toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: center; margin-bottom: 22px; }
.toolbar .sep { width: 1px; height: 20px; background: var(--border); margin: 0 4px; }
button.pill { font-family: var(--sans); font-size: 14px; font-weight: 500; color: var(--muted);
              background: rgba(255, 255, 255, .8); border: 1px solid var(--border); border-radius: 999px;
              padding: 6px 16px; cursor: pointer; transition: background .15s, color .15s, border-color .15s; }
button.pill:hover:not(:disabled) { border-color: var(--accent-light); color: var(--ink); }
button.pill[aria-pressed="true"], button.pill[aria-pressed="true"]:hover:not(:disabled) {
  background: var(--ink); border-color: var(--ink); color: var(--bg);
}
button.pill.walk[aria-pressed="true"], button.pill.walk[aria-pressed="true"]:hover {
  background: var(--hl); border-color: var(--hl); color: #fff;
}
button.pill.small { font-size: 12.5px; padding: 4px 12px; }
button:focus-visible, .pad:focus-visible { outline: 2px solid var(--link); outline-offset: 2px; }

/* 2-column stage */
.stage { display: grid; grid-template-columns: minmax(290px, 460px) minmax(300px, 1fr); gap: 28px;
         align-items: start; padding: 24px 0; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); }
.stage.compare { grid-template-columns: minmax(260px, 370px) minmax(320px, 1fr); }
.stage > div { min-width: 0; }
.label { font-family: var(--display); font-style: italic; font-size: 1.25rem; color: var(--accent);
         margin: 0 0 10px; display: flex; justify-content: space-between; align-items: baseline; }
.label span { font-family: var(--sans); font-style: normal; font-size: 12px; color: var(--muted); }

/* visual thumbnail pad */
.pad { position: relative; width: 100%; aspect-ratio: 1; border: 1px solid var(--border); border-radius: 6px;
       overflow: hidden; background: #eee8de; touch-action: none; cursor: crosshair; user-select: none; }
.pad-grid { position: absolute; inset: 0; display: grid; gap: 2px; padding: 2px; background: var(--border); }
.pad-tile { position: relative; width: 100%; height: 100%; overflow: hidden; background: #eee8de; }
.pad-tile img { width: 100%; height: 100%; object-fit: cover; display: block; pointer-events: none;
                transition: filter .15s, transform .15s; }
.pad-tile.sel { outline: 2px solid var(--hl); outline-offset: -2px; z-index: 2; }
.pad-tile .fail { position: absolute; inset: 0; display: grid; place-items: center; font-family: var(--mono);
                  font-size: 11px; color: var(--hl); background: #f6efe9; }
.corner { position: absolute; z-index: 4; pointer-events: none; font-family: var(--sans); font-size: 11px;
          font-weight: 600; letter-spacing: .04em; color: var(--ink); background: rgba(253, 251, 247, .9);
          border: 1px solid rgba(26, 26, 26, .14); border-radius: 999px; padding: 2px 9px;
          box-shadow: 0 1px 4px rgba(0, 0, 0, .08); }
.corner.bl { left: 8px; bottom: 8px; }
.corner.br { right: 8px; bottom: 8px; }
.corner.tl { left: 8px; top: 8px; }
.corner.tr { right: 8px; top: 8px; }
.cursor { position: absolute; z-index: 5; pointer-events: none; width: 26px; height: 26px; margin: -13px 0 0 -13px;
          border-radius: 50%; border: 2.5px solid var(--hl); background: rgba(192, 86, 43, .18);
          box-shadow: 0 0 0 2px rgba(253, 251, 247, .9), 0 2px 8px rgba(0, 0, 0, .22); }

/* live canvas */
.canvases { display: grid; grid-template-columns: 1fr; gap: 14px; }
.stage.compare .canvases { grid-template-columns: 1fr 1fr; }
.card { min-width: 0; }
.card-tag { display: none; font-family: var(--sans); font-size: 12px; font-weight: 600; letter-spacing: .06em;
            text-transform: uppercase; color: var(--accent); margin-bottom: 6px; text-align: center; }
.stage.compare .card-tag { display: block; }
.view { position: relative; width: 100%; aspect-ratio: 1; background: #f3efe8; border: 1px solid var(--border);
        border-radius: 6px; overflow: hidden; }
.view iframe { position: absolute; inset: 0; width: 100%; height: 100%; border: 0; display: block; }
.caption { margin-top: 12px; text-align: center; font-size: 16px; color: var(--muted);
           background: rgba(253, 251, 247, .85); padding: 4px 10px; border-radius: 4px; }
.caption b { color: var(--ink); font-weight: 500; }
.caption .mix { color: var(--hl); font-weight: 500; }

/* collapsible code drawer */
details.drawer { max-width: 820px; margin: 22px auto 0; }
details.drawer > summary { list-style: none; cursor: pointer; text-align: center; font-family: var(--sans);
                           font-size: 14px; font-weight: 500; color: var(--accent); padding: 8px 16px;
                           border: 1px solid var(--border); border-radius: 999px; width: fit-content; margin: 0 auto;
                           background: rgba(253, 251, 247, .9); }
details.drawer > summary::-webkit-details-marker { display: none; }
details.drawer > summary:hover { border-color: var(--accent); color: var(--ink); }
.drawer-body { margin-top: 14px; }
.drawer-bar { display: flex; justify-content: flex-end; gap: 8px; margin-bottom: 8px; }
.code { max-height: 420px; overflow: auto; background: rgba(255, 255, 255, .82); border: 1px solid var(--border);
        border-radius: 6px; font-family: var(--mono); font-size: 12px; line-height: 1.55; padding: 10px 0; }
.code .ln { display: grid; grid-template-columns: 3.2em 1.2em 1fr; white-space: pre; padding-right: 12px; }
.code .ln .n { color: #b8b0a4; text-align: right; padding-right: .7em; user-select: none; }
.code .ln .g { color: var(--muted); user-select: none; }
.code .ln.add { background: rgba(192, 86, 43, .09); box-shadow: inset 2px 0 var(--hl); }
.code .ln.add .g { color: var(--hl); }
.code .ln.del { background: rgba(93, 122, 138, .07); color: #9a948b; text-decoration: line-through;
                text-decoration-color: rgba(93, 122, 138, .45); }
.code .ln.del .g { color: var(--link); }
.tok-c { color: #9a8f80; font-style: italic; }
.tok-k { color: var(--link); }
.tok-n { color: var(--hl); }
.tok-s { color: #6f8a4e; }
.tok-f { color: var(--accent); }

@media (max-width: 820px) {
  .stage, .stage.compare { grid-template-columns: 1fr; gap: 20px; }
  .toolbar .sep { display: none; }
}
@media (max-width: 640px) {
  .pipeline-wide { display: none; }
  .pipeline-tall { display: block; }
  .intro { font-size: 18.5px; }
  section { margin-top: 44px; }
}
@media (max-width: 520px) {
  .stage.compare .canvases { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="page">
  <header class="top">
    <h1>Steering AI <em>Aesthetics</em> in Weight Space</h1>
    <p class="subtitle">One prompt that never changes. Two learned styles. Drag through the model’s weights and watch the flower change.</p>
    <nav class="links" aria-label="Page links">
      <a class="link-pill" href="#demo">Try the demo</a>
      <a class="link-pill" href="#how">How it works</a>
      __REPO_LINK__
    </nav>
    <div id="badge-wrap"></div>
  </header>

  <div class="prose intro">
    <p>Normally, if you want an AI to draw in a different style, you change the prompt. Ask for <q>a flower in ink wash</q> and you get ink wash. Here we do the opposite: the prompt is locked to <q>Draw a flower in p5.js,</q> and the only thing that changes is the model’s weights.</p>
    <p>We taught a small code-writing model two looks, <em class="name-a">__A_NAME__</em> and <em class="name-b">__B_NAME__</em>, by nudging its weights and never its instructions. The map below lets you slide between them, blend them, and push past them while a live sketch redraws the flower.</p>
  </div>

  <section id="demo">
    <div class="prose">
      <h2>Drag through weight space</h2>
      <p class="lede">Every tile is a flower the model drew at that point. Drag across the map (or use the arrow keys). The big canvas runs the model’s actual code live.</p>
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
      <div class="label">Live flower <span id="status"></span></div>
      <div class="canvases">
        <div class="card">
          <div class="card-tag" id="tag-a">Theta</div>
          <div class="view"><iframe id="live" title="live p5.js sketch" sandbox="allow-scripts" allow="accelerometer; gyroscope"></iframe></div>
        </div>
        <div class="card" id="card-b" hidden>
          <div class="card-tag" id="tag-b">Raw LoRA</div>
          <div class="view"><iframe id="live-b" title="comparison p5.js sketch" sandbox="allow-scripts" allow="accelerometer; gyroscope"></iframe></div>
        </div>
      </div>
      <div class="caption" id="caption"></div>
    </div>
  </div>

  <details class="drawer" id="code-drawer">
    <summary>Show generated code</summary>
    <div class="drawer-body">
      <div class="drawer-bar">
        <button class="pill small" id="diff" aria-pressed="false">Highlight changes</button>
        <button class="pill small" id="copy">Copy</button>
      </div>
      <div class="code" id="code"></div>
    </div>
  </details>
  </div>
  </section>

  <section id="how">
    <div class="prose">
      <h2>How it works</h2>
      <p class="lede">Five steps, repeated. Only the weights move; the prompt stays put.</p>
    </div>
    <div class="diagram">
      __PIPELINE_WIDE__
      __PIPELINE_TALL__
      <p class="diagram-caption" id="pipeline-caption" aria-live="polite">__PIPELINE_HINT__</p>
    </div>
    <div class="prose">
      <ul class="points">
        <li><b>Zero backpropagation.</b> We don’t compute gradients. We guess and check in parallel (a method called Evolution Strategies): try 16 slight weight nudges, render the flowers, let a vision-language judge pick the winners, and step in their direction.</li>
        <li><b>Why Theta instead of raw weights.</b> Blending or mutating a network’s raw weights usually breaks the code it writes. Theta compresses the adapter into a smooth latent space, so moving between styles stays coherent. Flip the <a href="#demo">Side-by-Side</a> toggle above to compare.</li>
        <li><b>Style lives in the weights, not the prompt.</b> The code model never sees the words <q class="full-a">__A_FULL__</q> or <q class="full-b">__B_FULL__</q>. Only the judge knows the target look.</li>
      </ul>
    </div>
  </section>

  <footer class="foot">Built on WeightSpace Labs’ <em>Theta</em> weight-space codec and <a href="https://p5js.org" rel="noopener">p5.js</a>.</footer>
</div>

<script type="application/json" id="grid-data">__DATA__</script>
<script type="application/json" id="p5-src">__P5_SRC__</script>
<script>
(() => {
'use strict';
const ROOT = JSON.parse(document.getElementById('grid-data').textContent);
const PAIRS = ROOT.pairs || [ROOT];  // one manifest -> the root itself; several -> {pairs: [...]}
const $ = (id) => document.getElementById(id);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const nearestIdx = (arr, v) => arr.reduce((best, x, k) => Math.abs(x - v) < Math.abs(arr[best] - v) ? k : best, 0);

// per-pair view of the data (reassigned by loadPair)
let DATA, AL, BE, SPACES, SHORT, amin, amax, bmin, bmax, loop;
const grid = {};
function loadPair(k) {
  DATA = PAIRS[k];
  AL = DATA.alphas; BE = DATA.betas; SPACES = DATA.spaces;
  SHORT = { a: DATA.styles.a.short || DATA.styles.a.name, b: DATA.styles.b.short || DATA.styles.b.name };
  amin = Math.min(...AL); amax = Math.max(...AL); bmin = Math.min(...BE); bmax = Math.max(...BE);
  for (const sp of Object.keys(grid)) delete grid[sp];
  for (const sp of SPACES) {
    grid[sp] = AL.map(() => BE.map(() => null));
    for (const p of DATA.points[sp]) grid[sp][p.i][p.j] = p;
  }
  loop = [[0, 0], [Math.min(1, amax), 0], [Math.min(1, amax), Math.min(1, bmax)], [0, Math.min(1, bmax)]];
}
loadPair(0);

if (PAIRS.some((p) => p.dry_run)) $('badge-wrap').innerHTML = '<span class="badge">dry-run preview</span>';

const state = { pair: 0, space: SPACES[0], compare: false, a: 0, b: 0, cell: [nearestIdx(AL, 0), nearestIdx(BE, 0)], diff: false, walking: false };
const point = (sp = state.space, c = state.cell) => grid[sp] && grid[sp][c[0]][c[1]];
const otherSpace = () => SPACES.find((s) => s !== state.space) || null;

// ------------------------------------------------------------------ visual thumbnail pad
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
      const p = grid[sp][i][j];
      const d = document.createElement('div');
      d.className = 'pad-tile';
      if (p && p.img) {
        const im = document.createElement('img');
        im.src = p.img; im.alt = '';
        d.appendChild(im);
      } else {
        const f = document.createElement('div');
        f.className = 'fail'; f.textContent = '✕';
        d.appendChild(f);
      }
      padGrid.appendChild(d);
      tiles[i][j] = d;
    }
  }
  refreshSel();
}
function refreshSel() {
  tiles.forEach((col, i) => col.forEach((t, j) => t && t.classList.toggle('sel', i === state.cell[0] && j === state.cell[1])));
}

// map (a, b) <-> normalized [0, 1] across tile centers
const toPctX = (a) => AL.length <= 1 ? 50 : ((a - amin) / (amax - amin) * (AL.length - 1) + 0.5) / AL.length * 100;
const toPctY = (b) => BE.length <= 1 ? 50 : (1 - ((b - bmin) / (bmax - bmin) * (BE.length - 1) + 0.5) / BE.length) * 100;
const fromClient = (ev) => {
  const r = pad.getBoundingClientRect();
  const u = clamp((ev.clientX - r.left) / r.width, 0, 1);
  const v = clamp(1 - (ev.clientY - r.top) / r.height, 0, 1);
  const a = AL.length <= 1 ? amin : amin + clamp((u * AL.length - 0.5) / (AL.length - 1), 0, 1) * (amax - amin);
  const b = BE.length <= 1 ? bmin : bmin + clamp((v * BE.length - 0.5) / (BE.length - 1), 0, 1) * (bmax - bmin);
  return [a, b];
};

function describeMix(a, b) {
  const pa = Math.round(a * 100), pb = Math.round(b * 100);
  if (pa === 0 && pb === 0) return 'Default model';
  const parts = [];
  if (pa !== 0) parts.push(`${pa}% ${SHORT.a}`);
  if (pb !== 0) parts.push(`${pb}% ${SHORT.b}`);
  return parts.join(' + ');
}

function updateCaption() {
  const p = point();
  const mix = p ? describeMix(p.alpha, p.beta) : '';
  $('caption').innerHTML = `Prompt: <b>“Draw a flower.”</b> &nbsp;·&nbsp; Weights: <span class="mix">${mix}</span>`;
}

function setCursor(a, b) {
  state.a = clamp(a, amin, amax);
  state.b = clamp(b, bmin, bmax);
  cursorEl.style.left = `${toPctX(state.a)}%`;
  cursorEl.style.top = `${toPctY(state.b)}%`;
  const cell = [nearestIdx(AL, state.a), nearestIdx(BE, state.b)];
  if (!state.cell || cell[0] !== state.cell[0] || cell[1] !== state.cell[1]) {
    state.cell = cell;
    onCell();
  }
}

function onCell() {
  refreshSel();
  updateCaption();
  renderCode();
  scheduleLive();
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
pad.addEventListener('pointerdown', (ev) => {
  stopWalk(); cancelAnimationFrame(tween);
  dragging = true; pad.setPointerCapture(ev.pointerId);
  setCursor(...fromClient(ev));
});
pad.addEventListener('pointermove', (ev) => { if (dragging) setCursor(...fromClient(ev)); });
const endDrag = () => { if (!dragging) return; dragging = false; glideTo(AL[state.cell[0]], BE[state.cell[1]], 180); };
pad.addEventListener('pointerup', endDrag);
pad.addEventListener('pointercancel', endDrag);
pad.addEventListener('keydown', (ev) => {
  const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[ev.key];
  if (!d) return; ev.preventDefault();
  glideTo(AL[clamp(state.cell[0] + d[0], 0, AL.length - 1)], BE[clamp(state.cell[1] + d[1], 0, BE.length - 1)], 160);
});

// ------------------------------------------------------------------ toolbar (space, compare, walk)
function updateToolbar() {
  document.querySelectorAll('[data-space]').forEach((b) => {
    const has = SPACES.includes(b.dataset.space);
    b.hidden = !has;
    b.setAttribute('aria-pressed', String(!state.compare && state.space === b.dataset.space));
  });
  const cmpBtn = $('compare');
  cmpBtn.hidden = SPACES.length < 2;
  cmpBtn.setAttribute('aria-pressed', String(state.compare));
  $('stage').classList.toggle('compare', state.compare);
  $('card-b').hidden = !state.compare;
  if (state.compare && SPACES.length >= 2) {
    $('tag-a').textContent = DATA.space_labels[SPACES[0]];
    $('tag-b').textContent = DATA.space_labels[SPACES[1]];
  }
}

function setSpace(sp) {
  if (!SPACES.includes(sp)) return;
  state.space = sp;
  state.compare = false;
  updateToolbar();
  buildPadGrid();
  onCell();
}

function setCompare(on) {
  if (SPACES.length < 2) return;
  state.compare = Boolean(on);
  updateToolbar();
  buildPadGrid();
  onCell();
}

document.querySelectorAll('[data-space]').forEach((b) => b.addEventListener('click', () => setSpace(b.dataset.space)));
$('compare').addEventListener('click', () => setCompare(!state.compare));

let walkRaf = null, walkT0 = 0;
function walkAt(u) {
  const n = loop.length, s = u * n, k = Math.floor(s), t = s - k;
  const P = (m) => loop[((m % n) + n) % n];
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

// ------------------------------------------------------------------ live p5 iframes (1 or 2)
const P5CFG = ROOT.p5;
const BOOT = `<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;overflow:hidden;background:#f3efe8}
body{display:flex;align-items:center;justify-content:center}
canvas{width:100%!important;height:100%!important;object-fit:contain;display:block}
</style>${P5CFG.mode === 'relative' ? `<script src="${P5CFG.src}"><\/script>` : ''}</head><body><script>
(function(){
  var CALLBACKS = ['preload','setup','draw','windowResized','mousePressed','mouseReleased','mouseClicked','mouseMoved',
    'mouseDragged','mouseWheel','doubleClicked','keyPressed','keyReleased','keyTyped','touchStarted','touchMoved','touchEnded'];
  var inst = null;
  function post(m){ parent.postMessage(m, '*'); }
  function seed(s){ s = s >>> 0; Math.random = function(){ s = (s + 0x6D2B79F5) | 0; var t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  window.addEventListener('error', function(e){ post({type:'error', msg: String(e.message || e)}); });
  function run(code, s){
    try { if (inst) inst.remove(); } catch (e) {}
    inst = null;
    CALLBACKS.forEach(function(k){ try { delete window[k]; } catch (e) { window[k] = undefined; } });
    document.querySelectorAll('canvas').forEach(function(c){ c.remove(); });
    seed(s);
    try { (0, eval)(code); inst = new p5(); post({type:'ok'}); }
    catch (e) { post({type:'error', msg: String(e && e.message || e)}); }
  }
  window.addEventListener('message', function(ev){
    var d = ev.data || {};
    if (d.type === 'lib') { try { (0, eval)(d.src); p5.disableFriendlyErrors = true; post({type:'ready'}); } catch (e) { post({type:'error', msg:'p5: ' + e}); } }
    else if (d.type === 'run') run(d.code, d.seed);
  });
  if (typeof p5 !== 'undefined') { p5.disableFriendlyErrors = true; post({type:'ready'}); } else post({type:'boot'});
})();
<\/script></body></html>`;

function makeRunner(iframeEl) {
  const runner = { el: iframeEl, ready: false, pending: null };
  window.addEventListener('message', (ev) => {
    if (ev.source !== iframeEl.contentWindow) return;
    const d = ev.data || {};
    if (d.type === 'boot') iframeEl.contentWindow.postMessage({ type: 'lib', src: JSON.parse($('p5-src').textContent) }, '*');
    else if (d.type === 'ready') { runner.ready = true; if (runner.pending) { runIn(runner, runner.pending); runner.pending = null; } }
    else if (d.type === 'error' && iframeEl === $('live')) $('status').textContent = 'sketch error';
    else if (d.type === 'ok' && iframeEl === $('live')) $('status').textContent = '';
  });
  iframeEl.srcdoc = BOOT;
  return runner;
}
function runIn(runner, p) {
  if (!p) return;
  if (!runner.ready) { runner.pending = p; return; }
  runner.el.contentWindow.postMessage({ type: 'run', code: p.code, seed: p.seed }, '*');
}

const runnerA = makeRunner($('live'));
const runnerB = PAIRS.some((p) => p.spaces.length >= 2) ? makeRunner($('live-b')) : null;
let liveTimer = null;
function scheduleLive() {
  clearTimeout(liveTimer);
  liveTimer = setTimeout(() => {
    if (state.compare && SPACES.length >= 2) {
      runIn(runnerA, point(SPACES[0]));
      if (runnerB) runIn(runnerB, point(SPACES[1]));
    } else {
      runIn(runnerA, point(state.space));
    }
  }, state.walking || dragging ? 130 : 20);
}

// ------------------------------------------------------------------ collapsible code viewer
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const KW = new Set('function const let var for if else return new of in while continue break true false null undefined this class'.split(' '));
const TOK = /(\/\/.*$)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`)|(\b\d+(?:\.\d+)?\b)|([A-Za-z_$][\w$]*)(?=\s*\()|([A-Za-z_$][\w$]*)/g;
function highlight(line) {
  let out = '', last = 0, m;
  TOK.lastIndex = 0;
  while ((m = TOK.exec(line))) {
    out += esc(line.slice(last, m.index));
    const [t] = m;
    if (m[1]) out += `<span class="tok-c">${esc(t)}</span>`;
    else if (m[2]) out += `<span class="tok-s">${esc(t)}</span>`;
    else if (m[3]) out += `<span class="tok-n">${t}</span>`;
    else if (m[4]) out += KW.has(t) ? `<span class="tok-k">${t}</span>` : `<span class="tok-f">${t}</span>`;
    else out += KW.has(t) ? `<span class="tok-k">${t}</span>` : esc(t);
    last = m.index + t.length;
  }
  return out + esc(line.slice(last));
}
function lcsDiff(a, b) {
  const n = a.length, m = b.length, L = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--)
    L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  const out = []; let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { out.push({ op: ' ', text: b[j] }); i++; j++; }
    else if (L[i + 1][j] >= L[i][j + 1]) out.push({ op: '-', text: a[i++] });
    else out.push({ op: '+', text: b[j++] });
  }
  while (i < n) out.push({ op: '-', text: a[i++] });
  while (j < m) out.push({ op: '+', text: b[j++] });
  return out;
}
const basePoint = (sp) => grid[sp][nearestIdx(AL, 0)][nearestIdx(BE, 0)];
function renderCode() {
  const sp = state.compare ? SPACES[0] : state.space;
  const p = point(sp), box = $('code');
  if (!p) { box.innerHTML = ''; return; }
  const lines = (p.code || '// (no code)').replace(/\n$/, '').split('\n');
  const base = basePoint(sp), baseLines = (base && base.code || '').replace(/\n$/, '').split('\n');
  const rows = state.diff ? lcsDiff(baseLines, lines) : lines.map((text) => ({ op: ' ', text }));
  let n = 0, out = '';
  for (const d of rows) {
    const cls = d.op === '+' ? ' add' : d.op === '-' ? ' del' : '';
    const num = d.op === '-' ? '' : ++n;
    out += `<div class="ln${cls}"><span class="n">${num}</span><span class="g">${d.op === ' ' ? '' : d.op === '+' ? '+' : '−'}</span><span>${highlight(d.text) || ' '}</span></div>`;
  }
  box.innerHTML = out;
}
$('diff').addEventListener('click', () => {
  state.diff = !state.diff;
  $('diff').setAttribute('aria-pressed', String(state.diff));
  renderCode();
});
$('copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(point().code || ''); $('copy').textContent = 'Copied'; }
  catch (e) { $('copy').textContent = 'Failed'; }
  setTimeout(() => { $('copy').textContent = 'Copy'; }, 1200);
});

// ------------------------------------------------------------------ how-it-works diagram
const capEl = $('pipeline-caption');
function pickStep(key) {
  const nodes = document.querySelectorAll('.pipeline .node');
  let picked = null;
  nodes.forEach((n) => { const on = n.dataset.step === key; n.classList.toggle('on', on); n.setAttribute('aria-pressed', String(on)); if (on) picked = n; });
  if (!picked) return;
  capEl.classList.add('picked');
  capEl.innerHTML = `<b>${esc(picked.getAttribute('aria-label'))}.</b> ${esc(picked.dataset.caption)}`;
}
document.querySelectorAll('.pipeline .node').forEach((n) => {
  n.setAttribute('aria-pressed', 'false');
  n.addEventListener('click', () => pickStep(n.dataset.step));
  n.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); pickStep(n.dataset.step); } });
});

// ------------------------------------------------------------------ style-pair switcher (>1 manifest)
function updatePairbar() {
  document.querySelectorAll('[data-pair]').forEach((b) => b.setAttribute('aria-pressed', String(Number(b.dataset.pair) === state.pair)));
}
function setPair(k) {
  k = Number(k);
  if (k === state.pair || !PAIRS[k]) return;
  stopWalk(); cancelAnimationFrame(tween);
  loadPair(k);
  state.pair = k;
  if (!SPACES.includes(state.space)) state.space = SPACES[0];
  if (SPACES.length < 2) state.compare = false;
  const setText = (sel, txt) => document.querySelectorAll(sel).forEach((el) => { el.textContent = txt; });
  setText('#corner-a, .name-a', SHORT.a);
  setText('#corner-b, .name-b', SHORT.b);
  setText('.full-a', DATA.styles.a.name);
  setText('.full-b', DATA.styles.b.name);
  document.title = `Steering AI Aesthetics in Weight Space · ${SHORT.a} × ${SHORT.b}`;
  state.a = clamp(state.a, amin, amax); state.b = clamp(state.b, bmin, bmax);  // keep the cursor where it was
  state.cell = [nearestIdx(AL, state.a), nearestIdx(BE, state.b)];
  updatePairbar();
  updateToolbar();
  buildPadGrid();
  setCursor(state.a, state.b);
  onCell();
}
document.querySelectorAll('[data-pair]').forEach((b) => b.addEventListener('click', () => setPair(b.dataset.pair)));

// ------------------------------------------------------------------ boot
updateToolbar();
buildPadGrid();
setCursor(0, 0);
onCell();
window.__explorer = { state, grid, setCursor, setSpace, setCompare, setPair, pairs: PAIRS.length, glideTo, startWalk, stopWalk, point, pickStep };
})();
</script>
</body>
</html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", nargs="+", help="latent_grid.json (several = one page with a style-pair switcher)")
    ap.add_argument("--out", default=None, help="output html (default: explorer.html next to the first manifest)")
    ap.add_argument("--p5", choices=["inline", "relative"], default="inline")
    ap.add_argument("--p5-path", default=None)
    ap.add_argument("--repo-url", default=None, help="adds a 'Code on GitHub' pill link to the header")
    a = ap.parse_args(argv)
    print(build(a.manifest[0] if len(a.manifest) == 1 else a.manifest, a.out, a.p5, a.p5_path, a.repo_url))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
