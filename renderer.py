"""Headless p5.js renderer: one persistent Chromium (Playwright), one reused page, offline p5.

* p5.min.js is served from a local file through ``page.route`` (no network at render time;
  ``ensure_p5`` downloads it once on a login node / laptop and caches it in ``assets/``).
* ``Math.random`` is replaced by a seeded PRNG before p5 loads, so ``random()``/``noise()``
  are reproducible per (candidate, seed).
* Capture happens after ``frames`` p5 frames (counted via a registered 'post' hook), or as
  soon as a ``noLoop()`` sketch has drawn once, or after a soft settle timeout. A hard
  timeout (e.g. an infinite loop in ``setup``) tears the page down and builds a fresh one.
* Every result carries console/page errors and image statistics; blank, monochrome and
  broken sketches are flagged so the run loop assigns them a penalty score without
  spending a VLM call.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

P5_VERSION = "1.11.10"
P5_URLS = [
    f"https://cdn.jsdelivr.net/npm/p5@{P5_VERSION}/lib/p5.min.js",
    f"https://cdnjs.cloudflare.com/ajax/libs/p5.js/{P5_VERSION}/p5.min.js",
]
ASSETS = Path(__file__).resolve().parent / "assets"
ORIGIN = "http://p5.local"

CHROMIUM_ARGS = [
    "--no-sandbox",
    "--disable-dev-shm-usage",
    "--disable-extensions",
    "--disable-background-networking",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "--renderer-process-limit=1",
    "--mute-audio",
    "--no-first-run",
    "--enable-unsafe-swiftshader",  # software WebGL for WEBGL-mode sketches
    "--use-angle=swiftshader",
    "--disable-accelerated-2d-canvas",  # 2D canvas on SwiftShader-GPU is ~6x slower than in-process raster; WebGL unaffected
]


def ensure_p5(path: str | Path | None = None) -> Path:
    """Return a local p5.min.js, downloading it once if allowed."""
    p = Path(path or os.environ.get("P5_JS_PATH") or ASSETS / f"p5-{P5_VERSION}.min.js")
    if p.exists() and p.stat().st_size > 100_000:
        return p
    if os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true") and os.environ.get("P5_ALLOW_DOWNLOAD") != "1":
        raise FileNotFoundError(f"{p} missing and running offline; run `python renderer.py --fetch` on a networked host")
    p.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for url in P5_URLS:
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                data = r.read()
            if len(data) > 100_000 and b"p5" in data[:2000]:
                p.write_bytes(data)
                return p
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"could not download p5.js: {last}")


# --------------------------------------------------------------------------- code extraction
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)(?:```|\Z)", re.S)
_SCRIPT = re.compile(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", re.S | re.I)
_DRAW_CALLS = re.compile(r"\b(createCanvas|background|ellipse|rect|line|vertex|bezier|circle|fill|stroke)\s*\(")


@dataclass
class Extracted:
    code: str
    method: str
    ok: bool


def _score_block(lang: str, body: str) -> float:
    s = len(body) / 1000.0
    if re.search(r"function\s+setup\s*\(", body):
        s += 10
    if re.search(r"function\s+draw\s*\(", body):
        s += 5
    if "new p5(" in body:
        s += 8
    if lang.lower() in ("js", "javascript", "p5", "p5js", "jsx", "html"):
        s += 2
    return s


def extract_code(text: str) -> Extracted:
    text = text or ""
    blocks = [(m.group(1), m.group(2)) for m in _FENCE.finditer(text)]
    method = "raw"
    if blocks:
        lang, body = max(blocks, key=lambda b: _score_block(*b))
        method = f"fenced:{lang or 'plain'}"
    else:
        body = text
        m = re.search(r"(function\s+setup\s*\(|let\s+\w+|const\s+\w+|var\s+\w+|//)", body)
        if m:
            body = body[m.start():]
    # HTML page -> inline scripts
    if re.search(r"<(html|body|script)\b", body, re.I):
        scripts = [s for s in _SCRIPT.findall(body) if s.strip()]
        if scripts:
            body = "\n".join(scripts)
            method += "+html"
    # strip ES-module syntax and node-isms that cannot run in a classic <script>
    body = re.sub(r"^\s*import\s.+?;?\s*$", "", body, flags=re.M)
    body = re.sub(r"^\s*export\s+default\s+", "", body, flags=re.M)
    body = re.sub(r"^\s*export\s+(?=(function|const|let|var|class)\b)", "", body, flags=re.M)
    body = re.sub(r"^\s*(module\.exports|require\().*$", "", body, flags=re.M)
    body = body.strip()
    has_setup = re.search(r"function\s+setup\s*\(|setup\s*=\s*(function|\()", body) or "new p5(" in body
    if not has_setup and _DRAW_CALLS.search(body):
        body = "function setup() {\n  createCanvas(512, 512);\n" + body + "\n}"
        method += "+wrapped"
        has_setup = True
    return Extracted(code=body, method=method, ok=bool(has_setup) and len(body) > 20)


# --------------------------------------------------------------------------- html harness
def build_html(code: str, seed: int, size: int = 512) -> str:
    # JSON string literal, with "</" and "<!--" neutralised so code can never close the harness <script>
    code_json = json.dumps(code).replace("</", "<\\/").replace("<!--", "<\\!--")
    return f"""<!doctype html><html><head><meta charset="utf-8">
<style>html,body{{margin:0;padding:0;background:#000;overflow:hidden}}canvas{{display:block}}</style>
<script>
(function(){{ let s = {int(seed) & 0xFFFFFFFF} >>> 0;
  Math.random = function(){{ s = (s + 0x6D2B79F5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }};
}})();
window.__errors = []; window.__frames = 0; window.__looping = true;
window.addEventListener('error', e => window.__errors.push(String(e.message || e)));
window.addEventListener('unhandledrejection', e => window.__errors.push('unhandled: ' + String(e.reason)));
</script>
<script src="{ORIGIN}/p5.min.js"></script>
<script>
p5.prototype.registerMethod('post', function() {{
  window.__frames = this.frameCount; window.__looping = this.isLooping ? this.isLooping() : true; }});
p5.disableFriendlyErrors = true;
</script>
</head><body>
<script>
try {{ (0, eval)({code_json}); }} catch (e) {{ window.__errors.push('eval: ' + String(e && e.message || e)); }}
</script>
</body></html>"""


# --------------------------------------------------------------------------- image checks
def image_stats(img: Image.Image) -> dict:
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    q = (a // 16).astype(np.int32)
    codes = q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]
    counts = np.bincount(codes.reshape(-1), minlength=4096)
    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    rg, yb = a[..., 0] - a[..., 1], 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    return {
        "lum_std": float(lum.std()),
        "lum_mean": float(lum.mean()),
        "dominant_frac": float(counts.max() / counts.sum()),
        "n_colors": int((counts > 0).sum()),
        "edge": float(gx + gy),
        "colorfulness": float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)),
    }


def degenerate_reason(stats: dict) -> str | None:
    if stats["dominant_frac"] > 0.985 or stats["n_colors"] < 3:
        return "blank"
    if stats["lum_std"] < 2.0 and stats["colorfulness"] < 2.0:
        return "monochrome"
    return None


@dataclass
class RenderResult:
    ok: bool
    failure: str | None
    png: str | None
    frames: int = 0
    elapsed: float = 0.0
    errors: list[str] = field(default_factory=list)
    console: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    extract_method: str = ""

    def to_json(self) -> dict:
        return asdict(self)


class P5Renderer:
    def __init__(
        self,
        p5_path: str | Path | None = None,
        size: int = 512,
        frames: int = 60,
        timeout_s: float = 8.0,
        soft_timeout_s: float = 4.0,
    ) -> None:
        self.p5_bytes = ensure_p5(p5_path).read_bytes()
        self.size, self.frames = size, frames
        self.timeout_s, self.soft_timeout_s = timeout_s, soft_timeout_s
        self._pw = self._browser = self._context = self._page = None
        self._html: dict[str, str] = {}

    # ---------------------------------------------------------------- lifecycle
    def __enter__(self) -> "P5Renderer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def start(self) -> None:
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True, args=CHROMIUM_ARGS)
        self._new_page()

    def _new_page(self) -> None:
        if self._context is not None:
            try:
                self._context.close()
            except Exception:  # noqa: BLE001
                pass
        self._context = self._browser.new_context(
            viewport={"width": self.size, "height": self.size}, device_scale_factor=1, java_script_enabled=True
        )
        page = self._context.new_page()
        page.route("**/*", self._serve)  # everything is served from memory; all other requests are blocked
        self._console: list[str] = []
        page.on("console", lambda m: self._console.append(f"{m.type}: {m.text}"[:300]) if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: self._console.append(f"pageerror: {e}"[:300]))
        self._page = page

    def _serve(self, route) -> None:
        url = route.request.url
        if url == f"{ORIGIN}/p5.min.js":
            route.fulfill(status=200, body=self.p5_bytes, content_type="application/javascript")
        elif url in self._html:
            route.fulfill(status=200, body=self._html[url], content_type="text/html")
        else:
            route.abort()

    def close(self) -> None:
        for obj in (self._context, self._browser):
            try:
                if obj is not None:
                    obj.close()
            except Exception:  # noqa: BLE001
                pass
        if self._pw is not None:
            self._pw.stop()
        self._pw = self._browser = self._context = self._page = None

    # ------------------------------------------------------------------ render
    def render(self, code: str, out_png: str | Path, seed: int = 0, extract_method: str = "") -> RenderResult:
        from playwright.sync_api import Error as PWError
        from playwright.sync_api import TimeoutError as PWTimeout

        t0 = time.time()
        out_png = Path(out_png)
        url = f"{ORIGIN}/s/{out_png.stem}-{seed}-{int(t0 * 1e6)}.html"
        self._html = {url: build_html(code, seed, self.size)}
        self._console.clear()
        page = self._page
        res = RenderResult(ok=False, failure=None, png=None, extract_method=extract_method)
        hard = False
        try:
            page.goto(url, wait_until="load", timeout=self.timeout_s * 1000)
            try:
                page.wait_for_function(
                    f"() => (window.__frames >= {self.frames}) || (window.__frames >= 1 && !window.__looping)"
                    " || (window.__errors.length > 0 && window.__frames === 0 && performance.now() > 600)"
                    " || (typeof window.draw !== 'function' && document.querySelector('canvas') && performance.now() > 400)",
                    timeout=self.soft_timeout_s * 1000,
                    polling=100,
                )
            except PWTimeout:
                res.failure = None  # soft timeout: still capture whatever is on the canvas
            info = page.evaluate(
                "() => ({f: window.__frames, e: window.__errors.slice(0, 8), c: [...document.querySelectorAll('canvas')]"
                ".filter(c => c.width > 0 && c.height > 0 && getComputedStyle(c).display !== 'none'"
                " && getComputedStyle(c).visibility !== 'hidden').length})"
            )
            res.frames, res.errors = int(info["f"]), list(info["e"])
            if info["c"] == 0:  # e.g. stuck in preload() on a blocked asset, or setup() threw
                res.failure = "js_error" if res.errors else "no_canvas"
            else:
                png = page.locator("canvas:visible").first.screenshot(timeout=self.timeout_s * 1000, type="png")
                img = Image.open(io.BytesIO(png)).convert("RGB")
                img = _fit(img, self.size)
                out_png.parent.mkdir(parents=True, exist_ok=True)
                img.save(out_png)
                res.png = str(out_png)
                res.stats = image_stats(img)
                res.failure = degenerate_reason(res.stats)
                res.ok = res.failure is None
        except (PWTimeout, PWError) as e:
            hard = True
            res.failure = "timeout" if isinstance(e, PWTimeout) or "Timeout" in str(e) else "browser_error"
            res.errors.append(str(e).splitlines()[0][:300])
        res.console = list(self._console)[:20]
        res.elapsed = time.time() - t0
        if hard:
            self._new_page()  # kills a renderer stuck in an infinite loop
        return res


def _fit(img: Image.Image, size: int) -> Image.Image:
    if img.size == (size, size):
        return img
    img = img.copy()
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="download/cache p5.min.js into assets/")
    ap.add_argument("--render", help="render a .js file to <file>.png")
    ap.add_argument("--selftest", action="store_true", help="launch Chromium and render a known sketch (exit 1 on failure)")
    a = ap.parse_args()
    if a.selftest:
        import tempfile

        sketch = ("function setup(){createCanvas(512,512);noLoop()}function draw(){background(245,238,220);noStroke();"
                  "for(let i=0;i<80;i++){fill(random(360)%255,120,90,150);circle(random(width),random(height),random(8,50))}}")
        with tempfile.TemporaryDirectory() as td, P5Renderer(frames=5, timeout_s=20, soft_timeout_s=5) as r:
            res = r.render(sketch, Path(td) / "selftest.png", seed=1)
        print(json.dumps({"ok": res.ok, "failure": res.failure, "elapsed": round(res.elapsed, 2), "errors": res.errors}))
        raise SystemExit(0 if res.ok else 1)
    if a.fetch:
        os.environ["P5_ALLOW_DOWNLOAD"] = "1"
        print(ensure_p5())
    if a.render:
        src = Path(a.render).read_text()
        ex = extract_code(src)
        with P5Renderer() as r:
            print(json.dumps(r.render(ex.code, Path(a.render).with_suffix(".png"), extract_method=ex.method).to_json(), indent=2))
