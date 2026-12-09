"""2D latent explorer: grid math, z(α, β) plane (codec + raw), manifest schema, HTML, end-to-end sweeps."""
import json
import re
import shutil
import subprocess
from collections import OrderedDict

import pytest
import torch
from PIL import Image

import explorer
import sweep_2d as sw
from dry_styles import StyleMix, flower_sketch
from tests.test_renderer import _chromium_available
from theta_codec import ThetaLoRACodec, latent_plane, random_lape, random_theta_pipeline

needs_chromium = pytest.mark.skipif(not _chromium_available(), reason="playwright chromium not installed")


# ------------------------------------------------------------------------------ grid math
def test_parse_axis_forms():
    assert sw.parse_axis("0,0.25,0.5,0.75,1,1.25") == [0, 0.25, 0.5, 0.75, 1.0, 1.25]
    assert sw.parse_axis("1, 0, 0.5, 0.5") == [0.0, 0.5, 1.0]  # sorted, unique
    assert sw.parse_axis("0:1.25:6") == [0, 0.25, 0.5, 0.75, 1.0, 1.25]
    assert sw.parse_axis("-1:1:3") == [-1.0, 0.0, 1.0]
    for bad in ("1", "0:1:1", "0.5,0.5"):
        with pytest.raises(ValueError):
            sw.parse_axis(bad)


def test_grid_points_index_and_nearest():
    A, B = [0.0, 0.5, 1.0, 1.25], [0.0, 1.0, 1.25]
    pts = sw.grid_points(A, B)
    assert len(pts) == 12 and len({p["name"] for p in pts}) == 12
    for p in pts:
        assert pts[sw.grid_index(A, p["i"], p["j"])] is p
        assert (A[p["i"]], B[p["j"]]) == (p["alpha"], p["beta"])
    assert [(p["i"], p["j"]) for p in pts[:5]] == [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1)]  # β-major
    assert sw.nearest_cell(A, B, 0.7, 0.1) == (1, 0)
    assert sw.nearest_cell(A, B, 0.8, 1.2) == (2, 2)
    assert sw.nearest_cell(A, B, 9, -9) == (3, 0)
    anc = sw.anchor_cells(A, B)
    assert anc == {"base": (0, 0), "style_a": (2, 0), "style_b": (0, 1), "hybrid": (2, 1), "extrapolate": (3, 2)}
    assert "extrapolate" not in sw.anchor_cells([0, 1], [0, 1])
    assert "style_a" not in sw.anchor_cells([0, 0.5], [0, 1])


# ------------------------------------------------------------------------------ z(α, β)
def test_latent_plane_is_linear_combination():
    g = torch.Generator().manual_seed(0)
    x0, dA, dB = (torch.randn(50, generator=g) for _ in range(3))
    coords = [(0, 0), (1, 0), (0, 1), (0.5, 0.25), (1.25, -0.5)]
    Z = latent_plane(x0, dA, dB, coords)
    assert Z.shape == (5, 50)
    for z, (a, b) in zip(Z, coords, strict=True):
        assert torch.allclose(z, x0 + a * dA + b * dB, atol=1e-6)
    assert torch.equal(Z[0], x0)
    # additivity: z(a1+a2, b1+b2) - z0 = (z(a1,b1) - z0) + (z(a2,b2) - z0)
    Z2 = latent_plane(x0, dA, dB, [(0.5, 0.25), (0.75, 0.5), (1.25, 0.75)])
    assert torch.allclose(Z2[2] - x0, (Z2[0] - x0) + (Z2[1] - x0), atol=1e-5)


@pytest.fixture(scope="module")
def codec():
    torch.manual_seed(0)
    sd = OrderedDict()
    for layer in range(2):
        p = f"base_model.model.model.layers.{layer}.self_attn.k_proj"
        sd[f"{p}.lora_A.weight"] = torch.randn(4, 300) * 0.05
        sd[f"{p}.lora_B.weight"] = torch.randn(64, 4) * 0.05
    return ThetaLoRACodec(random_theta_pipeline(seed=0), sd, "cpu", lape=random_lape(sd))


def test_codec_grid_matches_population_decode(codec):
    g = torch.Generator().manual_seed(1)
    dA, dB = 0.3 * torch.randn(codec.dim, generator=g), 0.3 * torch.randn(codec.dim, generator=g)
    coords = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5), (1.25, 1.25)]
    X = codec.latents_at_grid(dA, dB, coords)
    assert torch.allclose(X, latent_plane(codec.x0, dA, dB, coords))
    W = codec.weights_at_grid(dA, dB, coords, chunk=2)  # chunked decode == one decode
    assert W.shape == (5, codec.n_params)
    assert torch.allclose(W, codec.weights(X), atol=1e-5)
    assert torch.allclose(W[0], codec.w0, atol=1e-5)  # residual decoding: the base point is exactly w0
    assert torch.allclose(W[1], codec.weights_at_alpha(dA, [1.0])[0], atol=1e-5)  # 1D dial agrees on the axis
    Wc = codec.weights_at_grid(dA, dB, coords, constraint="clip", clip_mult=0.01)
    assert not torch.allclose(Wc[4], W[4])  # constraint is applied on the plane


def test_plane_coefficients_recover_linear_blends():
    g = torch.Generator().manual_seed(2)
    dA, dB = torch.randn(200, generator=g), torch.randn(200, generator=g)
    coords = [(0, 0), (1, 0), (0.3, 0.9), (1.25, -0.2)]
    dW = latent_plane(torch.zeros(200), dA, dB, coords)
    coef, off = sw.plane_coefficients(dW, dA, dB)
    assert torch.allclose(coef, torch.tensor(coords, dtype=torch.float32), atol=1e-4)
    assert float(off.max()) < 1e-5 and float(off[0]) == 0.0
    _, off2 = sw.plane_coefficients(dW + 0.5 * torch.randn(200, generator=g), dA, dB)
    assert float(off2[1:].min()) > 0.05


def test_product_nonlinearity_is_zero_on_endpoints_and_cross_terms_show_up():
    segs = [("m.lora_A.weight", 0, 6, (2, 3)), ("m.lora_B.weight", 6, 8, (4, 2))]
    g = torch.Generator().manual_seed(3)
    w0 = torch.randn(14, generator=g)
    wA, wB = w0 + torch.randn(14, generator=g), w0 + torch.randn(14, generator=g)
    coords = [(0, 0), (1, 0), (0, 1), (0.5, 0.5), (1, 1)]
    W = latent_plane(w0, wA - w0, wB - w0, coords)
    nl = sw.product_nonlinearity(segs, W, w0, wA, wB, coords)
    assert nl[:3].abs().max() < 1e-5
    assert float(nl[3]) > 0.01 and float(nl[4]) > 0.01  # B·A is bilinear in the raw LoRA factors
    # if only the B factor moves, ΔW = (B0 + αdB_A + βdB_B)·A0 is linear -> no cross terms
    wA2, wB2 = w0.clone(), w0.clone()
    wA2[6:] += 1.0
    wB2[6:] -= 0.5
    W2 = latent_plane(w0, wA2 - w0, wB2 - w0, coords)
    assert sw.product_nonlinearity(segs, W2, w0, wA2, wB2, coords).abs().max() < 1e-5


# ------------------------------------------------------------------------------ manifest + html
def _fake_manifest(tmp_path, spaces=("theta", "raw"), A=(0.0, 1.0, 1.25), B=(0.0, 1.0)):
    (tmp_path / "thumbs").mkdir(exist_ok=True)
    pts = {}
    for sp in spaces:
        pts[sp] = []
        for p in sw.grid_points(list(A), list(B)):
            th = tmp_path / "thumbs" / f"{sp}_{p['name']}.jpg"
            Image.new("RGB", (8, 8), (int(200 * p["alpha"]) % 255, 30, 90)).save(th)
            code = flower_sketch(StyleMix(p["alpha"], p["beta"], 0.3 if sp == "raw" else 0.0,
                                          label=f"</script><!-- z({p['alpha']},{p['beta']})"))
            pts[sp].append({**p, "seed": 1, "code": code, "ok": p["alpha"] != 1.25, "failure": None if p["alpha"] != 1.25 else "blank",
                            "thumb": th.relative_to(tmp_path).as_posix(), "png": None, "js": f"{sp}/{p['name']}.js"})
    return {"format": sw.FORMAT, "created": "now", "dry_run": True, "prompt": sw.NEUTRAL_PROMPT,
            "decoding": {"greedy": True, "temperature": 0, "seed": 1}, "alphas": list(A), "betas": list(B),
            "spaces": list(spaces), "styles": {"a": sw.style_meta("sumie"), "b": sw.style_meta("crt")}, "points": pts}


def test_validate_manifest(tmp_path):
    m = _fake_manifest(tmp_path)
    sw.validate_manifest(m)
    bad = json.loads(json.dumps(m))
    bad["points"]["raw"].pop()
    with pytest.raises(ValueError, match="points for a"):
        sw.validate_manifest(bad)
    bad = json.loads(json.dumps(m))
    bad["points"]["theta"][1]["alpha"] = 0.7
    with pytest.raises(ValueError, match="coordinates"):
        sw.validate_manifest(bad)
    bad = json.loads(json.dumps(m))
    bad["spaces"].append("best_of_n")
    with pytest.raises(ValueError, match="spaces"):
        sw.validate_manifest(bad)
    with pytest.raises(ValueError, match="format"):
        sw.validate_manifest({**m, "format": "v0"})
    with pytest.raises(ValueError, match="strictly increasing"):
        sw.validate_manifest({**m, "alphas": [1.0, 0.0, 1.25]})


def _script_json(html, el_id):
    m = re.search(rf'<script type="application/json" id="{el_id}">(.*?)</script>', html, re.S)
    assert m, el_id
    assert "<" not in m.group(1)  # nothing in the payload can close or comment out the <script>
    return json.loads(m.group(1))


def test_explorer_html_is_self_contained(tmp_path):
    m = _fake_manifest(tmp_path)
    (tmp_path / "latent_grid.json").write_text(json.dumps(m))
    out = explorer.build(tmp_path / "latent_grid.json")
    html = out.read_text()
    for needle in ('id="pad"', 'id="pad-grid"', 'id="live"', 'sandbox="allow-scripts"', 'id="code-drawer"',
                   'id="code"', 'id="diff"', 'id="walk"', 'id="compare"', 'data-space="theta"', 'data-space="raw"',
                   "Cormorant Garamond", "Crimson Pro", "Source Sans 3", "JetBrains Mono",
                   "--bg: #fdfbf7", "--hl: #c0562b", "29px 29px",
                   '<header class="top">', 'href="#demo"', 'href="#how"', '<section id="demo">', 'class="figure"',
                   '<section id="how">', 'id="pipeline-wide"', 'id="pipeline-tall"', 'id="pipeline-caption"',
                   "Steering AI <em>Aesthetics</em> in Weight Space", "Japanese Sumi-e Ink Wash", '<footer class="foot">'):
        assert needle in html, needle
    markup = html.split('<script type="application/json"')[0]
    for gone in ("Jump", "Replay", "ghost", "nonlinearity", "ΔW", "α"):  # the old cluttered chrome stays gone
        assert gone not in markup, gone
    for layout in ("wide", "tall"):
        svg = re.search(rf'<svg class="pipeline pipeline-{layout}".*?</svg>', html, re.S).group(0)
        assert re.findall(r'data-step="(\w+)"', svg) == ["prompt", "theta", "code", "browser", "judge"]
        assert "zero backpropagation" in svg and sw.NEUTRAL_PROMPT in svg  # captions ride on the nodes
    assert 'id="repo-link"' not in html
    linked = explorer.build(tmp_path / "latent_grid.json", tmp_path / "gh.html",
                            repo_url='https://github.com/x/y?a=1&b="2"').read_text()
    assert 'id="repo-link" href="https://github.com/x/y?a=1&amp;b=&quot;2&quot;"' in linked
    data = _script_json(html, "grid-data")
    assert data["spaces"] == ["theta", "raw"] and data["p5"] == {"mode": "inline"}
    p = data["points"]["raw"][0]
    assert p["img"].startswith("data:image/jpeg;base64,") and "</script><!--" in p["code"]
    p5src = _script_json(html, "p5-src")
    assert isinstance(p5src, str) and len(p5src) > 100_000
    # relative mode: p5 is referenced, not embedded
    rel = explorer.build(tmp_path / "latent_grid.json", tmp_path / "rel.html", p5_mode="relative").read_text()
    d = _script_json(rel, "grid-data")
    assert d["p5"]["mode"] == "relative" and d["p5"]["src"].endswith(".min.js") and len(rel) < len(html) - 100_000


def _culture_manifests(tmp_path):
    """Three style-pair manifests in sibling dirs; the second has only the theta space and a 2x2 grid."""
    specs = [("indian", "japanese", ("theta", "raw"), (0.0, 1.0, 1.25)), ("indian", "moroccan", ("theta",), (0.0, 1.0)),
             ("japanese", "dutch", ("theta", "raw"), (0.0, 1.0, 1.25))]
    paths = []
    for a, b, spaces, A in specs:
        d = tmp_path / f"{a}-{b}"
        d.mkdir()
        m = _fake_manifest(d, spaces=spaces, A=A)
        m["styles"] = {"a": sw.style_meta(a), "b": sw.style_meta(b)}
        (d / "latent_grid.json").write_text(json.dumps(m))
        paths.append(d / "latent_grid.json")
    return paths


def test_explorer_single_manifest_has_no_pair_switcher(tmp_path):
    m = _fake_manifest(tmp_path)
    (tmp_path / "latent_grid.json").write_text(json.dumps(m))
    html = explorer.build(tmp_path / "latent_grid.json").read_text()
    as_list = explorer.build([tmp_path / "latent_grid.json"], tmp_path / "list.html").read_text()
    assert html == as_list  # a one-element list is the single-manifest page, byte for byte
    assert 'id="pairbar"' not in html and "data-pair=" not in html
    assert "pairs" not in _script_json(html, "grid-data")


def test_explorer_multi_manifest_embeds_every_pair(tmp_path):
    paths = _culture_manifests(tmp_path)
    out = explorer.build(paths, tmp_path / "explorer.html")
    html = out.read_text()
    bar = re.search(r'<div class="pairbar" id="pairbar".*?</div>', html, re.S).group(0)
    assert re.findall(r'data-pair="(\d)" aria-pressed="(\w+)">([^<]+)<', bar) == [
        ("0", "true", "Indian × Japanese"), ("1", "false", "Indian × Moroccan"), ("2", "false", "Japanese × Dutch")]
    assert html.index('id="pairbar"') < html.index('class="toolbar"')
    data = _script_json(html, "grid-data")
    assert data["p5"] == {"mode": "inline"} and [p["label"] for p in data["pairs"]] == [
        "Indian × Japanese", "Indian × Moroccan", "Japanese × Dutch"]
    assert [p["spaces"] for p in data["pairs"]] == [["theta", "raw"], ["theta"], ["theta", "raw"]]
    for p in data["pairs"]:  # thumbnails resolve against each manifest's own directory
        assert all(q["img"].startswith("data:image/jpeg;base64,") for sp in p["spaces"] for q in p["points"][sp])
    assert "<title>Steering AI Aesthetics in Weight Space · Indian × Japanese</title>" in html
    assert 'id="corner-a">Indian<' in html and 'id="corner-b">Japanese<' in html
    # CLI: several positional manifests + --out
    cli_out = tmp_path / "cli.html"
    assert explorer.main([*map(str, paths), "--out", str(cli_out), "--p5", "relative"]) == 0
    assert len(_script_json(cli_out.read_text(), "grid-data")["pairs"]) == 3


@needs_chromium
def test_explorer_pair_switcher_in_chromium(tmp_path):
    from playwright.sync_api import sync_playwright

    out = explorer.build(_culture_manifests(tmp_path), tmp_path / "explorer.html")
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True, args=["--disable-accelerated-2d-canvas"])
        page = b.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("https://fonts.*/**", lambda r: r.abort())
        page.goto(out.as_uri())
        page.frame_locator("#live").locator("canvas").first.wait_for(timeout=10_000)
        assert page.locator("#pairbar").is_visible() and page.locator("#pairbar [data-pair]").count() == 3
        assert page.locator("#pad-grid .pad-tile").count() == 6
        page.evaluate("window.__explorer.setSpace('raw'); window.__explorer.setCursor(1.25, 1.0)")
        page.click("#compare")
        # theta-only 2x2 pair: compare and raw drop away, cursor clamps onto the smaller grid
        page.click('#pairbar [data-pair="1"]')
        st = page.evaluate("({pair: window.__explorer.state.pair, space: window.__explorer.state.space,"
                           " compare: window.__explorer.state.compare, cell: window.__explorer.state.cell})")
        assert st == {"pair": 1, "space": "theta", "compare": False, "cell": [1, 1]}
        assert page.locator("#pad-grid .pad-tile").count() == 4 and page.locator("#pad-grid .pad-tile.sel").count() == 1
        assert page.locator("#corner-a").inner_text() == "Indian" and page.locator("#corner-b").inner_text() == "Moroccan"
        assert not page.locator("#compare").is_visible() and not page.locator("#card-b").is_visible()
        assert page.locator('#pairbar [data-pair="1"]').get_attribute("aria-pressed") == "true"
        assert page.title().endswith("Indian × Moroccan") and "Moroccan Zellige Mosaic" in page.locator(".full-b").inner_text()
        page.click('#pairbar [data-pair="2"]')
        assert page.locator("#corner-a").inner_text() == "Japanese" and page.locator("#corner-b").inner_text() == "Dutch"
        assert page.locator("#pad-grid .pad-tile").count() == 6 and page.locator("#compare").is_visible()
        page.click("#compare")
        page.frame_locator("#live-b").locator("canvas").first.wait_for(timeout=10_000)
        page.wait_for_timeout(300)
        assert page.frame_locator("#live").locator("canvas").count() >= 1
        assert page.evaluate("document.documentElement.scrollWidth") <= 1280
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(200)
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        b.close()
    assert errors == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("mix", [StyleMix(0, 0), StyleMix(1, 0), StyleMix(0, 1), StyleMix(1, 1), StyleMix(1.25, 1.25, 0.9),
                                 StyleMix(0.5, 0.25, 0.2)])
def test_dry_style_sketches_are_valid_js(mix, tmp_path):
    f = tmp_path / "s.js"
    f.write_text(flower_sketch(mix))
    r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_dry_style_code_morphs():
    base, sumie, crt, hyb = (flower_sketch(StyleMix(*m)) for m in ((0, 0), (1, 0), (0, 1), (1, 1)))
    assert "PALETTE" in base and "inkPetal" not in base and "neonBloom" not in base
    assert "inkPetal" in sumie and "seal(" in sumie and "neonBloom" not in sumie and "PALETTE" not in sumie
    assert "neonBloom" in crt and "scanlines" in crt and "inkPetal" not in crt
    assert "inkPetal" in hyb and "neonBloom" in hyb
    assert "GLITCH" in flower_sketch(StyleMix(1, 0, 0.5)) and "ECHO" in flower_sketch(StyleMix(1.25, 0))


@needs_chromium
def test_explorer_runs_in_chromium(tmp_path):
    from playwright.sync_api import sync_playwright

    m = _fake_manifest(tmp_path)
    (tmp_path / "latent_grid.json").write_text(json.dumps(m))
    out = explorer.build(tmp_path / "latent_grid.json")
    with sync_playwright() as pw:
        b = pw.chromium.launch(headless=True, args=["--disable-accelerated-2d-canvas"])
        page = b.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("https://fonts.*/**", lambda r: r.abort())  # offline file:// open
        page.goto(out.as_uri())
        live = page.frame_locator("#live")
        live.locator("canvas").first.wait_for(timeout=10_000)
        assert page.locator("#pad-grid .pad-tile").count() == 6
        assert not page.locator("#code").is_visible()  # hidden in collapsed drawer by default
        # move to the hybrid point in raw space and open the code drawer with diff on
        page.evaluate("window.__explorer.setSpace('raw'); window.__explorer.setCursor(1.02, 0.97)")
        page.locator("#code-drawer summary").click()
        page.click("#diff")
        st = page.evaluate("({cell: window.__explorer.state.cell, space: window.__explorer.state.space})")
        assert st == {"cell": [1, 1], "space": "raw"}
        assert page.locator("#code .ln.add").count() > 5 and page.locator("#code .ln.del").count() > 0
        assert "z(1.0,1.0)" in page.locator("#code").inner_text()
        assert page.locator("#pad-grid .pad-tile.sel").count() == 1
        page.wait_for_timeout(400)
        assert page.frame_locator("#live").locator("canvas").count() >= 1
        # Side-by-side compare + auto walk
        page.click("#compare")
        assert page.locator("#card-b").is_visible()
        page.frame_locator("#live-b").locator("canvas").first.wait_for(timeout=10_000)
        page.click("#walk")
        page.wait_for_timeout(700)
        assert page.evaluate("window.__explorer.state.walking") is True
        page.click("#walk")
        assert page.evaluate("document.documentElement.scrollWidth") <= 1280
        assert page.locator("#badge-wrap .badge").inner_text().lower() == "dry-run preview"
        # how-it-works diagram: clicking a block explains it
        cap = page.locator("#pipeline-caption")
        assert "Click any block" in cap.inner_text()
        assert page.locator("#pipeline-wide").is_visible() and not page.locator("#pipeline-tall").is_visible()
        page.locator('#pipeline-wide [data-step="judge"]').click()
        assert cap.inner_text().startswith("VLM Judge.") and "zero backpropagation" in cap.inner_text()
        assert page.locator('.pipeline .node.on').count() == 2  # both layouts stay in sync
        page.locator('#pipeline-wide [data-step="theta"]').focus()
        page.keyboard.press("Enter")
        assert cap.inner_text().startswith("Theta Latent Space.")
        # phone width: stacked diagram, no horizontal overflow
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_timeout(200)
        assert not page.locator("#pipeline-wide").is_visible() and page.locator("#pipeline-tall").is_visible()
        page.locator('#pipeline-tall [data-step="browser"]').click()
        assert cap.inner_text().startswith("Headless Browser.")
        assert page.evaluate("document.documentElement.scrollWidth") <= 390
        b.close()
    assert errors == []


# ------------------------------------------------------------------------------ end to end
@needs_chromium
def test_dry_run_sweep_builds_explorer(tmp_path):
    out = tmp_path / "dry"
    assert sw.main(["--dry-run", "--alphas", "0,1,1.25", "--betas", "0,1", "--out", str(out), "--workers", "2", "--frames", "8"]) == 0
    m = json.loads((out / "latent_grid.json").read_text())
    sw.validate_manifest(m)
    assert m["spaces"] == ["theta", "raw"] and len(m["points"]["theta"]) == 6
    for sp in m["spaces"]:
        for p in m["points"][sp]:
            assert p["ok"], (sp, p["name"], p["failure"], p["errors"])
            assert (out / p["thumb"]).exists() and (out / p["png"]).exists() and (out / p["js"]).read_text() == p["code"]
    base = m["points"]["theta"][0]
    assert base["mix"] == {"ink": 0.0, "neon": 0.0, "glitch": 0.0} and base["dw_norm"] == 0.0
    sa = m["points"]["theta"][sw.grid_index(m["alphas"], 1, 0)]
    assert abs(sa["mix"]["ink"] - 1) < 1e-3 and abs(sa["mix"]["neon"]) < 1e-3  # endpoints decode exactly
    assert all(p["mix"]["glitch"] > 0 for p in m["points"]["raw"][1:])
    assert (out / "explorer.html").stat().st_size > 1_000_000


@needs_chromium
def test_real_sweep_on_evolved_dry_runs(tmp_path):
    """The non-dry path end to end: four tiny evolved runs -> Experiment rebuild -> batched greedy grid."""
    import run_ttt

    runs = {}
    for space in ("theta", "raw"):
        for style in ("sumie", "crt"):
            rd = tmp_path / f"{style}-{space}"
            assert run_ttt.main(["--dry-run", "--space", space, "--run-dir", str(rd), "--rounds", "1", "--pairs", "2",
                                 "--aesthetic", style, "--prompt-preset", "neutral"]) == 0
            runs[style, space] = rd
    out = tmp_path / "explorer"
    assert sw.main(["--delta-a", str(runs["sumie", "theta"]), "--delta-b", str(runs["crt", "theta"] / "delta_z.pt"),
                    "--raw-a", str(runs["sumie", "raw"]), "--raw-b", str(runs["crt", "raw"]),
                    "--alphas", "0,1,1.5", "--betas", "0,1", "--out", str(out), "--frames", "5"]) == 0
    m = json.loads((out / "latent_grid.json").read_text())
    sw.validate_manifest(m)
    assert m["spaces"] == ["theta", "raw"] and m["prompt"] == sw.NEUTRAL_PROMPT and m["decoding"]["greedy"]
    assert m["styles"]["a"]["name"] == "Japanese Sumi-e Ink Wash" and m["styles"]["b"]["name"] == "Retro Neon CRT Wireframe"
    for sp in m["spaces"]:
        assert m["points"][sp][0]["dw_norm"] == pytest.approx(0, abs=1e-4)  # (0, 0) is the base adapter
        assert all(p["code"] for p in m["points"][sp])
    assert (out / "explorer.html").exists()
