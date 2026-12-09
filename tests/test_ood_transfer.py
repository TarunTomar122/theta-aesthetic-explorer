"""OOD non-flower transfer: inputs, run-compat checks, manifest schema, parchment grid, end-to-end dry runs."""
import json

import pytest
from PIL import Image, ImageChops

import ood_transfer as ood
from tests.test_renderer import _chromium_available

needs_chromium = pytest.mark.skipif(not _chromium_available(), reason="playwright chromium not installed")

TAIL = "rich background texture, fine linework, and decorative framing."
HEAD = "Create a detailed, gallery-grade 512x512 p5.js generative art composition of "


# ------------------------------------------------------------------------------ inputs
def test_default_subject_prompts_are_exact():
    subs = ood.resolve_subjects(ood.DEFAULT_SUBJECTS)
    assert [s["key"] for s in subs] == ["bird", "house", "mountain", "teapot"]
    assert [s["label"] for s in subs] == ["Bird", "House", "Mountain", "Teapot"]
    want = {
        "bird": "a bird perched on a branch with intricate feathers, ",
        "house": "a house with intricate architecture, ",
        "mountain": "a mountain landscape with layered peaks, sky, ",
        "teapot": "a teapot with ornate curves, ",
    }
    for s in subs:
        assert s["prompt"] == HEAD + want[s["key"]] + TAIL
        assert "flower" not in s["prompt"] and "petal" not in s["prompt"]


def test_custom_subjects_and_errors():
    subs = ood.resolve_subjects(" teapot , lighthouse, koi_pond=Draw koi in a pond.")
    assert [s["key"] for s in subs] == ["teapot", "lighthouse", "koi_pond"]
    assert subs[1]["prompt"] == HEAD + "a lighthouse, " + TAIL
    assert subs[2] == {"key": "koi_pond", "label": "Koi Pond", "prompt": "Draw koi in a pond."}
    for bad in ("", " , ", "bird,bird"):
        with pytest.raises(SystemExit):
            ood.resolve_subjects(bad)


def test_parse_runs(tmp_path):
    assert ood.parse_runs(["indian=runs/a", "runs/b", "dutch = runs/c/delta_z.pt"]) == [
        ("indian", ood.Path("runs/a")), (None, ood.Path("runs/b")), ("dutch", ood.Path("runs/c/delta_z.pt"))]
    with pytest.raises(SystemExit, match="reserved"):
        ood.parse_runs(["Default=runs/a"])


def _fake_run(root, name, **cfg):
    d = root / name
    d.mkdir()
    base = {"space": "theta", "base_model": "Qwen/Qwen2.5-Coder-7B-Instruct", "lora_r": 4, "lora_alpha": 8.0,
            "lora_targets": "k_proj,v_proj", "lora_layers": "all", "lora_seed": 0, "init_adapter": None,
            "theta_model": "theta-200M", "latent_constraint": "clip", "clip_mult": 1.5, "dry_run": False,
            "aesthetic": name.split("-")[0], "prompt_text": "flowers"}
    (d / "config.json").write_text(json.dumps({**base, **cfg}))
    (d / "delta_z.pt").write_bytes(b"")
    return d


def test_load_columns_checks_layout(tmp_path):
    a, b = _fake_run(tmp_path, "indian-theta"), _fake_run(tmp_path, "moroccan-theta")
    cols, cfg = ood.load_columns(ood.parse_runs([f"{a}", f"zellige={b / 'delta_z.pt'}"]))
    assert [c["key"] for c in cols] == ["indian", "zellige"] and cfg["lora_r"] == 4
    assert cols[0]["label"] == "Indian" and cols[1]["label"] == "Zellige" and cols[1]["aesthetic"] == "moroccan"
    assert cols[0]["train_prompt"] == "flowers"
    c = _fake_run(tmp_path, "dutch-theta", lora_r=8)
    with pytest.raises(SystemExit, match="lora_r"):
        ood.load_columns(ood.parse_runs([str(a), str(c)]))
    r = _fake_run(tmp_path, "japanese-raw", space="raw")
    with pytest.raises(SystemExit, match="raw"):
        ood.load_columns(ood.parse_runs([str(r)]))
    with pytest.raises(SystemExit, match="duplicate"):
        ood.load_columns(ood.parse_runs([str(a), f"indian={b}"]))
    with pytest.raises(SystemExit, match="not found"):
        ood.load_columns(ood.parse_runs([str(tmp_path / "nope")]))


# ------------------------------------------------------------------------------ manifest + grid
def _fake_manifest(tmp_path, cols=("default", "indian", "japanese"), subs=("bird", "teapot")):
    cells = []
    for i, s in enumerate(subs):
        (tmp_path / s).mkdir(exist_ok=True)
        for j, c in enumerate(cols):
            ok = (s, c) != ("teapot", "japanese")
            png = None
            if ok:
                png = f"{s}/{c}.png"
                Image.new("RGB", (512, 512), (40 * j, 90 + 50 * i, 120)).save(tmp_path / png)
            cells.append({"subject": s, "column": c, "ok": ok, "failure": None if ok else "no_code", "png": png})
    return {"format": ood.FORMAT, "decoding": {"greedy": True, "temperature": 0, "seed": ood.SEED},
            "subjects": [{"key": s, "label": s.title(), "prompt": ""} for s in subs],
            "columns": [{"key": c, "label": ood.display_name(c) if c != "default" else "Default"} for c in cols],
            "cells": cells, "grid": "ood_grid.png"}


def test_validate_manifest(tmp_path):
    m = _fake_manifest(tmp_path)
    ood.validate_manifest(m)
    with pytest.raises(ValueError, match="format"):
        ood.validate_manifest({**m, "format": "v0"})
    with pytest.raises(ValueError, match="column 0"):
        ood.validate_manifest({**m, "columns": m["columns"][1:] + m["columns"][:1]})
    with pytest.raises(ValueError, match="exactly once"):
        ood.validate_manifest({**m, "cells": m["cells"][:-1]})
    with pytest.raises(ValueError, match="exactly once"):
        ood.validate_manifest({**m, "cells": m["cells"][:-1] + m["cells"][:1]})


def _inked(im):
    return ImageChops.difference(im, Image.new("RGB", im.size, ood.PAPER)).getbbox() is not None


def test_grid_is_parchment_with_headers(tmp_path):
    m = _fake_manifest(tmp_path)
    out = ood.build_grid(m, tmp_path, tmp_path / "ood_grid.png", tile=120)
    im = Image.open(out).convert("RGB")
    k = 120 / 360
    gap, margin, row_w, head_h = round(16 * k), round(36 * k), round(150 * k), round(78 * k)
    assert im.size == (2 * margin + row_w + 3 * 120 + 2 * gap, 2 * margin + head_h + 2 * 120 + gap)
    assert im.getpixel((2, 2)) == ood.PAPER == (0xFD, 0xFB, 0xF7)
    assert im.getpixel((im.width - 2, im.height - 2)) == ood.PAPER
    x = lambda j: margin + row_w + j * (120 + gap)  # noqa: E731
    y = lambda i: margin + head_h + i * (120 + gap)  # noqa: E731
    assert im.getpixel((x(1) + 60, y(0) + 60)) == (40, 90, 120)  # bird x indian tile lands in its cell
    assert im.getpixel((x(2) + 5, y(1) + 5)) == ood.EMPTY  # failed teapot x japanese -> placeholder
    header = im.crop((x(0), margin, x(2) + 120, margin + head_h))
    assert _inked(header)  # column headers were drawn
    rows = im.crop((margin, y(0), margin + row_w, y(1) + 120))
    assert _inked(rows)  # row headers were drawn


# ------------------------------------------------------------------------------ end to end
@needs_chromium
def test_dry_run_end_to_end(tmp_path):
    out = tmp_path / "ood"
    assert ood.main(["--dry-run", "--subjects", "bird,teapot", "--out", str(out), "--frames", "5", "--tile", "96"]) == 0
    m = json.loads((out / "ood_manifest.json").read_text())
    ood.validate_manifest(m)
    assert m["dry_run"] and m["decoding"] == {"greedy": True, "temperature": 0, "seed": 424242, "max_new_tokens": m["decoding"]["max_new_tokens"]}
    assert [c["label"] for c in m["columns"]] == ["Default", "Indian", "Japanese", "Moroccan", "Dutch"]
    assert m["columns"][0]["dw_norm"] == pytest.approx(0, abs=1e-4)  # column 0 is exactly the base adapter
    assert all(c["dw_norm"] > 1e-3 for c in m["columns"][1:])
    assert len(m["cells"]) == 10
    for c in m["cells"]:
        assert c["ok"], c
        assert (out / c["png"]).exists() and (out / c["js"]).read_text().strip()
        assert Image.open(out / c["png"]).size == (512, 512)
    assert Image.open(out / "ood_grid.png").getpixel((1, 1)) == ood.PAPER


@needs_chromium
def test_real_path_on_evolved_dry_run(tmp_path):
    """The --runs path: evolved run dir -> Experiment rebuild from config.json -> delta_z.pt residual decode."""
    import run_ttt

    rd = tmp_path / "indian-theta"
    assert run_ttt.main(["--dry-run", "--space", "theta", "--run-dir", str(rd), "--rounds", "1", "--pairs", "2",
                         "--aesthetic", "indian", "--prompt-preset", "rich"]) == 0
    out = tmp_path / "ood"
    assert ood.main(["--runs", f"indian={rd}", "--subjects", "house", "--out", str(out), "--frames", "5", "--tile", "96"]) == 0
    m = json.loads((out / "ood_manifest.json").read_text())
    assert [c["key"] for c in m["columns"]] == ["default", "indian"]
    assert m["columns"][1]["source"].endswith("delta_z.pt") and "flower" in m["train_prompt"]
    assert m["columns"][0]["dw_norm"] == pytest.approx(0, abs=1e-4)
    assert all(c["ok"] for c in m["cells"]) and (out / "ood_grid.png").exists()
