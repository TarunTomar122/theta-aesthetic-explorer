"""SD-Turbo + Theta pipeline on CPU with tiny real diffusers UNet/VAE, random Theta and a toy CLIP:
LoRA flat-buffer packing, one-step maths, Theta residual decoding, CLIP judge, ES loop + resume,
2D sweep, OOD transfer and the standalone explorer."""
import json
import re
import shutil

import pytest
import torch
from diffusers import EulerDiscreteScheduler
from PIL import Image

import sd_sweep_2d as sw
import sd_theta_ttt as sd

DRY = {"dry_run": True, "lora_r": 4, "lora_alpha": 8.0, "lora_scope": "up-cross", "lora_seed": 0,
       "latent_constraint": "clip", "clip_mult": 1.5, "theta_model": "theta-200M", "model": sd.SD_MODEL, "size": 64}


@pytest.fixture(scope="module")
def gen():
    return sd.OneStepSD.tiny("cpu", lora_kwargs={"r": 4, "alpha": 8.0, "scope": "up-cross", "seed": 0})


# ------------------------------------------------------------------------------ LoRA packing
def test_target_modules_and_canonical_keys():
    assert sd.lora_target_modules("all") == ["to_q", "to_k", "to_v", "to_out.0"]
    rx = sd.lora_target_modules("up-cross")
    assert re.fullmatch(rx, "up_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0")
    assert not re.fullmatch(rx, "up_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q")
    assert not re.fullmatch(rx, "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k")
    assert re.fullmatch(sd.lora_target_modules("cross"), "mid_block.attentions.0.transformer_blocks.0.attn2.to_v")
    assert sd.canonical_key("a.to_q.lora_A.default.weight") == "a.to_q.lora_A.weight"


def test_lora_params_are_views_of_one_flat_buffer(gen):
    lora = gen.lora
    assert lora.n_modules == 8 and len(lora.keys) == 16
    assert all(re.search(r"up_blocks\..*attn2\.to_(q|k|v|out\.0)\.lora_[AB]\.weight$", k) for k in lora.keys)
    params = [p for n, p in gen.unet.named_parameters() if ".lora_" in n]
    lo, hi = lora.flat.data_ptr(), lora.flat.data_ptr() + lora.flat.numel() * 4
    assert all(lo <= p.data_ptr() < hi and p.dtype == torch.float32 for p in params)
    # PEFT default init from a CPU generator: A ~ U(+-1/sqrt(in)), B = 0; reproducible
    for k, t in lora.state_dict(lora.w0).items():
        if ".lora_B." in k:
            assert t.abs().max() == 0
        else:
            assert 0 < t.abs().max() <= 1 / t.shape[1] ** 0.5
    again = sd.OneStepSD.tiny("cpu", lora_kwargs={"r": 4, "alpha": 8.0, "scope": "up-cross", "seed": 0})
    assert torch.equal(again.lora.w0, lora.w0)
    # load = one in-place copy that every PEFT parameter sees; state dict round trip
    w = torch.randn(lora.n_params)
    lora.load(w)
    assert torch.equal(torch.cat([p.detach().reshape(-1) for p in params]), w)
    assert torch.equal(lora.flat_from_state_dict(lora.state_dict()), w)
    lora.load(lora.w0)


def test_bf16_unet_with_fp32_lora_and_unbinding_guard():
    from diffusers import UNet2DConditionModel

    g = sd.OneStepSD.tiny("cpu", lora_kwargs={"scope": "up-cross"})
    # real path: the base model is cast first, the LoRA is attached afterwards (stays fp32, bound to flat)
    unet = UNet2DConditionModel.from_config(g.unet.config).to(torch.bfloat16).eval()
    lora = sd.UNetLoRA(unet, scope="up-cross")
    me = sd.OneStepSD(unet, g.vae, EulerDiscreteScheduler(timestep_spacing="trailing"), g._encode, lora, "cpu",
                      torch.bfloat16, size=64)
    W = torch.stack([lora.w0, lora.w0 + 0.5 * torch.randn(lora.n_params)])
    imgs = me.render(W, "a flower", me.noise(1))
    assert imgs.dtype == torch.float32 and torch.isfinite(imgs).all() and (imgs[0] - imgs[1]).abs().max() > 0
    unet.to(torch.bfloat16)  # casts (re-allocates) the fp32 LoRA params -> must fail loudly, not silently ignore the weights
    with pytest.raises(RuntimeError, match="re-allocated"):
        me.render(W, "a flower", me.noise(1))


def test_zero_B_is_the_untouched_model_and_weights_move_the_image(gen):
    noise = gen.noise(7)
    base = gen.render(gen.lora.w0[None], "a flower", noise)
    gen.unet.disable_adapters()
    try:
        plain = gen.decode(gen.denoise(noise, gen.embed("a flower")))
    finally:
        gen.unet.enable_adapters()
    assert torch.allclose(base, plain, atol=1e-6)
    W = gen.lora.w0[None] + 0.5 * torch.randn(2, gen.lora.n_params)
    imgs = gen.render(torch.cat([gen.lora.w0[None], W]), "a flower", noise)
    assert imgs.shape == (3, 3, 64, 64) and 0 <= imgs.min() and imgs.max() <= 1
    assert torch.allclose(imgs[0], base[0], atol=1e-6)  # CRN: same weights + same noise -> same image
    assert sd.image_shift(imgs[1:], base) > 1e-3
    gen.lora.load(gen.lora.w0)


@pytest.mark.parametrize("pred", ["epsilon", "v_prediction"])
def test_one_step_maths_matches_euler_scheduler(gen, pred):
    sch = EulerDiscreteScheduler(timestep_spacing="trailing", prediction_type=pred)
    me = sd.OneStepSD(gen.unet, gen.vae, sch, gen._encode, gen.lora, "cpu", torch.float32, size=64)
    sch.set_timesteps(1)
    t = sch.timesteps[0]
    lat = torch.randn(2, 4, 32, 32) * sch.init_noise_sigma
    out = torch.randn_like(lat)
    assert torch.allclose(sch.scale_model_input(lat, t), lat / (me.sigma ** 2 + 1) ** 0.5)
    ref = sch.step(out, t, lat).prev_sample
    assert torch.allclose(me.x0(out, lat), ref, rtol=1e-4, atol=1e-3)  # float32 at sigma ~ 14.6


# ------------------------------------------------------------------------------ Theta + judge
def test_theta_residual_decoding_is_exact_at_z0(gen, tmp_path):
    codec = sd.build_codec(DRY, gen.lora, torch.device("cpu"), tmp_path)
    assert codec.n_params == gen.lora.n_params and codec.keys == gen.lora.keys
    W = codec.weights(codec.x0[None])
    assert torch.allclose(W[0], gen.lora.w0, atol=1e-6)
    X = codec.x0[None] + 2.0 * torch.randn(2, codec.dim)
    dW = codec.weights(X) - gen.lora.w0
    assert dW.abs().max() > 0
    # 2D plane: (0, 0) is w0, (1, 0) equals residual decoding of z0 + dz_A
    dA, dB = X[0] - codec.x0, X[1] - codec.x0
    G = codec.weights_at_grid(dA, dB, [(0.0, 0.0), (1.0, 0.0)])
    assert torch.allclose(G[0], gen.lora.w0, atol=1e-6) and torch.allclose(G[1], W[0] + dW[0], atol=1e-5)


def test_clip_judge_formula_and_preprocess():
    j = sd.CLIPJudge.toy(sd.STYLES["japanese"]["prompt"])
    imgs = torch.rand(3, 3, 64, 80)
    assert j.preprocess(imgs).shape == (3, 3, 224, 224)
    s = j.score(imgs)
    e = j.embed_images(imgs)
    manual = 100 * (e @ j.text["style"] - 0.35 * (e @ j.text["anti"]) + 0.30 * (e @ j.text["subject"]))
    assert torch.allclose(s["score"], manual, atol=1e-4)
    assert torch.allclose(s["cos_style"], e @ j.text["style"])
    st = j.embed_text([sd.STYLES["japanese"]["prompt"], sd.STYLES["indian"]["prompt"]])
    multi = sw.style_scores(j, imgs, st)
    assert torch.allclose(multi[:, 0], s["score"], atol=1e-4)


def test_bisect_log_hits_target():
    x, trace = sd.bisect_log(lambda s: s ** 2, 0.25, 0.01, 10.0, iters=20)
    assert abs(x - 0.5) < 1e-3 and len(trace) == 20


# ------------------------------------------------------------------------------ ES loop
@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("sd-runs")
    out = {}
    for space in ("theta", "raw"):
        for style in ("indian", "japanese"):
            d = root / f"{style}-{space}"
            assert sd.main(["--dry-run", "--style", style, "--space", space, "--rounds", "3", "--pairs", "2",
                            "--snapshot-every", "2", "--run-dir", str(d)]) == 0
            out[(style, space)] = d
    return out


def test_es_run_outputs(runs):
    d = runs[("indian", "theta")]
    journal = [json.loads(x) for x in (d / "journal.jsonl").read_text().splitlines()]
    assert [r["round"] for r in journal] == [0, 1, 2]
    for r in journal:
        assert len(r["pop_scores"]) == 4 and r["best_center_score"] >= max(r["center_score"], r["pop_best"]) - 1e-6
    assert journal[-1]["best_center_score"] == max(max(r["center_score"], r["pop_best"]) for r in journal)
    for f in ("delta_z.pt", "state.pt", "best.png", "base.png", "scores.png", "evolution_grid.png", "calibration.json",
              "rounds/r000/center.jpg", "rounds/r000/best.jpg", "rounds/r000/population.jpg", "rounds/r002/population.jpg"):
        assert (d / f).exists(), f
    blob = torch.load(d / "delta_z.pt", weights_only=False)
    assert blob["space"] == "theta" and blob["style"] == "indian" and blob["delta"].abs().max() > 0
    calib = json.loads((d / "calibration.json").read_text())
    assert calib["sigma"] > 0 and calib["theta"]["windows"] >= 1 and calib["lora"]["n_params"] == 2048
    assert Image.open(d / "best.png").size == (64, 64)


def test_raw_run_outputs(runs):
    d = runs[("japanese", "raw")]
    blob = torch.load(d / "delta_w.pt", weights_only=False)
    assert blob["space"] == "raw" and len(blob["keys"]) == 16 and blob["delta"].numel() == 2048
    st = torch.load(d / "state.pt", weights_only=False)
    assert st["es"]["scale"] is not None and st["es"]["scale"].numel() == 2048
    calib = json.loads((d / "calibration.json").read_text())
    assert calib["raw_scale"]["multiplier"] > 0


def test_resume_extends_and_completed_run_is_skipped(runs, tmp_path):
    d = tmp_path / "resume"
    shutil.copytree(runs[("japanese", "theta")], d)
    args = ["--dry-run", "--style", "japanese", "--rounds", "3", "--pairs", "2", "--run-dir", str(d)]
    assert sd.main(args) == 0  # already complete: no-op
    assert len((d / "journal.jsonl").read_text().splitlines()) == 3
    args[4] = "4"
    assert sd.main(args) == 0
    journal = [json.loads(x) for x in (d / "journal.jsonl").read_text().splitlines()]
    assert [r["round"] for r in journal] == [0, 1, 2, 3]
    with pytest.raises(SystemExit):
        sd.main(["--dry-run", "--style", "indian", "--rounds", "5", "--pairs", "2", "--run-dir", str(d)])


# ------------------------------------------------------------------------------ sweep + explorer
def test_pairs_and_subjects():
    assert sw.default_pairs(["a", "b", "c", "d"]) == [("a", "b"), ("c", "d")]
    assert sw.default_pairs(["a", "b", "c"]) == [("a", "b"), ("c", "a")]
    assert sw.parse_pairs("a:c", ["a", "b", "c"]) == [("a", "c")]
    with pytest.raises(SystemExit):
        sw.parse_pairs("a:z", ["a", "b"])
    s = sw.resolve_subjects("bird,teapot,cat=a black cat")
    assert [x["prompt"] for x in s] == ["a bird", "a teapot", "a black cat"]


def test_sweep_ood_and_explorer(runs, tmp_path):
    out = tmp_path / "explorer"
    argv = ["--runs", f"indian={runs[('indian', 'theta')]}", f"japanese={runs[('japanese', 'theta')]}",
            "--raw-runs", f"indian={runs[('indian', 'raw')]}", f"japanese={runs[('japanese', 'raw')]}",
            "--alphas", "0,0.5,1", "--betas", "0,1", "--subjects", "bird,house", "--out", str(out)]
    assert sw.main(argv) == 0
    m = json.loads((out / "sd_grid.json").read_text())
    sw.validate_manifest(m)
    (pair,) = m["pairs"]
    assert pair["label"] == "Indian × Japanese" and pair["spaces"] == ["theta", "raw"]
    for sp in ("theta", "raw"):
        pts = pair["points"][sp]
        assert len(pts) == 6 and all((out / p["png"]).exists() and (out / p["thumb"]).exists() for p in pts)
        assert Image.open(out / pts[0]["png"]).size == (64, 64)
        assert set(pts[0]["scores"]) == {"a", "b"}
    # (0, 0) is the untouched model in both spaces: identical paintings
    o_t = next(p for p in pair["points"]["theta"] if p["i"] == 0 and p["j"] == 0)
    o_r = next(p for p in pair["points"]["raw"] if p["i"] == 0 and p["j"] == 0)
    a = torch.tensor(list(Image.open(out / o_t["png"]).getdata()), dtype=torch.float)
    b = torch.tensor(list(Image.open(out / o_r["png"]).getdata()), dtype=torch.float)
    assert (a - b).abs().max() <= 1
    # OOD: rows = subjects, columns = Default + theta cultures
    ood = json.loads((out / "ood_manifest.json").read_text())
    assert [c["key"] for c in ood["columns"]] == ["default", "indian", "japanese"] and len(ood["cells"]) == 6
    assert Image.open(out / "ood_grid.png").size[0] > 3 * 360
    assert len(m["evolution"]) == 4
    # explorer: standalone, every painting inlined, all controls present
    page = (out / "explorer.html").read_text()
    for s in ('data-space="theta"', 'data-space="raw"', 'id="compare"', 'id="walk"', 'id="pad"', 'id="ood-img"',
              "Side-by-Side", "Auto Walk", "<q>a flower</q>"):
        assert s in page, s
    data = json.loads(re.search(r'<script type="application/json" id="grid-data">(.*?)</script>', page, re.DOTALL).group(1))
    imgs = [p["img"] for p in data["pairs"][0]["points"]["theta"]]
    assert len(imgs) == 6 and all(x.startswith("data:image/jpeg;base64,") for x in imgs)
    assert data["ood"].startswith("data:image/jpeg") and len(data["evolution"]) == 4
    assert "<script src=" not in page  # no p5 / external JS: images only
    # multiple pairs -> pill switcher
    m2 = dict(m, pairs=[pair, dict(pair, key="japanese-indian", label="Japanese × Indian")])
    html2 = sw.build_explorer(m2, out, tmp_path / "multi.html").read_text()
    assert 'id="pairbar"' in html2 and "Japanese × Indian" in html2
    assert 'id="pairbar"' not in page


def test_incompatible_runs_are_rejected(runs, tmp_path):
    d = tmp_path / "other"
    shutil.copytree(runs[("japanese", "theta")], d)
    cfg = json.loads((d / "config.json").read_text())
    cfg["lora_r"] = 8
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(SystemExit):
        sw.main(["--runs", f"indian={runs[('indian', 'theta')]}", f"japanese={d}", "--out", str(tmp_path / "x")])
