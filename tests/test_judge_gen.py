import torch
from PIL import Image

from generator import CRNGumbelSampler, FenceStop
from judge import AESTHETICS, HeuristicJudge, combine, parse_judgement, rubric_prompt

CRIT = AESTHETICS["botanical"]["criteria"]


def test_parse_clean_json():
    txt = '{"composition": 7, "organic_detail": 6, "color_harmony": 8, "texture_craft": 5, "creativity": 6, "brief_fidelity": 9, "rationale": "nice"}'
    v, r, ok = parse_judgement(txt, CRIT)
    assert ok and v["color_harmony"] == 8 and r == "nice"


def test_parse_messy():
    txt = "Sure! ```json\n{'composition': 7, 'organic_detail': 12, \"rationale\": \"lush\",}\n``` color_harmony: 4"
    v, _r, ok = parse_judgement(txt, CRIT)
    assert not ok and v["composition"] == 7 and v["organic_detail"] == 10 and v["color_harmony"] == 4


def test_combine():
    assert combine({"composition": 6.0}, CRIT, 8.0, 0.5) == 7.0
    assert combine({}, CRIT, 8.0, 0.5) == 8.0
    assert combine({}, CRIT, None, 0.5) == 0.0


def test_style_presets_in_prompt():
    p = rubric_prompt("sumie")
    assert "sumi-e" in p and "style_fidelity" in p
    assert "TARGET STYLE" not in rubric_prompt("botanical")


def test_heuristic_judge_orders_blank_below_texture():
    j = HeuristicJudge()
    blank = Image.new("RGB", (64, 64), (255, 255, 255))
    busy = Image.effect_noise((64, 64), 80).convert("RGB")
    a, b = j.score([blank, busy])
    assert b.score > a.score


def test_crn_sampler_reproducible_and_distributional():
    logits = torch.log(torch.tensor([[0.6, 0.3, 0.1]]))
    picks = []
    for s in range(3000):
        p = CRNGumbelSampler([s], 1.0, 1.0, torch.device("cpu"))
        picks.append(int(p(None, logits.clone()).argmax()))
    freq = torch.bincount(torch.tensor(picks), minlength=3).float() / 3000
    torch.testing.assert_close(freq, torch.tensor([0.6, 0.3, 0.1]), atol=0.03, rtol=0)
    a = CRNGumbelSampler([5, 5, 6], 0.7, 0.9, torch.device("cpu"))
    out = a(None, torch.randn(1, 50).repeat(3, 1))
    assert torch.equal(out[0], out[1]) and not torch.equal(out[0], out[2])


def test_fence_stop():
    fence = torch.zeros(10, dtype=torch.long)
    fence[7] = 1
    st = FenceStop(fence, batch=2)
    assert st(torch.tensor([[1, 7], [1, 2]]), None).tolist() == [False, False]
    assert st(torch.tensor([[7], [2]]), None).tolist() == [True, False]
