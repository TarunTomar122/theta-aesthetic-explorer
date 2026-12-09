"""ThetaLoRACodec against the real Theta pipeline code (random tiny checkpoint, CPU)."""
from collections import OrderedDict

import pytest
import torch
from theta import EncodedModel

from lora_bank import theta_token_count
from theta_codec import ThetaLoRACodec, random_lape, random_theta_pipeline


def lora_sd(n_layers=2, r=8, d_in=300, d_out=64, extra_rows=0):
    torch.manual_seed(0)
    sd = OrderedDict()
    for l in range(n_layers):
        p = f"base_model.model.model.layers.{l}.self_attn"
        sd[f"{p}.k_proj.lora_A.weight"] = torch.randn(r, d_in)
        sd[f"{p}.k_proj.lora_B.weight"] = torch.randn(d_out + extra_rows, r)
        sd[f"{p}.tiny.lora_B.weight"] = torch.randn(5, 2)  # packed (width <= 2) path
    return sd


@pytest.fixture(scope="module")
def setup():
    sd = lora_sd(extra_rows=1100)  # > 2048 tokens -> multiple windows
    pipe = random_theta_pipeline(seed=0)
    lape = random_lape(sd)
    codec = ThetaLoRACodec(pipe, sd, "cpu", lape=lape, decode_batch=3)
    return pipe, sd, lape, codec


def official(pipe, sd, lape, Z):
    out = pipe.decode(EncodedModel(latents=list(Z.unbind(0)), state_dict=sd), lape=lape).state_dict
    return torch.cat([v.reshape(-1) for v in out.values()])


def test_layout(setup):
    _pipe, sd, _lape, c = setup
    assert c.n_windows >= 2
    assert c.n_params == sum(v.numel() for v in sd.values())
    assert c.n_tokens == theta_token_count([tuple(v.shape) for v in sd.values()])
    assert c.dim == c.n_tokens * 128
    assert torch.equal(c.gather_idx.sort().values.unique(), c.gather_idx.sort().values)  # injective


def test_fast_decode_matches_official_to_state_dict(setup):
    pipe, sd, lape, c = setup
    assert torch.equal(c.dec0, official(pipe, sd, lape, c.z0_full))


def test_batched_residual_decode(setup):
    pipe, sd, lape, c = setup
    g = torch.Generator().manual_seed(1)
    X = c.x0[None] + 0.7 * torch.randn(3, c.dim, generator=g)
    W = c.weights(X)
    for i in range(3):
        expect = c.w0 + official(pipe, sd, lape, c.to_full(X[i : i + 1])[0]) - c.dec0
        torch.testing.assert_close(W[i], expect, rtol=0, atol=1e-5)
    torch.testing.assert_close(c.weights(c.x0[None])[0], c.w0, rtol=0, atol=1e-5)


def test_padding_latents_are_inert(setup):
    _pipe, _sd, _lape, c = setup
    Z = c.to_full(c.x0[None])
    Z2 = Z.clone()
    Z2[:, ~c.valid] += 5.0
    torch.testing.assert_close(c.decode_full(Z), c.decode_full(Z2))  # masked slots never reach w


def test_projection(setup):
    _pipe, _sd, _lape, c = setup
    X = torch.randn(2, c.dim) * 3
    n = c.project(X, "shell").reshape(2, -1, 128).norm(dim=-1)
    torch.testing.assert_close(n, torch.full_like(n, c.prior_radius))
    n = c.project(X, "clip", 1.0).reshape(2, -1, 128).norm(dim=-1)
    assert float(n.max()) <= c.prior_radius + 1e-4
    assert torch.equal(c.project(X, "none"), X)


def test_delta_roundtrip_and_dial(setup, tmp_path):
    _pipe, _sd, _lape, c = setup
    X = c.x0 + 0.3 * torch.randn(c.dim)
    c.save_delta(tmp_path / "d.pt", X, meta={"round": 3})
    d = c.load_delta(tmp_path / "d.pt")
    torch.testing.assert_close(d, X - c.x0)
    W = c.weights_at_alpha(d, [0.0, 1.0])
    torch.testing.assert_close(W[0], c.w0, rtol=0, atol=1e-5)
    torch.testing.assert_close(W[1], c.weights(X[None])[0], rtol=0, atol=1e-5)


def test_induced_delta_rms(setup):
    _pipe, sd, _lape, c = setup
    s = c.induced_delta_rms(0.3, n_probe=2)
    assert s.shape == (c.n_params,) and bool((s > 0).all())
    off = 0
    for v in sd.values():  # constant within each tensor
        seg = s[off : off + v.numel()]
        assert torch.equal(seg, seg[:1].expand_as(seg))
        off += v.numel()


def test_shell_anchor_keeps_w0():
    sd = lora_sd(n_layers=1)
    pipe = random_theta_pipeline(seed=3)
    c = ThetaLoRACodec(pipe, sd, "cpu", lape=random_lape(sd))
    c.set_anchor("shell")
    W = c.weights(c.project(c.x0[None], "shell"))
    torch.testing.assert_close(W[0], c.w0, rtol=0, atol=1e-5)
