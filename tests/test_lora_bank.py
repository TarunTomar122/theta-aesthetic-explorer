"""LoRABank vs PEFT: identical key layout, identical logits, correct per-row routing."""
import pytest
import torch

from generator import tiny_causal_lm
from lora_bank import LoRABank, LoRASpec, theta_token_count

peft = pytest.importorskip("peft")


def random_flat(bank, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(bank.n_params, generator=g) * 0.05


def test_keys_match_peft_saved_format():
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict

    spec = LoRASpec(r=4, alpha=8, targets=("k_proj", "v_proj"), layers=(1, 3))
    bank = LoRABank(tiny_causal_lm(), spec, n_slots=2)
    pm = get_peft_model(tiny_causal_lm(), LoraConfig(r=4, lora_alpha=8, target_modules=["k_proj", "v_proj"],
                                                     layers_to_transform=[1, 3], layers_pattern="layers"))
    sd = get_peft_model_state_dict(pm)
    assert list(sd) == bank.keys()
    assert [tuple(v.shape) for v in sd.values()] == bank.shapes()
    assert bank.keys()[0] == "base_model.model.model.layers.1.self_attn.k_proj.lora_A.weight"


def test_logits_match_peft_and_routing(tmp_path):
    from peft import PeftModel

    spec = LoRASpec(r=4, alpha=8, targets=("q_proj", "v_proj", "down_proj"))
    model = tiny_causal_lm()
    bank = LoRABank(model, spec, n_slots=3)
    W = torch.stack([random_flat(bank, s) for s in range(3)])
    bank.set_slots(W)
    ids = torch.randint(0, 320, (1, 10), generator=torch.Generator().manual_seed(0))
    for i in (0, 2):
        bank.save_peft_adapter(W[i], tmp_path / f"a{i}", "tiny")
        ref = PeftModel.from_pretrained(tiny_causal_lm(), tmp_path / f"a{i}").eval()
        bank.route([i])
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids=ids).logits, ref(input_ids=ids).logits, atol=1e-5, rtol=1e-4)
        assert torch.allclose(bank.load_peft_adapter(tmp_path / f"a{i}"), W[i])
    # mixed routing in one batch equals per-slot runs
    bank.route([2, 0, 1, 2])
    with torch.no_grad():
        mixed = model(input_ids=ids.repeat(4, 1)).logits
        for b, slot in enumerate([2, 0, 1, 2]):
            bank.route([slot])
            torch.testing.assert_close(mixed[b], model(input_ids=ids).logits[0], atol=1e-5, rtol=1e-4)
        bank.route(None, enabled=False)
        base = model(input_ids=ids).logits
    ref0 = tiny_causal_lm()
    with torch.no_grad():
        torch.testing.assert_close(base, ref0(input_ids=ids).logits)


def test_peft_init_is_identity_and_token_count():
    spec = LoRASpec(r=8, alpha=16, targets=("k_proj", "v_proj"))
    bank = LoRABank(tiny_causal_lm(), spec, n_slots=1)
    w0 = bank.peft_init(0)
    sd = bank.state_dict_from_flat(w0)
    assert all(float(v.abs().max()) == 0 for k, v in sd.items() if "lora_B" in k)
    assert all(float(v.abs().max()) <= 1 / 256 ** 0.5 + 1e-6 for k, v in sd.items() if "lora_A" in k)
    # Qwen2.5-Coder-3B default (k,v r=16, 36 layers): 768 tokens/layer
    assert theta_token_count([(16, 2048), (256, 16), (16, 2048), (256, 16)]) == 768
