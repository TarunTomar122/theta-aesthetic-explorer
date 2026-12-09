"""SLM p5.js code generator with a whole ES population in one batched ``generate`` call.

* ``LoRABank`` routes batch row b to adapter slot rows[b] (two bmm per LoRA'd linear).
* Common random numbers: sampling is Gumbel-max with one torch.Generator per row, seeded by
  the row's sample seed. Antithetic partners (and every candidate in a round) share seeds,
  so fitness differences come from the weights, not from sampling luck. temperature=0 is
  plain greedy.
* ``FenceStop`` ends a row as soon as its closing ``` fence is emitted (saves the chatter
  after the code block).
"""

from __future__ import annotations

import math
import os

import torch
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from lora_bank import LoRABank, LoRASpec
from prompts import PROMPTS, SYSTEM_PROMPT  # noqa: F401  (re-exported)

class CRNGumbelSampler(LogitsProcessor):
    """Temperature + top-p, then per-row seeded Gumbel noise; greedy argmax == a CRN sample."""

    def __init__(self, seeds: list[int], temperature: float, top_p: float, device: torch.device) -> None:
        self.gens = [torch.Generator(device=device).manual_seed(int(s) & 0x7FFFFFFFFFFFFFFF) for s in seeds]
        self.temperature, self.top_p, self.device = temperature, top_p, device

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        scores = scores.float() / self.temperature
        if self.top_p < 1.0:
            sorted_s, idx = scores.sort(dim=-1, descending=True)
            probs = sorted_s.softmax(-1)
            remove = (probs.cumsum(-1) - probs) > self.top_p
            sorted_s = sorted_s.masked_fill(remove, float("-inf"))
            scores = torch.full_like(scores, float("-inf")).scatter(1, idx, sorted_s)
        V = scores.shape[-1]
        u = torch.stack([torch.rand(V, generator=g, device=self.device) for g in self.gens])
        gumbel = -torch.log(-torch.log(u.clamp(1e-10, 1 - 1e-7)))
        return scores + gumbel


class FenceStop(StoppingCriteria):
    def __init__(self, fence_counts: torch.Tensor, batch: int, n: int = 2) -> None:
        self.fence = fence_counts
        self.count = torch.zeros(batch, dtype=torch.long, device=fence_counts.device)
        self.n = n

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> torch.BoolTensor:
        self.count += self.fence[input_ids[:, -1]]
        return self.count >= self.n


class CodeGenerator:
    def __init__(
        self,
        model_name: str,
        lora: LoRASpec,
        n_slots: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 1536,
        temperature: float = 0.7,
        top_p: float = 0.95,
        gen_batch: int = 64,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        offline = os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true")
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left", local_files_only=offline)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, local_files_only=offline)
        self.model.to(device).eval().requires_grad_(False)
        self.device = torch.device(device)
        self.bank = LoRABank(self.model, lora, n_slots)
        self.max_new_tokens, self.temperature, self.top_p = max_new_tokens, temperature, top_p
        self.gen_batch = gen_batch
        self.system_prompt = system_prompt
        V = max(self.model.config.get_text_config().vocab_size, len(self.tok))
        counts = torch.zeros(V, dtype=torch.long)
        for i, t in enumerate(self.tok.convert_ids_to_tokens(list(range(len(self.tok))))):
            if t and "```" in t:
                counts[i] = t.count("```")
        self.fence_counts = counts.to(self.device)

    @property
    def n_params(self) -> int:
        return self.bank.n_params

    def chat(self, prompt: str) -> str:
        msgs = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def generate(self, prompt: str, rows: list[int | None], seeds: list[int], max_new_tokens: int | None = None) -> list[str]:
        """rows[b] = LoRA slot for batch row b (None = base model); seeds[b] = CRN sample seed."""
        text = self.chat(prompt)
        outs: list[str] = []
        for s in range(0, len(rows), self.gen_batch):
            r, sd = rows[s : s + self.gen_batch], seeds[s : s + self.gen_batch]
            enc = self.tok([text] * len(r), return_tensors="pt", padding=True).to(self.device)
            ids = self._generate_ids(enc["input_ids"], enc["attention_mask"], r, sd, max_new_tokens or self.max_new_tokens, stop=True)
            outs.extend(self.tok.batch_decode(ids[:, enc["input_ids"].shape[1] :], skip_special_tokens=True))
        return outs

    def _generate_ids(self, input_ids, attention_mask, rows, seeds, max_new_tokens, stop: bool):
        if any(r is None for r in rows):
            if not all(r is None for r in rows):
                raise ValueError("mixing base-model rows with LoRA rows in one batch is not supported")
            self.bank.route(None, enabled=False)
        else:
            self.bank.route(rows)
        procs = LogitsProcessorList()
        if self.temperature > 0:
            procs.append(CRNGumbelSampler(seeds, self.temperature, self.top_p, self.device))
        stops = StoppingCriteriaList([FenceStop(self.fence_counts, len(rows))]) if stop else None
        try:
            return self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                logits_processor=procs,
                stopping_criteria=stops,
                pad_token_id=self.tok.pad_token_id,
            )
        finally:
            self.bank.route(None, enabled=True)

    @torch.inference_mode()
    def kl_to_base(self, text: str, rows: list[int]) -> list[float]:
        """Mean per-token KL(base || slot) on a teacher-forced text: a functional perturbation size."""
        enc = self.tok([text], return_tensors="pt").to(self.device)
        self.bank.route(None, enabled=False)
        base = self.model(**enc).logits.float().log_softmax(-1)
        out = []
        for i in range(0, len(rows), self.gen_batch):
            r = rows[i : i + self.gen_batch]
            self.bank.route(r)
            ids = enc["input_ids"].repeat(len(r), 1)
            lp = self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits.float().log_softmax(-1)
            kl = (base.exp() * (base - lp)).sum(-1).mean(-1)
            out.extend(kl.tolist())
        self.bank.route(None, enabled=True)
        return out


# ------------------------------------------------------------------------------ dry run
def tiny_causal_lm(seed: int = 0):
    """A real (random) Qwen2 causal LM small enough for CPU: exercises bank routing + CRN sampling."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=320, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    return Qwen2ForCausalLM(cfg).eval().requires_grad_(False)


class ProceduralGenerator:
    """CPU stand-in for the SLM: the sketch's parameters are a smooth function of each slot's LoRA weights.

    It still runs a real batched ``generate`` through the LoRA bank with CRN sampling on a
    tiny random Qwen2 (so the routing path is exercised), then emits a p5.js sketch whose
    design parameters are tanh-projections of the slot's weights. The ES loop therefore has a
    genuine weights -> rendered image -> score signal to climb.
    """

    def __init__(self, lora: LoRASpec, n_slots: int, device: str = "cpu", temperature: float = 0.7, n_features: int = 8, seed: int = 0) -> None:
        self.model = tiny_causal_lm(seed)
        self.device = torch.device(device)
        self.bank = LoRABank(self.model, lora, n_slots, dtype=torch.float32)
        self.temperature, self.top_p = temperature, 0.95
        g = torch.Generator().manual_seed(seed + 1)
        P = torch.randn(n_features, self.bank.n_params, generator=g)
        self.P = P / P.norm(dim=1, keepdim=True)
        self.w_ref: torch.Tensor | None = None  # set to w0 by the experiment
        self.tau = 0.1  # projection scale of a typical ES perturbation in the dry-run setting
        self.model_name = "procedural-dry-run"

    @property
    def n_params(self) -> int:
        return self.bank.n_params

    def _features(self, rows: list[int | None]) -> torch.Tensor:
        W = torch.stack([self.bank.buf[r].float() if r is not None else self.w_ref for r in rows])
        return torch.tanh(((W - self.w_ref) @ self.P.T) / self.tau)

    @torch.inference_mode()
    def generate(self, prompt: str, rows: list[int | None], seeds: list[int], max_new_tokens: int | None = None) -> list[str]:
        if self.w_ref is None:
            raise RuntimeError("ProceduralGenerator.w_ref must be set to w0")
        ids = torch.randint(0, 320, (1, 12), generator=torch.Generator().manual_seed(7)).repeat(len(rows), 1)
        if all(r is None for r in rows):
            self.bank.route(None, enabled=False)
        else:
            self.bank.route(rows)
        procs = LogitsProcessorList([CRNGumbelSampler(seeds, self.temperature, self.top_p, self.device)]) if self.temperature > 0 else None
        self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=6, do_sample=False,
                            temperature=None, top_p=None, top_k=None, logits_processor=procs, pad_token_id=0)
        self.bank.route(None, enabled=True)
        F = self._features(rows)
        return [self._sketch(f.tolist(), seed) for f, seed in zip(F, seeds, strict=True)]

    def kl_to_base(self, text: str, rows: list[int]) -> list[float]:
        ids = torch.randint(0, 320, (1, 24), generator=torch.Generator().manual_seed(3))
        self.bank.route(None, enabled=False)
        base = self.model(input_ids=ids).logits.log_softmax(-1)
        self.bank.route(rows)
        lp = self.model(input_ids=ids.repeat(len(rows), 1)).logits.log_softmax(-1)
        self.bank.route(None, enabled=True)
        return (base.exp() * (base - lp)).sum(-1).mean(-1).tolist()

    @staticmethod
    def _sketch(f: list[float], seed: int) -> str:
        n_flowers = 3 + int(round(6 * (f[0] + 1)))
        hue = int(180 * (f[1] + 1)) % 360
        petals = 5 + int(round(3 * (f[2] + 1)))
        sway = 0.3 * f[3]
        grass = 20 + int(80 * (f[4] + 1))
        sat = int(35 + 30 * (f[5] + 1))
        bg = int(30 + 100 * (f[6] + 1))
        layers = 1 + int(round(2 * (f[7] + 1)))
        return f"""Here is your sketch:
```javascript
function setup() {{
  createCanvas(512, 512);
  colorMode(HSB, 360, 100, 100, 100);
  randomSeed({seed % 100000});
  noiseSeed({seed % 100000});
  noLoop();
}}
function draw() {{
  background(40, 12, {bg % 100});
  for (let i = 0; i < {grass}; i++) {{
    stroke(100 + random(40), 50, 40 + random(30), 70);
    strokeWeight(random(0.5, 2));
    const x = random(width);
    noFill();
    bezier(x, height, x + {sway:.3f} * 120, height - 120, x - 30, height - 200, x + random(-40, 40), height - random(150, 320));
  }}
  for (let k = 0; k < {n_flowers}; k++) {{
    const cx = random(60, width - 60), cy = random(80, height - 160), r = random(18, 46);
    stroke(110, 60, 45); strokeWeight(2); noFill();
    bezier(cx, cy, cx + {sway:.3f} * 90, cy + 80, cx - 20, cy + 160, cx + random(-20, 20), height);
    noStroke();
    for (let L = 0; L < {layers}; L++) {{
      for (let p = 0; p < {petals}; p++) {{
        const a = TWO_PI * p / {petals} + L * 0.3;
        fill(({hue} + 25 * L + random(-12, 12)) % 360, {sat}, 90 - 12 * L, 55);
        push(); translate(cx, cy); rotate(a);
        ellipse(r * (0.6 - 0.12 * L), 0, r * (1.3 - 0.2 * L), r * 0.45);
        pop();
      }}
    }}
    fill(45, 80, 95); circle(cx, cy, r * 0.35);
  }}
}}
```"""
