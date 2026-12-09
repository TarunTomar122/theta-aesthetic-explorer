"""Local VLM aesthetic judge (Qwen2.5-VL-7B-Instruct, bf16) with a structured rubric.

Scoring per image (batched):
1. Greedy generation of a JSON object with one integer 0-10 per rubric criterion + a short
   rationale. Parsed robustly (first {...} block -> json; per-criterion regex fallback).
2. A calibration pass: the JSON answer is appended as the assistant turn and the judge is
   asked for a single overall digit 0-9; the score is the *expectation* over the next-token
   distribution restricted to the ten digit tokens (Qwen tokenises digits individually), which
   is continuous and far less quantised than a sampled integer.
final = json_weight * weighted_criteria_mean + (1 - json_weight) * 10/9 * E[digit]   (0..10)

Aesthetic presets live here (``AESTHETICS``) so that the target style can be put *only* in the
judge while the generator prompt stays neutral.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field

import torch
from PIL import Image

BASE_CRITERIA = [
    ("composition", "deliberate layout, focal point, balance, use of negative space", 1.0),
    ("organic_detail", "natural, living structure: varied stems/petals/leaves, believable growth, no clip-art", 1.0),
    ("color_harmony", "a coherent, sophisticated palette; no garish default primaries", 1.0),
    ("texture_craft", "layering, line quality, grain, translucency, fine detail that rewards a closer look", 1.0),
    ("creativity", "non-generic, surprising, would stand out among generative-art submissions", 1.0),
]

AESTHETICS: dict[str, dict] = {
    "botanical": {
        "brief": "an ambitious botanical study of wildflowers rendered as generative art",
        "style": None,
        "criteria": BASE_CRITERIA + [("brief_fidelity", "clearly depicts wildflowers / botanical subject matter", 1.0)],
    },
    "sumie": {
        "brief": "a flower",
        "style": "Japanese sumi-e ink wash: warm cream/rice-paper background, only black and grey ink strokes of "
        "varying wetness, generous empty space, a single small vermilion accent or seal stamp",
        "criteria": BASE_CRITERIA + [("style_fidelity", "unmistakably sumi-e ink wash as described", 3.0)],
    },
    "crt": {
        "brief": "a flower",
        "style": "retro vector CRT / oscilloscope: pitch-black background, glowing thin cyan or green wireframe lines and "
        "concentric curves, phosphor glow, absolutely no solid fills",
        "criteria": BASE_CRITERIA + [("style_fidelity", "unmistakably a glowing vector-CRT wireframe as described", 3.0)],
    },
    "stained_glass": {
        "brief": "a flower",
        "style": "cathedral stained glass: thick black lead lines partitioning the whole canvas into jewel-toned "
        "facets (cobalt, ruby, amber, emerald), luminous colour",
        "criteria": BASE_CRITERIA + [("style_fidelity", "unmistakably stained glass as described", 3.0)],
    },
    "risograph": {
        "brief": "a flower",
        "style": "two-colour risograph / woodblock print: flat cream paper, only indigo and terracotta inks, bold graphic "
        "silhouettes, grain/stipple texture, slight misregistration, no smooth gradients",
        "criteria": BASE_CRITERIA + [("style_fidelity", "unmistakably a two-colour risograph print as described", 3.0)],
    },
    "indian": {
        "brief": "a flower",
        "style": "traditional Indian block-print / Kalamkari textile art: warm aged khadi cream background, rich natural-dye "
        "palette of deep terracotta red, indigo blue, turmeric ochre, and forest green, symmetric pointed lotus petals, "
        "concentric mandala/rangoli rings, paisley curves, fine dark ink outlines and decorative ornamental borders",
        "criteria": BASE_CRITERIA + [("style_fidelity", "unmistakably traditional Indian block-print / Kalamkari floral design", 3.0)],
    },
    "japanese": {
        "brief": "a flower",
        "style": "traditional Japanese sumi-e ink-wash painting: warm ivory rice-paper background, expressive black and grey "
        "calligraphic brush strokes of varying wetness, organic asymmetry, generous empty negative space, and a single small "
        "vermilion red hanko seal accent",
        "criteria": BASE_CRITERIA + [("style_fidelity", "unmistakably traditional Japanese sumi-e ink-wash design", 3.0)],
    },
    "moroccan": {
        "brief": "a flower",
        "style": "Moroccan Zellige mosaic tilework: intricate geometric 8- and 12-pointed star floral tessellations, "
        "deep cobalt blue, turquoise teal, warm terracotta, saffron gold, crisp white grout lines, strict radial symmetry",
        "criteria": BASE_CRITERIA + [("style_fidelity", "unmistakably Moroccan Zellige geometric mosaic design", 3.0)],
    },
    "dutch": {
        "brief": "a flower",
        "style": "traditional Dutch Delft Blue porcelain: pure glazed porcelain white background with exclusively deep cobalt "
        "and pale sky-blue fine brushwork, ornate curling botanical stems, delicate petal shading, and decorative floral framing",
        "criteria": BASE_CRITERIA + [("style_fidelity", "unmistakably Dutch Delft Blue cobalt-on-white porcelain design", 3.0)],
    },
}

SYSTEM = (
    "You are a demanding curator of generative and botanical art. You judge images produced by p5.js sketches. "
    "You are calibrated: 5 = competent but unremarkable, 7 = strong, 9-10 = exceptional and rare. Blank or "
    "near-empty canvases, error text, default primitives scattered at random, and clip-art score 0-2."
)


def rubric_prompt(aesthetic: str, brief: str | None = None) -> str:
    a = AESTHETICS[aesthetic]
    lines = [f"The sketch was asked to depict: {brief or a['brief']}."]
    if a["style"]:
        lines.append(f"TARGET STYLE (judge against this): {a['style']}.")
    lines.append("Score the image on each criterion with an integer 0-10:")
    for name, desc, _w in a["criteria"]:
        lines.append(f"- {name}: {desc}")
    keys = ", ".join(f'"{n}": <int>' for n, _d, _w in a["criteria"])
    lines.append(f'Reply with ONLY a JSON object: {{{keys}, "rationale": "<max 25 words>"}}')
    return "\n".join(lines)


OVERALL_Q = "Considering everything, give one overall score from 0 to 9. Reply with a single digit."


@dataclass
class JudgeResult:
    score: float
    criteria: dict[str, float] = field(default_factory=dict)
    expected_overall: float | None = None
    rationale: str = ""
    raw: str = ""
    parse_ok: bool = False

    def to_json(self) -> dict:
        return asdict(self)


def parse_judgement(text: str, criteria: list[tuple[str, str, float]]) -> tuple[dict[str, float], str, bool]:
    names = [n for n, _d, _w in criteria]
    vals: dict[str, float] = {}
    rationale = ""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        blob = m.group(0)
        for attempt in (blob, re.sub(r",\s*}", "}", blob.replace("'", '"'))):
            try:
                d = json.loads(attempt)
                for n in names:
                    if n in d:
                        vals[n] = float(d[n])
                rationale = str(d.get("rationale", ""))[:300]
                break
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    for n in names:
        if n not in vals:
            mm = re.search(rf"{n}\W{{0,4}}(\d+(?:\.\d+)?)", text, re.I)
            if mm:
                vals[n] = float(mm.group(1))
    if not rationale:
        mm = re.search(r"rationale\W+(.+?)[\"}\n]", text, re.I)
        rationale = mm.group(1)[:300] if mm else ""
    vals = {k: min(10.0, max(0.0, v)) for k, v in vals.items()}
    return vals, rationale, len(vals) == len(names)


def combine(vals: dict[str, float], criteria, expected: float | None, json_weight: float) -> float:
    if vals:
        wsum = sum(w for n, _d, w in criteria if n in vals)
        crit = sum(vals[n] * w for n, _d, w in criteria if n in vals) / wsum
    else:
        crit = None
    if crit is None and expected is None:
        return 0.0
    if crit is None:
        return expected
    if expected is None:
        return crit
    return json_weight * crit + (1 - json_weight) * expected


class VLMJudge:
    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        aesthetic: str = "botanical",
        brief: str | None = None,
        image_size: int = 448,
        batch_size: int = 8,
        max_new_tokens: int = 160,
        json_weight: float = 0.5,
        model: torch.nn.Module | None = None,  # inject a preloaded/tiny model (tests)
    ) -> None:
        from transformers import AutoProcessor

        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as VLM
        except ImportError:  # pragma: no cover
            from transformers import AutoModelForImageTextToText as VLM
        offline = os.environ.get("HF_HUB_OFFLINE", "0") in ("1", "true")
        self.processor = AutoProcessor.from_pretrained(model_name, local_files_only=offline)
        self.processor.tokenizer.padding_side = "left"
        self.model = model if model is not None else VLM.from_pretrained(model_name, dtype=dtype, local_files_only=offline)
        self.model.to(device).eval()
        self.device = device
        self.aesthetic, self.brief = aesthetic, brief
        self.criteria = AESTHETICS[aesthetic]["criteria"]
        self.prompt = rubric_prompt(aesthetic, brief)
        self.image_size, self.batch_size = image_size, batch_size
        self.max_new_tokens, self.json_weight = max_new_tokens, json_weight
        tok = self.processor.tokenizer
        self.digit_ids = []
        for d in range(10):
            ids = tok.encode(str(d), add_special_tokens=False)
            assert len(ids) == 1, f"digit {d} is not a single token"
            self.digit_ids.append(ids[0])

    def _messages(self, answer: str | None = None) -> list[dict]:
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt}]},
        ]
        if answer is not None:
            msgs += [
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                {"role": "user", "content": [{"type": "text", "text": OVERALL_Q}]},
            ]
        return msgs

    def _prep(self, img: Image.Image) -> Image.Image:
        return img.convert("RGB").resize((self.image_size, self.image_size), Image.LANCZOS)

    @torch.inference_mode()
    def score(self, images: list[Image.Image]) -> list[JudgeResult]:
        out: list[JudgeResult] = []
        for i in range(0, len(images), self.batch_size):
            out.extend(self._score_batch([self._prep(im) for im in images[i : i + self.batch_size]]))
        return out

    def _score_batch(self, imgs: list[Image.Image]) -> list[JudgeResult]:
        P = self.processor
        text = P.apply_chat_template(self._messages(), tokenize=False, add_generation_prompt=True)
        inputs = P(text=[text] * len(imgs), images=imgs, padding=True, return_tensors="pt").to(self.device)
        gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        answers = P.batch_decode(gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        # calibration pass: expected overall digit
        texts2 = [P.apply_chat_template(self._messages(a.strip()), tokenize=False, add_generation_prompt=True) for a in answers]
        inputs2 = P(text=texts2, images=imgs, padding=True, return_tensors="pt").to(self.device)
        logits = self.model(**inputs2).logits[:, -1, :].float()
        probs = torch.softmax(logits[:, self.digit_ids], dim=-1)
        expected = (probs * torch.arange(10, device=probs.device)).sum(-1) * (10.0 / 9.0)
        results = []
        for a, e in zip(answers, expected.tolist(), strict=True):
            vals, rationale, ok = parse_judgement(a, self.criteria)
            results.append(JudgeResult(
                score=combine(vals, self.criteria, e, self.json_weight),
                criteria=vals, expected_overall=e, rationale=rationale, raw=a[:600], parse_ok=ok,
            ))
        return results


class HeuristicJudge:
    """Image-statistics proxy judge for CPU dry runs / smoke tests (no model download)."""

    def __init__(self, aesthetic: str = "botanical", **_: object) -> None:
        self.aesthetic = aesthetic

    def score(self, images: list[Image.Image]) -> list[JudgeResult]:
        from renderer import image_stats

        res = []
        for im in images:
            s = image_stats(im)
            crit = {
                "color_harmony": 10 * math.tanh(s["colorfulness"] / 45),
                "texture_craft": 10 * math.tanh(s["edge"] / 12),
                "composition": 10 * (1 - s["dominant_frac"]),
                "organic_detail": 10 * math.tanh(s["n_colors"] / 60),
            }
            score = sum(crit.values()) / len(crit)
            res.append(JudgeResult(score=score, criteria=crit, expected_overall=None,
                                   rationale="heuristic proxy (colorfulness/edges/coverage)", parse_ok=True))
        return res
