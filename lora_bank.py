"""A population of LoRA adapters living inside one HF causal LM, routed per batch row.

Every targeted ``nn.Linear`` is wrapped by :class:`BatchedLoRALinear`, which holds the
A/B factors of *all* population slots as strided views into one contiguous buffer
``bank.buf`` of shape ``(n_slots, n_params)``. Writing a whole population of adapters
is therefore a single ``buf.copy_(W)``, and a forward pass routes batch row ``b`` to
slot ``ctx.rows[b]`` with two ``bmm`` calls per layer. That lets us generate K
candidates (one per perturbed adapter) in one batched ``generate`` call.

Parameter naming/ordering follows PEFT's *saved adapter* format exactly
(``base_model.model.<module>.lora_A.weight`` of shape (r, in) followed by
``...lora_B.weight`` of shape (out, r)), which is also the exact layout Theta saw in
training (its LAPE store contains these strings), and ``save_peft_adapter`` writes a
directory that ``peft.PeftModel.from_pretrained`` loads unchanged.
"""

from __future__ import annotations

import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn


@dataclass
class LoRASpec:
    r: int = 16
    alpha: float = 32.0
    targets: tuple[str, ...] = ("k_proj", "v_proj")
    layers: tuple[int, ...] | None = None  # None = every layer

    @property
    def scaling(self) -> float:
        return self.alpha / self.r

    @staticmethod
    def parse_layers(text: str | None) -> tuple[int, ...] | None:
        """'all' | '0-11' | '0,4,8' | '24-35,12'."""
        if text is None or text.strip().lower() in ("", "all", "none"):
            return None
        out: list[int] = []
        for part in text.split(","):
            part = part.strip()
            if "-" in part:
                lo, hi = part.split("-")
                out.extend(range(int(lo), int(hi) + 1))
            else:
                out.append(int(part))
        return tuple(sorted(set(out)))


@dataclass
class RoutingContext:
    enabled: bool = True
    rows: torch.Tensor | None = None  # (batch,) long slot index per batch row
    identity: bool = False  # rows == arange(n_slots): skip the gather


class BatchedLoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, scaling: float, ctx: RoutingContext) -> None:
        super().__init__()
        self.base = base
        self.r = r
        self.scaling = scaling
        self.ctx = ctx
        self.in_features = base.in_features
        self.out_features = base.out_features
        # Views into LoRABank.buf; set by LoRABank (plain attributes, not parameters,
        # so they never leak into model.state_dict()).
        self.A: torch.Tensor | None = None  # (S, r, in)
        self.B: torch.Tensor | None = None  # (S, out, r)

    @property
    def weight(self) -> torch.Tensor:  # some HF code introspects .weight
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        ctx = self.ctx
        if not ctx.enabled or self.A is None:
            return y
        rows = ctx.rows
        b = x.shape[0]
        xx = x.reshape(b, -1, self.in_features).to(self.A.dtype)
        if rows is None:
            A, B = self.A[0], self.B[0]
            d = (xx @ A.transpose(0, 1)) @ B.transpose(0, 1)
        else:
            if rows.shape[0] != b:
                raise RuntimeError(f"LoRA routing has {rows.shape[0]} rows but the batch has {b}")
            if ctx.identity and self.A.shape[0] == b:
                A, B = self.A, self.B
            else:
                A, B = self.A.index_select(0, rows), self.B.index_select(0, rows)
            d = torch.bmm(torch.bmm(xx, A.transpose(1, 2)), B.transpose(1, 2))
        return y + (d * self.scaling).reshape(y.shape).to(y.dtype)


_LAYER_RE = re.compile(r"\.(?:layers|h|blocks)\.(\d+)\.")


@dataclass
class _Entry:
    module_name: str
    module: BatchedLoRALinear
    a_off: int
    b_off: int


class LoRABank:
    """Inject a population of LoRA slots into ``model`` and manage their flat weights."""

    def __init__(
        self,
        model: nn.Module,
        spec: LoRASpec,
        n_slots: int,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        self.model = model
        self.spec = spec
        self.n_slots = n_slots
        self.ctx = RoutingContext()
        first = next(model.parameters())
        self.dtype = dtype or first.dtype
        self.device = torch.device(device) if device is not None else first.device

        targets = set(spec.targets)
        layers = set(spec.layers) if spec.layers is not None else None
        chosen: list[tuple[str, nn.Linear]] = []
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear) or name.split(".")[-1] not in targets:
                continue
            if layers is not None:
                m = _LAYER_RE.search("." + name + ".")
                if m is None or int(m.group(1)) not in layers:
                    continue
            chosen.append((name, mod))
        if not chosen:
            raise ValueError(f"No nn.Linear modules matched targets={sorted(targets)} layers={spec.layers}")

        self.entries: list[_Entry] = []
        off = 0
        for name, lin in chosen:
            wrapped = BatchedLoRALinear(lin, spec.r, spec.scaling, self.ctx)
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, wrapped)
            a_off = off
            off += spec.r * lin.in_features
            b_off = off
            off += lin.out_features * spec.r
            self.entries.append(_Entry(name, wrapped, a_off, b_off))
        self.n_params = off
        self.buf = torch.zeros(n_slots, self.n_params, dtype=self.dtype, device=self.device)
        self._bind_views()

    # ------------------------------------------------------------------ layout
    def _bind_views(self) -> None:
        r, S = self.spec.r, self.n_slots
        for e in self.entries:
            m = e.module
            m.A = self.buf[:, e.a_off : e.a_off + r * m.in_features].view(S, r, m.in_features)
            m.B = self.buf[:, e.b_off : e.b_off + m.out_features * r].view(S, m.out_features, r)

    def keys(self) -> list[str]:
        out = []
        for e in self.entries:
            out.append(f"base_model.model.{e.module_name}.lora_A.weight")
            out.append(f"base_model.model.{e.module_name}.lora_B.weight")
        return out

    def shapes(self) -> list[tuple[int, int]]:
        out = []
        for e in self.entries:
            out.append((self.spec.r, e.module.in_features))
            out.append((e.module.out_features, self.spec.r))
        return out

    def segments(self) -> list[tuple[str, int, int, tuple[int, int]]]:
        """(key, offset, numel, shape) in flat order."""
        out, off = [], 0
        for k, s in zip(self.keys(), self.shapes(), strict=True):
            n = s[0] * s[1]
            out.append((k, off, n, s))
            off += n
        return out

    # --------------------------------------------------------------- weights
    def peft_init(self, seed: int = 0) -> torch.Tensor:
        """PEFT's default LoRA init: A ~ kaiming_uniform(a=sqrt(5)), B = 0. float32 CPU."""
        g = torch.Generator().manual_seed(seed)
        flat = torch.zeros(self.n_params)
        for _key, off, n, (rows, cols) in self.segments():
            if _key.endswith("lora_A.weight"):
                bound = 1.0 / math.sqrt(cols)  # kaiming_uniform_(a=sqrt(5)) on (r, in)
                flat[off : off + n] = (torch.rand(n, generator=g) * 2 - 1) * bound
        return flat

    def state_dict_from_flat(self, flat: torch.Tensor) -> "OrderedDict[str, torch.Tensor]":
        flat = flat.detach().float().cpu()
        return OrderedDict((k, flat[off : off + n].view(s).clone()) for k, off, n, s in self.segments())

    def flat_from_state_dict(self, sd: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = []
        for k, _off, _n, s in self.segments():
            if k not in sd:
                raise KeyError(f"adapter is missing {k}")
            t = sd[k]
            if tuple(t.shape) != tuple(s):
                raise ValueError(f"{k}: expected shape {s}, got {tuple(t.shape)}")
            parts.append(t.detach().float().cpu().reshape(-1))
        return torch.cat(parts)

    def set_slots(self, W: torch.Tensor, start: int = 0) -> None:
        """Write rows of W (k, n_params) into slots [start, start+k)."""
        if W.dim() == 1:
            W = W[None]
        self.buf[start : start + W.shape[0]].copy_(W.to(device=self.buf.device, dtype=self.buf.dtype))

    def route(self, rows: list[int] | torch.Tensor | None, enabled: bool = True) -> None:
        self.ctx.enabled = enabled
        if rows is None:
            self.ctx.rows, self.ctx.identity = None, False
            return
        t = torch.as_tensor(rows, dtype=torch.long, device=self.buf.device)
        self.ctx.rows = t
        self.ctx.identity = t.numel() == self.n_slots and bool(
            torch.equal(t.cpu(), torch.arange(self.n_slots))
        )

    # -------------------------------------------------------------- peft I/O
    def save_peft_adapter(self, flat: torch.Tensor, out_dir: str | Path, base_model: str, extra: dict | None = None) -> Path:
        from safetensors.torch import save_file

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        sd = {k: v.contiguous() for k, v in self.state_dict_from_flat(flat).items()}
        save_file(sd, str(out / "adapter_model.safetensors"))
        cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": base_model,
            "r": self.spec.r,
            "lora_alpha": self.spec.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": False,
            "init_lora_weights": True,
            "inference_mode": True,
            "target_modules": sorted(set(self.spec.targets)),
            "layers_to_transform": list(self.spec.layers) if self.spec.layers is not None else None,
            "layers_pattern": "layers" if self.spec.layers is not None else None,
            "use_rslora": False,
            "use_dora": False,
        }
        (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        if extra:
            (out / "theta_p5_meta.json").write_text(json.dumps(extra, indent=2) + "\n")
        return out

    def load_peft_adapter(self, path: str | Path) -> torch.Tensor:
        from safetensors.torch import load_file

        path = Path(path)
        cfg = json.loads((path / "adapter_config.json").read_text())
        if int(cfg["r"]) != self.spec.r:
            raise ValueError(f"adapter r={cfg['r']} but bank r={self.spec.r}")
        sd = load_file(str(path / "adapter_model.safetensors"))
        return self.flat_from_state_dict(sd)


@dataclass
class ParamSummary:
    n_params: int
    n_modules: int
    theta_tokens: int
    per_key_tokens: dict[str, int] = field(default_factory=dict)


def theta_token_count(shapes: list[tuple[int, int]], tokensize: int = 256) -> int:
    """Token count under Theta's tokenizer (wide: ceil(cols/256) per row; packed if cols<=2)."""
    total = 0
    for rows, cols in shapes:
        if cols <= 2:
            total += math.ceil(rows * cols / tokensize)
        else:
            total += rows * math.ceil(cols / tokensize)
    return total
