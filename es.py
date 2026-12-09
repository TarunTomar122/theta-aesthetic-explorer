"""Antithetic evolution strategies over a flat parameter vector (theta latents or raw LoRA weights).

Population for round t with P pairs (K = 2P candidates, interleaved +/-):
    x_{2i}   = c_t + sigma_t * s (.) eps_i
    x_{2i+1} = c_t - sigma_t * s (.) eps_i
where ``s`` is a per-coordinate scale (ones in Theta space; the per-tensor RMS-matched scale in
raw space). Noise is regenerated deterministically from (seed, t), so a resumed run is exact
and nothing but the centre needs checkpointing.

Update (identical in both spaces, which is what makes the raw-space run a matched control):
    u      = shape(f)                       centred ranks in [-.5, .5] (or z-scores)
    a_i    = (u_{2i} - u_{2i+1}) / 2
    g_hat  = sum_i a_i eps_i / sqrt(sum_i a_i^2)     (unit variance per coordinate)
    v      = beta v + lr_t sigma_t s (.) g_hat ;  c_{t+1} = c_t + v
so ``lr = 1`` moves the centre as far as one perturbation, in the estimated ascent direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def centered_ranks(f: torch.Tensor) -> torch.Tensor:
    """Ties get their average rank; output in [-0.5, 0.5]."""
    n = f.numel()
    if n == 1:
        return torch.zeros_like(f)
    order = torch.argsort(f, stable=True)
    ranks = torch.empty(n, dtype=torch.float64)
    ranks[order] = torch.arange(n, dtype=torch.float64)
    fv = f.double()
    for v in torch.unique(fv):  # average ties
        m = fv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return (ranks / (n - 1) - 0.5).to(f.dtype)


def zscore(f: torch.Tensor) -> torch.Tensor:
    s = f.std(unbiased=False)
    return (f - f.mean()) / s if s > 0 else torch.zeros_like(f)


def cosine_schedule(t: int, total: int, base: float, min_frac: float) -> float:
    if total <= 1:
        return base
    frac = min(max(t / (total - 1), 0.0), 1.0)
    return base * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * frac)))


@dataclass
class ESConfig:
    n_pairs: int = 8
    sigma: float = 0.3
    lr: float = 0.5
    lr_min_frac: float = 0.2
    sigma_decay: float = 1.0  # sigma_t = sigma * decay**t
    momentum: float = 0.0
    shaping: str = "rank"  # rank | zscore
    seed: int = 0
    rounds: int = 12


@dataclass
class ESStep:
    grad_signal: float  # ||a|| (0 = all pairs tied)
    step_norm: float
    lr: float
    sigma: float
    utilities: list[float]


class AntitheticES:
    def __init__(self, cfg: ESConfig, dim: int, device: torch.device | str, scale: torch.Tensor | None = None) -> None:
        self.cfg = cfg
        self.dim = dim
        self.device = torch.device(device)
        self.scale = scale.to(self.device) if scale is not None else None
        self.velocity = torch.zeros(dim, device=self.device)

    def sigma_at(self, t: int) -> float:
        return self.cfg.sigma * (self.cfg.sigma_decay ** t)

    def lr_at(self, t: int) -> float:
        return cosine_schedule(t, self.cfg.rounds, self.cfg.lr, self.cfg.lr_min_frac)

    def noise(self, t: int) -> torch.Tensor:
        g = torch.Generator(device=self.device).manual_seed(self.cfg.seed * 1_000_003 + t * 7919 + 17)
        return torch.randn(self.cfg.n_pairs, self.dim, generator=g, device=self.device)

    def _scaled(self, eps: torch.Tensor) -> torch.Tensor:
        return eps * self.scale if self.scale is not None else eps

    def population(self, center: torch.Tensor, t: int) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Returns (2P, dim) interleaved [+eps_0, -eps_0, +eps_1, ...] and (pair, sign) labels."""
        eps = self._scaled(self.noise(t)) * self.sigma_at(t)
        pop = torch.stack([center + eps, center - eps], dim=1).reshape(-1, self.dim)
        labels = [(i, s) for i in range(self.cfg.n_pairs) for s in (+1, -1)]
        return pop, labels

    def shape(self, fitness: torch.Tensor) -> torch.Tensor:
        return centered_ranks(fitness) if self.cfg.shaping == "rank" else zscore(fitness)

    def step(self, center: torch.Tensor, t: int, fitness: list[float] | torch.Tensor) -> tuple[torch.Tensor, ESStep]:
        f = torch.as_tensor(fitness, dtype=torch.float32)
        if f.numel() != 2 * self.cfg.n_pairs:
            raise ValueError(f"expected {2 * self.cfg.n_pairs} fitness values, got {f.numel()}")
        u = self.shape(f)
        a = (u[0::2] - u[1::2]) / 2
        norm = float(a.norm())
        lr, sigma = self.lr_at(t), self.sigma_at(t)
        if norm == 0.0:
            delta = torch.zeros(self.dim, device=self.device)
        else:
            g_hat = (a.to(self.device)[:, None] * self.noise(t)).sum(0) / norm
            delta = lr * sigma * self._scaled(g_hat)
        self.velocity = self.cfg.momentum * self.velocity + delta
        new_center = center + self.velocity
        return new_center, ESStep(norm, float(self.velocity.norm()), lr, sigma, u.tolist())

    def state_dict(self) -> dict:
        return {"velocity": self.velocity.cpu(), "scale": None if self.scale is None else self.scale.cpu()}

    def load_state_dict(self, sd: dict) -> None:
        self.velocity = sd["velocity"].to(self.device)
        if sd.get("scale") is not None:
            self.scale = sd["scale"].to(self.device)
