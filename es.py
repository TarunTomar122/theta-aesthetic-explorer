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

Elitist / trust-region extensions (both off by default, so plain ES is unchanged):
    elite pull   c_{t+1} += rho * (mean_{k in E} x_k - c_t), E = top-``elite_k`` valid candidates
                 whose fitness beats the centre's own evaluated score (no pull if none do).
    rollback     if the centre's score collapses (< ``rollback_frac`` * previous centre score, when
                 that was >= ``rollback_min_score``), return ``fallback`` (the best centre seen so far)
                 instead of stepping, zero the momentum and damp lr by ``rollback_damp``.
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
    elite_pull: float = 0.0  # rho; 0 = plain ES
    elite_k: int = 2
    rollback: bool = False
    rollback_frac: float = 0.5
    rollback_min_score: float = 1.5
    rollback_damp: float = 0.7  # lr multiplier per rollback
    rollback_min_lr_mult: float = 0.25


@dataclass
class ESStep:
    grad_signal: float  # ||a|| (0 = all pairs tied)
    step_norm: float
    lr: float
    sigma: float
    utilities: list[float]
    n_elite: int = 0
    elite_pull_norm: float = 0.0
    rolled_back: bool = False
    lr_mult: float = 1.0


class AntitheticES:
    def __init__(self, cfg: ESConfig, dim: int, device: torch.device | str, scale: torch.Tensor | None = None) -> None:
        self.cfg = cfg
        self.dim = dim
        self.device = torch.device(device)
        self.scale = scale.to(self.device) if scale is not None else None
        self.velocity = torch.zeros(dim, device=self.device)
        self.lr_mult = 1.0  # damped by rollbacks
        self.prev_center_score: float | None = None
        self.n_rollbacks = 0

    def sigma_at(self, t: int) -> float:
        return self.cfg.sigma * (self.cfg.sigma_decay ** t)

    def lr_at(self, t: int) -> float:
        return cosine_schedule(t, self.cfg.rounds, self.cfg.lr, self.cfg.lr_min_frac) * self.lr_mult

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

    def trust_check(self, center_score: float | None) -> bool:
        """Rollback guard on the centre's evaluated score. True = collapse: momentum is zeroed, lr damped,
        and the reference score reset (the restored centre's next evaluation becomes the new reference)."""
        cfg = self.cfg
        if not cfg.rollback or center_score is None:
            return False
        prev = self.prev_center_score
        if prev is not None and prev >= cfg.rollback_min_score and center_score < cfg.rollback_frac * prev:
            self.velocity = torch.zeros_like(self.velocity)
            self.lr_mult = max(cfg.rollback_min_lr_mult, self.lr_mult * cfg.rollback_damp)
            self.prev_center_score = None
            self.n_rollbacks += 1
            return True
        self.prev_center_score = float(center_score)
        return False

    def elites(self, fitness: torch.Tensor, center_score: float | None, valid: list[bool] | None = None) -> list[int]:
        """Indices of the top-``elite_k`` valid candidates that beat the centre (best first)."""
        if self.cfg.elite_pull <= 0 or self.cfg.elite_k <= 0 or center_score is None:
            return []
        order = torch.argsort(fitness, descending=True, stable=True).tolist()
        ok = [k for k in order if (valid is None or valid[k]) and float(fitness[k]) > center_score]
        return ok[: self.cfg.elite_k]

    def step(self, center: torch.Tensor, t: int, fitness: list[float] | torch.Tensor, center_score: float | None = None,
             valid: list[bool] | None = None, fallback: torch.Tensor | None = None) -> tuple[torch.Tensor, ESStep]:
        """One update. ``center_score`` (the centre's own evaluated fitness) enables the elite pull and the
        rollback guard; ``valid`` masks out failed candidates as elites; ``fallback`` is the rollback target."""
        f = torch.as_tensor(fitness, dtype=torch.float32)
        if f.numel() != 2 * self.cfg.n_pairs:
            raise ValueError(f"expected {2 * self.cfg.n_pairs} fitness values, got {f.numel()}")
        if valid is not None and len(valid) != f.numel():
            raise ValueError(f"expected {f.numel()} validity flags, got {len(valid)}")
        u = self.shape(f)
        if self.trust_check(center_score):
            target = (fallback if fallback is not None else center).to(self.device).clone()
            return target, ESStep(0.0, float((target - center).norm()), self.lr_at(t), self.sigma_at(t), u.tolist(),
                                  rolled_back=True, lr_mult=self.lr_mult)
        a = (u[0::2] - u[1::2]) / 2
        norm = float(a.norm())
        lr, sigma = self.lr_at(t), self.sigma_at(t)
        eps = self.noise(t)
        if norm == 0.0:
            delta = torch.zeros(self.dim, device=self.device)
        else:
            g_hat = (a.to(self.device)[:, None] * eps).sum(0) / norm
            delta = lr * sigma * self._scaled(g_hat)
        self.velocity = self.cfg.momentum * self.velocity + delta
        new_center = center + self.velocity
        elite = self.elites(f, center_score, valid)
        pull_norm = 0.0
        if elite:
            off = self._scaled(eps) * sigma  # x_k - c = sign_k * off[k // 2]
            target_off = torch.stack([off[k // 2] * (1.0 if k % 2 == 0 else -1.0) for k in elite]).mean(0)
            pull = self.cfg.elite_pull * target_off
            new_center = new_center + pull
            pull_norm = float(pull.norm())
        return new_center, ESStep(norm, float((new_center - center).norm()), lr, sigma, u.tolist(),
                                  n_elite=len(elite), elite_pull_norm=pull_norm, lr_mult=self.lr_mult)

    def state_dict(self) -> dict:
        return {"velocity": self.velocity.cpu(), "scale": None if self.scale is None else self.scale.cpu(),
                "lr_mult": self.lr_mult, "prev_center_score": self.prev_center_score, "n_rollbacks": self.n_rollbacks}

    def load_state_dict(self, sd: dict) -> None:
        self.velocity = sd["velocity"].to(self.device)
        if sd.get("scale") is not None:
            self.scale = sd["scale"].to(self.device)
        self.lr_mult = float(sd.get("lr_mult", 1.0))
        self.prev_center_score = sd.get("prev_center_score")
        self.n_rollbacks = int(sd.get("n_rollbacks", 0))
