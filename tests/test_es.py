import torch

from es import AntitheticES, ESConfig, centered_ranks, cosine_schedule


def test_centered_ranks():
    u = centered_ranks(torch.tensor([3.0, 1.0, 2.0, 2.0]))
    torch.testing.assert_close(u, torch.tensor([0.5, -0.5, 0.0, 0.0]))
    assert float(centered_ranks(torch.tensor([5.0, 5.0])).abs().sum()) == 0


def test_antithetic_population_and_determinism():
    es = AntitheticES(ESConfig(n_pairs=3, sigma=0.5, seed=1), dim=10, device="cpu")
    c = torch.randn(10)
    pop, labels = es.population(c, t=4)
    torch.testing.assert_close(pop[0::2] + pop[1::2], 2 * c.expand(3, 10))
    assert labels == [(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]
    torch.testing.assert_close(es.population(c, 4)[0], pop)
    assert not torch.equal(es.population(c, 5)[0], pop)


def test_zero_signal_and_scale():
    scale = torch.linspace(0.1, 1.0, 6)
    es = AntitheticES(ESConfig(n_pairs=2, sigma=1.0), dim=6, device="cpu", scale=scale)
    c = torch.zeros(6)
    c2, st = es.step(c, 0, [1.0, 1.0, 2.0, 2.0])
    assert st.grad_signal == 0 and torch.equal(c2, c)
    pop, _ = es.population(c, 0)
    eps = es.noise(0)
    torch.testing.assert_close(pop[0], eps[0] * scale)


def test_es_climbs_a_quadratic():
    torch.manual_seed(0)
    target = torch.randn(200)
    cfg = ESConfig(n_pairs=8, sigma=0.3, lr=1.0, rounds=60, lr_min_frac=0.3)
    es = AntitheticES(cfg, dim=200, device="cpu")
    c = torch.zeros(200)
    d0 = float((c - target).norm())
    for t in range(cfg.rounds):
        pop, _ = es.population(c, t)
        f = -(pop - target).pow(2).sum(1)
        c, _ = es.step(c, t, f)
    assert float((c - target).norm()) < 0.8 * d0


def test_schedule():
    assert cosine_schedule(0, 10, 1.0, 0.2) == 1.0
    assert abs(cosine_schedule(9, 10, 1.0, 0.2) - 0.2) < 1e-9


# ------------------------------------------------------------------ elitist / trust-region extensions
def _pair(cfg_kw):
    """Two optimisers on identical noise: plain ES and the variant under test."""
    base = dict(n_pairs=2, sigma=0.5, lr=0.6, rounds=4, seed=3)
    return AntitheticES(ESConfig(**base), dim=7, device="cpu"), AntitheticES(ESConfig(**base, **cfg_kw), dim=7, device="cpu")


def test_elite_pull_moves_toward_top_valid_candidates_above_centre():
    plain, el = _pair({"elite_pull": 0.25, "elite_k": 2})
    c = torch.randn(7)
    f = [1.0, 0.0, 5.0, 0.5]
    pop, _ = el.population(c, 0)
    c_plain, _ = plain.step(c, 0, f)
    c_el, st = el.step(c, 0, f, center_score=0.8)
    torch.testing.assert_close(c_el - c_plain, 0.25 * ((pop[2] + pop[0]) / 2 - c))  # top-2 above 0.8: #2 then #0
    assert st.n_elite == 2 and st.elite_pull_norm > 0
    # an invalid (failed) candidate is never an elite
    _, el = _pair({"elite_pull": 0.25, "elite_k": 2})
    c_el, st = el.step(c, 0, f, center_score=0.8, valid=[True, True, False, True])
    torch.testing.assert_close(c_el - c_plain, 0.25 * (pop[0] - c))
    assert st.n_elite == 1
    # nobody beats the centre, or no centre score -> exactly plain ES
    for kw in ({"center_score": 9.0}, {}):
        _, el = _pair({"elite_pull": 0.25})
        c_el, st = el.step(c, 0, f, **kw)
        torch.testing.assert_close(c_el, c_plain)
        assert st.n_elite == 0


def test_rollback_guard_restores_best_centre_and_damps_lr():
    _, es = _pair({"rollback": True, "momentum": 0.5})
    c, best = torch.zeros(7), torch.full((7,), 3.0)
    f = [1.0, 0.0, 2.0, 0.5]
    lr0 = es.lr_at(1)
    c1, st = es.step(c, 0, f, center_score=3.0, fallback=best)  # arms the guard (3.0 >= 1.5)
    assert not st.rolled_back and es.prev_center_score == 3.0 and es.velocity.norm() > 0
    c2, st = es.step(c1, 1, f, center_score=1.0, fallback=best)  # 1.0 < 0.5 * 3.0 -> collapse
    assert st.rolled_back and torch.equal(c2, best)
    assert es.velocity.norm() == 0 and es.n_rollbacks == 1
    assert abs(es.lr_at(1) - 0.7 * lr0) < 1e-9 and es.prev_center_score is None
    c3, st = es.step(c2, 2, f, center_score=0.2, fallback=best)  # reference was reset: no rollback loop
    assert not st.rolled_back and not torch.equal(c3, best)
    # state round-trips for resume
    es2 = AntitheticES(es.cfg, dim=7, device="cpu")
    es2.load_state_dict(es.state_dict())
    assert (es2.lr_mult, es2.prev_center_score, es2.n_rollbacks) == (es.lr_mult, es.prev_center_score, es.n_rollbacks)
    # older checkpoints without these keys still load
    es2.load_state_dict({"velocity": torch.zeros(7), "scale": None})
    assert es2.lr_mult == 1.0 and es2.prev_center_score is None


def test_rollback_guard_thresholds_and_off_by_default():
    _, es = _pair({"rollback": True})
    c, best = torch.zeros(7), torch.ones(7)
    es.step(c, 0, [1.0, 0.0, 2.0, 0.5], center_score=1.0, fallback=best)  # below rollback_min_score: not armed
    _, st = es.step(c, 1, [1.0, 0.0, 2.0, 0.5], center_score=0.0, fallback=best)
    assert not st.rolled_back
    es.step(c, 2, [1.0, 0.0, 2.0, 0.5], center_score=2.0, fallback=best)
    _, st = es.step(c, 3, [1.0, 0.0, 2.0, 0.5], center_score=1.2, fallback=best)  # 1.2 >= 0.5 * 2.0: fine
    assert not st.rolled_back
    plain, _ = _pair({})
    plain.step(c, 0, [1.0, 0.0, 2.0, 0.5], center_score=5.0, fallback=best)
    _, st = plain.step(c, 1, [1.0, 0.0, 2.0, 0.5], center_score=0.0, fallback=best)
    assert not st.rolled_back and plain.lr_mult == 1.0


def test_elitist_es_still_climbs_a_quadratic():
    """On a smooth landscape the pull is ~neutral; it must not break convergence."""
    torch.manual_seed(0)
    target = torch.randn(200)
    dists = {}
    for pull in (0.0, 0.25):
        cfg = ESConfig(n_pairs=8, sigma=0.3, lr=1.0, rounds=60, lr_min_frac=0.3, elite_pull=pull, rollback=True)
        es = AntitheticES(cfg, dim=200, device="cpu")
        c = torch.zeros(200)
        for t in range(cfg.rounds):
            pop, _ = es.population(c, t)
            f = -(pop - target).pow(2).sum(1)
            c, _ = es.step(c, t, f, center_score=float(-(c - target).pow(2).sum()), fallback=c)
        dists[pull] = float((c - target).norm())
    assert dists[0.25] < 0.8 * float(target.norm()) and dists[0.25] < 1.05 * dists[0.0]
