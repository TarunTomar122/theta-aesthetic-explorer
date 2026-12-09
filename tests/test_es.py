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
