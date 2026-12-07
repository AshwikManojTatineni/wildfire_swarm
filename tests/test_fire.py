import math

import pytest
import torch

from conftest import fire

FireGrid = fire.FireGrid


def grid(num_envs=2, **kw):
    base = dict(num_envs=num_envs, size_m=10.0, cell_m=1.0, device="cpu", spread_prob=1.0, tick_s=1.0)
    base.update(kw)
    return FireGrid(**base)


def ignite_center(g, env=0):
    g.intensity[env, 5, 5] = 0.5
    g.ever[env, 5, 5] = True


def test_one_tick_spreads_only_to_four_neighbours():
    g = grid()
    ignite_center(g)
    g.step(1.0)
    burning = g.burning()[0]
    expected = {(5, 5), (4, 5), (6, 5), (5, 4), (5, 6)}
    assert {tuple(i) for i in burning.nonzero().tolist()} == expected
    assert not g.burning()[1].any()


def test_spread_needs_fuel():
    g = grid()
    ignite_center(g)
    g.fuel[0, 4, 5] = 0.0
    g.step(1.0)
    assert not g.burning()[0, 4, 5]


def test_suppress_inside_radius_only_and_keeps_history():
    g = grid()
    g.intensity[0] = 0.8
    g.ever[0] = True
    xy = torch.tensor([[[0.5, 0.5]], [[0.0, 0.0]]])
    active = torch.tensor([[True], [False]])
    removed = g.suppress(xy, active, radius=1.0, amount=1.0)
    assert removed[0] > 0 and removed[1] == 0
    assert g.intensity[0, 5, 5] == 0.0 and g.intensity[0, 4, 5] == 0.0
    assert g.intensity[0, 0, 0] == pytest.approx(0.8)
    assert g.ever[0].all()


def test_extinguish_below_threshold():
    g = grid()
    g.intensity[0, 5, 5] = 0.15
    g.suppress(torch.tensor([[[0.5, 0.5]], [[0.0, 0.0]]]), torch.tensor([[True], [False]]), radius=0.5, amount=0.1)
    assert g.intensity[0, 5, 5] == 0.0


def test_sample_points_and_out_of_bounds():
    g = grid()
    g.intensity[0, 5, 5] = 0.7
    vals = g.sample(torch.tensor([[[0.5, 0.5], [99.0, 0.0]], [[0.5, 0.5], [0.0, 0.0]]]))
    assert vals[0, 0] == pytest.approx(0.7) and vals[0, 1] == 0.0 and vals[1, 0] == 0.0


def test_heat_cools_with_time_constant():
    g = grid(spread_prob=0.0, cool_tau_s=5.0)
    g.heat[0, 2, 2] = 1.0
    for _ in range(500):
        g.step(0.01)
    assert g.heat[0, 2, 2] == pytest.approx(math.exp(-1.0), rel=0.02)


def test_reset_only_given_envs_and_ignites_outside_clearing():
    torch.manual_seed(0)
    g = grid(size_m=40.0)
    g.intensity[:] = 0.3
    g.reset(torch.tensor([1]), num_ignitions=2, clearing_radius=8.0)
    assert (g.intensity[0] == 0.3).all()
    lit = g.burning()[1].nonzero().float()
    assert len(lit) == 2
    centers = lit + 0.5 - 20.0
    assert (centers.norm(dim=1) >= 8.0).all()


def test_burnt_out_cell_dies_down():
    g = grid(spread_prob=0.0)
    g.intensity[0, 5, 5] = 1.0
    g.fuel[0, 5, 5] = 0.0
    for _ in range(100):
        g.step(0.1)
    assert g.intensity[0, 5, 5] == 0.0


def test_ignite_picks_fresh_cells_outside_clearing():
    g = grid(spread_prob=0.0)
    g.ever[0] = True
    g.ever[0, 0, 0] = False
    g.ignite(torch.tensor([0, 1]), 1, 3.0)
    assert g.burning()[0, 0, 0] and g.burning()[0].sum() == 1
    hot = g.burning()[1].nonzero()[0]
    assert g.centers[hot[0], hot[1]].norm() >= 3.0


def test_ignitions_keep_away_from_offset_start():
    torch.manual_seed(1)
    g = grid(num_envs=4, size_m=40.0, spread_prob=0.0)
    start = torch.tensor([-16.0, 0.0])
    pick = g.reset(torch.arange(4), num_ignitions=3, clearing_radius=9.0, start=tuple(start.tolist()))
    assert pick.shape == (4, 3)
    lit = g.centers.view(-1, 2)[pick.flatten()]
    assert ((lit - start).norm(dim=1) >= 9.0).all()
    assert g.burning().flatten(1).sum(1).tolist() == [3, 3, 3, 3]


def test_seeded_fire_ignores_other_random_draws():
    runs = []
    for noise in (0, 50):
        g = grid(spread_prob=0.3)
        g.seed(4)
        ignite_center(g)
        for _ in range(8):
            torch.rand(noise)
            g.step(1.0)
        runs.append(g.ever.clone())
    assert torch.equal(runs[0], runs[1]) and runs[0].sum() > 1
