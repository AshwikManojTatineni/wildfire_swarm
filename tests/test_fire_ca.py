import torch

from conftest import fire


def ca(**kw):
    base = dict(num_envs=1, size_m=21.0, cell_m=1.0, device="cpu", model="ca", tick_s=1.0, spot_rate=0.0)
    base.update(kw)
    g = fire.FireGrid(**base)
    g.seed(0)
    g.reset(torch.tensor([0]), 0, 0.0)
    g.veg.zero_()
    g.den.zero_()
    g.intensity[0, 10, 10] = 0.5
    g.ever[0, 10, 10] = True
    return g


def test_wind_pushes_spread_downwind():
    g = ca()
    g.wind[0] = torch.tensor([5.0, 0.0])
    p = g.spread_probability()[0]
    assert p[11, 10] > p[10, 11] > p[9, 10] > 0


def test_fire_spreads_faster_uphill():
    g = ca()
    g.elev[0] = torch.arange(21.0).view(21, 1).expand(21, 21) * 0.5
    p = g.spread_probability()[0]
    assert p[11, 10] > p[9, 10]


def test_calm_flat_rate_matches_period():
    g = ca(ca_period_s=34.0)
    p = g.spread_probability()[0, 11, 10]
    assert abs(p.item() - (1 - (1 - 0.58) ** (1 / 34))) < 1e-4


def test_spotting_ignites_downwind_and_is_reported():
    g = ca(spot_rate=1.0, spot_dist=2.0)
    g.wind[0] = torch.tensor([3.0, 0.0])
    g.intensity[0, 3:8, 3:8] = 0.9
    g.ever[0, 3:8, 3:8] = True
    g._spot()
    spots = g.take_spots()[0]
    assert spots.any()
    xs = spots.nonzero()[:, 0].float()
    assert xs.mean() > 5.0
    assert not g.take_spots().any()


def test_spot_risk_lies_downwind_of_known_fire():
    from conftest import mission

    heat = torch.zeros(1, 20, 20)
    heat[0, 8:10, 8:10] = 0.8
    risk = mission.spot_risk(heat, torch.tensor([[3.0, 0.0]]), 20.0, 1.5)[0]
    assert risk[8:10, 8:10].sum() == 0
    assert risk[14:, 8:10].sum() > risk[:6, 8:10].sum()
