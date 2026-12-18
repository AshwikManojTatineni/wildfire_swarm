import math

import numpy as np
import torch

from conftest import consensus, mission, scene


def maps(robots=3):
    return consensus.ConsensusMaps(1, robots, 4, 8.0, 1.0, "cpu")


def test_links_need_range_on_both_sides_and_drop_cuts_them():
    m = maps()
    xy = torch.tensor([[[0.0, 0.0], [5.0, 0.0], [30.0, 0.0]]])
    ranges = torch.tensor([[[0, 60, 60], [10, 0, 10], [20, 20, 0.0]]])
    adj = m.connect(xy, ranges)
    assert adj[0].tolist() == [[False, True, False], [True, False, False], [False, False, False]]
    drop = torch.zeros(1, 3, 3, dtype=torch.bool)
    drop[0, 1, 0] = True
    assert not m.connect(xy, ranges, drop).any()


def test_exchange_spreads_one_hop_per_step_with_newest_value():
    m = maps()
    flat, valid = torch.tensor([[5]]), torch.ones(1, 1, dtype=torch.bool)
    m.write("heat", 0, flat, torch.tensor([[0.9]]), valid, torch.tensor([1.0]))
    m.write("heat", 1, flat, torch.tensor([[0.2]]), valid, torch.tensor([2.0]))
    m.links = torch.tensor([[[False, True, False], [True, False, True], [False, True, False]]])
    m.exchange()
    assert m.heat[0, 0].flatten()[5] == 0.2
    assert m.heat[0, 2].flatten()[5] == 0.2
    assert m.fused("heat")[0].flatten()[5] == 0.2


def test_occupancy_layers_spread_by_radio_and_reset_clears():
    m = maps()
    now = torch.tensor([1.0])
    m.observe(0, torch.tensor([[[0.2, 0.2], [99.0, 0.0]]]), torch.ones(1, 2, dtype=torch.bool), 3.0, now)
    assert m.occ[0, 0].sum() == 1 and m.occ[0, 1].sum() == 0
    m.links[0, 1, 0] = True
    m.exchange()
    assert m.occ[0, 1].sum() == 1 and m.occ[0, 2].sum() == 0
    assert m.fused_occ(slice(1, 3)).sum() == 1
    m.reset(torch.tensor([0]))
    assert not m.occ.any() and (m.heat_t == -1).all()


def test_fusion_adds_sources_once_and_lidar_beats_aerial_free():
    m = maps()
    cell = torch.tensor([[[0.2, 0.2]]])
    one = torch.ones(1, 1, dtype=torch.bool)
    for t in range(5):
        now = torch.tensor([float(t)])
        m.observe(0, cell, one, -1.0, now)
        m.observe(1, cell, one, -1.0, now)
        m.observe(2, cell, one, 3.0, now)
        m.links[0] = True
        m.links[0, 0, 0] = False
        m.exchange()
    ev = m.evidence()[0, 0]
    assert ev.max() == 12 - 3 - 3
    assert m.occ[0, 0].sum() == 1


def test_poses_and_trails_travel_on_the_radio_board():
    m = consensus.ConsensusMaps(1, 3, 4, 8.0, 1.0, "cpu", goals=1, trail=2)
    m.reset_poses(torch.tensor([0]), torch.tensor([[[1.0, 1.0]]]))
    m.post_poses(2, torch.tensor([[[3.0, -1.0]]]), torch.tensor([2.0]))
    m.post_trails(0, torch.tensor([[[[1.0, 0.0], [2.0, 0.0]]]]), torch.tensor([[True]]), torch.tensor([2.0]))
    assert torch.allclose(m.pose[0, 0, 0], torch.tensor([1.0, 1.0]))
    m.links[0, 0, 2] = m.links[0, 2, 0] = True
    m.exchange()
    assert torch.allclose(m.pose[0, 0, 0], torch.tensor([3.0, -1.0]))
    pts, ok = m.own_trails(2, torch.tensor([3.0]), 5.0)
    assert ok.all() and torch.allclose(pts[0, 0, 1], torch.tensor([2.0, 0.0]))


def test_smoke_drifts_downwind_and_decays_without_source():
    n, size = 20, 20.0
    smoke = torch.zeros(1, n, n)
    smoke[0, 10, 10] = 1.0
    wind = torch.tensor([[2.0, 0.0]])
    for _ in range(10):
        smoke = mission.smoke_step(smoke, torch.zeros_like(smoke), wind, 0.1, size, diffusion=0.0)
    w = smoke[0].sum(1)
    centre = (w * torch.arange(n)).sum() / w.sum()
    assert 11.5 < centre < 12.5
    assert smoke.sum() < 1.0


def test_smoke_sense_points_up_the_gradient():
    n, size = 40, 40.0
    c = (torch.arange(n) + 0.5) - n / 2
    field = torch.exp(-c[:, None] / 5).expand(n, n)[None].clone()
    s = mission.smoke_sense(field, torch.tensor([[[0.0, 0.0]]]), size)
    assert s[0, 0, 1] < 0 and abs(s[0, 0, 2]) < 1e-4
    assert math.isclose(mission.sample_field(field, torch.tensor([[[0.0, 0.0]]]), size).item(), 1.0, rel_tol=0.2)


def test_cells_around_flags_cells_outside_the_map():
    off = mission.disk_offsets(1.0, 1.0, "cpu")
    assert len(off) == 5
    flat, valid = mission.cells_around(torch.tensor([[[-3.9, 0.1]]]), off, 8, 1.0, 8.0)
    assert valid.sum() == 4
    assert (flat[valid] >= 0).all() and (flat[valid] < 64).all()


def test_lidar_hits_nearest_trunk_surface():
    trees = torch.tensor([[[5.0, 0.0, 1.0], [3.0, 0.0, 0.5], [0.0, 0.0, 0.0]]])
    r = mission.lidar_2d(torch.zeros(1, 1, 2), torch.zeros(1, 1), trees, 4, 20.0)
    assert torch.allclose(r[0, 0], torch.tensor([20.0, 20.0, 2.5, 20.0]))


def test_spread_priority_broadcasts_exposure_over_robots():
    ever = torch.zeros(1, 4, 4, dtype=torch.bool)
    fuel = torch.ones(1, 4, 4)
    heat = torch.full((1, 3, 4, 4), 0.8)
    p = mission.spread_priority(heat, ever, fuel, 0.5)
    assert p.shape == heat.shape
    assert torch.allclose(p[0, 0], p[0, 2])


def test_mirrored_ground_matches_heights_at_the_seam():
    verts = np.array([[-1, -1, 0.0], [1, -1, 1.0], [1, 1, 2.0], [-1, 1, 3.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    v, f = scene.surround_ground(verts, faces, 1.0, 2.0)
    assert len(f) == 18 and len(v) == 36
    seam = v[(np.abs(v[:, 0] - 1) < 1e-6) & (np.abs(v[:, 1] + 1) < 1e-6) & (np.abs(v[:, 2] - 1) > 1e-6)]
    assert len(seam) == 0
    items = scene.surround_items([("tree", np.array([0.9, 0.0]), 1.0)], 1.0, 2.0)
    assert len(items) == 9 and any(np.allclose(i[1], [1.1, 0.0]) for i in items)


def test_hillside_is_not_a_wall_but_a_trunk_is():
    low = torch.tensor([[1.0, 2.0, 10.0]])
    high = torch.tensor([[3.5, 2.1, 10.0]])
    assert mission.solid_hits(low, high, 0.25).tolist() == [[False, True, True]]


def test_drone_goals_relay_over_radio_and_expire():
    m = consensus.ConsensusMaps(1, 3, 4, 8.0, 1.0, "cpu", goals=2)
    goal = torch.tensor([[[1.0, 2.0], [3.0, -1.0]]])
    m.post_goals(0, goal, torch.tensor([[True, False]]), torch.tensor([5.0]))
    m.links = torch.tensor([[[False, True, False], [True, False, True], [False, True, False]]])
    xy, ok, _ = m.own_goals(1, torch.tensor([5.0]), 10.0)
    assert not ok.any()
    m.exchange()
    xy, ok, _ = m.own_goals(1, torch.tensor([5.5]), 10.0)
    assert ok[0].tolist() == [True, False] and xy[0, 0].tolist() == [1.0, 2.0]
    m.exchange()
    assert m.goal_t[0, 2, 0] == 5.0
    _, ok, age = m.own_goals(1, torch.tensor([16.0]), 10.0)
    assert not ok.any() and age[0, 0] == 11.0
    m.reset(torch.tensor([0]))
    assert (m.goal_t < 0).all()
