import math

import torch

from conftest import fire, mission


def grid():
    return fire.FireGrid(num_envs=2, size_m=10.0, cell_m=1.0, device="cpu", spread_prob=0.0)


def test_lidar_misses_become_max_range():
    hits = torch.tensor([[[3.0, 4.0, 0.0], [float("inf")] * 3]])
    r = mission.lidar_ranges(hits, torch.zeros(1, 3), max_dist=10.0)
    assert r.tolist() == [[5.0, 10.0]]


def test_thermal_sees_ground_fire_but_not_through_trunks_or_misses():
    g = grid()
    g.intensity[0, 5, 5] = 0.8
    origins = torch.tensor([[100.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    hits = torch.tensor([
        [[100.5, 0.5, 0.0], [100.5, 0.5, 6.0], [float("inf")] * 3],
        [[0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    ])
    r, flat, valid = mission.thermal_readings(g, hits, origins)
    assert valid[0].tolist() == [True, False, False]
    assert math.isclose(r[0, 0].item(), 0.8, rel_tol=1e-6) and r[0, 1] == 0 and r[1, 0] == 0
    assert flat[0, 0] == 5 * 10 + 5


def test_update_map_counts_only_new_hot_cells():
    m = torch.zeros(2, 10, 10)
    readings = torch.tensor([[0.8, 0.0], [0.0, 0.0]])
    flat = torch.tensor([[55, 3], [0, 0]])
    valid = torch.tensor([[True, True], [False, False]])
    assert mission.update_map(m, readings, flat, valid, thr=0.1).tolist() == [1, 0]
    assert m[0, 5, 5] == 0.8
    assert mission.update_map(m, readings, flat, valid, thr=0.1).tolist() == [0, 0]
    readings[0, 0] = 0.0
    mission.update_map(m, readings, flat, valid, thr=0.1)
    assert m[0, 5, 5] == 0.0


def test_nearest_hotspot_distance():
    g = grid()
    m = torch.zeros(2, 10, 10)
    m[0, 5, 5] = 0.9
    xy = torch.tensor([[[3.5, 4.5]], [[0.0, 0.0]]])
    d = mission.nearest_hotspot_dist(m, g.centers, xy, thr=0.1)
    assert math.isclose(d[0, 0].item(), 5.0, rel_tol=1e-6) and math.isinf(d[1, 0].item())


def test_yaw_quat():
    q = mission.yaw_quat(torch.tensor([math.pi]))
    assert torch.allclose(q, torch.tensor([[0.0, 0.0, 0.0, 1.0]]), atol=1e-6)


def test_update_coverage_counts_new_sections_once():
    cover = torch.zeros(2, 4, 4)
    xy = torch.tensor([[[-19.0, -19.0], [-18.0, -18.0]], [[19.0, 0.5], [50.0, 50.0]]])
    assert mission.update_coverage(cover, xy, 40.0).tolist() == [1.0, 2.0]
    assert cover[0, 0, 0] == 1 and cover[1, 3, 2] == 1 and cover[1, 3, 3] == 1
    assert mission.update_coverage(cover, xy, 40.0).tolist() == [0.0, 0.0]


def test_fire_reach_uses_closest_robot_per_hot_cell():
    centers = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    heat = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    xy = torch.tensor([[[0.0, 3.0], [10.0, 1.0]], [[0.0, 0.0], [5.0, 5.0]]])
    assert mission.fire_reach(heat, centers, xy, 0.5).tolist() == [2.0, 0.0]


def test_teammates_lists_others_relative():
    xy = torch.tensor([[[0.0, 0.0], [2.0, 0.0], [0.0, 4.0]]])
    m = mission.teammates(xy, 2.0)
    assert m.shape == (1, 3, 4)
    assert m[0, 0].tolist() == [1.0, 0.0, 0.0, 2.0]
    assert m[0, 1].tolist() == [-1.0, 0.0, -1.0, 2.0]


def test_spread_priority_favours_fire_front_with_fuel():
    heat = torch.zeros(1, 5, 5)
    heat[0, 2, 1] = heat[0, 2, 3] = 1.0
    ever = heat > 0
    ever[0, :, :2] = True
    fuel = torch.ones(1, 5, 5)
    p = mission.spread_priority(heat, ever, fuel, 0.5)
    assert p[0, 2, 3] > p[0, 2, 1] > 0
    assert p[0, 0, 0] == 0


def test_zone_priority_sums_inside_radius():
    centers = torch.tensor([[0.0, 0.0], [1.0, 0.0], [9.0, 0.0]])
    priority = torch.tensor([[1.0, 2.0, 4.0]])
    zones = torch.tensor([[[0.0, 0.0], [9.0, 0.0]]])
    assert mission.zone_priority(priority, centers, zones, 1.5).tolist() == [[3.0, 4.0]]


def test_fire_reach_weights_cells():
    centers = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    heat = torch.tensor([[1.0, 1.0]])
    xy = torch.tensor([[[0.0, 0.0]]])
    assert mission.fire_reach(heat, centers, xy, 0.5, torch.tensor([[0.0, 1.0]])).tolist() == [10.0]
