"""Sensor post-processing and shared map."""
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
    g.intensity[0, 5, 5] = 0.8                                     # cell centre (0.5, 0.5) env-local
    origins = torch.tensor([[100.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    hits = torch.tensor([
        [[100.5, 0.5, 0.0], [100.5, 0.5, 6.0], [float("inf")] * 3],   # ground, trunk top, miss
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
    assert mission.update_map(m, readings, flat, valid, thr=0.1).tolist() == [0, 0]   # already known
    readings[0, 0] = 0.0                                                              # seen extinguished
    mission.update_map(m, readings, flat, valid, thr=0.1)
    assert m[0, 5, 5] == 0.0


def test_nearest_hotspot_distance():
    g = grid()
    m = torch.zeros(2, 10, 10)
    m[0, 5, 5] = 0.9                                                # centre (0.5, 0.5)
    xy = torch.tensor([[[3.5, 4.5]], [[0.0, 0.0]]])
    d = mission.nearest_hotspot_dist(m, g.centers, xy, thr=0.1)
    assert math.isclose(d[0, 0].item(), 5.0, rel_tol=1e-6) and math.isinf(d[1, 0].item())


def test_yaw_quat():
    q = mission.yaw_quat(torch.tensor([math.pi]))
    assert torch.allclose(q, torch.tensor([[0.0, 0.0, 0.0, 1.0]]), atol=1e-6)
