import math
import sys
from pathlib import Path

import pytest
import torch

from conftest import _load, consensus, fire, mission

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/eval"))
ks = pytest.importorskip("kinematic_sim")
classical = ks.classical
localize = _load("localize")


def team(heat, age, uav_xy, ugv_xy=None):
    n = heat.shape[-1]
    g = fire.FireGrid(1, float(n), 1.0, "cpu")
    ugv_xy = torch.zeros(1, 2, 2) if ugv_xy is None else ugv_xy
    zeros = torch.zeros(1, ugv_xy.shape[1])
    return classical.Team(ugv_xy, zeros, torch.zeros_like(ugv_xy), uav_xy, heat, heat, torch.zeros(1, 4, 4),
                          g.centers, torch.zeros(1, 2 * n, 2 * n, dtype=torch.bool), float(n),
                          torch.zeros(1, uav_xy.shape[1], 3), torch.tensor([[1.0, 0.0]]), uav_heat=heat, uav_age=age)


def test_drones_split_up_and_revisit_the_stalest_fire():
    heat = torch.zeros(1, 20, 20)
    heat[0, 3, 3] = heat[0, 16, 16] = 0.8
    age = torch.full_like(heat, 1.0)
    age[0, 14:19, 14:19] = 30.0
    t = team(heat, age, torch.tensor([[[0.0, 0.0], [0.5, 0.0]]]))
    goals = classical.uav_goals(t)
    assert (goals[0] - torch.tensor([6.5, 6.5])).norm(dim=-1).min() < 2.5
    assert (goals[0, 0] - goals[0, 1]).norm() >= 6.0


def test_bigger_fire_gets_more_robots_and_small_fire_one():
    p = torch.zeros(1, 20, 20)
    p[0, 2:7, 2:7] = 1.0
    p[0, 15, 15] = 0.5
    g = fire.FireGrid(1, 20.0, 1.0, "cpu")
    xy = torch.zeros(1, 6, 2)
    goal, ok = classical.dispatch(p, g.centers, xy)
    big = (goal[0] - torch.tensor([-5.5, -5.5])).norm(dim=-1) < (goal[0] - torch.tensor([5.5, 5.5])).norm(dim=-1)
    small = ~big
    assert ok.all() and small.sum() == 1 and big.sum() == 5


def test_lone_small_fire_does_not_pull_every_robot():
    p = torch.zeros(1, 20, 20)
    p[0, 10, 10] = 0.6
    g = fire.FireGrid(1, 20.0, 1.0, "cpu")
    _, ok = classical.dispatch(p, g.centers, torch.zeros(1, 6, 2))
    assert ok.sum() == 1


def test_nearest_drone_takes_the_fire_and_amr_keeps_a_live_goal():
    heat = torch.zeros(1, 20, 20)
    heat[0, 15, 4] = 0.9
    age = torch.full_like(heat, 1.0)
    t = team(heat, age, torch.tensor([[[-8.0, -8.0], [5.0, -5.0]]]))
    goals = classical.uav_goals(t)
    assert (goals[0, 1] - torch.tensor([5.5, -5.5])).norm() < 2.5
    p = torch.zeros(1, 20, 20)
    p[0, 2:6, 2:6] = 1.0
    p[0, 14:17, 14:17] = 1.0
    g = fire.FireGrid(1, 20.0, 1.0, "cpu")
    prev = torch.tensor([[[5.5, 5.5]]])
    goal, ok = classical.dispatch(p, g.centers, torch.tensor([[[-3.0, -6.0]]]), prev)
    assert ok.all() and (goal[0, 0] - torch.tensor([-6.0, -6.0])).norm() < 3.0
    goal, ok = classical.dispatch(p, g.centers, torch.tensor([[[0.0, 8.0]]]), prev)
    assert ok.all() and (goal[0, 0] - torch.tensor([5.0, 5.0])).norm() < 3.0


def test_carter_stops_at_the_near_edge_and_teammates_take_other_edges():
    p = torch.zeros(1, 20, 20)
    p[0, 8:13, 8:13] = 1.0
    g = fire.FireGrid(1, 20.0, 1.0, "cpu")
    xy = torch.tensor([[[-8.0, 0.0], [-8.0, 0.5], [8.0, 0.0]]])
    goal, ok = classical.dispatch(p, g.centers, xy)
    assert ok.all()
    assert goal[0, 0, 0] < -2.5 and goal[0, 2, 0] > 2.5
    assert (goal[0, 0] - goal[0, 1]).norm() > 1.0
    burning = g.centers.view(-1, 2)[p.flatten() > 0]
    gap = (goal[0][:, None] - burning[None]).norm(dim=-1).min(dim=-1).values
    assert (gap > 0.7).all() and (gap < 2.0).all()


def test_planner_prefers_going_around_a_fire():
    fire_hot = torch.zeros(1, 20, 20, dtype=torch.bool)
    fire_hot[0, 5:15, 9:11] = True
    occ = torch.zeros(1, 80, 80, dtype=torch.bool)
    start, goal = torch.tensor([[[0.0, -6.0]]]), torch.tensor([[[0.0, 6.0]]])
    pts, ok = classical.trails(occ, None, start, goal, 20.0, fire=fire_hot)
    inside = (pts[0, 0, :, 0].abs() < 4.5) & (pts[0, 0, :, 1].abs() < 0.9)
    assert ok.all() and not inside.any()


def test_targets_stay_off_the_tile_edge():
    p = torch.zeros(1, 20, 20)
    p[0, 0, 19] = 1.0
    g = fire.FireGrid(1, 20.0, 1.0, "cpu")
    xy, _, valid = classical.fire_targets(p, g.centers)
    assert valid[0, 0] and xy[0, 0].abs().max() <= 10.0 - classical.EDGE + 1e-6


def test_thermal_sees_trunk_tops_and_ground_but_not_under_closed_canopy():
    local = torch.tensor([[[0.0, 0.0, 6.0], [2.0, 0.0, 0.1], [4.0, 0.0, 0.1], [1.0, 1.0, float("inf")]]])
    seen = torch.tensor([[True, True, False, True]])
    xy, top, ground = mission.thermal_evidence(local, 2.2, seen)
    assert top.tolist() == [[True, False, False, False]]
    assert ground.tolist() == [[False, True, False, False]]


def test_lidar_marks_the_hit_and_clears_the_ray():
    xy = torch.zeros(1, 1, 2)
    hit, hit_ok, free, free_ok = mission.lidar_evidence(xy, torch.tensor([[[3.0, 10.0]]]),
                                                        torch.tensor([[[0.0, math.pi]]]),
                                                        torch.tensor([[[True, False]]]), 10.0, 0.5, every=1)
    assert torch.allclose(hit[0, 0, 0], torch.tensor([3.0, 0.0])) and hit_ok[0, 0].tolist() == [True, False]
    cleared = free[0, 0][free_ok[0, 0]]
    assert cleared[:, 0].max() < 3.0 and cleared[:, 0].min() < -9.0


def test_canopy_closes_only_under_crowns():
    trees = torch.tensor([[[0.0, 0.0, 0.2]]])
    g = torch.Generator().manual_seed(0)
    mask = mission.canopy_mask(trees, 40, 20.0, 1.5, 1.0, g)
    assert mask[0, 20, 20] and not mask[0, 0, 0]


def test_trail_threads_a_gap_and_marks_a_cheap_corridor():
    occ = torch.zeros(1, 80, 80, dtype=torch.bool)
    occ[0, 40, :] = True
    occ[0, 40, 60:64] = False
    start, goal = torch.tensor([[[-5.0, 0.0]]]), torch.tensor([[[5.0, 0.0]]])
    pts, ok = classical.trails(occ, None, start, goal, 20.0)
    assert ok.all()
    crossing = pts[0, 0][(pts[0, 0, :, 0] > -0.5) & (pts[0, 0, :, 0] < 0.5)]
    assert len(crossing) == 0 or (crossing[:, 1] > 4.0).all()
    assert (pts[0, 0, :, 1] > 2.0).any()
    lane = classical.trail_corridor(pts, ok, goal, 80, 20.0)
    gap = classical.cell_of(torch.tensor([0.1, 5.4]), 80, 20.0)
    assert lane[0, 0, gap[0], gap[1]] and not lane[0, 0, 40, 10]


def test_each_carter_plans_around_its_teammates_but_not_itself():
    c = (torch.arange(80, dtype=torch.float32) + 0.5) * 0.25 - 10.0
    grid = torch.stack(torch.meshgrid(c, c, indexing="ij"), dim=-1)
    xy = torch.tensor([[[0.0, 0.0], [2.0, 0.0]]])
    mates = classical.teammates_grid(xy, grid)
    a, b = classical.cell_of(xy[0, 0], 80, 20.0), classical.cell_of(xy[0, 1], 80, 20.0)
    assert mates[0, 0, b[0], b[1]] and not mates[0, 0, a[0], a[1]]
    assert mates[0, 1, a[0], a[1]] and not mates[0, 1, b[0], b[1]]


def test_a_carter_that_stops_moving_blocks_the_way_ahead_and_replans():
    n = 20
    g = fire.FireGrid(1, float(n), 1.0, "cpu")
    p = torch.zeros(1, n, n)
    p[0, 15:18, 10] = 1.0
    t = classical.Team(torch.tensor([[[-6.0, 0.0]]]), torch.zeros(1, 1), torch.zeros(1, 1, 2),
                       torch.zeros(1, 1, 2), p, p, torch.zeros(1, 4, 4), g.centers,
                       torch.zeros(1, 80, 80, dtype=torch.bool), float(n), torch.zeros(1, 1, 3),
                       torch.tensor([[1.0, 0.0]]))
    planner = classical.Planner("dijkstra", float(n), "cpu")
    for _ in range(classical.STUCK_STEPS + 2):
        planner.act(t)
    assert planner.stuck_events >= 1
    ahead = classical.cell_of(torch.tensor([-5.4, 0.0]), 80, 20.0)
    assert planner.block[0, 0, ahead[0], ahead[1]] > 0
    assert planner.field[0, 0, ahead[0], ahead[1]] >= 1e5


def test_dense_forest_keeps_a_carter_sized_gap():
    t, _ = ks.forest(2, 0)
    for k in range(2):
        rows = t[k][t[k][:, 0] < 100]
        d = (rows[:, None, :2] - rows[None, :, :2]).norm(dim=-1) - rows[:, None, 2] - rows[None, :, 2]
        d.fill_diagonal_(9.0)
        assert len(rows) > 80 and d.min() >= 1.0 - 1e-3


def test_ignition_keeps_off_the_edge():
    g = fire.FireGrid(4, 20.0, 1.0, "cpu")
    g.seed(0)
    pick = g.reset(torch.arange(4), 6, 0.0, edge=2.0)
    xy = g.centers.view(-1, 2)[pick]
    assert (xy.abs() <= 8.0).all()


def test_scan_match_pulls_a_drifted_estimate_back():
    m = consensus.ConsensusMaps(1, 1, 20, 20.0, 0.5, "cpu")
    wall = torch.stack([torch.full((40,), 3.25), torch.linspace(-9.8, 9.8, 40)], -1)[None]
    m.observe(0, wall, torch.ones(1, 40, dtype=torch.bool), 3.0, torch.tensor([0.0]))
    loc = localize.Localizer(1, 1, "cpu", match_gain=1.0)
    loc.reset(torch.tensor([0]), torch.tensor([[[0.5, 0.0]]]))
    rel = (wall - torch.tensor([0.0, 0.0]))[:, None]
    for _ in range(4):
        loc.match(m.occ, rel, torch.ones(1, 1, 40, dtype=torch.bool), 0.5, 20.0)
    assert loc.error(torch.zeros(1, 1, 2)) < 0.3


def test_gps_keeps_odometry_drift_bounded():
    loc = localize.Localizer(64, 1, "cpu", odom_noise=0.2)
    loc.reset(torch.arange(64), torch.zeros(64, 1, 2))
    true = torch.zeros(64, 1, 2)
    vel = torch.tensor([1.0, 0.0]).expand(64, 1, 2)
    for _ in range(600):
        true = true + vel * 0.1
        loc.predict(vel, 0.1)
        loc.gps(true, 0.1)
    assert loc.error(true).mean() < 1.5


def test_pool_grid_keeps_the_hottest_reading():
    r = torch.zeros(2, 289)
    r[1, 140] = 0.9
    out = mission.pool_grid(r, 5)
    assert out.shape == (2, 25) and out[1].max() == pytest.approx(0.9) and out[0].max() == 0


def test_unseen_forest_outranks_a_fire_just_seen():
    heat = torch.zeros(1, 20, 20)
    heat[0, 10, 10] = 0.8
    age = torch.full_like(heat, 1e3)
    age[0, 5:16, 5:16] = 1.0
    t = team(heat, age, torch.tensor([[[0.5, 0.5]]]))
    goal = classical.uav_goals(t)[0, 0]
    assert (goal - torch.tensor([0.5, 0.5])).norm() > 4.0


def test_drone_keeps_its_target_until_it_arrives():
    heat = torch.zeros(1, 20, 20)
    heat[0, 4, 4] = heat[0, 15, 15] = 0.8
    age = torch.full_like(heat, 30.0)
    t = team(heat, age, torch.tensor([[[0.6, 0.6]]]))
    prev = torch.tensor([[[-5.5, -5.5]]])
    assert (classical.uav_goals(t, prev)[0, 0] - prev[0, 0]).norm() < 3.0


def test_smoke_target_stays_inside_the_tile():
    heat = torch.zeros(1, 20, 20)
    t = team(heat, torch.full_like(heat, 1e3), torch.tensor([[[6.0, 0.0]]]))
    t.uav_smoke = torch.tensor([[[0.5, 0.3, 0.0]]])
    target, seek = classical.smoke_goal(t)
    assert target[0, 0, 0] <= 8.0 and not seek[0, 0] or (target[0, 0] - t.uav_xy[0, 0]).norm() > 1.0
    t.uav_xy = torch.tensor([[[7.9, 0.0]]])
    _, seek = classical.smoke_goal(t)
    assert not seek[0, 0]


def test_smoke_seek_is_held_through_a_lost_reading():
    heat = torch.zeros(1, 20, 20)
    t = team(heat, torch.full_like(heat, 1e3), torch.tensor([[[0.0, 0.0]]]))
    t.uav_smoke = torch.tensor([[[0.5, 0.3, 0.0]]])
    p = classical.Planner("apf", 20.0, "cpu")
    first = p._uav_plan(t).clone()
    t.uav_smoke = torch.zeros(1, 1, 3)
    assert torch.allclose(p._uav_plan(t), first)


def test_geofence_drops_outward_commands():
    xy = torch.tensor([[[9.5, 0.0], [0.0, 0.0]]])
    v = torch.tensor([[[1.0, 0.5], [1.0, 0.5]]])
    out = classical.geofence(xy, v, 10.0)
    assert out[0, 0, 0] < 0 and torch.allclose(out[0, 1], v[0, 1])


def test_amrs_learn_fire_only_from_drone_thermal():
    sim = ks.KinematicSwarm(ks.forest_trees(1, 0))
    sim.reset(0)
    sim.uav_xy[:] = 9.0
    sim.fire.intensity[:] = 0.0
    sim.fire.intensity[0, 10, 10] = 1.0
    sim.ugv_xy[:] = 0.5
    sim.maps.reset(torch.arange(1))
    sim._sense()
    assert sim.maps.heat[0, sim.nu:].max() == 0.0


def test_a_carter_that_cannot_move_calls_for_help_and_the_nearest_iris_answers():
    watch = mission.StuckWatch(1, 2, "cpu", 0.3, 3.0)
    xy = torch.tensor([[[0.0, 0.0], [5.0, 0.0]]])
    active = torch.tensor([[True, True]])
    new = torch.zeros(1, 2, dtype=torch.bool)
    for k in range(31):
        moving = xy.clone()
        moving[0, 1, 0] += 0.05 * k
        new |= watch.update(moving, active, 0.1)
    assert new[0, 0] and not new[0, 1] and watch.calling[0, 0] and not watch.calling[0, 1]
    m = consensus.ConsensusMaps(1, 5, 20, 20.0, 0.25, "cpu", goals=2)
    now = torch.tensor([3.0])
    m.post_help(3, xy, watch.calling, now)
    m.connect(torch.tensor([[[0.0, 0.0], [9.0, 0.0], [-9.0, 0.0], [0.0, 0.0], [5.0, 0.0]]]),
              torch.full((5, 5), 30.0), torch.zeros(1, 5, 5, dtype=torch.bool))
    m.exchange()
    calls, ok = m.help_calls(slice(0, 3), now, 4.0)
    assert ok[0, 0] and not ok[0, 1]
    goal, busy = classical.help_goals(torch.tensor([[[8.0, 0.0], [1.0, 1.0], [-8.0, 0.0]]]), calls, ok)
    assert busy[0].tolist() == [False, True, False] and (goal[0, 1] - xy[0, 0]).norm() < 1e-6


def test_iris_overhead_fixes_a_drifted_carter_only_through_a_canopy_gap():
    canopy = torch.zeros(1, 20, 20, dtype=torch.bool)
    canopy[0, 15, 10] = True
    true = torch.tensor([[[0.5, 0.5], [5.5, 0.5]]])
    seen = mission.overhead(torch.tensor([[[0.0, 0.0], [5.0, 0.0]]]), true, canopy, 20.0, 3.0)
    assert seen[0].tolist() == [True, False]
    loc = localize.Localizer(1, 2, "cpu")
    loc.xy = true + torch.tensor([[[2.0, 0.0], [2.0, 0.0]]])
    for _ in range(100):
        loc.fix(true, seen, 0.3, 0.05)
    err = (loc.xy - true).norm(dim=-1)[0]
    assert err[0] < 0.4 and err[1] > 1.9


def test_map_keeps_lidar_and_aerial_features_apart():
    team = torch.tensor([[5, 3, -3, -2, 0]])
    ground = torch.tensor([[3, 0, -2, 0, 0]])
    assert mission.map_layers(team, ground).tolist() == [[1, 2, -1, -2, 0]]
