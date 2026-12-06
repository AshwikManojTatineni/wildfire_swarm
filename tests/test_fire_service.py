import numpy as np

from conftest import fire_service, scene

import map_video


def service(n=20, wind=(0.0, 0.0), trees=None):
    trees = np.zeros(n * n, bool) if trees is None else trees
    return fire_service.FireService(n=n, cell=1.0, size=float(n), ground=np.zeros(n * n), trees=trees, wind=wind)


def centre_fire(n=20):
    heat = np.zeros((n, n))
    heat[10, 10] = 1.0
    return heat


def test_heat_flux_falls_with_distance_and_costmap_is_bounded():
    s = service()
    q = s.hrr(centre_fire())
    flux = s.heat_flux(q)
    assert flux[10, 10] > flux[10, 13] > flux[10, 18] > 0
    expected = fire_service.RADIANT_FRACTION * q[10, 10] / (4 * np.pi * (9.0 + 1.0))
    assert np.isclose(flux[10, 13], expected, rtol=1e-6)
    for k in range(5):
        out = s.step(0.1 * k, centre_fire(), np.zeros((2, 2)))
    assert out["cost"].max() <= 100 and out["cost"][10, 10] > out["cost"][0, 0]


def test_trees_add_fuel_and_flame_height():
    trees = np.zeros(400, bool)
    trees[10 * 20 + 10] = True
    bare, wooded = service(), service(trees=trees)
    assert wooded.hrr(centre_fire())[10, 10] == 2.5 * bare.hrr(centre_fire())[10, 10]
    tall, short = (x.flame_height(x.hrr(centre_fire()))[10, 10] for x in (wooded, bare))
    assert tall > short > 0


def test_dose_integrates_flux_over_time():
    s = service()
    robot = np.array([[13.5 - 10.0, 10.5 - 10.0]])
    s.step(0.0, centre_fire(), robot)
    out = s.step(2.0, centre_fire(), robot)
    assert np.isclose(out["dose"][0], 2.0 * out["flux"][0], rtol=1e-5)


def test_smoke_drifts_downwind():
    s = service(wind=(2.0, 0.0))
    for k in range(40):
        out = s.step(0.25 * k, centre_fire(), np.zeros((1, 2)))
    smoke = out["smoke"].astype(float)
    assert smoke[15, 10] > smoke[5, 10]


def test_fire_zones_split_separate_fires():
    heat = np.zeros((10, 10))
    heat[1:3, 1:3] = 0.5
    heat[7, 7] = 0.9
    c = (np.arange(10) + 0.5) - 5
    centers = np.stack(np.meshgrid(c, c, indexing="ij"), -1)
    zones = sorted(scene.fire_zones(heat, centers, 0.1), key=lambda z: len(z[0]))
    assert [len(z[0]) for z in zones] == [1, 4]
    assert np.allclose(zones[0][2], centers[7, 7]) and np.allclose(zones[1][2], [-3.0, -3.0])


def test_planner_goes_around_trees_and_assignment_covers_every_zone():
    trees = [("pine", np.array([0.0, y]), 0.0, 5.0, 0.2) for y in np.arange(-4.0, 4.5, 0.5)]
    planner = map_video.Planner(trees, 20.0)
    path = planner.plan(np.array([-5.0, 0.0]), np.array([5.0, 0.0]), np.zeros((20, 20)))
    assert np.linalg.norm(path[-1] - [5.0, 0.0]) <= map_video.REACH + 0.5
    assert np.abs(path[:, 1]).max() > 4.0
    robots = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [9.0, 9.0]])
    out = map_video.assign(robots, [np.array([0.0, 1.0]), np.array([20.0, 20.0])])
    assert set(out) == {0, 1} and out[3] == 1
