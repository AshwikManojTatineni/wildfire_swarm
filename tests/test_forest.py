from types import SimpleNamespace

import numpy as np
import pytest

from conftest import forest


def cfg(**kw):
    base = dict(size=(40.0, 40.0), grid_spacing=0.5, octaves=6, persistence=0.3, lacunarity=2.0,
                roughness_range=(1.5, 3.0), clearing_radius=6.0, clearing_blend=8.0,
                tree_density_range=(1.0, 4.0), tree_height_range=(4.0, 7.5),
                species_mix={"birch": 40.0, "spruce": 35.0, "pine": 25.0}, tree_gap=1.0,
                rock_density_range=(0.5, 2.0), rock_radius_range=(0.15, 0.4))
    base.update(kw)
    return SimpleNamespace(**base)


def split(meshes):
    tall = [m for m in meshes[1:] if m.bounds[1][2] - m.bounds[0][2] > 2.0]
    low = [m for m in meshes[1:] if m.bounds[1][2] - m.bounds[0][2] <= 2.0]
    return meshes[0], tall, low


def test_ground_covers_tile_and_clearing_is_flat():
    np.random.seed(0)
    c = cfg()
    meshes, origin = forest.forest_tile(1.0, c)
    assert origin.tolist() == [20.0, 20.0, 0.0]
    ground = meshes[0]
    assert ground.bounds[0][:2].tolist() == [0.0, 0.0] and ground.bounds[1][:2].tolist() == [40.0, 40.0]
    v = ground.vertices
    inside = np.hypot(v[:, 0] - 20.0, v[:, 1] - 20.0) <= c.clearing_radius
    assert np.abs(v[inside, 2]).max() < 1e-9
    assert v[:, 2].max() - v[:, 2].min() <= c.roughness_range[1] + 1e-6
    assert v[:, 2].max() - v[:, 2].min() > 1.5


def test_slopes_stay_drivable():
    np.random.seed(3)
    ground = forest.forest_tile(1.0, cfg())[0][0]
    n = int(round(40.0 / 0.5)) + 1
    h = ground.vertices[:, 2].reshape(n, n)
    steepest = max(np.abs(np.diff(h, axis=0)).max(), np.abs(np.diff(h, axis=1)).max())
    assert np.degrees(np.arctan(steepest / 0.5)) < 22.0


@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_tree_and_rock_counts_follow_density(difficulty):
    np.random.seed(1)
    c = cfg()
    _, trees, rocks = split(forest.forest_tile(difficulty, c)[0])
    expected = forest.trunk_count(difficulty, c)
    assert expected == round((1.0 + 3.0 * difficulty) * 16)
    assert 0.9 * expected <= len(trees) <= expected
    assert len(rocks) <= forest.rock_count(difficulty, c)


def test_trees_stand_on_ground_outside_clearing():
    np.random.seed(2)
    c = cfg()
    meshes, origin = forest.forest_tile(1.0, c)
    ground, trees, _ = split(meshes)
    n = int(round(40.0 / 0.5)) + 1
    h = ground.vertices[:, 2].reshape(n, n)
    for t in trees:
        (x0, y0, z0), (x1, y1, z1) = t.bounds
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2
        g = forest.height_at(h, 0.5, cx, cy)
        assert np.hypot(cx - origin[0], cy - origin[1]) >= c.clearing_radius
        assert z0 == pytest.approx(g - 0.2) and 4.0 <= z1 - g <= 7.5 + 1e-6
        assert min(abs(r / (z1 - g) - k) for k in forest.TRUNK_RATIO.values()) < 2e-3


def test_species_ratios_are_distinguishable():
    k = sorted(forest.TRUNK_RATIO.values())
    assert min(b - a for a, b in zip(k, k[1:])) > 0.005


def test_deterministic_with_numpy_seed():
    np.random.seed(7)
    a, _ = forest.forest_tile(0.3, cfg())
    np.random.seed(7)
    b, _ = forest.forest_tile(0.3, cfg())
    assert [m.bounds.tolist() for m in a] == [m.bounds.tolist() for m in b]


def test_clearing_moves_with_offset():
    np.random.seed(3)
    c = cfg(clearing_offset=(-12.0, 0.0), tree_density_range=(6.0, 8.0))
    assert forest.clearing_center(c) == (8.0, 20.0)
    meshes, _ = forest.forest_tile(1.0, c)
    _, tall, _ = split(meshes)
    xy = np.array([m.bounds.mean(axis=0)[:2] for m in tall])
    assert (np.linalg.norm(xy - [8.0, 20.0], axis=1) > c.clearing_radius).all()
    assert (np.linalg.norm(xy - [20.0, 20.0], axis=1) < c.clearing_radius).any()
