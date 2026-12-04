"""Forest tile generator: one Isaac Lab sub-terrain = flat ground + tree-trunk cylinders."""
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import forest

forest_tile, trunk_count = forest.forest_tile, forest.trunk_count


def cfg(**kw):
    base = dict(size=(40.0, 40.0), tree_density_range=(0.02, 0.06), trunk_radius_range=(0.15, 0.35),
                trunk_height=6.0, clearing_radius=6.0)
    base.update(kw)
    return SimpleNamespace(**base)


def trunks_of(meshes):
    return meshes[1:]


def test_origin_is_tile_center_on_ground():
    np.random.seed(0)
    meshes, origin = forest_tile(0.5, cfg())
    assert origin.tolist() == [20.0, 20.0, 0.0]
    ground = meshes[0]
    assert ground.bounds[1][2] == pytest.approx(0.0)                  # top of the ground slab at z = 0
    assert ground.bounds[0][:2].tolist() == [0.0, 0.0] and ground.bounds[1][:2].tolist() == [40.0, 40.0]


@pytest.mark.parametrize("difficulty", [0.0, 0.5, 1.0])
def test_trunk_count_follows_density(difficulty):
    np.random.seed(1)
    c = cfg()
    meshes, _ = forest_tile(difficulty, c)
    assert len(trunks_of(meshes)) == trunk_count(difficulty, c)
    lo, hi = c.tree_density_range
    assert trunk_count(difficulty, c) == round((lo + (hi - lo) * difficulty) * 40.0 * 40.0)


def test_clearing_and_bounds_respected():
    np.random.seed(2)
    c = cfg()
    meshes, origin = forest_tile(1.0, c)
    for t in trunks_of(meshes):
        (x0, y0, z0), (x1, y1, z1) = t.bounds
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2
        assert np.hypot(cx - origin[0], cy - origin[1]) >= c.clearing_radius + r - 1e-6
        assert r <= cx <= 40.0 - r and r <= cy <= 40.0 - r
        assert z0 == pytest.approx(0.0) and z1 == pytest.approx(c.trunk_height)
        assert c.trunk_radius_range[0] - 1e-6 <= r <= c.trunk_radius_range[1] + 1e-6


def test_deterministic_with_numpy_seed():
    np.random.seed(7)
    a, _ = forest_tile(0.3, cfg())
    np.random.seed(7)
    b, _ = forest_tile(0.3, cfg())
    assert [m.bounds.tolist() for m in a] == [m.bounds.tolist() for m in b]
