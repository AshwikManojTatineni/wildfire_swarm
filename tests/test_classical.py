import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/eval"))
ks = pytest.importorskip("kinematic_sim")


@pytest.fixture(scope="module")
def trees():
    return ks.forest_trees(2, seed=0)


def test_team_starts_at_start_edge(trees):
    sim = ks.KinematicSwarm(trees)
    sim.reset(0)
    start = torch.tensor(ks.mission_start())
    assert start[0] < -4
    assert ((sim.ugv_xy - start).norm(dim=-1) < 2.0).all()


@pytest.mark.parametrize("method", list(ks.classical.METHODS))
def test_every_method_moves_the_team_towards_fire(trees, method):
    sim = ks.KinematicSwarm(trees)
    sim.reset(0)
    planner = ks.classical.Planner(method, sim.tile, "cpu", seed=0)
    start = sim.ugv_xy.clone()
    for _ in range(150):
        ugv, uav = planner.act(sim.team())
        assert ugv.shape == (2, ks.CFG["NUM_UGV"], 2) and uav.shape == (2, ks.CFG["NUM_UAV"], 2)
        assert ugv.abs().max() <= 1.0 + 1e-5 and uav.abs().max() <= 1.0 + 1e-5
        sim.step(ugv, uav)
    assert (sim.ugv_xy - start).norm(dim=-1).mean() > 3.0
    assert sim.metrics()["coverage"].min() > 0.2
