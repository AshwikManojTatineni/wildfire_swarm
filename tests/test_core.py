import importlib
import sys
import types
from types import SimpleNamespace

import torch

from conftest import SWARM


def swarm_package(name="ncr_swarm_core_pkg"):
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(SWARM)]
        sys.modules[name] = pkg
    return (importlib.import_module(f"{name}.swarm_core"), importlib.import_module(f"{name}.swarm_params"),
            importlib.import_module(f"{name}.classical"))


core, params, classical = swarm_package()


class FlatHost(core.SwarmCore):
    def __init__(self, num_envs=2):
        self.cfg = SimpleNamespace(**params.params_dict(), seed=3)
        self.num_envs, self.device = num_envs, "cpu"
        self.step_dt = self.cfg.physics_dt * self.cfg.decimation
        self.max_episode_length = int(self.cfg.episode_length_s / self.step_dt)
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.extras = {}
        self._init_mission()
        self.thermal_starts, _ = core.thermal_pattern(self.cfg, "cpu")
        self.lidar_dirs = core.lidar_pattern(params.LIDAR_SCAN, "cpu")
        E = num_envs
        self.uav = torch.zeros(E, params.NUM_UAV, 3)
        self.ugv = torch.zeros(E, params.NUM_UGV, 3)
        self.yaw = torch.zeros(E, params.NUM_UGV)
        self.uav_v = torch.zeros_like(self.uav)
        self.ugv_v = torch.zeros_like(self.ugv)

    def _origins(self):
        return torch.zeros(self.num_envs, 3)

    def _uav_pos(self):
        return self.uav

    def _uav_vel(self):
        return self.uav_v

    def _ugv_pos(self):
        return self.ugv

    def _ugv_vel(self):
        return self.ugv_v

    def _ugv_yaw(self):
        return self.yaw

    def _ugv_up(self):
        return torch.full_like(self.yaw, -1.0)

    def _thermal_hits(self, i):
        hits = self.uav[:, i, None, :] + self.thermal_starts
        hits[..., 2] = 0.0
        return hits

    def _lidar_data(self, i, high):
        far = torch.full((self.num_envs, len(self.lidar_dirs), 3), float("inf"))
        pos = self.ugv[:, i].clone()
        pos[:, 2] += self.cfg.lidar_heights[int(high)]
        return far, pos

    def reset(self):
        ids = torch.arange(self.num_envs)
        self._log_episodes(ids)
        self.episode_length_buf[:] = 0
        uav, ugv_xy, yaw = self._spawn_layout(self.num_envs)
        self.uav[:] = uav
        self.ugv[..., :2], self.yaw[:] = ugv_xy, yaw
        self._reset_mission(ids, ugv_xy, uav[..., :2])

    def step(self, actions):
        self._set_commands(actions)
        dt = self.step_dt
        self.uav_v = self._uav_velocity_targets()
        self.uav = self.uav + self.uav_v * dt
        left, right = self._wheel_targets()
        v = 0.5 * (left + right) * self.cfg.wheel_radius
        w = (right - left) * self.cfg.wheel_radius / self.cfg.wheel_base
        self.yaw = self.yaw + w * dt
        self.ugv_v = torch.stack([v * torch.cos(self.yaw), v * torch.sin(self.yaw), torch.zeros_like(v)], -1)
        self.ugv = self.ugv + self.ugv_v * dt
        self.episode_length_buf += 1
        dones = self._get_dones()
        return self._get_observations(), self._get_rewards(), dones


def test_core_runs_and_matches_policy_sizes():
    host = FlatHost()
    host.reset()
    obs = host._get_observations()
    for name in params.UAV_NAMES:
        assert obs[name].shape == (2, params.UAV_OBS)
    for name in params.UGV_NAMES:
        assert obs[name].shape == (2, params.UGV_OBS)
    planner = classical.Planner("dijkstra", params.TILE, "cpu", seed=0)
    for _ in range(30):
        ugv, uav = planner.act(host.team_state())
        actions = {f"uav_{i}": uav[:, i] for i in range(params.NUM_UAV)}
        actions.update({f"ugv_{i}": ugv[:, i] for i in range(params.NUM_UGV)})
        obs, rew, (terminated, _) = host.step(actions)
        assert all(torch.isfinite(o).all() for o in obs.values())
        assert torch.isfinite(rew["uav_0"]).all()
    m = host.metrics()
    assert m["zones"].min() >= params.SwarmParams.num_ignitions
    assert m["coverage"].max() > 0
    assert (host.map_heat > 0).any()
    frame = host.map_frame(0, planner)
    assert frame["uav_pos"].shape == (params.NUM_UAV, 3)
    assert frame["map"].shape == (host.maps.m, host.maps.m) and (frame["map"] < 0).any()
    assert frame["ugv_trail"].shape == (params.NUM_UGV, classical.TRAIL_LEN, 2)
    assert host._trail_tick >= 1


def test_ray_patterns_match_isaac_lab_layout():
    cfg = SimpleNamespace(**params.params_dict())
    starts, dirs = core.thermal_pattern(cfg, "cpu")
    assert starts.shape == (289, 3) and (dirs[:, 2] == -1).all()
    assert torch.allclose(starts[:2, :2], torch.tensor([[-6.0, -6.0], [-5.25, -6.0]]))
    lidar = core.lidar_pattern(params.LIDAR_SCAN, "cpu")
    assert lidar.shape == (180, 3)
    assert torch.allclose(lidar[0], torch.tensor([-1.0, 0.0, 0.0]), atol=1e-6)


def test_contact_penalised_once_then_lightly():
    host = FlatHost()
    host.reset()
    near = torch.full((host.num_envs, len(host.lidar_dirs), 3), float("inf"))
    host._lidar_data = lambda i, high: (
        (near if i == 0 else torch.full_like(near, float("inf"))),
        host.ugv[:, i].clone(),
    )
    near[..., :] = 0.0
    near[..., 0] = host.ugv[:, 0, None, 0] + 0.2
    near[..., 1] = host.ugv[:, 0, None, 1]
    zero = {n: torch.zeros(host.num_envs, 2) for n in [*params.UAV_NAMES, *params.UGV_NAMES]}
    news, contacts = [], []
    for _ in range(3):
        host.step(zero)
        news.append(host._step_terms["new_contacts"].clone())
        contacts.append(host._step_terms["contact"].clone())
    assert (news[0] >= 1).all() and (news[1] == 0).all() and (news[2] == 0).all()
    assert all((c >= 1).all() for c in contacts)
    assert (host._step_terms["collisions"] >= 1).all()
