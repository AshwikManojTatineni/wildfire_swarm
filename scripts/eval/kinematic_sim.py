import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SWARM = ROOT / "source/narrow_corridor_robot/narrow_corridor_robot/tasks/direct/swarm"
HOT = 0.1


def load(name, path):
    spec = importlib.util.spec_from_file_location(f"ncr_eval_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fire_mod = load("fire", SWARM / "fire.py")
mission = load("mission", SWARM / "mission.py")
classical = load("classical", SWARM / "classical.py")


def forest_trees(num_envs, seed, tile=40.0):
    forest = load("forest", SWARM / "forest.py")
    atlas = load("atlas", ROOT / "scripts/terrain_atlas.py")
    cfg = atlas.terrain_cfg()
    cfg.clearing_offset = mission_start()
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tiles = []
    for _ in range(num_envs):
        meshes, _ = forest.forest_tile(rng.uniform(0.0, 1.0), cfg)
        rows = []
        for m in meshes[1:]:
            (x0, y0, z0), (x1, y1, z1) = m.bounds
            rows.append(((x0 + x1) / 2 - tile / 2, (y0 + y1) / 2 - tile / 2, (x1 - x0) / 2))
        tiles.append(rows)
    t = max(len(r) for r in tiles)
    out = np.zeros((num_envs, t, 3), np.float32)
    out[..., :2] = 1e3
    for i, rows in enumerate(tiles):
        out[i, :len(rows)] = rows
    return torch.from_numpy(out)


def mission_start():
    import ast

    tree = ast.parse((SWARM / "swarm_env_cfg.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "START_XY":
            return tuple(ast.literal_eval(node.value))
    return (0.0, 0.0)


class KinematicSwarm:
    def __init__(self, trees, tile=40.0, n_uav=3, n_ugv=6, dt=0.1, device="cpu"):
        self.trees, self.tile, self.dt, self.device = trees.to(device), tile, dt, device
        self.E, self.nu, self.ng = trees.shape[0], n_uav, n_ugv
        self.start = torch.tensor(mission_start(), device=device)
        self.fire = fire_mod.FireGrid(self.E, tile, 1.0, device, spread_prob=0.05)
        self.c = dict(num_ignitions=4, ignition_min_radius=9.0, new_zone_prob=0.02, max_zones=8, reach_radius=4.0,
                      priority_radius=5.0, suppress_radius=3.0, suppress_rate=0.5, dwell_speed=0.15, sections=4,
                      footprint=6.0)

    def reset(self, seed):
        torch.manual_seed(seed)
        self.fire.seed(seed)
        E, dev, Z = self.E, self.device, self.c["max_zones"]
        a = torch.rand(E, 1, device=dev) * 2 * np.pi + torch.arange(self.ng, device=dev) * 2 * np.pi / self.ng
        self.ugv_xy = self.start + 1.5 * torch.stack([torch.cos(a), torch.sin(a)], -1)
        self.ugv_yaw = torch.rand(E, self.ng, device=dev) * 2 * np.pi - np.pi
        self.ugv_vel = torch.zeros(E, self.ng, 2, device=dev)
        offs = torch.tensor([[0.0, 1.5 * (i - (self.nu - 1) / 2)] for i in range(self.nu)], device=dev)
        self.uav_xy = (self.start + offs).expand(E, -1, -1).clone()
        self.map_heat = torch.zeros_like(self.fire.intensity)
        self.cover = torch.zeros(E, self.c["sections"], self.c["sections"], device=dev)
        self.zone_xy = torch.zeros(E, Z, 2, device=dev)
        self.zone_t0 = torch.full((E, Z), float("inf"), device=dev)
        self.zone_reach_t = torch.full((E, Z), float("inf"), device=dev)
        self.t_all = torch.full((E,), float("inf"), device=dev)
        self.t_out = torch.full((E,), float("inf"), device=dev)
        self.collisions = torch.zeros(E, device=dev)
        self.zones = torch.zeros(E, dtype=torch.long, device=dev)
        self.t = 0.0
        ids = torch.arange(E, device=dev)
        pick = self.fire.reset(ids, self.c["num_ignitions"], self.c["ignition_min_radius"], tuple(self.start.tolist()))
        self._add_zones(ids, pick)
        self.zones[:] = self.c["num_ignitions"]
        self.priority = torch.zeros_like(self.map_heat)
        self._sense()

    def _add_zones(self, ids, pick):
        if len(ids) == 0:
            return
        slot = self.zones[ids].unsqueeze(1) + torch.arange(pick.shape[1], device=self.device)
        ok = slot < self.c["max_zones"]
        e = ids.unsqueeze(1).expand_as(pick)[ok]
        self.zone_xy[e, slot[ok]] = self.fire.centers.view(-1, 2)[pick[ok]]
        self.zone_t0[e, slot[ok]] = self.t

    def _sense(self):
        c = self.fire.centers
        seen = torch.zeros_like(self.map_heat, dtype=torch.bool)
        for i in range(self.nu):
            seen |= ((c[None] - self.uav_xy[:, i, None, None]).abs().amax(-1) <= self.c["footprint"])
        for i in range(self.ng):
            seen |= ((c[None] - self.ugv_xy[:, i, None, None]).norm(dim=-1) <= self.c["suppress_radius"])
        self.map_heat = torch.where(seen, self.fire.intensity, self.map_heat)
        self.priority = mission.spread_priority(self.map_heat, self.fire.ever, self.fire.fuel, HOT)

    def team(self):
        return classical.Team(self.ugv_xy, self.ugv_yaw, self.ugv_vel, self.uav_xy, self.map_heat, self.priority,
                              self.cover, self.fire.centers, self.trees, self.tile)

    def step(self, ugv_act, uav_act):
        dt, c = self.dt, self.c
        v = ugv_act[..., 0].clamp(-1, 1) * 1.0
        w = ugv_act[..., 1].clamp(-1, 1) * 2.0
        self.ugv_yaw = self.ugv_yaw + w * dt
        step = torch.stack([torch.cos(self.ugv_yaw), torch.sin(self.ugv_yaw)], -1) * v.unsqueeze(-1) * dt
        new = (self.ugv_xy + step).clamp(-self.tile / 2 + 0.5, self.tile / 2 - 0.5)
        gap = (new[:, :, None] - self.trees[:, None, :, :2]).norm(dim=-1) - self.trees[:, None, :, 2]
        hit = (gap < 0.15).any(-1)
        self.collisions += hit.sum(1).float()
        new = torch.where(hit.unsqueeze(-1), self.ugv_xy, new)
        self.ugv_vel = (new - self.ugv_xy) / dt
        self.ugv_xy = new
        self.uav_xy = (self.uav_xy + uav_act.clamp(-1, 1) * 4.0 * dt).clamp(-self.tile / 2 + 0.5, self.tile / 2 - 0.5)
        self.t += dt

        spawn = (self.fire.draw(self.E) < c["new_zone_prob"] * dt) & (self.zones < c["max_zones"])
        score = self.fire.draw(self.E, self.fire.n * self.fire.n)
        ids = spawn.nonzero().flatten()
        start = tuple(self.start.tolist())
        self._add_zones(ids, self.fire.ignite(ids, 1, c["ignition_min_radius"], start, score[ids]))
        self.zones[ids] += 1
        self.fire.step(dt)
        dwell = self.ugv_vel.norm(dim=-1) < c["dwell_speed"]
        self.fire.suppress(self.ugv_xy, dwell, c["suppress_radius"], c["suppress_rate"] * dt)
        self._sense()
        mission.update_coverage(self.cover, torch.cat([self.ugv_xy, self.uav_xy], 1), self.tile)
        active = torch.isfinite(self.zone_t0)
        near = (self.ugv_xy[:, None] - self.zone_xy[:, :, None]).norm(dim=-1).min(-1).values < c["reach_radius"]
        newly = near & active & ~torch.isfinite(self.zone_reach_t)
        self.zone_reach_t = torch.where(newly, torch.full_like(self.zone_reach_t, self.t), self.zone_reach_t)
        all_reached = active.any(1) & (torch.isfinite(self.zone_reach_t) | ~active).all(1)
        self.t_all = torch.where(all_reached & ~torch.isfinite(self.t_all), torch.full_like(self.t_all, self.t),
                                 self.t_all)
        out = ~self.fire.burning().flatten(1).any(1)
        self.t_out = torch.where(out & ~torch.isfinite(self.t_out), torch.full_like(self.t_out, self.t), self.t_out)

    def metrics(self):
        active = torch.isfinite(self.zone_t0)
        reached = torch.isfinite(self.zone_reach_t) & active
        latency = torch.where(reached, self.zone_reach_t - self.zone_t0, torch.zeros_like(self.zone_t0))
        now = torch.full((self.E,), self.t, device=self.device)
        return {
            "zones": active.sum(1).float(),
            "zones_reached": reached.sum(1).float(),
            "reach_latency": latency.sum(1) / reached.sum(1).clamp(min=1),
            "time_all_reached": torch.where(torch.isfinite(self.t_all), self.t_all, now),
            "all_reached": torch.isfinite(self.t_all).float(),
            "time_fire_out": torch.where(torch.isfinite(self.t_out), self.t_out, now),
            "fire_out": torch.isfinite(self.t_out).float(),
            "burning": self.fire.burning().flatten(1).sum(1).float(),
            "burned": self.fire.ever.flatten(1).sum(1).float(),
            "coverage": self.cover.flatten(1).mean(1),
            "collisions": self.collisions.clone(),
        }
