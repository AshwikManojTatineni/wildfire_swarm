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
consensus = load("consensus", SWARM / "consensus.py")
localize = load("localize", SWARM / "localize.py")
classical = load("classical", SWARM / "classical.py")


params = load("swarm_params", SWARM / "swarm_params.py")


CFG = params.params_dict()


def mission_start():
    return tuple(CFG["START_XY"])


def forest(num_envs, seed, tile=CFG["TILE"]):
    forest_mod = load("forest", SWARM / "forest.py")
    atlas = load("atlas", ROOT / "scripts/terrain_atlas.py")
    cfg = atlas.terrain_cfg()
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tiles, mesh = [], None
    for k in range(num_envs):
        meshes, _ = forest_mod.forest_tile(rng.uniform(0.0, 1.0), cfg)
        rows = []
        for m in meshes[1:]:
            (x0, y0, _), (x1, y1, _) = m.bounds
            rows.append(((x0 + x1) / 2 - tile / 2, (y0 + y1) / 2 - tile / 2, (x1 - x0) / 2))
        tiles.append(rows)
        if k == 0:
            verts, faces, offset = [], [], 0
            for m in meshes:
                verts.append(np.asarray(m.vertices, np.float32) - np.array([tile / 2, tile / 2, 0.0], np.float32))
                faces.append(np.asarray(m.faces, np.int64) + offset)
                offset += len(m.vertices)
            mesh = (np.concatenate(verts), np.concatenate(faces))
    t = max(len(r) for r in tiles)
    out = np.zeros((num_envs, t, 3), np.float32)
    out[..., :2] = 1e3
    for i, rows in enumerate(tiles):
        out[i, :len(rows)] = rows
    return torch.from_numpy(out), mesh


def forest_trees(num_envs, seed, tile=CFG["TILE"]):
    return forest(num_envs, seed, tile)[0]


class KinematicSwarm:
    def __init__(self, trees, tile=CFG["TILE"], n_uav=CFG["NUM_UAV"], n_ugv=CFG["NUM_UGV"], dt=0.1, device="cpu"):
        self.trees, self.tile, self.dt, self.device = trees.to(device), tile, dt, device
        self.E, self.nu, self.ng = trees.shape[0], n_uav, n_ugv
        self.use_goals = True
        self.R = n_uav + n_ugv
        self.start = torch.tensor(mission_start(), device=device)
        self.fire = fire_mod.FireGrid(self.E, tile, 1.0, device, spread_prob=CFG["fire_spread_prob"],
                                      model=CFG["fire_model"], ca_period_s=CFG["fire_ca_period"],
                                      spot_rate=CFG["fire_spot_rate"], spot_dist=CFG["fire_spot_dist"])
        keys = ("num_ignitions", "ignition_min_radius", "new_zone_prob", "max_zones", "reach_radius",
                "priority_radius", "suppress_radius", "suppress_rate", "dwell_speed", "comm_loss", "smoke_tau",
                "uav_max_speed", "goal_ttl", "ignition_edge", "thermal_ground_z")
        self.c = {k: CFG[k] for k in keys}
        self.c.update(sections=CFG["SECTIONS"], footprint=6.0, lidar_rays=CFG["LIDAR_SCAN"], lidar_range=10.0,
                      wind=CFG["wind_speed_range"], uav_alt=10.0)
        self.maps = consensus.ConsensusMaps(self.E, self.R, self.fire.n, tile, classical.GRID, device,
                                            goals=n_ugv, trail=classical.TRAIL_LEN)
        gen = torch.Generator(device=device).manual_seed(5)
        self.canopy = mission.canopy_mask(self.trees, self.maps.m, tile, CFG["canopy_crown"], CFG["canopy_closed"],
                                          gen)
        half = CFG["thermal_size"] / 2
        g = torch.arange(-half, half + 1e-9, CFG["thermal_resolution"], device=device)
        self.thermal_grid = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(-1, 2)
        self.trail_tick = -1
        air = torch.arange(self.R, device=device) < n_uav
        self.ranges = torch.where(air[:, None] & air[None], CFG["comm_range_air"],
                                  torch.where(air[:, None] | air[None], CFG["comm_range_air_ground"],
                                              CFG["comm_range_ground"]))
        f = int(self.c["footprint"])
        k = torch.arange(-f, f + 1, device=device)
        self.square = torch.stack(torch.meshgrid(k, k, indexing="ij"), dim=-1).view(-1, 2)
        self.here = torch.zeros(1, 2, dtype=torch.long, device=device)
        self.loc = localize.Localizer(self.E, n_ugv, device, CFG["gps_sigma"], CFG["gps_period"],
                                      CFG["gps_gain"], CFG["odom_noise"], match_gain=CFG["match_gain"])
        tall = self.trees[..., 2] > 0
        self.tree_xy, self.tree_ok = self.trees[..., :2], tall

    def reset(self, seed):
        torch.manual_seed(seed)
        self.fire.seed(seed)
        E, dev, Z = self.E, self.device, self.c["max_zones"]
        a = torch.rand(E, 1, device=dev) * 2 * np.pi + torch.arange(self.ng, device=dev) * 2 * np.pi / self.ng
        self.ugv_xy = self.start + 1.5 * torch.stack([torch.cos(a), torch.sin(a)], -1)
        self.ugv_yaw = torch.rand(E, self.ng, device=dev) * 2 * np.pi - np.pi
        self.ugv_vel = torch.zeros(E, self.ng, 2, device=dev)
        self.loc.reset(torch.arange(E, device=dev), self.ugv_xy.clone())
        self.loc_err = torch.zeros(E, device=dev)
        offs = torch.tensor([[0.0, 1.5 * (i - (self.nu - 1) / 2)] for i in range(self.nu)], device=dev)
        self.uav_xy = (self.start + offs).expand(E, -1, -1).clone()
        heading = torch.rand(E, device=dev) * 2 * np.pi
        lo, hi = self.c["wind"]
        speed = lo + (hi - lo) * torch.rand(E, device=dev)
        self.wind = speed[:, None] * torch.stack([torch.cos(heading), torch.sin(heading)], -1)
        self.smoke = torch.zeros_like(self.fire.intensity)
        self.maps.reset(torch.arange(E, device=dev))
        self.maps.reset_poses(torch.arange(E, device=dev), self.ugv_xy)
        self.trail_tick = -1
        self.stuck = mission.StuckWatch(E, self.ng, dev, CFG["stuck_move"], CFG["stuck_hold"])
        self.stuck_events = torch.zeros(E, device=dev)
        self.trail = torch.zeros(E, self.ng, classical.TRAIL_LEN, 2, device=dev)
        self.trail_ok = torch.zeros(E, self.ng, dtype=torch.bool, device=dev)
        self.map_heat = torch.zeros_like(self.fire.intensity)
        self.known = torch.zeros_like(self.fire.intensity, dtype=torch.bool)
        self.ones = torch.ones_like(self.fire.intensity)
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
        pick = self.fire.reset(ids, self.c["num_ignitions"], self.c["ignition_min_radius"], tuple(self.start.tolist()),
                               self.c["ignition_edge"])
        self._add_zones(ids, pick)
        self.zones[:] = self.c["num_ignitions"]
        self.priority = torch.zeros_like(self.map_heat)
        self.amr_heat = torch.zeros_like(self.map_heat)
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
        m, n, tile = self.maps, self.fire.n, self.tile
        now = torch.full((self.E,), self.t, device=self.device)
        source = torch.where(self.fire.burning(), self.fire.intensity, torch.zeros_like(self.fire.intensity))
        self.smoke = mission.smoke_step(self.smoke, source, self.wind, self.dt, tile, self.c["smoke_tau"])
        heat = self.fire.intensity.flatten(1)
        for i in range(self.nu):
            flat, valid = mission.cells_around(self.uav_xy[:, i], self.square, n, 1.0, tile)
            m.write("heat", i, flat, heat.gather(1, flat), valid, now)
            pts = self.uav_xy[:, i, None] + self.thermal_grid
            gap = (pts[:, :, None] - self.trees[:, None, :, :2]).norm(dim=-1) - self.trees[:, None, :, 2]
            top = ((gap < 0) & self.tree_ok[:, None]).any(-1)
            z = torch.where(top, torch.full_like(gap[..., 0], 5.0), torch.zeros_like(gap[..., 0]))
            err = torch.randn(self.E, 1, 2, device=self.device) * 0.6 * CFG["uav_gps_sigma"]
            seen = ~mission.grid_value(self.canopy, pts, tile)
            local = torch.cat([pts + err, z.unsqueeze(-1)], -1)
            xy, occ, ground = mission.thermal_evidence(local, CFG["thermal_ground_z"], seen)
            m.observe(i, xy, occ, CFG["thermal_top_w"], now)
            m.observe(i, xy, ground, CFG["thermal_ground_w"], now)
        rng = mission.lidar_2d(self.ugv_xy, self.ugv_yaw, self.trees, self.c["lidar_rays"], self.c["lidar_range"])
        ang = self.ugv_yaw[..., None] + torch.linspace(-np.pi, np.pi, self.c["lidar_rays"] + 1,
                                                       device=self.device)[:-1]
        hits = self.ugv_xy[:, :, None] + rng[..., None] * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        rel = hits - self.ugv_xy[:, :, None]
        ok = rng < self.c["lidar_range"] - 0.05
        if self.t > 0:
            self.loc.predict(self.ugv_vel, self.dt)
            if CFG["ugv_gps"]:
                self.loc.gps(self.ugv_xy, self.dt)
            self.loc.match(m.occ_of(slice(self.nu, None)), rel[:, :, ::5], ok[:, :, ::5], m.occ_cell, tile)
            seen = mission.overhead(self.uav_xy, self.ugv_xy, self.canopy, tile, CFG["assist_radius"])
            self.loc.fix(self.ugv_xy, seen, 0.6 * CFG["uav_gps_sigma"], CFG["assist_gain"])
        est = self.loc.xy
        self.loc_err += self.loc.error(self.ugv_xy) * self.dt
        hit, hit_ok, free, free_ok = mission.lidar_evidence(est, rng, ang, ok, self.c["lidar_range"], m.occ_cell,
                                                            CFG["lidar_every"])
        body = torch.ones(self.E, 1, dtype=torch.bool, device=self.device)
        for i in range(self.ng):
            m.observe(self.nu + i, free[:, i], free_ok[:, i], CFG["lidar_free_w"], now)
            m.observe(self.nu + i, est[:, i:i + 1], body, CFG["lidar_free_w"], now)
            m.observe(self.nu + i, hit[:, i], hit_ok[:, i], CFG["lidar_hit_w"], now)
        goal, goal_ok, _ = m.own_goals(self.nu, now, self.c["goal_ttl"])
        active = goal_ok & ((goal - est).norm(dim=-1) > 2.5)
        new = self.stuck.update(est, active, self.dt)
        self.stuck_events += new.sum(1).float()
        if new.any():
            spot = mission.ahead_disc(est, self.ugv_yaw, CFG["stuck_ahead"], CFG["stuck_radius"], m.occ_cell)
            for i in range(self.ng):
                m.observe(self.nu + i, spot[:, i], new[:, i:i + 1].expand(-1, spot.shape[2]), CFG["lidar_hit_w"], now)
        m.post_poses(self.nu, est, now)
        m.post_help(self.nu, est, self.stuck.calling, now)
        xy = torch.cat([self.uav_xy, est], dim=1)
        flat, valid = mission.cells_around(xy, self.here, n, 1.0, tile)
        sensed = mission.sample_field(self.smoke, xy, tile).clamp(min=0)
        for r in range(self.R):
            m.write("smoke", r, flat[:, r], sensed[:, r:r + 1], valid[:, r], now)
        for i in range(self.nu):
            prio = mission.spread_priority(m.heat[:, i], self.known, self.ones, HOT)
            goal, ok = classical.dispatch(prio, self.fire.centers, m.pose[:, i], m.goal[:, i])
            m.post_goals(i, goal, ok, now)
        m.connect(torch.cat([self.uav_xy, self.ugv_xy], dim=1), self.ranges,
                  self.fire.draw(self.E, self.R, self.R) < self.c["comm_loss"])
        m.exchange()
        self.map_heat = m.fused("heat")
        self.known |= self.map_heat > HOT
        self.amr_heat = m.fused("heat", slice(self.nu, None))
        self.priority = mission.spread_priority(self.amr_heat, self.known, self.ones, HOT)
        self.goal, self.goal_ok, _ = m.own_goals(self.nu, now, self.c["goal_ttl"])
        tick = int(self.t / CFG["trail_period"] + 1e-6)
        if tick != self.trail_tick:
            self.trail_tick = tick
            i = tick % self.nu
            occ, free_map = m.map_of(i)
            fresh = (m.goal_t[:, i] >= 0) & (self.t - m.goal_t[:, i] < self.c["goal_ttl"])
            pts, reach = classical.trails(occ, free_map, m.pose[:, i], m.goal[:, i], tile,
                                          fire=m.heat[:, i] > HOT)
            m.post_trails(i, pts, fresh & reach, now)
        self.trail, self.trail_ok = m.own_trails(self.nu, now, CFG["trail_ttl"])
        self.help, self.help_ok = m.help_calls(slice(0, self.nu), now, CFG["help_ttl"])

    def team(self):
        now = torch.full((self.E,), self.t, device=self.device)
        uav = slice(0, self.nu)
        amr = slice(self.nu, None)
        return classical.Team(self.loc.xy, self.ugv_yaw, self.ugv_vel, self.uav_xy, self.amr_heat, self.priority,
                              self.cover, self.fire.centers, self.maps.fused_occ(amr), self.tile,
                              mission.smoke_sense(self.smoke, self.uav_xy, self.tile), self.wind,
                              self.goal if self.use_goals else None, self.goal_ok if self.use_goals else None,
                              self.maps.fused("heat", uav), self.maps.age("heat", now, uav), None,
                              self.maps.fused_free(amr), self.trail if self.use_goals else None,
                              self.trail_ok if self.use_goals else None,
                              self.help if self.use_goals else None, self.help_ok if self.use_goals else None)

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
        pair = (new[:, :, None] - self.ugv_xy[:, None]).norm(dim=-1)
        pair = pair + torch.eye(self.ng, device=self.device) * 1e3
        closer = pair < (self.ugv_xy[:, :, None] - self.ugv_xy[:, None]).norm(dim=-1)
        bump = ((pair < 0.7) & closer).any(-1)
        new = torch.where(bump.unsqueeze(-1), self.ugv_xy, new)
        self.ugv_vel = (new - self.ugv_xy) / dt
        self.ugv_xy = new
        step = uav_act.clamp(-1, 1) * self.c["uav_max_speed"] * dt
        self.uav_xy = (self.uav_xy + step).clamp(-self.tile / 2 + 0.5, self.tile / 2 - 0.5)
        self.t += dt

        spawn = (self.fire.draw(self.E) < c["new_zone_prob"] * dt) & (self.zones < c["max_zones"])
        score = self.fire.draw(self.E, self.fire.n * self.fire.n)
        ids = spawn.nonzero().flatten()
        start = tuple(self.start.tolist())
        self._add_zones(ids, self.fire.ignite(ids, 1, c["ignition_min_radius"], start, score[ids],
                                              edge=c["ignition_edge"]))
        self.zones[ids] += 1
        self.fire.step(dt, self.wind)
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

    def _map(self, k):
        ev = self.maps.team_evidence()[k]
        return mission.map_layers(ev, self.maps.team_evidence(slice(self.nu, None))[k], consensus.OCC_AT,
                                  consensus.FREE_AT).numpy()

    def frame(self, k=0, planner=None):
        uav_goal = getattr(planner, "uav_goal", None)
        return {
            "ugv_est": self.loc.xy[k].numpy().copy(),
            "ugv_goal": self.goal[k].numpy().copy(),
            "ugv_goal_ok": self.goal_ok[k].numpy().copy(),
            "uav_goal": (np.full((self.nu, 2), np.nan, np.float32) if uav_goal is None
                         else uav_goal[k].numpy().astype(np.float32)),
            "t": np.float32(self.t),
            "uav_pos": torch.cat([self.uav_xy[k], torch.full((self.nu, 1), self.c["uav_alt"])], -1).numpy(),
            "ugv_pos": torch.cat([self.ugv_xy[k], torch.zeros(self.ng, 1)], -1).numpy(),
            "fire": self.fire.intensity[k].numpy().astype(np.float16),
            "known": self.map_heat[k].numpy().astype(np.float16),
            "cover": self.cover[k].numpy().copy(),
            "smoke": np.clip(np.log1p(self.smoke[k].numpy()) / 3.0, 0, 1).astype(np.float16),
            "occ": self.maps.fused_occ()[k].numpy().copy(),
            "map": self._map(k),
            "ugv_trail": self.trail[k].numpy().astype(np.float32),
            "ugv_trail_ok": self.trail_ok[k].numpy().copy(),
            "ugv_help": self.help_ok[k].numpy().copy(),
            "links": self.maps.links[k].numpy().copy(),
        }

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
            "loc_error": self.loc_err / max(self.t, self.dt),
        }
