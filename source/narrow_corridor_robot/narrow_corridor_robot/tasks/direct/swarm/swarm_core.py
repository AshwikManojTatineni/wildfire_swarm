from __future__ import annotations

import torch
import torch.nn.functional as F

from . import classical, mission
from .consensus import ConsensusMaps
from .fire import FireGrid
from .localize import Localizer
from .swarm_params import (LIDAR_RAYS, MAP_POOL, NUM_UAV, NUM_UGV, SECTIONS, START_XY, THERMAL_RAYS, TILE, UAV_NAMES,
                           UGV_NAMES)

ROBOTS = NUM_UAV + NUM_UGV
POSSIBLE_AGENTS = [*UAV_NAMES, *UGV_NAMES]

HOT = 0.1


def yaw_of(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def up_of(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return -(1 - 2 * (x * x + y * y))


def thermal_pattern(cfg, device) -> tuple[torch.Tensor, torch.Tensor]:
    half = cfg.thermal_size / 2
    x = torch.arange(-half, half + 1.0e-9, cfg.thermal_resolution, device=device)
    gx, gy = torch.meshgrid(x, x, indexing="xy")
    starts = torch.zeros(gx.numel(), 3, device=device)
    starts[:, 0], starts[:, 1] = gx.flatten(), gy.flatten()
    dirs = torch.zeros_like(starts)
    dirs[:, 2] = -1.0
    return starts, dirs


def lidar_pattern(scan: int, device) -> torch.Tensor:
    angles = torch.deg2rad(torch.linspace(-180.0, 180.0, scan + 1)[:-1]).to(device)
    return torch.stack([torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)], dim=-1)


class SwarmCore:

    def _init_mission(self) -> None:
        cfg, E, dev = self.cfg, self.num_envs, self.device
        self.fire = FireGrid(E, TILE, cfg.fire_cell, dev, spread_prob=cfg.fire_spread_prob, model=cfg.fire_model,
                             ca_period_s=cfg.fire_ca_period, spot_rate=cfg.fire_spot_rate,
                             spot_dist=cfg.fire_spot_dist)
        self.fire.seed(cfg.seed if cfg.seed is not None else 0)
        self.map_heat = torch.zeros_like(self.fire.intensity)
        self.cover = torch.zeros(E, SECTIONS, SECTIONS, device=dev)
        self.burnt = torch.zeros(E, device=dev)
        self.zones = torch.zeros(E, dtype=torch.long, device=dev)
        self.start = torch.tensor(START_XY, device=dev)
        self.priority = torch.zeros_like(self.fire.intensity)
        n = self.fire.n
        self.maps = ConsensusMaps(E, ROBOTS, n, TILE, cfg.occ_cell, dev, goals=NUM_UGV, trail=classical.TRAIL_LEN)
        self.canopy = None
        self._trail_tick = -1
        self.stuck = mission.StuckWatch(E, NUM_UGV, dev, cfg.stuck_move, cfg.stuck_hold)
        self.stuck_count = torch.zeros(E, device=dev)
        self.smoke = torch.zeros_like(self.fire.intensity)
        self.unmapped_smoke = torch.zeros_like(self.fire.intensity)
        self.exposed = torch.zeros_like(self.fire.intensity)
        self.ones = torch.ones_like(self.fire.intensity)
        self.goal_d = torch.full((E, NUM_UGV), float("nan"), device=dev)
        self.in_contact = torch.zeros(E, NUM_UGV, dtype=torch.bool, device=dev)
        self.goal_prev = torch.zeros(E, NUM_UGV, 2, device=dev)
        self.wind = torch.zeros(E, 2, device=dev)
        self.known_ever = torch.zeros(E, n, n, dtype=torch.bool, device=dev)
        self.smoke_phi = torch.full((E,), float("nan"), device=dev)
        self.reach_phi = torch.full((E,), float("nan"), device=dev)
        self.monitor_phi = torch.full((E,), float("nan"), device=dev)
        self.loc = Localizer(E, NUM_UGV, dev, cfg.gps_sigma, cfg.gps_period, cfg.gps_gain, cfg.odom_noise,
                             match_gain=cfg.match_gain, seed=cfg.seed if cfg.seed is not None else 0)
        self.uav_loc = Localizer(E, NUM_UAV, dev, cfg.uav_gps_sigma, cfg.uav_gps_period, cfg.uav_gps_gain,
                                 0.02, seed=(cfg.seed if cfg.seed is not None else 0) + 7)
        self.ep_loc_err = torch.zeros(E, device=dev)
        air = torch.arange(ROBOTS, device=dev) < NUM_UAV
        self.comm_ranges = torch.where(air[:, None] & air[None], cfg.comm_range_air,
                                       torch.where(air[:, None] | air[None], cfg.comm_range_air_ground,
                                                   cfg.comm_range_ground))
        self._here = torch.zeros(1, 2, dtype=torch.long, device=dev)
        Z = cfg.max_zones
        self.zone_xy = torch.zeros(E, Z, 2, device=dev)
        self.zone_t0 = torch.full((E, Z), float("inf"), device=dev)
        self.zone_reach_t = torch.full((E, Z), float("inf"), device=dev)
        self.t_all_reached = torch.full((E,), float("inf"), device=dev)
        self.t_fire_out = torch.full((E,), float("inf"), device=dev)
        self.ep_return = torch.zeros(E, device=dev)
        self.ep_collisions = torch.zeros(E, device=dev)
        self.ep_ugv_dist = torch.zeros(E, device=dev)
        self.final_metrics: dict[str, torch.Tensor] | None = None
        self.final_ids = torch.zeros(0, dtype=torch.long, device=dev)
        self.episode_log: list[dict] = []
        self.uav_cmd = torch.zeros(E, NUM_UAV, 2, device=dev)
        self.ugv_cmd = torch.zeros(E, NUM_UGV, 2, device=dev)
        self._uav_alt = torch.tensor([cfg.uav_altitude + i * cfg.uav_altitude_step for i in range(NUM_UAV)], device=dev)
        self._step_terms = {k: torch.zeros(E, device=dev) for k in ("removed", "new_hot", "approach", "collisions",
                                                                      "covered", "burnt", "fire_out", "out_of_bounds",
                                                                      "flipped", "reached", "smoke", "monitor", "goal",
                                                                      "new_contacts", "contact")}

    def _origins(self) -> torch.Tensor:
        raise NotImplementedError

    def _uav_pos(self) -> torch.Tensor:
        raise NotImplementedError

    def _uav_vel(self) -> torch.Tensor:
        raise NotImplementedError

    def _ugv_pos(self) -> torch.Tensor:
        raise NotImplementedError

    def _ugv_vel(self) -> torch.Tensor:
        raise NotImplementedError

    def _ugv_yaw(self) -> torch.Tensor:
        raise NotImplementedError

    def _ugv_up(self) -> torch.Tensor:
        raise NotImplementedError

    def _thermal_hits(self, i: int) -> torch.Tensor:
        raise NotImplementedError

    def _terrain_heights(self, env_ids: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        return torch.zeros(xy.shape[:-1], device=self.device)

    def _lidar_data(self, i: int, high: bool) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def _lidar_angles(self, i: int, rays: int) -> torch.Tensor:
        a = torch.linspace(-torch.pi, torch.pi, rays + 1, device=self.device)[:-1]
        return self._ugv_yaw()[:, i, None] + a

    def _set_commands(self, actions: dict[str, torch.Tensor]) -> None:
        self.uav_cmd = torch.stack([actions[n] for n in UAV_NAMES], dim=1).clamp(-1.0, 1.0) * self.cfg.uav_max_speed
        self.uav_cmd = classical.geofence(self._uav_local()[..., :2], self.uav_cmd, TILE / 2)
        a = torch.stack([actions[n] for n in UGV_NAMES], dim=1).clamp(-1.0, 1.0)
        xy = self._ugv_local()[..., :2]
        yaw = self._ugv_yaw()
        ahead = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
        out = ((xy.abs() > TILE / 2 - classical.FENCE) & (xy * ahead > 0)).any(-1) & (a[..., 0] > 0)
        a = torch.stack([torch.where(out, torch.zeros_like(a[..., 0]), a[..., 0]), a[..., 1]], dim=-1)
        self.ugv_cmd = a * torch.tensor([self.cfg.ugv_max_speed, self.cfg.ugv_max_yaw_rate], device=self.device)

    def _wheel_targets(self) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.cfg
        v, w = self.ugv_cmd[..., 0], self.ugv_cmd[..., 1]
        return (v - 0.5 * c.wheel_base * w) / c.wheel_radius, (v + 0.5 * c.wheel_base * w) / c.wheel_radius

    def _uav_velocity_targets(self) -> torch.Tensor:
        vz = 1.0 * (self._origins()[:, None, 2] + self._uav_alt - self._uav_pos()[..., 2])
        return torch.cat([self.uav_cmd, vz.unsqueeze(-1)], dim=-1)

    def _ugv_local(self) -> torch.Tensor:
        return self._ugv_pos() - self._origins().unsqueeze(1)

    def _uav_local(self) -> torch.Tensor:
        return self._uav_pos() - self._origins().unsqueeze(1)

    def _scan(self) -> tuple[torch.Tensor, torch.Tensor]:
        far = self.cfg.lidar_range
        low = torch.stack([mission.lidar_ranges(*self._lidar_data(i, False), far) for i in range(NUM_UGV)], dim=1)
        high = torch.stack([mission.lidar_ranges(*self._lidar_data(i, True), far) for i in range(NUM_UGV)], dim=1)
        solid = mission.solid_hits(low, high, self.cfg.lidar_wall_tol)
        return torch.where(solid, low, torch.full_like(low, far)), solid, low

    def _lidar(self) -> torch.Tensor:
        scan, _, _ = self._scan()
        return scan.view(*scan.shape[:2], LIDAR_RAYS, -1).min(dim=-1).values

    def _now(self) -> torch.Tensor:
        return self.episode_length_buf.float() * self.step_dt

    def _add_zones(self, env_ids: torch.Tensor, pick: torch.Tensor) -> None:
        if len(env_ids) == 0 or pick.numel() == 0:
            return
        slot = self.zones[env_ids].unsqueeze(1) + torch.arange(pick.shape[1], device=self.device)
        ok = slot < self.cfg.max_zones
        e = env_ids.unsqueeze(1).expand_as(pick)[ok]
        slot, cell = slot[ok], pick[ok]
        self.zone_xy[e, slot] = self.fire.centers.view(-1, 2)[cell]
        self.zone_t0[e, slot] = self._now()[e]
        self.zone_reach_t[e, slot] = float("inf")

    def _thermal_hits_est(self, i: int) -> torch.Tensor:
        hits = self._thermal_hits(i)
        err = self._uav_est()[:, i] - self._uav_local()[:, i, :2]
        return torch.cat([hits[..., :2] + err.unsqueeze(1), hits[..., 2:]], dim=-1)

    def _thermal(self, i: int):
        return mission.thermal_readings(self.fire, self._thermal_hits_est(i), self._origins(),
                                        self.cfg.thermal_ground_z)

    def _uav_est(self) -> torch.Tensor:
        return self.uav_loc.xy

    def _ugv_est(self) -> torch.Tensor:
        return self.loc.xy

    def _after_mission_step(self) -> None:
        pass

    def _mission_step(self) -> None:
        c, dt, t = self.cfg, self.step_dt, self._step_terms
        self.extras.pop("log", None)
        spawn = (self.fire.draw(self.num_envs) < c.new_zone_prob * dt) & (self.zones < c.max_zones)
        score = self.fire.draw(self.num_envs, self.fire.n * self.fire.n)
        ids = spawn.nonzero().flatten()
        self._add_zones(ids, self.fire.ignite(ids, 1, c.ignition_min_radius, START_XY, score[ids],
                                              edge=c.ignition_edge))
        self.zones[ids] += 1
        self.fire.step(dt, self.wind)
        spots = self.fire.take_spots().flatten(1)
        has = spots.any(1) & (self.zones < c.max_zones)
        sid = has.nonzero().flatten()
        if len(sid):
            self._add_zones(sid, spots[sid].float().argmax(1, keepdim=True))
            self.zones[sid] += 1
        ugv = self._ugv_local()
        speed = self._ugv_vel()[..., :2].norm(dim=-1)
        dwell = speed < self.cfg.dwell_speed
        self.ep_ugv_dist += speed.mean(dim=1) * dt
        self.ep_loc_err += self.loc.error(ugv[..., :2]) * dt
        t["removed"] = self.fire.suppress(ugv[..., :2], dwell, self.cfg.suppress_radius, self.cfg.suppress_rate * dt)

        uav = self._uav_local()
        self._sense_and_share(uav, ugv)
        now_u = self._now()
        uav_part = slice(0, NUM_UAV)
        value = classical.monitor_value(self.maps.fused("heat", uav_part), self.maps.age("heat", now_u, uav_part))
        phi = value.mean(dim=(1, 2))
        t["monitor"] = torch.nan_to_num(self.monitor_phi - phi)
        self.monitor_phi = phi
        hot = self.map_heat > HOT
        t["new_hot"] = (hot & ~self.known_ever).flatten(1).sum(1).float()
        self.known_ever |= hot
        phi = torch.log1p(mission.sample_field(self.unmapped_smoke, uav[..., :2], TILE).clamp(min=0)).sum(1)
        t["smoke"] = torch.nan_to_num(phi - self.smoke_phi)
        self.smoke_phi = phi

        self.exposed = mission.exposure(self.known_ever, self.ones)
        self.priority = mission.spread_priority(self.map_heat, self.known_ever, self.ones, HOT, self.exposed)
        dist = mission.fire_reach(self.map_heat, self.fire.centers, ugv[..., :2], HOT, self.priority)
        dist = torch.where((self.map_heat > HOT).flatten(1).any(1), dist, torch.full_like(dist, float("nan")))
        t["approach"] = torch.nan_to_num(self.reach_phi - dist).clamp(-0.2, 0.2)
        self.reach_phi = dist
        goal_xy, goal_ok, _ = self.maps.own_goals(NUM_UAV, self._now(), c.goal_ttl)
        goal_d = torch.where(goal_ok, (goal_xy - ugv[..., :2]).norm(dim=-1), torch.full_like(self.goal_d, float("nan")))
        same = (goal_xy - self.goal_prev).norm(dim=-1) < 1.0
        step = torch.where(same, self.goal_d - goal_d, torch.zeros_like(goal_d))
        t["goal"] = torch.nan_to_num(step).clamp(-0.2, 0.2).sum(dim=1)
        self.goal_d, self.goal_prev = goal_d, goal_xy
        now = self._now()
        active = torch.isfinite(self.zone_t0)
        near = (ugv[:, None, :, :2] - self.zone_xy[:, :, None]).norm(dim=-1).min(dim=-1).values < c.reach_radius
        newly = near & active & ~torch.isfinite(self.zone_reach_t)
        true_priority = mission.spread_priority(self.fire.intensity, self.fire.ever, self.fire.fuel, HOT)
        zp = mission.zone_priority(true_priority, self.fire.centers, self.zone_xy, c.priority_radius) * active
        rank = zp / zp.max(dim=1, keepdim=True).values.clamp(min=1e-6)
        t["reached"] = (newly.float() * (0.5 + 0.5 * rank)).sum(dim=1)
        self.zone_reach_t = torch.where(newly, now.unsqueeze(1), self.zone_reach_t)
        all_reached = active.any(1) & (torch.isfinite(self.zone_reach_t) | ~active).all(1)
        self.t_all_reached = torch.where(all_reached & ~torch.isfinite(self.t_all_reached), now, self.t_all_reached)
        t["covered"] = mission.update_coverage(self.cover, torch.cat([ugv[..., :2], uav[..., :2]], dim=1), TILE)
        burnt = self.fire.ever.flatten(1).sum(dim=1).float()
        t["burnt"] = burnt - self.burnt
        self.burnt = burnt

        near_tree = self._lidar().min(dim=-1).values < self.cfg.collision_dist
        lidar_hit = near_tree.sum(1)
        pair = (ugv[:, :, None, :2] - ugv[:, None, :, :2]).norm(dim=-1)
        close = pair < self.cfg.ugv_pair_dist
        pair_hit = (close.sum(dim=(1, 2)) - NUM_UGV) // 2
        t["collisions"] = (lidar_hit + pair_hit).float()
        contact = near_tree | (close.sum(dim=-1) > 1)
        t["new_contacts"] = (contact & ~self.in_contact).sum(1).float()
        t["contact"] = contact.sum(1).float()
        self.in_contact = contact

        xy = torch.cat([ugv[..., :2], uav[..., :2]], dim=1)
        t["out_of_bounds"] = (xy.abs() > TILE / 2 - 0.5).any(dim=-1).any(dim=-1).float()
        t["flipped"] = (self._ugv_up() > -0.5).any(1).float()
        t["fire_out"] = (~self.fire.burning().flatten(1).any(dim=1)).float()
        out = t["fire_out"] > 0
        self.t_fire_out = torch.where(out & ~torch.isfinite(self.t_fire_out), now, self.t_fire_out)

        self._after_mission_step()

    def _sense_and_share(self, uav: torch.Tensor, ugv: torch.Tensor) -> None:
        c, m, now = self.cfg, self.maps, self._now()
        source = torch.where(self.fire.burning(), self.fire.intensity, torch.zeros_like(self.fire.intensity))
        self.smoke = mission.smoke_step(self.smoke, source, self.wind, self.step_dt, TILE, c.smoke_tau)
        self.unmapped_smoke = mission.smoke_step(self.unmapped_smoke, source * (~self.known_ever), self.wind,
                                                 self.step_dt, TILE, c.smoke_tau)
        origins = self._origins()
        self.uav_loc.predict(self._uav_vel()[..., :2], self.step_dt)
        self.uav_loc.gps(uav[..., :2], self.step_dt)
        for i in range(NUM_UAV):
            readings, flat, valid = self._thermal(i)
            m.write("heat", i, flat, readings, valid, now)
            true = self._thermal_hits(i) - origins.unsqueeze(1)
            seen = torch.ones(true.shape[:-1], dtype=torch.bool, device=self.device)
            if self.canopy is not None:
                seen = ~mission.grid_value(self.canopy, torch.nan_to_num(true[..., :2], posinf=1e6, neginf=-1e6), TILE)
            xy, top, ground = mission.thermal_evidence(self._thermal_hits_est(i) - origins.unsqueeze(1),
                                                       c.thermal_ground_z, seen)
            m.observe(i, xy, top, c.thermal_top_w, now)
            m.observe(i, xy, ground, c.thermal_ground_w, now)
        _, solid, low = self._scan()
        rel, ok = [], []
        for i in range(NUM_UGV):
            hits, pos = self._lidar_data(i, False)
            d = hits - pos.unsqueeze(1)
            rng = d.norm(dim=-1)
            ok.append(torch.isfinite(d).all(-1) & (rng < c.lidar_range - 0.05) & solid[:, i])
            rel.append(torch.nan_to_num(d[..., :2]))
        rel, ok = torch.stack(rel, 1), torch.stack(ok, 1)
        vel = self._ugv_vel()[..., :2]
        self.loc.predict(vel, self.step_dt)
        if c.ugv_gps:
            self.loc.gps(ugv[..., :2], self.step_dt)
        self.loc.match(m.occ_of(slice(NUM_UAV, None)), rel[:, :, ::5], ok[:, :, ::5], m.occ_cell, TILE)
        seen = mission.overhead(uav[..., :2], ugv[..., :2], self.canopy, TILE, c.assist_radius)
        self.loc.fix(ugv[..., :2], seen, 0.6 * c.uav_gps_sigma, c.assist_gain)
        est = self._ugv_est()
        angles = torch.stack([self._lidar_angles(i, low.shape[-1]) for i in range(NUM_UGV)], dim=1)
        hit, hit_ok, free, free_ok = mission.lidar_evidence(est, low, angles, solid, c.lidar_range, m.occ_cell,
                                                            c.lidar_every)
        body = torch.ones(est.shape[0], 1, dtype=torch.bool, device=self.device)
        for i in range(NUM_UGV):
            m.observe(NUM_UAV + i, free[:, i], free_ok[:, i], c.lidar_free_w, now)
            m.observe(NUM_UAV + i, est[:, i:i + 1], body, c.lidar_free_w, now)
            m.observe(NUM_UAV + i, hit[:, i], hit_ok[:, i], c.lidar_hit_w, now)
        goal, goal_ok, _ = m.own_goals(NUM_UAV, now, c.goal_ttl)
        active = goal_ok & ((goal - est).norm(dim=-1) > 2.5)
        new = self.stuck.update(est, active, self.step_dt)
        self.stuck_count += new.sum(1).float()
        if new.any():
            spot = mission.ahead_disc(est, self._ugv_yaw(), c.stuck_ahead, c.stuck_radius, m.occ_cell)
            for i in range(NUM_UGV):
                m.observe(NUM_UAV + i, spot[:, i], new[:, i:i + 1].expand(-1, spot.shape[2]), c.lidar_hit_w, now)
        m.post_poses(NUM_UAV, est, now)
        m.post_help(NUM_UAV, est, self.stuck.calling, now)
        xy = torch.cat([self._uav_est(), est], dim=1)
        flat, valid = mission.cells_around(xy, self._here, self.fire.n, self.fire.cell_m, TILE)
        sensed = mission.sample_field(self.smoke, xy, TILE).clamp(min=0)
        for r in range(ROBOTS):
            m.write("smoke", r, flat[:, r], sensed[:, r:r + 1], valid[:, r], now)
        for i in range(NUM_UAV):
            prio = mission.spread_priority(m.heat[:, i], self.known_ever, self.ones, HOT, self.exposed)
            goal, ok = classical.dispatch(prio, self.fire.centers, m.pose[:, i], m.goal[:, i])
            m.post_goals(i, goal, ok, now)
        drop = self.fire.draw(self.num_envs, ROBOTS, ROBOTS) < c.comm_loss
        m.connect(torch.cat([uav[..., :2], ugv[..., :2]], dim=1), self.comm_ranges, drop)
        m.exchange()
        self.map_heat = m.fused("heat")
        self._plan_trails(now)

    def _plan_trails(self, now: torch.Tensor) -> None:
        c, m = self.cfg, self.maps
        if c.trail_period <= 0:
            return
        tick = int(now.max().item() / c.trail_period)
        if tick == self._trail_tick:
            return
        self._trail_tick = tick
        i = tick % NUM_UAV
        occ, free = m.map_of(i)
        stamp = m.goal_t[:, i]
        ok = (stamp >= 0) & (now[:, None] - stamp < c.goal_ttl)
        pts, reach = classical.trails(occ, free, m.pose[:, i], m.goal[:, i], TILE, fire=m.heat[:, i] > HOT)
        m.post_trails(i, pts, ok & reach, now)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        own = self.maps.heat
        prio = mission.spread_priority(own, self.known_ever, self.ones, HOT, self.exposed)
        prio = prio / prio.flatten(2).max(dim=-1).values.clamp(min=1e-6)[..., None, None]
        E, R, n = own.shape[0], own.shape[1], own.shape[-1]
        pooled = torch.cat([F.adaptive_max_pool2d(own.reshape(E * R, 1, n, n), MAP_POOL).view(E, R, -1),
                            F.adaptive_max_pool2d(prio.reshape(E * R, 1, n, n), MAP_POOL).view(E, R, -1),
                            self.cover.flatten(1).unsqueeze(1).expand(-1, R, -1)], dim=-1)
        uav, ugv = self._uav_local().clone(), self._ugv_local()
        uav[..., :2] = self._uav_est()
        est = self._ugv_est()
        xy = torch.cat([uav[..., :2], ugv[..., :2]], dim=1)
        smell = mission.smoke_sense(self.smoke, xy, TILE)
        stale = (self.maps.own_age("heat", self._now())[:, :NUM_UAV] / classical.MONITOR_AGE).clamp(0, 1)
        stale = F.adaptive_avg_pool2d(stale.reshape(-1, 1, n, n), MAP_POOL).view(E, NUM_UAV, -1)
        wind = (self.wind / 3.0).unsqueeze(1).expand(-1, R, -1)
        sense = torch.cat([smell, wind, self.maps.connectivity().unsqueeze(-1)], dim=-1)
        uav_mates, ugv_mates = mission.teammates(uav[..., :2], TILE / 2), mission.teammates(est, TILE / 2)
        uav_vel, ugv_vel, ugv_yaw = self._uav_vel(), self._ugv_vel(), self._ugv_yaw()
        obs = {}
        for i, name in enumerate(UAV_NAMES):
            readings = mission.pool_grid(self._thermal(i)[0], int(round(THERMAL_RAYS**0.5)))
            obs[name] = torch.cat([uav[:, i] / (TILE / 2), uav_vel[:, i] / self.cfg.uav_max_speed,
                                   readings, pooled[:, i], uav_mates[:, i], sense[:, i], stale[:, i]], dim=1)
        lidar = self._lidar() / self.cfg.lidar_range
        goal_xy, goal_ok, goal_age = self.maps.own_goals(NUM_UAV, self._now(), self.cfg.goal_ttl)
        rel = torch.where(goal_ok.unsqueeze(-1), goal_xy - est, torch.zeros_like(goal_xy)) / (TILE / 2)
        goal = torch.cat([rel, goal_ok.float().unsqueeze(-1),
                          (goal_age / self.cfg.goal_ttl).clamp(0, 1).unsqueeze(-1)], dim=-1)
        for i, name in enumerate(UGV_NAMES):
            yaw = ugv_yaw[:, i]
            obs[name] = torch.cat([est[:, i] / (TILE / 2), ugv_vel[:, i, :2] / self.cfg.ugv_max_speed,
                                   torch.stack([torch.sin(yaw), torch.cos(yaw)], 1), lidar[:, i],
                                   pooled[:, NUM_UAV + i], ugv_mates[:, i], sense[:, NUM_UAV + i], goal[:, i]], dim=1)
        return obs

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        c, t = self.cfg, self._step_terms
        team = (c.rew_suppress * t["removed"] + c.rew_detect * t["new_hot"] + c.rew_approach * t["approach"]
                + c.rew_collision * t["new_contacts"] + c.rew_contact * t["contact"]
                + c.rew_cover * t["covered"] + c.rew_burn * t["burnt"]
                + c.rew_time + c.rew_fire_out * t["fire_out"] + c.rew_reach * t["reached"]
                + c.rew_smoke * t["smoke"] + c.rew_monitor * t["monitor"] + c.rew_goal * t["goal"]
                + c.rew_out_of_bounds * torch.maximum(t["out_of_bounds"], t["flipped"]))
        self.ep_return += team
        self.ep_collisions += t["collisions"]
        return {name: team for name in POSSIBLE_AGENTS}

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        self._mission_step()
        t = self._step_terms
        terminated = (t["fire_out"] + t["out_of_bounds"] + t["flipped"]) > 0
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return ({n: terminated for n in POSSIBLE_AGENTS}, {n: time_out for n in POSSIBLE_AGENTS})

    def _spawn_layout(self, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.device
        uav = torch.zeros(k, NUM_UAV, 3, device=dev)
        uav[..., 0] = self.start[0]
        uav[..., 1] = self.start[1] + 1.5 * (torch.arange(NUM_UAV, device=dev) - (NUM_UAV - 1) / 2)
        uav[..., 2] = self._uav_alt
        spin = torch.rand(k, device=dev) * 2 * torch.pi
        ugv_xy, ugv_yaw = [], []
        for i in range(NUM_UGV):
            a = spin + i * 2 * torch.pi / NUM_UGV
            ugv_xy.append(self.start + 1.5 * torch.stack([torch.cos(a), torch.sin(a)], dim=1))
            ugv_yaw.append(torch.rand(k, device=dev) * 2 * torch.pi - torch.pi)
        return uav, torch.stack(ugv_xy, dim=1), torch.stack(ugv_yaw, dim=1)

    def _reset_mission(self, env_ids: torch.Tensor, ugv_xy: torch.Tensor, uav_xy: torch.Tensor) -> None:
        k = len(env_ids)
        self.loc.reset(env_ids, ugv_xy)
        self.uav_loc.reset(env_ids, uav_xy)
        self.monitor_phi[env_ids] = float("nan")
        self.ep_loc_err[env_ids] = 0.0
        self.zone_t0[env_ids] = float("inf")
        self.zone_reach_t[env_ids] = float("inf")
        self.t_all_reached[env_ids] = float("inf")
        self.t_fire_out[env_ids] = float("inf")
        self.ep_return[env_ids] = 0.0
        self.ep_collisions[env_ids] = 0.0
        self.ep_ugv_dist[env_ids] = 0.0
        self.zones[env_ids] = 0
        pick = self.fire.reset(env_ids, self.cfg.num_ignitions, self.cfg.ignition_min_radius, START_XY,
                               self.cfg.ignition_edge)
        self._add_zones(env_ids, pick)
        z = self._terrain_heights(env_ids, self.fire.centers.expand(k, -1, -1, -1))
        self.fire.set_terrain(env_ids, -F.max_pool2d(-z.unsqueeze(1), 3, 1, 1).squeeze(1))
        self.fire.take_spots()
        self.map_heat[env_ids] = 0.0
        self.maps.reset(env_ids)
        self.maps.reset_poses(env_ids, ugv_xy)
        self.stuck.reset(env_ids, ugv_xy)
        self.stuck_count[env_ids] = 0.0
        self._trail_tick = -1
        self.smoke[env_ids] = 0.0
        self.unmapped_smoke[env_ids] = 0.0
        self.known_ever[env_ids] = False
        self.smoke_phi[env_ids] = float("nan")
        self.reach_phi[env_ids] = float("nan")
        self.goal_d[env_ids] = float("nan")
        self.in_contact[env_ids] = False
        lo, hi = self.cfg.wind_speed_range
        heading = torch.rand(k, device=self.device) * 2 * torch.pi
        speed = lo + (hi - lo) * torch.rand(k, device=self.device)
        self.wind[env_ids] = speed.unsqueeze(1) * torch.stack([torch.cos(heading), torch.sin(heading)], dim=1)
        self.cover[env_ids] = 0.0
        self.zones[env_ids] = torch.clamp(self.zones[env_ids] + self.cfg.num_ignitions, max=self.cfg.max_zones)
        self.burnt[env_ids] = self.fire.ever[env_ids].flatten(1).sum(dim=1).float()
        self.uav_cmd[env_ids] = 0.0
        self.ugv_cmd[env_ids] = 0.0

    def metrics(self) -> dict[str, torch.Tensor]:
        now = self._now()
        active = torch.isfinite(self.zone_t0)
        reached = torch.isfinite(self.zone_reach_t) & active
        latency = torch.where(reached, self.zone_reach_t - self.zone_t0, torch.zeros_like(self.zone_t0))
        return {
            "zones": active.sum(1).float(),
            "zones_reached": reached.sum(1).float(),
            "reach_latency": latency.sum(1) / reached.sum(1).clamp(min=1),
            "time_all_reached": torch.where(torch.isfinite(self.t_all_reached), self.t_all_reached, now),
            "all_reached": torch.isfinite(self.t_all_reached).float(),
            "time_fire_out": torch.where(torch.isfinite(self.t_fire_out), self.t_fire_out, now),
            "fire_out": torch.isfinite(self.t_fire_out).float(),
            "burning": self.fire.burning().flatten(1).sum(1).float(),
            "burned": self.fire.ever.flatten(1).sum(1).float(),
            "coverage": self.cover.flatten(1).mean(1),
            "collisions": self.ep_collisions.clone(),
            "length": now.clone(),
            "ugv_speed": self.ep_ugv_dist / now.clamp(min=self.step_dt),
            "loc_error": self.ep_loc_err / now.clamp(min=self.step_dt),
            "left_tile": self._step_terms["out_of_bounds"].clone(),
            "flipped": self._step_terms["flipped"].clone(),
            "return": self.ep_return.clone(),
        }

    def _log_episodes(self, env_ids: torch.Tensor) -> None:
        self.final_metrics, self.final_ids = self.metrics(), env_ids
        if len(env_ids) == 0 or not torch.isfinite(self.zone_t0[env_ids]).any():
            return
        done = env_ids[self.episode_length_buf[env_ids] > 0]
        if len(done) == 0:
            return
        m = {k: v[done].mean().item() for k, v in self.metrics().items()}
        self.episode_log.append({"step": int(getattr(self, "common_step_counter", 0)), "episodes": len(done), **m})
        self.extras["log"] = {f"Episode/{k}": torch.tensor(v) for k, v in m.items()}

    def team_state(self) -> classical.Team:
        nu = NUM_UAV
        uav = self._uav_local().clone()
        uav[..., :2] = self._uav_est()
        amr, air = slice(nu, None), slice(0, nu)
        heat = self.maps.fused("heat", amr)
        now = self._now()
        priority = mission.spread_priority(heat, self.known_ever, self.ones, HOT, self.exposed)
        goal, ok, _ = self.maps.own_goals(nu, now, self.cfg.goal_ttl)
        trail, trail_ok = self.maps.own_trails(nu, now, self.cfg.trail_ttl)
        calls, calls_ok = self.maps.help_calls(air, now, self.cfg.help_ttl)
        return classical.Team(self.loc.xy, self._ugv_yaw(), self._ugv_vel()[..., :2], uav[..., :2], heat, priority,
                              self.cover, self.fire.centers, self.maps.fused_occ(amr), TILE,
                              mission.smoke_sense(self.smoke, uav[..., :2], TILE), self.wind, goal, ok,
                              self.maps.fused("heat", air), self.maps.age("heat", now, air),
                              mission.spot_risk(self.maps.fused("heat", air), self.wind, TILE,
                                                self.cfg.fire_spot_dist),
                              self.maps.fused_free(amr), trail, trail_ok, calls, calls_ok)

    def map_frame(self, k: int = 0, planner=None) -> dict:
        import numpy as np

        goal, ok, _ = self.maps.own_goals(NUM_UAV, self._now(), self.cfg.goal_ttl)
        trail, trail_ok = self.maps.own_trails(NUM_UAV, self._now(), self.cfg.trail_ttl)
        ev = self.maps.team_evidence()[k]
        layers = mission.map_layers(ev, self.maps.team_evidence(slice(NUM_UAV, None))[k])
        calls, calls_ok = self.maps.help_calls(slice(0, NUM_UAV), self._now(), self.cfg.help_ttl)
        uav_goal = getattr(planner, "uav_goal", None)
        return {
            "ugv_est": self.loc.xy[k].cpu().numpy(),
            "ugv_goal": goal[k].cpu().numpy(),
            "ugv_goal_ok": ok[k].cpu().numpy(),
            "uav_goal": (np.full((NUM_UAV, 2), np.nan, np.float32) if uav_goal is None
                         else uav_goal[k].cpu().numpy().astype(np.float32)),
            "t": np.float32(self._now()[k].item()),
            "uav_pos": self._uav_local()[k].cpu().numpy(),
            "ugv_pos": self._ugv_local()[k].cpu().numpy(),
            "fire": self.fire.intensity[k].cpu().numpy().astype(np.float16),
            "known": self.map_heat[k].cpu().numpy().astype(np.float16),
            "cover": self.cover[k].cpu().numpy(),
            "smoke": torch.log1p(self.smoke[k]).div(3.0).clamp(0, 1).cpu().numpy().astype(np.float16),
            "occ": (ev >= 3).cpu().numpy(),
            "map": layers.cpu().numpy(),
            "ugv_help": calls_ok[k].cpu().numpy(),
            "ugv_trail": trail[k].cpu().numpy().astype(np.float32),
            "ugv_trail_ok": trail_ok[k].cpu().numpy(),
            "links": self.maps.links[k].cpu().numpy(),
        }
