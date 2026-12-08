from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectMARLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors import RayCaster

from . import classical, mission
from .consensus import ConsensusMaps
from .fire import FireGrid
from .localize import Localizer
from .swarm_env_cfg import (LIDAR_RAYS, MAP_POOL, NUM_UAV, NUM_UGV, SECTIONS, START_XY, THERMAL_RAYS, TILE,
                            UAV_NAMES, UGV_NAMES, SwarmEnvCfg)

ROBOTS = NUM_UAV + NUM_UGV

HOT = 0.1


class SwarmEnv(DirectMARLEnv):
    cfg: SwarmEnvCfg

    def __init__(self, cfg: SwarmEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        E, dev = self.num_envs, self.device
        self.fire = FireGrid(E, TILE, cfg.fire_cell, dev, spread_prob=cfg.fire_spread_prob)
        self.fire.seed(cfg.seed if cfg.seed is not None else 0)
        self.map_heat = torch.zeros_like(self.fire.intensity)
        self.cover = torch.zeros(E, SECTIONS, SECTIONS, device=dev)
        self.burnt = torch.zeros(E, device=dev)
        self.zones = torch.zeros(E, dtype=torch.long, device=dev)
        self.start = torch.tensor(START_XY, device=dev)
        self.priority = torch.zeros_like(self.fire.intensity)
        n = self.fire.n
        self.maps = ConsensusMaps(E, ROBOTS, n, TILE, cfg.occ_cell, dev, goals=NUM_UGV, occ_min=cfg.occ_min_hits,
                                  decay=cfg.occ_decay)
        self.smoke = torch.zeros_like(self.fire.intensity)
        self.unmapped_smoke = torch.zeros_like(self.fire.intensity)
        self.exposed = torch.zeros_like(self.fire.intensity)
        self.ones = torch.ones_like(self.fire.intensity)
        self.goal_d = torch.full((E, NUM_UGV), float("nan"), device=dev)
        self.goal_prev = torch.zeros(E, NUM_UGV, 2, device=dev)
        self.wind = torch.zeros(E, 2, device=dev)
        self.known_ever = torch.zeros(E, n, n, dtype=torch.bool, device=dev)
        self.smoke_phi = torch.full((E,), float("nan"), device=dev)
        self.reach_phi = torch.full((E,), float("nan"), device=dev)
        self.monitor_phi = torch.full((E,), float("nan"), device=dev)
        self.loc = Localizer(E, NUM_UGV, dev, cfg.gps_sigma, cfg.gps_period, cfg.gps_gain, cfg.odom_noise,
                             match_gain=cfg.match_gain, seed=cfg.seed if cfg.seed is not None else 0)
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
        self._uav_body = self.uavs[0].find_bodies("body")[0]
        self._uav_mass = self.uavs[0].root_physx_view.get_masses()[0].sum().item()
        self._uav_inertia = self.uavs[0].data.default_inertia[0].sum(0)[[0, 4, 8]].to(dev)
        self._uav_alt = torch.tensor([cfg.uav_altitude + i * cfg.uav_altitude_step for i in range(NUM_UAV)], device=dev)
        self._gravity = torch.tensor(self.sim.cfg.gravity, device=dev).norm().item()
        self._wheels = [ugv.find_joints(["left_wheel_joint", "right_wheel_joint"])[0] for ugv in self.ugvs]
        self._step_terms = {k: torch.zeros(E, device=dev) for k in ("removed", "new_hot", "approach", "collisions",
                                                                      "covered", "burnt", "fire_out", "out_of_bounds",
                                                                      "flipped", "reached", "smoke", "monitor", "goal")}
        self._fire_markers = VisualizationMarkers(cfg.fire_markers) if cfg.show_fire else None

    def _setup_scene(self):
        self.uavs = [Articulation(getattr(self.cfg, f"uav_{i}")) for i in range(NUM_UAV)]
        self.ugvs = [Articulation(getattr(self.cfg, f"ugv_{i}")) for i in range(NUM_UGV)]
        self.thermals = [RayCaster(getattr(self.cfg, f"thermal_{i}")) for i in range(NUM_UAV)]
        self.lidars = [RayCaster(getattr(self.cfg, f"lidar_{i}")) for i in range(NUM_UGV)]
        self.lidars_hi = [RayCaster(getattr(self.cfg, f"lidar_hi_{i}")) for i in range(NUM_UGV)]
        for i, (uav, thermal) in enumerate(zip(self.uavs, self.thermals)):
            self.scene.articulations[f"uav_{i}"] = uav
            self.scene.sensors[f"thermal_{i}"] = thermal
        for i, (ugv, lidar) in enumerate(zip(self.ugvs, self.lidars)):
            self.scene.articulations[f"ugv_{i}"] = ugv
            self.scene.sensors[f"lidar_{i}"] = lidar
            self.scene.sensors[f"lidar_hi_{i}"] = self.lidars_hi[i]

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        self.uav_cmd = torch.stack([actions[n] for n in UAV_NAMES], dim=1).clamp(-1.0, 1.0) * self.cfg.uav_max_speed
        self.uav_cmd = classical.geofence(self._uav_local()[..., :2], self.uav_cmd, TILE / 2)
        a = torch.stack([actions[n] for n in UGV_NAMES], dim=1).clamp(-1.0, 1.0)
        xy = self._ugv_local()[..., :2]
        yaw = torch.stack([u.data.heading_w for u in self.ugvs], dim=1)
        ahead = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
        out = ((xy.abs() > TILE / 2 - classical.FENCE) & (xy * ahead > 0)).any(-1) & (a[..., 0] > 0)
        a = torch.stack([torch.where(out, torch.zeros_like(a[..., 0]), a[..., 0]), a[..., 1]], dim=-1)
        self.ugv_cmd = a * torch.tensor([self.cfg.ugv_max_speed, self.cfg.ugv_max_yaw_rate], device=self.device)

    def _apply_action(self) -> None:
        c = self.cfg
        for i, uav in enumerate(self.uavs):
            d = uav.data
            vz_des = 1.0 * (self._origins()[:, 2] + self._uav_alt[i] - d.root_pos_w[:, 2])
            v_des = torch.cat([self.uav_cmd[:, i], vz_des.unsqueeze(1)], dim=1)
            force = self._uav_mass * c.vel_gain * (v_des - d.root_lin_vel_w)
            force[:, 2] += self._uav_mass * self._gravity
            q = d.root_quat_w
            tilt = -2.0 * torch.sign(q[:, :1]) * q[:, 1:]
            torque = self._uav_inertia * (c.att_kp * tilt - c.att_kd * d.root_ang_vel_w)
            uav.instantaneous_wrench_composer.set_forces_and_torques(
                forces=force.unsqueeze(1), torques=torque.unsqueeze(1), body_ids=self._uav_body, is_global=True
            )
        v, w = self.ugv_cmd[..., 0], self.ugv_cmd[..., 1]
        left = (v - 0.5 * c.wheel_base * w) / c.wheel_radius
        right = (v + 0.5 * c.wheel_base * w) / c.wheel_radius
        for i, ugv in enumerate(self.ugvs):
            ugv.set_joint_velocity_target(torch.stack([left[:, i], right[:, i]], dim=1), joint_ids=self._wheels[i])

    def _origins(self) -> torch.Tensor:
        return self._terrain.env_origins

    def _ugv_local(self) -> torch.Tensor:
        pos = torch.stack([u.data.root_pos_w for u in self.ugvs], dim=1)
        return pos - self._origins().unsqueeze(1)

    def _uav_local(self) -> torch.Tensor:
        pos = torch.stack([u.data.root_pos_w for u in self.uavs], dim=1)
        return pos - self._origins().unsqueeze(1)

    def _scan(self) -> tuple[torch.Tensor, torch.Tensor]:
        far = self.lidars[0].cfg.max_distance
        low = torch.stack([mission.lidar_ranges(l.data.ray_hits_w, l.data.pos_w, far) for l in self.lidars], dim=1)
        high = torch.stack([mission.lidar_ranges(l.data.ray_hits_w, l.data.pos_w, far) for l in self.lidars_hi], dim=1)
        solid = mission.solid_hits(low, high, self.cfg.lidar_wall_tol)
        return torch.where(solid, low, torch.full_like(low, far)), solid

    def _lidar(self) -> torch.Tensor:
        scan, _ = self._scan()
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

    def _thermal(self, i: int):
        return mission.thermal_readings(self.fire, self.thermals[i].data.ray_hits_w, self._origins(),
                                        self.cfg.thermal_ground_z)

    def _ugv_est(self) -> torch.Tensor:
        return self.loc.xy

    def _mission_step(self) -> None:
        c, dt, t = self.cfg, self.step_dt, self._step_terms
        self.extras.pop("log", None)
        spawn = (self.fire.draw(self.num_envs) < c.new_zone_prob * dt) & (self.zones < c.max_zones)
        score = self.fire.draw(self.num_envs, self.fire.n * self.fire.n)
        ids = spawn.nonzero().flatten()
        self._add_zones(ids, self.fire.ignite(ids, 1, c.ignition_min_radius, START_XY, score[ids],
                                              edge=c.ignition_edge))
        self.zones[ids] += 1
        self.fire.step(dt)
        ugv = self._ugv_local()
        speed = torch.stack([u.data.root_lin_vel_w[:, :2].norm(dim=-1) for u in self.ugvs], dim=1)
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

        lidar_hit = (self._lidar().min(dim=-1).values < self.cfg.collision_dist).sum(1)
        pair = (ugv[:, :, None, :2] - ugv[:, None, :, :2]).norm(dim=-1)
        pair_hit = ((pair < self.cfg.ugv_pair_dist).sum(dim=(1, 2)) - NUM_UGV) // 2
        t["collisions"] = (lidar_hit + pair_hit).float()

        xy = torch.cat([ugv[..., :2], uav[..., :2]], dim=1)
        t["out_of_bounds"] = (xy.abs() > TILE / 2 - 0.5).any(dim=-1).any(dim=-1).float()
        t["flipped"] = torch.stack([u.data.projected_gravity_b[:, 2] > -0.5 for u in self.ugvs], 1).any(1).float()
        t["fire_out"] = (~self.fire.burning().flatten(1).any(dim=1)).float()
        out = t["fire_out"] > 0
        self.t_fire_out = torch.where(out & ~torch.isfinite(self.t_fire_out), now, self.t_fire_out)

        if self._fire_markers is not None:
            self._show_fire()

    def _sense_and_share(self, uav: torch.Tensor, ugv: torch.Tensor) -> None:
        c, m, now = self.cfg, self.maps, self._now()
        source = torch.where(self.fire.burning(), self.fire.intensity, torch.zeros_like(self.fire.intensity))
        self.smoke = mission.smoke_step(self.smoke, source, self.wind, self.step_dt, TILE, c.smoke_tau)
        self.unmapped_smoke = mission.smoke_step(self.unmapped_smoke, source * (~self.known_ever), self.wind,
                                                 self.step_dt, TILE, c.smoke_tau)
        origins = self._origins()
        m.decay()
        for i in range(NUM_UAV):
            readings, flat, valid = self._thermal(i)
            m.write("heat", i, flat, readings, valid, now)
            tops, high = mission.aerial_obstacles(self.thermals[i].data.ray_hits_w, origins, c.thermal_ground_z)
            m.mark_occupied(i, tops, high, persistent=True)
        _, solid = self._scan()
        rel, ok = [], []
        for i in range(NUM_UGV):
            lidar = self.lidars[i]
            d = lidar.data.ray_hits_w - lidar.data.pos_w.unsqueeze(1)
            rng = d.norm(dim=-1)
            ok.append(torch.isfinite(d).all(-1) & (rng < lidar.cfg.max_distance - 0.05) & solid[:, i])
            rel.append(torch.nan_to_num(d[..., :2]))
        rel, ok = torch.stack(rel, 1), torch.stack(ok, 1)
        vel = torch.stack([u.data.root_lin_vel_w[:, :2] for u in self.ugvs], dim=1)
        self.loc.predict(vel, self.step_dt)
        self.loc.gps(ugv[..., :2], self.step_dt)
        self.loc.match(m.aerial[:, NUM_UAV:], rel[:, :, ::5], ok[:, :, ::5], m.occ_cell, TILE)
        est = self._ugv_est()
        for i in range(NUM_UGV):
            m.mark_occupied(NUM_UAV + i, est[:, i, None] + rel[:, i], ok[:, i])
        xy = torch.cat([uav[..., :2], est], dim=1)
        flat, valid = mission.cells_around(xy, self._here, self.fire.n, self.fire.cell_m, TILE)
        sensed = mission.sample_field(self.smoke, xy, TILE).clamp(min=0)
        for r in range(ROBOTS):
            m.write("smoke", r, flat[:, r], sensed[:, r:r + 1], valid[:, r], now)
        for i in range(NUM_UAV):
            prio = mission.spread_priority(m.heat[:, i], self.known_ever, self.ones, HOT, self.exposed)
            goal, ok = classical.dispatch(prio, self.fire.centers, est, m.goal[:, i])
            m.post_goals(i, goal, ok, now)
        drop = self.fire.draw(self.num_envs, ROBOTS, ROBOTS) < c.comm_loss
        m.connect(torch.cat([uav[..., :2], ugv[..., :2]], dim=1), self.comm_ranges, drop)
        m.exchange()
        self.map_heat = m.fused("heat")

    def _get_observations(self) -> dict[str, torch.Tensor]:
        own = self.maps.heat
        prio = mission.spread_priority(own, self.known_ever, self.ones, HOT, self.exposed)
        prio = prio / prio.flatten(2).max(dim=-1).values.clamp(min=1e-6)[..., None, None]
        E, R, n = own.shape[0], own.shape[1], own.shape[-1]
        pooled = torch.cat([F.adaptive_max_pool2d(own.reshape(E * R, 1, n, n), MAP_POOL).view(E, R, -1),
                            F.adaptive_max_pool2d(prio.reshape(E * R, 1, n, n), MAP_POOL).view(E, R, -1),
                            self.cover.flatten(1).unsqueeze(1).expand(-1, R, -1)], dim=-1)
        uav, ugv = self._uav_local(), self._ugv_local()
        est = self._ugv_est()
        xy = torch.cat([uav[..., :2], ugv[..., :2]], dim=1)
        smell = mission.smoke_sense(self.smoke, xy, TILE)
        stale = (self.maps.own_age("heat", self._now())[:, :NUM_UAV] / classical.MONITOR_AGE).clamp(0, 1)
        stale = F.adaptive_avg_pool2d(stale.reshape(-1, 1, n, n), MAP_POOL).view(E, NUM_UAV, -1)
        wind = (self.wind / 3.0).unsqueeze(1).expand(-1, R, -1)
        sense = torch.cat([smell, wind, self.maps.connectivity().unsqueeze(-1)], dim=-1)
        uav_mates, ugv_mates = mission.teammates(uav[..., :2], TILE / 2), mission.teammates(est, TILE / 2)
        obs = {}
        for i, name in enumerate(UAV_NAMES):
            readings = mission.pool_grid(self._thermal(i)[0], int(round(THERMAL_RAYS**0.5)))
            obs[name] = torch.cat([uav[:, i] / (TILE / 2), self.uavs[i].data.root_lin_vel_w / self.cfg.uav_max_speed,
                                   readings, pooled[:, i], uav_mates[:, i], sense[:, i], stale[:, i]], dim=1)
        lidar = self._lidar() / self.lidars[0].cfg.max_distance
        goal_xy, goal_ok, goal_age = self.maps.own_goals(NUM_UAV, self._now(), self.cfg.goal_ttl)
        rel = torch.where(goal_ok.unsqueeze(-1), goal_xy - est, torch.zeros_like(goal_xy)) / (TILE / 2)
        goal = torch.cat([rel, goal_ok.float().unsqueeze(-1),
                          (goal_age / self.cfg.goal_ttl).clamp(0, 1).unsqueeze(-1)], dim=-1)
        for i, name in enumerate(UGV_NAMES):
            d = self.ugvs[i].data
            yaw = d.heading_w
            obs[name] = torch.cat([est[:, i] / (TILE / 2), d.root_lin_vel_w[:, :2] / self.cfg.ugv_max_speed,
                                   torch.stack([torch.sin(yaw), torch.cos(yaw)], 1), lidar[:, i],
                                   pooled[:, NUM_UAV + i], ugv_mates[:, i], sense[:, NUM_UAV + i], goal[:, i]], dim=1)
        return obs

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        c, t = self.cfg, self._step_terms
        team = (c.rew_suppress * t["removed"] + c.rew_detect * t["new_hot"] + c.rew_approach * t["approach"]
                + c.rew_collision * t["collisions"] + c.rew_cover * t["covered"] + c.rew_burn * t["burnt"]
                + c.rew_time + c.rew_fire_out * t["fire_out"] + c.rew_reach * t["reached"]
                + c.rew_smoke * t["smoke"] + c.rew_monitor * t["monitor"] + c.rew_goal * t["goal"]
                + c.rew_out_of_bounds * torch.maximum(t["out_of_bounds"], t["flipped"]))
        self.ep_return += team
        self.ep_collisions += t["collisions"]
        return {name: team for name in self.cfg.possible_agents}

    def _get_dones(self) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        self._mission_step()
        t = self._step_terms
        terminated = (t["fire_out"] + t["out_of_bounds"] + t["flipped"]) > 0
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return ({n: terminated for n in self.cfg.possible_agents}, {n: time_out for n in self.cfg.possible_agents})

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.uavs[0]._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device)
        self._log_episodes(env_ids)
        super()._reset_idx(env_ids)
        k, origins = len(env_ids), self._origins()[env_ids]
        base = origins.clone()
        base[:, :2] += self.start
        zeros_vel = torch.zeros(k, 6, device=self.device)

        for i, uav in enumerate(self.uavs):
            pose = torch.zeros(k, 7, device=self.device)
            pose[:, :3] = base
            pose[:, 1] += 1.5 * (i - (NUM_UAV - 1) / 2)
            pose[:, 2] += self._uav_alt[i]
            pose[:, 3] = 1.0
            uav.write_root_pose_to_sim(pose, env_ids)
            uav.write_root_velocity_to_sim(zeros_vel, env_ids)
            uav.write_joint_state_to_sim(uav.data.default_joint_pos[env_ids], uav.data.default_joint_vel[env_ids],
                                         None, env_ids)

        spin = torch.rand(k, device=self.device) * 2 * torch.pi
        start_xy = []
        for i, ugv in enumerate(self.ugvs):
            a = spin + i * 2 * torch.pi / NUM_UGV
            pose = torch.zeros(k, 7, device=self.device)
            pose[:, 0] = base[:, 0] + 1.5 * torch.cos(a)
            pose[:, 1] = base[:, 1] + 1.5 * torch.sin(a)
            start_xy.append(pose[:, :2] - origins[:, :2])
            pose[:, 2] = origins[:, 2] + 0.05
            pose[:, 3:] = mission.yaw_quat(torch.rand(k, device=self.device) * 2 * torch.pi - torch.pi)
            ugv.write_root_pose_to_sim(pose, env_ids)
            ugv.write_root_velocity_to_sim(zeros_vel, env_ids)
            ugv.write_joint_state_to_sim(ugv.data.default_joint_pos[env_ids], ugv.data.default_joint_vel[env_ids],
                                         None, env_ids)

        self.loc.reset(env_ids, torch.stack(start_xy, dim=1))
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
        self.map_heat[env_ids] = 0.0
        self.maps.reset(env_ids)
        self.smoke[env_ids] = 0.0
        self.unmapped_smoke[env_ids] = 0.0
        self.known_ever[env_ids] = False
        self.smoke_phi[env_ids] = float("nan")
        self.reach_phi[env_ids] = float("nan")
        self.goal_d[env_ids] = float("nan")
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

    def _show_fire(self) -> None:
        heat = self.fire.intensity[0].flatten()
        n = heat.numel()
        pos = torch.zeros(n, 3, device=self.device)
        pos[:, :2] = self.fire.centers.reshape(-1, 2) + self._origins()[0, :2]
        pos[:, 2] = self._origins()[0, 2] + 0.05
        size = torch.where(heat > HOT, heat.clamp(0.3, 1.0), torch.full_like(heat, 1e-3))
        scales = torch.stack([size, size, size * 3.0], dim=1)
        self._fire_markers.visualize(translations=pos, scales=scales)
