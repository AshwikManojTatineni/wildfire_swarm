from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectMARLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors import RayCaster

from . import mission
from .fire import FireGrid
from .swarm_env_cfg import MAP_POOL, NUM_UAV, NUM_UGV, SECTIONS, TILE, UAV_NAMES, UGV_NAMES, SwarmEnvCfg

HOT = 0.1


class SwarmEnv(DirectMARLEnv):
    cfg: SwarmEnvCfg

    def __init__(self, cfg: SwarmEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        E, dev = self.num_envs, self.device
        self.fire = FireGrid(E, TILE, cfg.fire_cell, dev, spread_prob=cfg.fire_spread_prob)
        self.map_heat = torch.zeros_like(self.fire.intensity)
        self.cover = torch.zeros(E, SECTIONS, SECTIONS, device=dev)
        self.burnt = torch.zeros(E, device=dev)
        self.zones = torch.zeros(E, dtype=torch.long, device=dev)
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
                                                                      "flipped")}
        self._fire_markers = VisualizationMarkers(cfg.fire_markers) if cfg.show_fire else None

    def _setup_scene(self):
        self.uavs = [Articulation(getattr(self.cfg, f"uav_{i}")) for i in range(NUM_UAV)]
        self.ugvs = [Articulation(getattr(self.cfg, f"ugv_{i}")) for i in range(NUM_UGV)]
        self.thermals = [RayCaster(getattr(self.cfg, f"thermal_{i}")) for i in range(NUM_UAV)]
        self.lidars = [RayCaster(getattr(self.cfg, f"lidar_{i}")) for i in range(NUM_UGV)]
        for i, (uav, thermal) in enumerate(zip(self.uavs, self.thermals)):
            self.scene.articulations[f"uav_{i}"] = uav
            self.scene.sensors[f"thermal_{i}"] = thermal
        for i, (ugv, lidar) in enumerate(zip(self.ugvs, self.lidars)):
            self.scene.articulations[f"ugv_{i}"] = ugv
            self.scene.sensors[f"lidar_{i}"] = lidar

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
        a = torch.stack([actions[n] for n in UGV_NAMES], dim=1).clamp(-1.0, 1.0)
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

    def _lidar(self) -> torch.Tensor:
        return torch.stack(
            [mission.lidar_ranges(l.data.ray_hits_w, l.data.pos_w, l.cfg.max_distance) for l in self.lidars], dim=1
        )

    def _thermal(self, i: int):
        return mission.thermal_readings(self.fire, self.thermals[i].data.ray_hits_w, self._origins(),
                                        self.cfg.thermal_ground_z)

    def _mission_step(self) -> None:
        c, dt, t = self.cfg, self.step_dt, self._step_terms
        spawn = (torch.rand(self.num_envs, device=self.device) < c.new_zone_prob * dt) & (self.zones < c.max_zones)
        ids = spawn.nonzero().flatten()
        self.fire.ignite(ids, 1, c.ignition_min_radius)
        self.zones[ids] += 1
        self.fire.step(dt)
        ugv = self._ugv_local()
        speed = torch.stack([u.data.root_lin_vel_w[:, :2].norm(dim=-1) for u in self.ugvs], dim=1)
        dwell = speed < self.cfg.dwell_speed
        t["removed"] = self.fire.suppress(ugv[..., :2], dwell, self.cfg.suppress_radius, self.cfg.suppress_rate * dt)

        t["new_hot"] = torch.zeros(self.num_envs, device=self.device)
        for i in range(NUM_UAV):
            readings, flat, valid = self._thermal(i)
            t["new_hot"] += mission.update_map(self.map_heat, readings, flat, valid, HOT).float()
        near = ((self.fire.centers.view(1, 1, *self.fire.centers.shape) - ugv[..., None, None, :2]).norm(dim=-1)
                <= self.cfg.suppress_radius).any(dim=1)
        self.map_heat = torch.where(near, self.fire.intensity, self.map_heat)

        t["approach"] = mission.fire_reach(self.map_heat, self.fire.centers, ugv[..., :2], HOT)
        uav = self._uav_local()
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

        if self._fire_markers is not None:
            self._show_fire()

    def _get_observations(self) -> dict[str, torch.Tensor]:
        shared = torch.cat([F.adaptive_max_pool2d(self.map_heat.unsqueeze(1), MAP_POOL).flatten(1),
                            self.cover.flatten(1)], dim=1)
        uav, ugv = self._uav_local(), self._ugv_local()
        uav_mates, ugv_mates = mission.teammates(uav[..., :2], TILE / 2), mission.teammates(ugv[..., :2], TILE / 2)
        obs = {}
        for i, name in enumerate(UAV_NAMES):
            readings, _, _ = self._thermal(i)
            obs[name] = torch.cat([uav[:, i] / (TILE / 2), self.uavs[i].data.root_lin_vel_w / self.cfg.uav_max_speed,
                                   readings, shared, uav_mates[:, i]], dim=1)
        lidar = self._lidar() / self.lidars[0].cfg.max_distance
        for i, name in enumerate(UGV_NAMES):
            d = self.ugvs[i].data
            yaw = d.heading_w
            obs[name] = torch.cat([ugv[:, i, :2] / (TILE / 2), d.root_lin_vel_w[:, :2] / self.cfg.ugv_max_speed,
                                   torch.stack([torch.sin(yaw), torch.cos(yaw)], 1), lidar[:, i], shared,
                                   ugv_mates[:, i]], dim=1)
        return obs

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        c, t = self.cfg, self._step_terms
        team = (c.rew_suppress * t["removed"] + c.rew_detect * t["new_hot"] + c.rew_approach * t["approach"]
                + c.rew_collision * t["collisions"] + c.rew_cover * t["covered"] + c.rew_burn * t["burnt"]
                + c.rew_time + c.rew_fire_out * t["fire_out"]
                + c.rew_out_of_bounds * torch.maximum(t["out_of_bounds"], t["flipped"]))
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
        super()._reset_idx(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device)
        k, origins = len(env_ids), self._origins()[env_ids]
        zeros_vel = torch.zeros(k, 6, device=self.device)

        for i, uav in enumerate(self.uavs):
            pose = torch.zeros(k, 7, device=self.device)
            pose[:, :3] = origins
            pose[:, 0] += 1.5 * (i - (NUM_UAV - 1) / 2)
            pose[:, 2] += self._uav_alt[i]
            pose[:, 3] = 1.0
            uav.write_root_pose_to_sim(pose, env_ids)
            uav.write_root_velocity_to_sim(zeros_vel, env_ids)
            uav.write_joint_state_to_sim(uav.data.default_joint_pos[env_ids], uav.data.default_joint_vel[env_ids],
                                         None, env_ids)

        spin = torch.rand(k, device=self.device) * 2 * torch.pi
        for i, ugv in enumerate(self.ugvs):
            a = spin + i * 2 * torch.pi / NUM_UGV
            pose = torch.zeros(k, 7, device=self.device)
            pose[:, 0] = origins[:, 0] + 1.5 * torch.cos(a)
            pose[:, 1] = origins[:, 1] + 1.5 * torch.sin(a)
            pose[:, 2] = origins[:, 2] + 0.05
            pose[:, 3:] = mission.yaw_quat(torch.rand(k, device=self.device) * 2 * torch.pi - torch.pi)
            ugv.write_root_pose_to_sim(pose, env_ids)
            ugv.write_root_velocity_to_sim(zeros_vel, env_ids)
            ugv.write_joint_state_to_sim(ugv.data.default_joint_pos[env_ids], ugv.data.default_joint_vel[env_ids],
                                         None, env_ids)

        self.fire.reset(env_ids, self.cfg.num_ignitions, self.cfg.ignition_min_radius)
        self.map_heat[env_ids] = 0.0
        self.cover[env_ids] = 0.0
        self.zones[env_ids] = self.cfg.num_ignitions
        self.burnt[env_ids] = self.fire.ever[env_ids].flatten(1).sum(dim=1).float()
        self.uav_cmd[env_ids] = 0.0
        self.ugv_cmd[env_ids] = 0.0

    def _show_fire(self) -> None:
        heat = self.fire.intensity[0].flatten()
        n = heat.numel()
        pos = torch.zeros(n, 3, device=self.device)
        pos[:, :2] = self.fire.centers.reshape(-1, 2) + self._origins()[0, :2]
        pos[:, 2] = self._origins()[0, 2] + 0.05
        size = torch.where(heat > HOT, heat.clamp(0.3, 1.0), torch.full_like(heat, 1e-3))
        scales = torch.stack([size, size, size * 3.0], dim=1)
        self._fire_markers.visualize(translations=pos, scales=scales)
