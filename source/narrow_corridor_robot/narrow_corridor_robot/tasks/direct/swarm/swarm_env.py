"""Wildfire swarm: a thermal UAV finds hotspots, four ground robots drive there and suppress them.

Agents: ``uav`` (commands horizontal velocity, holds altitude) and ``ugv_0..3`` (forward speed and
yaw rate). Robots are force-driven rigid bodies. All agents share one team reward:
suppressed fire, newly detected hotspots, approach to known hotspots, collisions and time.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject
from isaaclab.envs import DirectMARLEnv
from isaaclab.sensors import RayCaster

from . import mission
from .fire import FireGrid
from .swarm_env_cfg import MAP_POOL, NUM_UGV, TILE, UGV_NAMES, SwarmEnvCfg

HOT = 0.1  # intensity above which a mapped cell counts as a hotspot


class SwarmEnv(DirectMARLEnv):
    cfg: SwarmEnvCfg

    def __init__(self, cfg: SwarmEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        E, dev = self.num_envs, self.device
        self.fire = FireGrid(E, TILE, cfg.fire_cell, dev, spread_prob=cfg.fire_spread_prob)
        self.map_heat = torch.zeros_like(self.fire.intensity)        # shared map of observed fire
        self.uav_cmd = torch.zeros(E, 2, device=dev)
        self.ugv_cmd = torch.zeros(E, NUM_UGV, 2, device=dev)
        self._uav_mass = cfg.uav.spawn.mass_props.mass
        self._ugv_mass = cfg.ugv_0.spawn.mass_props.mass
        self._ugv_inertia = 0.5 * self._ugv_mass * cfg.ugv_0.spawn.radius**2
        self._step_terms = {k: torch.zeros(E, device=dev) for k in
                            ("removed", "new_hot", "approach", "collisions", "fire_out", "out_of_bounds", "flipped")}
        self._frames, self._trunks = [], None

    # ------------------------------------------------------------------ scene
    def _setup_scene(self):
        self.uav = RigidObject(self.cfg.uav)
        self.ugvs = [RigidObject(getattr(self.cfg, f"ugv_{i}")) for i in range(NUM_UGV)]
        self.thermal = RayCaster(self.cfg.thermal)
        self.lidars = [RayCaster(getattr(self.cfg, f"lidar_{i}")) for i in range(NUM_UGV)]
        self.scene.rigid_objects["uav"] = self.uav
        for i, (ugv, lidar) in enumerate(zip(self.ugvs, self.lidars)):
            self.scene.rigid_objects[f"ugv_{i}"] = ugv
            self.scene.sensors[f"lidar_{i}"] = lidar
        self.scene.sensors["thermal"] = self.thermal

        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ------------------------------------------------------------------ control
    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        self.uav_cmd = actions["uav"].clamp(-1.0, 1.0) * self.cfg.uav_max_speed
        a = torch.stack([actions[n] for n in UGV_NAMES], dim=1).clamp(-1.0, 1.0)
        self.ugv_cmd = a * torch.tensor([self.cfg.ugv_max_speed, self.cfg.ugv_max_yaw_rate], device=self.device)

    def _apply_action(self) -> None:
        k = self.cfg.vel_gain
        # UAV: horizontal velocity tracking, altitude hold, no rotation
        d = self.uav.data
        vz_des = 1.0 * (self._origins()[:, 2] + self.cfg.uav_altitude - d.root_pos_w[:, 2])
        v_des = torch.cat([self.uav_cmd, vz_des.unsqueeze(1)], dim=1)
        force = self._uav_mass * k * (v_des - d.root_lin_vel_w)
        torque = -0.1 * k * d.root_ang_vel_w
        self.uav.set_external_force_and_torque(force.unsqueeze(1), torque.unsqueeze(1), is_global=True)
        # UGVs: unicycle (forward speed, yaw rate) tracked with planar force and yaw torque
        for i, ugv in enumerate(self.ugvs):
            d = ugv.data
            yaw = d.heading_w
            v_des = self.ugv_cmd[:, i, 0:1] * torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=1)
            force = torch.zeros(self.num_envs, 3, device=self.device)
            force[:, :2] = self._ugv_mass * k * (v_des - d.root_lin_vel_w[:, :2])
            torque = -self._ugv_inertia * k * d.root_ang_vel_w                 # damp roll / pitch
            torque[:, 2] = self._ugv_inertia * k * (self.ugv_cmd[:, i, 1] - d.root_ang_vel_w[:, 2])
            ugv.set_external_force_and_torque(force.unsqueeze(1), torque.unsqueeze(1), is_global=True)

    # ------------------------------------------------------------------ sensing helpers
    def _origins(self) -> torch.Tensor:
        return self._terrain.env_origins

    def _ugv_local(self) -> torch.Tensor:
        pos = torch.stack([u.data.root_pos_w for u in self.ugvs], dim=1)    # (E, 4, 3)
        return pos - self._origins().unsqueeze(1)

    def _lidar(self) -> torch.Tensor:
        return torch.stack(
            [mission.lidar_ranges(l.data.ray_hits_w, l.data.pos_w, l.cfg.max_distance) for l in self.lidars], dim=1
        )                                                                     # (E, 4, 36)

    def _thermal(self):
        return mission.thermal_readings(self.fire, self.thermal.data.ray_hits_w, self._origins())

    # ------------------------------------------------------------------ mission step (once per env step)
    def _mission_step(self) -> None:
        dt, t = self.step_dt, self._step_terms
        self.fire.step(dt)
        ugv = self._ugv_local()
        speed = torch.stack([u.data.root_lin_vel_w[:, :2].norm(dim=-1) for u in self.ugvs], dim=1)
        dwell = speed < self.cfg.dwell_speed
        t["removed"] = self.fire.suppress(ugv[..., :2], dwell, self.cfg.suppress_radius, self.cfg.suppress_rate * dt)

        # shared map: UAV thermal rays, plus what the ground robots see around themselves
        readings, flat, valid = self._thermal()
        t["new_hot"] = mission.update_map(self.map_heat, readings, flat, valid, HOT).float()
        near = ((self.fire.centers.view(1, 1, *self.fire.centers.shape) - ugv[..., None, None, :2]).norm(dim=-1)
                <= self.cfg.suppress_radius).any(dim=1)
        self.map_heat = torch.where(near, self.fire.intensity, self.map_heat)

        dist = mission.nearest_hotspot_dist(self.map_heat, self.fire.centers, ugv[..., :2], HOT)
        known = torch.isfinite(dist)
        t["approach"] = torch.where(known, dist, torch.zeros_like(dist)).sum(1) / known.sum(1).clamp(min=1)

        lidar_hit = (self._lidar().min(dim=-1).values < self.cfg.collision_dist).sum(1)
        pair = (ugv[:, :, None, :2] - ugv[:, None, :, :2]).norm(dim=-1)
        pair_hit = ((pair < 0.8).sum(dim=(1, 2)) - NUM_UGV) // 2
        t["collisions"] = (lidar_hit + pair_hit).float()

        uav = self.uav.data.root_pos_w - self._origins()
        xy = torch.cat([ugv[..., :2], uav[:, None, :2]], dim=1)
        t["out_of_bounds"] = (xy.abs() > TILE / 2 - 0.5).any(dim=-1).any(dim=-1).float()
        t["flipped"] = torch.stack([u.data.projected_gravity_b[:, 2] > -0.5 for u in self.ugvs], 1).any(1).float()
        t["fire_out"] = (~self.fire.burning().flatten(1).any(dim=1)).float()

        if self.cfg.record_video:
            self._record_frame()

    # ------------------------------------------------------------------ MARL interface
    def _get_observations(self) -> dict[str, torch.Tensor]:
        origins = self._origins()
        heat_map = F.adaptive_max_pool2d(self.map_heat.unsqueeze(1), MAP_POOL).flatten(1)
        readings, _, _ = self._thermal()
        u = self.uav.data
        obs = {"uav": torch.cat([(u.root_pos_w - origins) / (TILE / 2), u.root_lin_vel_w / self.cfg.uav_max_speed,
                                 readings, heat_map], dim=1)}
        lidar = self._lidar() / self.lidars[0].cfg.max_distance
        ugv = self._ugv_local()
        for i, name in enumerate(UGV_NAMES):
            d = self.ugvs[i].data
            yaw = d.heading_w
            obs[name] = torch.cat([ugv[:, i, :2] / (TILE / 2), d.root_lin_vel_w[:, :2] / self.cfg.ugv_max_speed,
                                   torch.stack([torch.sin(yaw), torch.cos(yaw)], 1), lidar[:, i], heat_map], dim=1)
        return obs

    def _get_rewards(self) -> dict[str, torch.Tensor]:
        c, t = self.cfg, self._step_terms
        team = (c.rew_suppress * t["removed"] + c.rew_detect * t["new_hot"] + c.rew_approach * t["approach"]
                + c.rew_collision * t["collisions"] + c.rew_time + c.rew_fire_out * t["fire_out"]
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
            env_ids = self.uav._ALL_INDICES
        super()._reset_idx(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device)
        k, origins = len(env_ids), self._origins()[env_ids]
        zeros_vel = torch.zeros(k, 6, device=self.device)

        uav_pose = torch.zeros(k, 7, device=self.device)
        uav_pose[:, :3] = origins + torch.tensor([0.0, 0.0, self.cfg.uav_altitude], device=self.device)
        uav_pose[:, 3] = 1.0
        self.uav.write_root_pose_to_sim(uav_pose, env_ids)
        self.uav.write_root_velocity_to_sim(zeros_vel, env_ids)

        spin = torch.rand(k, device=self.device) * 2 * torch.pi
        for i, ugv in enumerate(self.ugvs):        # spread on a 2.5 m circle in the clearing, random heading
            a = spin + i * 2 * torch.pi / NUM_UGV
            pose = torch.zeros(k, 7, device=self.device)
            pose[:, 0] = origins[:, 0] + 2.5 * torch.cos(a)
            pose[:, 1] = origins[:, 1] + 2.5 * torch.sin(a)
            pose[:, 2] = origins[:, 2] + 0.25
            pose[:, 3:] = mission.yaw_quat(torch.rand(k, device=self.device) * 2 * torch.pi - torch.pi)
            ugv.write_root_pose_to_sim(pose, env_ids)
            ugv.write_root_velocity_to_sim(zeros_vel, env_ids)

        self.fire.reset(env_ids, self.cfg.num_ignitions, self.cfg.ignition_min_radius)
        self.map_heat[env_ids] = 0.0
        self.uav_cmd[env_ids] = 0.0
        self.ugv_cmd[env_ids] = 0.0

    # ------------------------------------------------------------------ top-down video of env 0
    def _record_frame(self) -> None:
        from .topdown import render_frame

        if self._trunks is None:
            self._trunks = self._scan_trunks()
        o = self._origins()[0]
        ugv = self._ugv_local()[0].cpu().numpy()
        yaw = torch.stack([u.data.heading_w[0] for u in self.ugvs]).cpu().numpy()
        uav = (self.uav.data.root_pos_w[0] - o)[:2].cpu().numpy()
        burning = int(self.fire.burning()[0].sum())
        caption = f"t={self.episode_length_buf[0].item() * self.step_dt:5.1f} s  burning cells={burning}"
        self._frames.append(render_frame(
            fire=self.fire.intensity[0].cpu().numpy(), size_m=TILE, trunks=self._trunks, uav_xy=uav,
            ugv_xy=ugv[:, :2], ugv_yaw=yaw, seen=(self.map_heat[0] > HOT).float().cpu().numpy(), caption=caption,
        ))

    def _scan_trunks(self):
        """Trunk positions on env 0's tile: dense downward rays against the terrain mesh, hits above 1 m."""
        from isaaclab.utils.warp import raycast_mesh

        o = self._origins()[0]
        g = torch.arange(-TILE / 2, TILE / 2, 0.25, device=self.device) + 0.125
        gx, gy = torch.meshgrid(g, g, indexing="ij")
        starts = torch.stack([gx.flatten() + o[0], gy.flatten() + o[1], torch.full_like(gx.flatten(), 20.0)], 1)
        dirs = torch.zeros_like(starts)
        dirs[:, 2] = -1.0
        hits = raycast_mesh(starts.unsqueeze(0), dirs.unsqueeze(0), RayCaster.meshes[self.cfg.terrain.prim_path],
                            max_dist=30.0)[0][0]
        trunk = torch.isfinite(hits[:, 2]) & (hits[:, 2] - o[2] > 1.0)
        xy = (hits[trunk, :2] - o[:2]).cpu().numpy()
        return np.concatenate([xy, np.full((len(xy), 1), 0.15)], axis=1)

    def close(self):
        if self.cfg.record_video and self._frames:
            from .topdown import write_video

            write_video(self._frames, self.cfg.video_path, fps=int(round(1.0 / self.step_dt)))
            print(f"[INFO] top-down video: {self.cfg.video_path} ({len(self._frames)} frames)")
            self._frames = []
        super().close()
