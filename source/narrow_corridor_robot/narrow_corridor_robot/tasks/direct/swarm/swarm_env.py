from __future__ import annotations

from collections.abc import Sequence

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectMARLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sensors import RayCaster
from isaaclab.utils.warp import raycast_mesh

from . import mission
from .swarm_core import HOT, ROBOTS, SwarmCore
from .swarm_env_cfg import NUM_UAV, NUM_UGV, SwarmEnvCfg

__all__ = ["SwarmEnv", "ROBOTS", "HOT"]


class SwarmEnv(DirectMARLEnv, SwarmCore):
    cfg: SwarmEnvCfg
    _get_observations = SwarmCore._get_observations
    _get_rewards = SwarmCore._get_rewards
    _get_dones = SwarmCore._get_dones

    def __init__(self, cfg: SwarmEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._init_mission()
        dev = self.device
        self._uav_body = self.uavs[0].find_bodies("body")[0]
        self._uav_mass = self.uavs[0].root_physx_view.get_masses()[0].sum().item()
        self._uav_inertia = self.uavs[0].data.default_inertia[0].sum(0)[[0, 4, 8]].to(dev)
        self._gravity = torch.tensor(self.sim.cfg.gravity, device=dev).norm().item()
        self._wheels = [ugv.find_joints(["joint_wheel_left", "joint_wheel_right"])[0] for ugv in self.ugvs]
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

    def _origins(self) -> torch.Tensor:
        return self._terrain.env_origins

    def _uav_pos(self) -> torch.Tensor:
        return torch.stack([u.data.root_pos_w for u in self.uavs], dim=1)

    def _uav_vel(self) -> torch.Tensor:
        return torch.stack([u.data.root_lin_vel_w for u in self.uavs], dim=1)

    def _ugv_pos(self) -> torch.Tensor:
        return torch.stack([u.data.root_pos_w for u in self.ugvs], dim=1)

    def _ugv_vel(self) -> torch.Tensor:
        return torch.stack([u.data.root_lin_vel_w for u in self.ugvs], dim=1)

    def _ugv_yaw(self) -> torch.Tensor:
        return torch.stack([u.data.heading_w for u in self.ugvs], dim=1)

    def _ugv_up(self) -> torch.Tensor:
        return torch.stack([u.data.projected_gravity_b[:, 2] for u in self.ugvs], dim=1)

    def _thermal_hits(self, i: int) -> torch.Tensor:
        return self.thermals[i].data.ray_hits_w

    def _terrain_heights(self, env_ids: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        mesh = RayCaster.meshes.get(self.cfg.terrain.prim_path)
        if mesh is None:
            return torch.zeros(xy.shape[:-1], device=self.device)
        o = self._origins()[env_ids]
        shape = xy.shape[:-1]
        flat = xy.reshape(len(env_ids), -1, 2) + o[:, None, :2]
        starts = torch.cat([flat, (o[:, 2:3] + 50.0).unsqueeze(1).expand(-1, flat.shape[1], -1)], dim=-1)
        dirs = torch.zeros_like(starts)
        dirs[..., 2] = -1.0
        hits = raycast_mesh(starts, dirs, max_dist=100.0, mesh=mesh)[0]
        z = torch.nan_to_num(hits[..., 2] - o[:, 2:3], posinf=0.0, neginf=0.0)
        return z.view(shape)

    def _lidar_data(self, i: int, high: bool) -> tuple[torch.Tensor, torch.Tensor]:
        lidar = (self.lidars_hi if high else self.lidars)[i]
        return lidar.data.ray_hits_w, lidar.data.pos_w

    def _pre_physics_step(self, actions: dict[str, torch.Tensor]) -> None:
        self._set_commands(actions)

    def _apply_action(self) -> None:
        c = self.cfg
        v_des = self._uav_velocity_targets()
        for i, uav in enumerate(self.uavs):
            d = uav.data
            force = self._uav_mass * c.vel_gain * (v_des[:, i] - d.root_lin_vel_w)
            force[:, 2] += self._uav_mass * self._gravity
            q = d.root_quat_w
            tilt = -2.0 * torch.sign(q[:, :1]) * q[:, 1:]
            torque = self._uav_inertia * (c.att_kp * tilt - c.att_kd * d.root_ang_vel_w)
            uav.instantaneous_wrench_composer.set_forces_and_torques(
                forces=force.unsqueeze(1), torques=torque.unsqueeze(1), body_ids=self._uav_body, is_global=True
            )
        left, right = self._wheel_targets()
        for i, ugv in enumerate(self.ugvs):
            ugv.set_joint_velocity_target(torch.stack([left[:, i], right[:, i]], dim=1), joint_ids=self._wheels[i])

    def _after_mission_step(self) -> None:
        if self._fire_markers is not None:
            self._show_fire()

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.uavs[0]._ALL_INDICES
        env_ids = torch.as_tensor(env_ids, device=self.device)
        self._log_episodes(env_ids)
        super()._reset_idx(env_ids)
        k, origins = len(env_ids), self._origins()[env_ids]
        zeros_vel = torch.zeros(k, 6, device=self.device)
        uav_xyz, ugv_xy, ugv_yaw = self._spawn_layout(k)

        for i, uav in enumerate(self.uavs):
            pose = torch.zeros(k, 7, device=self.device)
            pose[:, :3] = origins + uav_xyz[:, i]
            pose[:, 3] = 1.0
            uav.write_root_pose_to_sim(pose, env_ids)
            uav.write_root_velocity_to_sim(zeros_vel, env_ids)
            uav.write_joint_state_to_sim(uav.data.default_joint_pos[env_ids], uav.data.default_joint_vel[env_ids],
                                         None, env_ids)

        for i, ugv in enumerate(self.ugvs):
            pose = torch.zeros(k, 7, device=self.device)
            pose[:, :2] = origins[:, :2] + ugv_xy[:, i]
            pose[:, 2] = origins[:, 2] + 0.05
            pose[:, 3:] = mission.yaw_quat(ugv_yaw[:, i])
            ugv.write_root_pose_to_sim(pose, env_ids)
            ugv.write_root_velocity_to_sim(zeros_vel, env_ids)
            ugv.write_joint_state_to_sim(ugv.data.default_joint_pos[env_ids], ugv.data.default_joint_vel[env_ids],
                                         None, env_ids)

        self._reset_mission(env_ids, ugv_xy, uav_xyz[..., :2])

    def _show_fire(self) -> None:
        heat = self.fire.intensity[0].flatten()
        n = heat.numel()
        pos = torch.zeros(n, 3, device=self.device)
        pos[:, :2] = self.fire.centers.reshape(-1, 2) + self._origins()[0, :2]
        pos[:, 2] = self._origins()[0, 2] + 0.05
        size = torch.where(heat > HOT, heat.clamp(0.3, 1.0), torch.full_like(heat, 1e-3))
        scales = torch.stack([size, size, size * 3.0], dim=1)
        self._fire_markers.visualize(translations=pos, scales=scales)
