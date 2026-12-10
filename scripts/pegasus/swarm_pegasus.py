import argparse
import importlib
import json
import os
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWARM = ROOT / "source/narrow_corridor_robot/narrow_corridor_robot/tasks/direct/swarm"

parser = argparse.ArgumentParser(description="Run the wildfire swarm mission on Isaac Sim 6.2 with Pegasus Iris UAVs.")
parser.add_argument("--method", default="dijkstra", help="Classical planner name, 'policy' or 'random'.")
parser.add_argument("--checkpoint", default=None, help="skrl MAPPO checkpoint for --method policy.")
parser.add_argument("--steps", type=int, default=600, help="Mission steps (10 per simulated second).")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="logs/pegasus", help="Results directory.")
parser.add_argument("--asset_root", default=os.environ.get("NCR_ASSET_ROOT", ""), help="Folder holding Robots/.")
parser.add_argument("--frame_every", type=int, default=1, help="Mission steps between replay frames.")
parser.add_argument("--gui", action="store_true", help="Open the Isaac Sim window.")
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": not args.gui})

import numpy as np
import torch
import warp as wp
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.experimental.prims import Articulation, XformPrim
from pegasus.simulator.logic.backends.backend import Backend, BackendConfig
from pegasus.simulator.logic.interface.pegasus_interface import PegasusInterface
from pegasus.simulator.logic.vehicles.multirotor import Multirotor, MultirotorConfig
from pegasus.simulator.params import ROBOTS


def swarm_modules():
    name = "ncr_swarm"
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(SWARM)]
        sys.modules[name] = pkg
    return {m: importlib.import_module(f"{name}.{m}") for m in ("swarm_core", "swarm_params", "classical", "forest")}


M = swarm_modules()
core, P, classical = M["swarm_core"], M["swarm_params"], M["classical"]
NUM_UAV, NUM_UGV, TILE = P.NUM_UAV, P.NUM_UGV, P.TILE
wp.init()


@wp.kernel
def _raycast(mesh: wp.uint64, starts: wp.array(dtype=wp.vec3), dirs: wp.array(dtype=wp.vec3), max_t: float,
             hits: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    q = wp.mesh_query_ray(mesh, starts[i], dirs[i], max_t)
    if q.result:
        hits[i] = starts[i] + q.t * dirs[i]
    else:
        hits[i] = wp.vec3(wp.inf, wp.inf, wp.inf)


class RayCaster:
    def __init__(self, verts: np.ndarray, faces: np.ndarray, device: str):
        self.device = device
        self.mesh = wp.Mesh(points=wp.array(verts, dtype=wp.vec3, device=device),
                            indices=wp.array(faces.flatten().astype(np.int32), dtype=wp.int32, device=device))

    def cast(self, starts: torch.Tensor, dirs: torch.Tensor, max_t: float) -> torch.Tensor:
        shape = starts.shape
        s = wp.from_torch(starts.reshape(-1, 3).contiguous().float(), dtype=wp.vec3)
        d = wp.from_torch(dirs.expand_as(starts).reshape(-1, 3).contiguous().float(), dtype=wp.vec3)
        out = wp.empty(s.shape[0], dtype=wp.vec3, device=self.device)
        wp.launch(_raycast, dim=s.shape[0], inputs=[self.mesh.id, s, d, float(max_t), out], device=self.device)
        return wp.to_torch(out).view(shape)


class VelocityBackend(Backend):
    def __init__(self, cfg, mass=1.5, kr=3.5, kw=0.5, max_tilt=0.6):
        super().__init__(BackendConfig())
        self.cfg, self.m, self.g = cfg, mass, 9.81
        self.kr, self.kw, self.max_tilt = kr, kw, max_tilt
        self.v_xy = np.zeros(2)
        self.alt = 10.0
        self.state = None
        self.input_ref = [0.0, 0.0, 0.0, 0.0]

    def update_state(self, state):
        self.state = state

    def update_sensor(self, sensor_type, data):
        pass

    def update_graphical_sensor(self, sensor_type, data):
        pass

    def input_reference(self):
        return self.input_ref

    def start(self):
        pass

    def stop(self):
        pass

    def reset(self):
        self.v_xy[:] = 0.0

    def update(self, dt):
        s = self.state
        if s is None or self.vehicle is None:
            return
        v_des = np.array([self.v_xy[0], self.v_xy[1], 1.0 * (self.alt - s.position[2])])
        f = self.m * self.cfg.vel_gain * (v_des - s.linear_velocity) + np.array([0.0, 0.0, self.m * self.g])
        f[2] = max(f[2], 0.2 * self.m * self.g)
        horiz = np.linalg.norm(f[:2])
        limit = f[2] * np.tan(self.max_tilt)
        if horiz > limit:
            f[:2] *= limit / horiz
        R = Rotation.from_quat(s.attitude).as_matrix()
        thrust = float(f @ R[:, 2])
        z_des = f / np.linalg.norm(f)
        y_des = np.cross(z_des, np.array([1.0, 0.0, 0.0]))
        y_des /= np.linalg.norm(y_des)
        R_des = np.c_[np.cross(y_des, z_des), y_des, z_des]
        E = R_des.T @ R - R.T @ R_des
        e_r = 0.5 * np.array([E[2, 1], E[0, 2], E[1, 0]])
        tau = -self.kr * e_r - self.kw * np.asarray(s.angular_velocity)
        self.input_ref = self.vehicle.force_and_torques_to_velocities(thrust, tau)


def forest_world(seed: int):
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    meshes, _ = M["forest"].forest_tile(rng.uniform(0.0, 1.0), P.forest_cfg())
    verts, faces, offset = [], [], 0
    for m in meshes:
        verts.append(np.asarray(m.vertices, np.float32) - np.array([TILE / 2, TILE / 2, 0.0], np.float32))
        faces.append(np.asarray(m.faces, np.int64) + offset)
        offset += len(m.vertices)
    return np.concatenate(verts), np.concatenate(faces)


def add_ground(stage, verts, faces):
    mesh = UsdGeom.Mesh.Define(stage, "/World/ground/terrain")
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.flatten().astype(np.int32)))
    mesh.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.35, 0.2)])
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
    material = UsdShade.Material.Define(stage, "/World/ground/physics_material")
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(1.0)
    api.CreateDynamicFrictionAttr(1.0)
    PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    UsdLux.DomeLight.Define(stage, Sdf.Path("/World/Light")).CreateIntensityAttr(2000.0)


def yaw_quat_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)


class PegasusSwarm(core.SwarmCore):
    def __init__(self, seed: int, asset_root: str):
        self.cfg = types.SimpleNamespace(**P.params_dict(), seed=seed)
        self.num_envs, self.device = 1, "cuda:0" if torch.cuda.is_available() else "cpu"
        self.physics_dt = self.cfg.physics_dt
        self.step_dt = self.physics_dt * self.cfg.decimation
        self.max_episode_length = int(round(self.cfg.episode_length_s / self.step_dt))
        self.episode_length_buf = torch.zeros(1, dtype=torch.long, device=self.device)
        self.extras = {}
        torch.manual_seed(seed)
        self._init_mission()
        self.verts, self.faces = forest_world(seed)
        self.caster = RayCaster(self.verts, self.faces, self.device)
        starts, dirs = core.thermal_pattern(self.cfg, self.device)
        self.thermal_starts, self.thermal_dirs = starts, dirs
        self.lidar_dirs = core.lidar_pattern(P.LIDAR_SCAN, self.device)

        self.pg = PegasusInterface()
        self.pg.set_world_settings(physics_dt=self.physics_dt, rendering_dt=4 * self.physics_dt)
        self.pg.initialize_world()
        self.world = self.pg.world
        stage = stage_utils.get_current_stage(backend="usd")
        add_ground(stage, self.verts, self.faces)

        uav_xyz, ugv_xy, ugv_yaw = self._spawn_layout(1)
        ground = self._ground_z(ugv_xy[0])
        self.backends, self.uavs = [], []
        for i in range(NUM_UAV):
            backend = VelocityBackend(self.cfg)
            backend.alt = float(uav_xyz[0, i, 2])
            config = MultirotorConfig()
            config.backends = [backend]
            config.sensors = []
            config.graphical_sensors = []
            pos = uav_xyz[0, i].tolist()
            self.uavs.append(Multirotor(f"/World/uav_{i}", ROBOTS["Iris"], i, pos, [0.0, 0.0, 0.0, 1.0], config=config))
            self.backends.append(backend)

        jetbot = f"{asset_root.rstrip('/')}/Robots/NVIDIA/Jetbot/jetbot.usd"
        paths = [f"/World/ugv_{i}" for i in range(NUM_UGV)]
        for p in paths:
            stage_utils.add_reference_to_stage(usd_path=jetbot, path=p)
        ugv_pos = torch.cat([ugv_xy[0], ground.unsqueeze(-1) + 0.05], dim=-1)
        XformPrim(paths, positions=ugv_pos.cpu().numpy(), orientations=yaw_quat_wxyz(ugv_yaw[0]).cpu().numpy(),
                  reset_xform_op_properties=True)
        self.ugvs = Articulation(paths)
        self.world.reset()
        self.wheels = self.ugvs.get_dof_indices(["left_wheel_joint", "right_wheel_joint"])
        self._read_ugvs()
        self._ugv_vel_w = torch.zeros(1, NUM_UGV, 3, device=self.device)
        self._reset_mission(torch.zeros(1, dtype=torch.long, device=self.device), ugv_xy)

    def _ground_z(self, xy: torch.Tensor) -> torch.Tensor:
        starts = torch.cat([xy, torch.full_like(xy[:, :1], 50.0)], dim=-1)
        hits = self.caster.cast(starts, torch.tensor([0.0, 0.0, -1.0], device=self.device), 100.0)
        return torch.nan_to_num(hits[:, 2], posinf=0.0)

    def _read_ugvs(self):
        pos, quat = self.ugvs.get_world_poses()
        self._ugv_p = torch.as_tensor(pos.numpy(), device=self.device).view(1, NUM_UGV, 3)
        self._ugv_q = torch.as_tensor(quat.numpy(), device=self.device).view(1, NUM_UGV, 4)

    def _origins(self):
        return torch.zeros(1, 3, device=self.device)

    def _uav_pos(self):
        return torch.tensor(np.stack([u.state.position for u in self.uavs]), dtype=torch.float32,
                            device=self.device).unsqueeze(0)

    def _uav_vel(self):
        return torch.tensor(np.stack([u.state.linear_velocity for u in self.uavs]), dtype=torch.float32,
                            device=self.device).unsqueeze(0)

    def _uav_quat(self):
        q = np.stack([u.state.attitude for u in self.uavs])[:, [3, 0, 1, 2]]
        return torch.tensor(q, dtype=torch.float32, device=self.device).unsqueeze(0)

    def _ugv_pos(self):
        return self._ugv_p

    def _ugv_vel(self):
        return self._ugv_vel_w

    def _ugv_yaw(self):
        return core.yaw_of(self._ugv_q)

    def _ugv_up(self):
        return core.up_of(self._ugv_q)

    def _thermal_hits(self, i):
        starts = self._uav_pos()[:, i, None, :] + self.thermal_starts
        return self.caster.cast(starts, self.thermal_dirs, self.cfg.thermal_range)

    def _lidar_data(self, i, high):
        z = self.cfg.lidar_heights[int(high)]
        rot = Rotation.from_quat(self._ugv_q[0, i, [1, 2, 3, 0]].cpu().numpy())
        pos = self._ugv_p[:, i] + torch.tensor(rot.apply([0.0, 0.0, z]), dtype=torch.float32, device=self.device)
        starts = pos[:, None, :].expand(-1, len(self.lidar_dirs), -1)
        return self.caster.cast(starts, self.lidar_dirs, self.cfg.lidar_range), pos

    def step(self, actions):
        self._set_commands(actions)
        for i, b in enumerate(self.backends):
            b.v_xy = self.uav_cmd[0, i].cpu().numpy().astype(float)
            b.alt = float(self._uav_alt[i])
        left, right = self._wheel_targets()
        targets = torch.stack([left[0], right[0]], dim=-1).cpu().numpy()
        self.ugvs.set_dof_velocity_targets(targets, dof_indices=self.wheels)
        p0 = self._ugv_p.clone()
        for _ in range(self.cfg.decimation // 4):
            self.world.step(render=True)
        self._read_ugvs()
        self._ugv_vel_w = (self._ugv_p - p0) / self.step_dt
        self.episode_length_buf += 1
        terminated, time_out = self._get_dones()
        rewards = self._get_rewards()
        return self._get_observations(), rewards, terminated, time_out


def policy_runner(checkpoint: str, device: str):
    import gymnasium as gym
    import yaml
    from skrl.utils.runner.torch import Runner

    cfg = yaml.safe_load((SWARM / "agents/skrl_mappo_cfg.yaml").read_text())
    cfg["trainer"]["close_environment_at_exit"] = False
    cfg["agent"]["experiment"]["write_interval"] = 0
    cfg["agent"]["experiment"]["checkpoint_interval"] = 0
    agents = [*P.UAV_NAMES, *P.UGV_NAMES]
    obs = {a: gym.spaces.Box(-np.inf, np.inf, ((P.UAV_OBS if a.startswith("uav") else P.UGV_OBS),)) for a in agents}
    state = gym.spaces.Box(-np.inf, np.inf, (NUM_UAV * P.UAV_OBS + NUM_UGV * P.UGV_OBS,))
    env = types.SimpleNamespace(
        num_envs=1, num_agents=len(agents), max_num_agents=len(agents), device=torch.device(device),
        possible_agents=agents, agents=agents, observation_spaces=obs, state_spaces={a: state for a in agents},
        action_spaces={a: gym.spaces.Box(-1.0, 1.0, (2,)) for a in agents},
        observation_space=lambda a: obs[a], action_space=lambda a: gym.spaces.Box(-1.0, 1.0, (2,)),
        state_space=lambda a: state, close=lambda: None,
    )
    runner = Runner(env, cfg)
    runner.agent.load(checkpoint)
    runner.agent.set_running_mode("eval")
    return runner


def frame(base, extra) -> dict:
    f = base.map_frame(0, extra.get("planner"))
    f["uav_quat"] = base._uav_quat()[0].cpu().numpy()
    f["ugv_quat"] = base._ugv_q[0].cpu().numpy()
    f["fire"] = base.fire.intensity[0].cpu().numpy().astype(np.float16)
    return f


def main():
    os.makedirs(args.out, exist_ok=True)
    base = PegasusSwarm(args.seed, args.asset_root)
    agents = [*P.UAV_NAMES, *P.UGV_NAMES]
    planner = runner = None
    if args.method == "policy":
        if not args.checkpoint:
            raise SystemExit("--method policy needs --checkpoint")
        runner = policy_runner(args.checkpoint, base.device)
    elif args.method != "random":
        planner = classical.Planner(args.method, TILE, base.device, seed=args.seed)
    obs = base._get_observations()
    frames, every = [], max(1, args.frame_every)
    t0 = time.time()
    for step in range(args.steps):
        if not app.is_running():
            break
        with torch.no_grad():
            if planner is not None:
                ugv, uav = planner.act(base.team_state())
                actions = {**{f"uav_{i}": uav[:, i] for i in range(NUM_UAV)},
                           **{f"ugv_{i}": ugv[:, i] for i in range(NUM_UGV)}}
            elif runner is not None:
                out = runner.agent.act(obs, timestep=0, timesteps=0)
                actions = {a: out[-1][a].get("mean_actions", out[0][a]) for a in agents}
            else:
                actions = {a: 2 * torch.rand(1, 2, device=base.device) - 1 for a in agents}
        obs, _, terminated, time_out = base.step(actions)
        if step % every == 0:
            frames.append(frame(base, {"planner": planner}))
        if bool(terminated[agents[0]][0]) or bool(time_out[agents[0]][0]):
            break
    wall = time.time() - t0
    metrics = {k: float(torch.as_tensor(v).flatten()[0]) for k, v in base.metrics().items()}
    metrics.update(method=args.method, steps=step + 1, wall_s=wall, sim_s=float(base._now()[0]),
                   realtime=float(base._now()[0]) / max(wall, 1e-6), seed=args.seed, backend="isaacsim6.2+pegasus")
    with open(os.path.join(args.out, f"pegasus_{args.method}.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    data = {k: np.stack([f[k] for f in frames]) for k in frames[0] if k != "t"}
    np.savez_compressed(os.path.join(args.out, f"pegasus_{args.method}.npz"), **data,
                        t=np.array([f["t"] for f in frames]), dt=every * base.step_dt, verts=base.verts,
                        faces=base.faces, fire_centers=base.fire.centers.cpu().numpy(),
                        wind=base.wind[0].cpu().numpy(), suppress_radius=base.cfg.suppress_radius)
    print(json.dumps(metrics, indent=2))
    base.world.stop()


if __name__ == "__main__":
    try:
        main()
    finally:
        app.close()
