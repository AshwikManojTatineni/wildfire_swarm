# Adapted from Isaac Lab v2.3.2 scripts/reinforcement_learning/skrl/play.py (BSD-3-Clause,
# Copyright (c) 2022-2026, The Isaac Lab Project Developers).

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Play the swarm task and record a rendered video.")
parser.add_argument("--num_envs", type=int, default=16, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Isaac-NCR-Swarm-Direct-v0", help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint (default: latest run).")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment.")
parser.add_argument("--algorithm", type=str, default="MAPPO", choices=["IPPO", "MAPPO"], help="Trained algorithm.")
parser.add_argument("--random", action="store_true", default=False, help="Random actions, no checkpoint (smoke test).")
parser.add_argument("--steps", type=int, default=600, help="Environment steps to run (10 per simulated second).")
parser.add_argument("--video", action="store_true", default=False, help="Record a rendered video (needs an RT-core GPU).")
parser.add_argument("--video_length", type=int, default=600, help="Length of the recorded video (in steps).")
parser.add_argument("--record", type=str, default=None, help="Save one forest (robots, fire, terrain) to this .npz for replay.")
parser.add_argument("--replay_env", type=int, default=0, help="Which environment (forest) --record saves.")
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.video:
    args_cli.enable_cameras = True
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import os
import time

import gymnasium as gym
import numpy as np
import torch
from skrl.utils.runner.torch import Runner

from isaaclab_rl.skrl import SkrlVecEnvWrapper

import isaaclab_tasks
import narrow_corridor_robot.tasks
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

algorithm = args_cli.algorithm.lower()


@hydra_task_config(args_cli.task, f"skrl_{algorithm}_cfg_entry_point")
def main(env_cfg, experiment_cfg: dict):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    experiment_cfg["seed"] = args_cli.seed if args_cli.seed is not None else experiment_cfg["seed"]
    env_cfg.seed = experiment_cfg["seed"]

    log_root_path = os.path.abspath(os.path.join("logs", "skrl", experiment_cfg["agent"]["experiment"]["directory"]))
    if args_cli.random:
        resume_path = None
        log_dir = os.path.join(log_root_path, time.strftime("%Y-%m-%d_%H-%M-%S") + "_random")
    else:
        resume_path = os.path.abspath(args_cli.checkpoint) if args_cli.checkpoint else get_checkpoint_path(
            log_root_path, run_dir=f".*_{algorithm}_torch", other_dirs=["checkpoints"]
        )
        log_dir = os.path.dirname(os.path.dirname(resume_path))
    env_cfg.log_dir = log_dir
    env_cfg.show_fire = args_cli.video

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    frames = record(env.unwrapped, args_cli.replay_env) if args_cli.record else None
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print(f"[INFO] Recording video to: {video_kwargs['video_folder']}")
        env = gym.wrappers.RecordVideo(env, **video_kwargs)
    env = SkrlVecEnvWrapper(env, ml_framework="torch")
    agents = env.possible_agents

    runner = None
    if resume_path:
        experiment_cfg["trainer"]["close_environment_at_exit"] = False
        experiment_cfg["agent"]["experiment"]["write_interval"] = 0
        experiment_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
        runner = Runner(env, experiment_cfg)
        print(f"[INFO] Loading model checkpoint from: {resume_path}")
        runner.agent.load(resume_path)
        runner.agent.set_running_mode("eval")

    obs, _ = env.reset()
    for _ in range(args_cli.steps):
        if not simulation_app.is_running():
            break
        with torch.inference_mode():
            if runner is None:
                actions = {a: 2 * torch.rand(env.num_envs, env.action_spaces[a].shape[0], device=env.device) - 1
                           for a in agents}
            else:
                outputs = runner.agent.act(obs, timestep=0, timesteps=0)
                actions = {a: outputs[-1][a].get("mean_actions", outputs[0][a]) for a in agents}
            obs, _, _, _, _ = env.step(actions)

    if frames is not None:
        save_replay(env.unwrapped, frames, args_cli.record)
    env.close()


def record(base, k: int, every: int = 8) -> list:
    frames, apply, count = [], base._apply_action, [0]

    def apply_and_record():
        apply()
        if count[0] % every == 0:
            o = base._origins()[k]
            frames.append({
                "uav_pos": torch.stack([u.data.root_pos_w[k] - o for u in base.uavs]),
                "uav_quat": torch.stack([u.data.root_quat_w[k] for u in base.uavs]),
                "uav_joint": torch.stack([u.data.joint_pos[k] for u in base.uavs]),
                "ugv_pos": torch.stack([u.data.root_pos_w[k] - o for u in base.ugvs]),
                "ugv_quat": torch.stack([u.data.root_quat_w[k] for u in base.ugvs]),
                "ugv_joint": torch.stack([u.data.joint_pos[k] for u in base.ugvs]),
                "fire": base.fire.intensity[k].half(),
            })
            frames[-1] = {name: v.cpu() for name, v in frames[-1].items()}
        count[0] += 1

    base._apply_action = apply_and_record
    base.replay_dt = every * base.physics_dt
    base.replay_env = k
    return frames


def forest_mesh(base) -> tuple[np.ndarray, np.ndarray]:
    import omni.usd
    from pxr import Usd, UsdGeom

    k = base.replay_env
    stage = omni.usd.get_context().get_stage()
    prim = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(base.cfg.terrain.prim_path)) if p.IsA(UsdGeom.Mesh))
    mesh = UsdGeom.Mesh(prim)
    verts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
    verts = verts - base._origins()[k].cpu().numpy()
    centre = verts[faces].mean(axis=1)
    keep = (np.abs(centre[:, :2]) < base.fire.size_m / 2).all(axis=1)
    used, faces = np.unique(faces[keep], return_inverse=True)
    return verts[used], faces.reshape(-1, 3)


def save_replay(base, frames: list, path: str) -> None:
    verts, faces = forest_mesh(base)
    data = {k: torch.stack([f[k] for f in frames]).numpy() for k in frames[0]}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(
        path, **data, dt=base.replay_dt, verts=verts, faces=faces, fire_centers=base.fire.centers.cpu().numpy(),
        uav_joint_names=np.array(base.uavs[0].joint_names), ugv_joint_names=np.array(base.ugvs[0].joint_names),
    )
    print(f"[INFO] Replay with {len(frames)} frames saved to: {path}")


if __name__ == "__main__":
    main()
    simulation_app.close()
