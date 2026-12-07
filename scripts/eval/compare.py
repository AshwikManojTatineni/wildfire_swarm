import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "render")]

parser = argparse.ArgumentParser(description="Compare the learned policy with classical multi-robot navigation.")
parser.add_argument("--backend", choices=["isaac", "kinematic"], default="isaac")
parser.add_argument("--methods", nargs="*", default=None, help="Subset of methods (default: policy + all classical).")
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--steps", type=int, default=900, help="Steps per method (10 per simulated second).")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--out", type=str, default=None)
parser.add_argument("--task", type=str, default="Isaac-NCR-Swarm-Direct-v0")
parser.add_argument("--algorithm", type=str, default="MAPPO", choices=["IPPO", "MAPPO"])
CURVES = ("coverage", "zones", "zones_reached", "all_reached", "burning", "burned", "fire_out", "collisions")
FINALS = (*CURVES, "time_all_reached", "reach_latency", "time_fire_out")

if __name__ == "__main__":
    args_cli, rest = parser.parse_known_args()
    if args_cli.backend == "isaac":
        from isaaclab.app import AppLauncher

        launcher_parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(launcher_parser)
        launch_args, hydra_args = launcher_parser.parse_known_args(rest)
        sys.argv = [sys.argv[0]] + hydra_args
        simulation_app = AppLauncher(launch_args).app
        args_cli.device = launch_args.device

import numpy as np
import torch


class Recorder:
    def __init__(self, num_envs, device):
        self.done = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.frozen = None
        self.curves = {k: [] for k in CURVES}

    def update(self, metrics, finished=None, final=None):
        if self.frozen is None:
            self.frozen = {k: v.clone() for k, v in metrics.items()}
        if finished is not None and final is not None:
            new = finished & ~self.done
            for k in self.frozen:
                self.frozen[k] = torch.where(new, final[k], self.frozen[k])
            self.done |= new
        for k in self.frozen:
            self.frozen[k] = torch.where(self.done, self.frozen[k], metrics[k])
        for k in CURVES:
            self.curves[k].append(self.frozen[k].float().cpu().numpy())

    def result(self):
        out = {f"curve/{k}": np.stack(v) for k, v in self.curves.items()}
        out.update({f"final/{k}": self.frozen[k].float().cpu().numpy() for k in FINALS})
        return out


class KinematicBackend:
    def __init__(self, args):
        import kinematic_sim as ks

        self.ks, self.args = ks, args
        self.sim = ks.KinematicSwarm(ks.forest_trees(args.num_envs, args.seed))
        self.classical, self.dt = ks.classical, self.sim.dt
        self.label = "kinematic 2D sim (local check)"

    def methods(self):
        return list(self.classical.METHODS)

    def run(self, method, steps):
        self.sim.reset(self.args.seed)
        planner = self.classical.Planner(method, self.sim.trees, self.sim.tile, seed=self.args.seed)
        rec = Recorder(self.sim.E, "cpu")
        for _ in range(steps):
            ugv, uav = planner.act(self.sim.team())
            self.sim.step(ugv, uav)
            rec.update(self.sim.metrics())
        return rec.result()


class IsaacBackend:
    def __init__(self, args):
        import gymnasium as gym
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry
        from skrl.utils.runner.torch import Runner

        import narrow_corridor_robot.tasks  # noqa: F401
        from narrow_corridor_robot.tasks.direct.swarm import classical
        from narrow_corridor_robot.tasks.direct.swarm.swarm_env_cfg import NUM_UAV, NUM_UGV, TILE

        self.args, self.classical, self.tile = args, classical, TILE
        self.nu, self.ng = NUM_UAV, NUM_UGV
        algorithm = args.algorithm.lower()
        env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
        agent_cfg = load_cfg_from_registry(args.task, f"skrl_{algorithm}_cfg_entry_point")
        env_cfg.scene.num_envs = args.num_envs
        env_cfg.sim.device = args.device or env_cfg.sim.device
        env_cfg.seed = args.seed
        self.env = SkrlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), ml_framework="torch")
        self.base = self.env.unwrapped
        self.dt = self.base.step_dt
        self.checkpoint = None
        try:
            root = os.path.abspath(os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"]))
            self.checkpoint = os.path.abspath(args.checkpoint) if args.checkpoint else get_checkpoint_path(
                root, run_dir=f".*_{algorithm}_torch", other_dirs=["checkpoints"])
        except Exception as exc:
            print(f"[COMPARE] no checkpoint, the learned policy is skipped: {exc}")
        self.runner = None
        if self.checkpoint:
            agent_cfg["trainer"]["close_environment_at_exit"] = False
            agent_cfg["agent"]["experiment"]["write_interval"] = 0
            agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
            self.runner = Runner(self.env, agent_cfg)
            self.runner.agent.load(self.checkpoint)
            self.runner.agent.set_running_mode("eval")
            print(f"[COMPARE] learned policy from {self.checkpoint}")
        self.trees = self._trees()
        self.label = f"Isaac Lab, {args.num_envs} forests"

    def methods(self):
        return (["policy"] if self.runner else []) + list(self.classical.METHODS)

    def _trees(self):
        import omni.usd
        from pxr import Usd, UsdGeom
        from scene import split_scene

        stage = omni.usd.get_context().get_stage()
        root = self.base.cfg.terrain.prim_path
        prim = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.IsA(UsdGeom.Mesh))
        mesh = UsdGeom.Mesh(prim)
        verts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
        centre = verts[faces].mean(axis=1)
        origins = self.base._origins().cpu().numpy()
        cache, rows = {}, []
        for o in origins:
            key = tuple(np.round(o[:2], 2))
            if key not in cache:
                keep = (np.abs(centre[:, :2] - o[:2]) < self.tile / 2).all(axis=1)
                used, local = np.unique(faces[keep], return_inverse=True)
                _, trees, rocks = split_scene(verts[used] - o, local.reshape(-1, 3))
                cache[key] = ([(t[1][0], t[1][1], t[4]) for t in trees]
                              + [(r[1][0], r[1][1], r[3]) for r in rocks])
            rows.append(cache[key])
        print(f"[COMPARE] obstacle maps for {len(cache)} distinct forest tiles")
        out = np.zeros((len(rows), max(len(r) for r in rows), 3), np.float32)
        out[..., :2] = 1e3
        for i, r in enumerate(rows):
            out[i, :len(r)] = r
        return torch.from_numpy(out).to(self.base.device)

    def team(self):
        b = self.base
        ugv, uav = b._ugv_local(), b._uav_local()
        yaw = torch.stack([u.data.heading_w for u in b.ugvs], 1)
        vel = torch.stack([u.data.root_lin_vel_w[:, :2] for u in b.ugvs], 1)
        return self.classical.Team(ugv[..., :2], yaw, vel, uav[..., :2], b.map_heat, b.priority, b.cover,
                                   b.fire.centers, self.trees, self.tile)

    def run(self, method, steps):
        torch.manual_seed(self.args.seed)
        self.base.fire.seed(self.args.seed)
        self.env._reset_once = True
        obs, _ = self.env.reset()
        planner = None
        if method != "policy":
            planner = self.classical.Planner(method, self.trees, self.tile, seed=self.args.seed)
        rec = Recorder(self.base.num_envs, self.base.device)
        for _ in range(steps):
            with torch.inference_mode():
                if planner is None:
                    out = self.runner.agent.act(obs, timestep=0, timesteps=0)
                    actions = {a: out[-1][a].get("mean_actions", out[0][a]) for a in self.env.possible_agents}
                else:
                    ugv, uav = planner.act(self.team())
                    actions = {f"uav_{i}": uav[:, i] for i in range(self.nu)}
                    actions.update({f"ugv_{i}": ugv[:, i] for i in range(self.ng)})
                obs, _, terminated, truncated, _ = self.env.step(actions)
            first = self.env.possible_agents[0]
            finished = (terminated[first] | truncated[first]).view(-1).bool()
            final = self.base.final_metrics if finished.any() else None
            rec.update(self.base.metrics(), finished, final)
        return rec.result()


def labels(classical):
    return {"policy": "Learned MAPPO policy", **classical.METHODS}


def main():
    args = args_cli
    backend = KinematicBackend(args) if args.backend == "kinematic" else IsaacBackend(args)
    methods = args.methods or backend.methods()
    out = Path(args.out or f"logs/compare/{time.strftime('%Y-%m-%d_%H-%M-%S')}_{args.backend}")
    out.mkdir(parents=True, exist_ok=True)
    results, timing = {}, {}
    for method in methods:
        start = time.time()
        res = backend.run(method, args.steps)
        timing[method] = time.time() - start
        results.update({f"{method}/{k}": v for k, v in res.items()})
        f = res
        print(f"[COMPARE] {method:13s} {timing[method]:6.1f} s | spots reached "
              f"{f['final/zones_reached'].mean():.2f}/{f['final/zones'].mean():.2f}, all reached in "
              f"{100 * f['final/all_reached'].mean():.0f}% of forests, burned {f['final/burned'].mean():.0f} cells, "
              f"coverage {100 * f['final/coverage'].mean():.0f}%", flush=True)
    np.savez_compressed(out / "results.npz", **results)
    meta = {"methods": methods, "labels": labels(backend.classical), "dt": backend.dt, "steps": args.steps,
            "num_envs": args.num_envs, "seed": args.seed, "backend": backend.label, "wall_s": timing,
            "checkpoint": getattr(backend, "checkpoint", None)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[COMPARE] results -> {out}")
    import plots

    plots.make(out)


if __name__ == "__main__":
    main()
    if args_cli.backend == "isaac":
        simulation_app.close()
