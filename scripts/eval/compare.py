import argparse
import glob
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "render")]

parser = argparse.ArgumentParser(description="Compare the learned policy with classical multi-robot navigation.")
parser.add_argument("--backend", choices=["isaac", "kinematic"], default="isaac")
parser.add_argument("--methods", nargs="*", default=None, help="Subset of methods (default: policy + all classical).")
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--steps", type=int, default=900, help="Steps per method (10 per simulated second).")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--results", type=str, default=None, help="Results folder (default: logs/results/<date>).")
parser.add_argument("--no_videos", action="store_true", help="Skip the per-method map videos.")
parser.add_argument("--no_post", action="store_true", help="Only run the methods; graphs and videos come later.")
parser.add_argument("--post_only", action="store_true", help="Graphs and videos from a finished run, no simulator.")
parser.add_argument("--budget_min", type=float, default=95.0, help="Start no method that would end past this.")
parser.add_argument("--redo", action="store_true", help="Run methods again even if this folder already has them.")
parser.add_argument("--no_goals", action="store_true", help="Kinematic backend: AMRs ignore drone goals.")
parser.add_argument("--task", type=str, default="Isaac-NCR-Swarm-Direct-v0")
parser.add_argument("--algorithm", type=str, default="MAPPO", choices=["IPPO", "MAPPO"])
CURVES = ("coverage", "zones", "zones_reached", "all_reached", "burning", "burned", "fire_out", "collisions")
FINALS = (*CURVES, "time_all_reached", "reach_latency", "time_fire_out")

if __name__ == "__main__":
    args_cli, rest = parser.parse_known_args()
    if args_cli.backend == "isaac" and not args_cli.post_only:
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
        row = torch.stack([self.frozen[k].float() for k in CURVES]).cpu().numpy()
        for k, v in zip(CURVES, row):
            self.curves[k].append(v)

    def result(self):
        out = {f"curve/{k}": np.stack(v) for k, v in self.curves.items()}
        out.update({f"final/{k}": self.frozen[k].float().cpu().numpy() for k in FINALS})
        return out


def tag(frame, metrics, k=0):
    frame.update({key: np.float32(metrics[key][k].item()) for key in ("zones", "zones_reached", "burned")})
    return frame


class KinematicBackend:
    def __init__(self, args):
        import kinematic_sim as ks

        self.ks, self.args = ks, args
        trees, self.mesh = ks.forest(args.num_envs, args.seed)
        self.sim = ks.KinematicSwarm(trees)
        self.sim.use_goals = not args.no_goals
        self.classical, self.dt = ks.classical, self.sim.dt
        self.centers = self.sim.fire.centers.numpy()
        self.label = "kinematic 2D sim (local check)"

    def methods(self):
        return list(self.classical.METHODS)

    def run(self, method, steps):
        self.sim.reset(self.args.seed)
        planner = self.classical.Planner(method, self.sim.tile, "cpu", seed=self.args.seed)
        rec, frames = Recorder(self.sim.E, "cpu"), []
        for _ in range(steps):
            ugv, uav = planner.act(self.sim.team())
            self.sim.step(ugv, uav)
            m = self.sim.metrics()
            rec.update(m)
            frames.append(tag(self.sim.frame(0, planner), m))
        return rec.result(), frames


class IsaacBackend:
    def __init__(self, args):
        import gymnasium as gym
        from isaaclab_rl.skrl import SkrlVecEnvWrapper
        from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry
        from skrl.utils.runner.torch import Runner

        import narrow_corridor_robot.tasks  # noqa: F401
        from narrow_corridor_robot.tasks.direct.swarm import classical, mission
        from narrow_corridor_robot.tasks.direct.swarm.swarm_env_cfg import NUM_UAV, NUM_UGV, TILE

        self.args, self.classical, self.mission, self.tile = args, classical, mission, TILE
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
        self.centers = self.base.fire.centers.cpu().numpy()
        self.checkpoint, self.runner = None, None
        try:
            root = os.path.abspath(os.path.join("logs", "skrl", agent_cfg["agent"]["experiment"]["directory"]))
            self.checkpoint = os.path.abspath(args.checkpoint) if args.checkpoint else get_checkpoint_path(
                root, run_dir=f".*_{algorithm}_torch", other_dirs=["checkpoints"])
            agent_cfg["trainer"]["close_environment_at_exit"] = False
            agent_cfg["agent"]["experiment"]["write_interval"] = 0
            agent_cfg["agent"]["experiment"]["checkpoint_interval"] = 0
            self.runner = Runner(self.env, agent_cfg)
            self.runner.agent.load(self.checkpoint)
            self.runner.agent.set_running_mode("eval")
            print(f"[COMPARE] learned policy from {self.checkpoint}")
        except Exception as exc:
            self.runner = None
            print(f"[COMPARE] the learned policy is skipped, no usable checkpoint ({self.checkpoint}): {exc!r}")
        self.mesh = self._forest_mesh(0)
        self.label = f"Isaac Lab, {args.num_envs} forests"

    def methods(self):
        return (["policy"] if self.runner else []) + list(self.classical.METHODS)

    def _forest_mesh(self, k):
        import omni.usd
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath(self.base.cfg.terrain.prim_path)
        prim = next(p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh))
        mesh = UsdGeom.Mesh(prim)
        verts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32) - self.base._origins()[k].cpu().numpy()
        faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64).reshape(-1, 3)
        keep = (np.abs(verts[faces].mean(axis=1)[:, :2]) < self.tile / 2).all(axis=1)
        used, faces = np.unique(faces[keep], return_inverse=True)
        return verts[used], faces.reshape(-1, 3)

    def team(self):
        b, mission = self.base, self.mission
        ugv, uav = b._ugv_local(), b._uav_local()
        yaw = torch.stack([u.data.heading_w for u in b.ugvs], 1)
        vel = torch.stack([u.data.root_lin_vel_w[:, :2] for u in b.ugvs], 1)
        amr, air = slice(self.nu, None), slice(0, self.nu)
        heat = b.maps.fused("heat", amr)
        now = b._now()
        priority = mission.spread_priority(heat, b.known_ever, b.ones, 0.1, b.exposed)
        goal, ok, _ = b.maps.own_goals(self.nu, now, b.cfg.goal_ttl)
        return self.classical.Team(b.loc.xy, yaw, vel, uav[..., :2], heat, priority, b.cover, b.fire.centers,
                                   b.maps.fused_occ(), self.tile, mission.smoke_sense(b.smoke, uav[..., :2],
                                                                                        self.tile), b.wind,
                                   goal, ok, b.maps.fused("heat", air), b.maps.age("heat", now, air))

    def frame(self, k=0, planner=None):
        b = self.base
        o = b._origins()[k]
        goal, ok, _ = b.maps.own_goals(self.nu, b._now(), b.cfg.goal_ttl)
        uav_goal = getattr(planner, "uav_goal", None)
        return {
            "ugv_est": b.loc.xy[k].cpu().numpy(),
            "ugv_goal": goal[k].cpu().numpy(),
            "ugv_goal_ok": ok[k].cpu().numpy(),
            "uav_goal": (np.full((self.nu, 2), np.nan, np.float32) if uav_goal is None
                         else uav_goal[k].cpu().numpy().astype(np.float32)),
            "t": np.float32(b._now()[k].item()),
            "uav_pos": torch.stack([u.data.root_pos_w[k] - o for u in b.uavs]).cpu().numpy(),
            "ugv_pos": torch.stack([u.data.root_pos_w[k] - o for u in b.ugvs]).cpu().numpy(),
            "fire": b.fire.intensity[k].cpu().numpy().astype(np.float16),
            "known": b.map_heat[k].cpu().numpy().astype(np.float16),
            "cover": b.cover[k].cpu().numpy(),
            "smoke": torch.log1p(b.smoke[k]).div(3.0).clamp(0, 1).cpu().numpy().astype(np.float16),
            "occ": b.maps.fused_occ()[k].cpu().numpy(),
            "links": b.maps.links[k].cpu().numpy(),
        }

    def run(self, method, steps):
        torch.manual_seed(self.args.seed)
        self.base.fire.seed(self.args.seed)
        self.env._reset_once = True
        obs, _ = self.env.reset()
        planner = None
        if method != "policy":
            planner = self.classical.Planner(method, self.tile, self.base.device, seed=self.args.seed)
        rec, frames = Recorder(self.base.num_envs, self.base.device), []
        first = self.env.possible_agents[0]
        for _ in range(steps):
            with torch.no_grad():
                if planner is None:
                    out = self.runner.agent.act(obs, timestep=0, timesteps=0)
                    actions = {a: out[-1][a].get("mean_actions", out[0][a]) for a in self.env.possible_agents}
                else:
                    ugv, uav = planner.act(self.team())
                    actions = {f"uav_{i}": uav[:, i] for i in range(self.nu)}
                    actions.update({f"ugv_{i}": ugv[:, i] for i in range(self.ng)})
                obs, _, terminated, truncated, _ = self.env.step(actions)
            finished = (terminated[first] | truncated[first]).view(-1).bool()
            final = self.base.final_metrics if finished.any() else None
            m = self.base.metrics()
            rec.update(m, finished, final)
            if not rec.done[0]:
                frames.append(tag(self.frame(0, planner), m))
        return rec.result(), frames


def labels(classical):
    return {"policy": "Learned MAPPO policy", **classical.METHODS}


def save_replay(path, frames, mesh, centers, dt):
    data = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    np.savez_compressed(path, **data, verts=mesh[0], faces=mesh[1], fire_centers=centers, dt=dt)


def collect_convergence(out, rows):
    import plots

    found = glob.glob(os.path.join("logs", "skrl", "**", "convergence.csv"), recursive=True)
    if not found:
        print("[COMPARE] no convergence.csv under logs/skrl, the convergence folder stays empty")
        return
    path = max(found, key=os.path.getmtime)
    run = Path(path).parent
    shutil.copy(path, out / "convergence.csv")
    for f in glob.glob(str(run / "events.out.tfevents*")):
        shutil.copy(f, out)
    ckpts = sorted(glob.glob(str(run / "checkpoints" / "*.pt")), key=os.path.getmtime)
    (out / "training_run.txt").write_text(f"run: {run}\ncheckpoints: {len(ckpts)}\n"
                                          f"last: {ckpts[-1] if ckpts else '-'}\n")
    plots.convergence(rows, out, path)


def merge(out, order):
    runs = out / "runs"
    found = {p.stem for p in runs.glob("*.json")}
    done = [m for m in order if m in found] + sorted(found - set(order))
    if not done:
        return []
    results, meta = {}, None
    for m in done:
        info = json.loads((runs / f"{m}.json").read_text())
        meta = meta or {**info, "methods": [], "wall_s": {}}
        meta["methods"].append(m)
        meta["wall_s"][m] = info["wall_s"]
        with np.load(runs / f"{m}.npz") as res:
            results.update({f"{m}/{k}": res[k] for k in res.files})
    np.savez_compressed(out / "results.npz", **results)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return done


def post(root, no_videos=False):
    out, videos = root / "comparison", root / "methods"
    if (out / "runs").is_dir():
        merge(out, json.loads((out / "meta.json").read_text())["methods"] if (out / "meta.json").exists() else [])
    meta = json.loads((out / "meta.json").read_text())
    import plots

    rows = plots.make(out)
    collect_convergence(root / "convergence", rows)
    if not no_videos:
        import method_videos

        method_videos.make(videos, meta["methods"], meta["labels"])
    print(f"[COMPARE] results -> {root}")


def main():
    args = args_cli
    if args.post_only:
        return post(Path(args.results), args.no_videos)
    backend = KinematicBackend(args) if args.backend == "kinematic" else IsaacBackend(args)
    methods = args.methods or backend.methods()
    root = Path(args.results or f"logs/results/{time.strftime('%Y-%m-%d_%H-%M-%S')}_{args.backend}")
    out, videos, conv = root / "comparison", root / "methods", root / "convergence"
    for d in (out, videos / "replays", conv):
        d.mkdir(parents=True, exist_ok=True)
    runs = out / "runs"
    runs.mkdir(exist_ok=True)
    order = ["policy", *backend.classical.METHODS]
    begin, slowest = time.time(), 0.0
    for method in methods:
        if not args.redo and (runs / f"{method}.json").exists():
            print(f"[COMPARE] {method} already in {runs}, skipped", flush=True)
            continue
        left = args.budget_min * 60 - (time.time() - begin)
        if slowest and left < 1.2 * slowest:
            print(f"[COMPARE] {left / 60:.0f} min left, not enough for {method} (slowest so far "
                  f"{slowest / 60:.0f} min); the next evaluate job picks it up", flush=True)
            break
        start = time.time()
        try:
            res, frames = backend.run(method, args.steps)
        except Exception:
            print(f"[COMPARE] {method} FAILED:\n{traceback.format_exc()}", flush=True)
            continue
        wall = time.time() - start
        slowest = max(slowest, wall)
        np.savez_compressed(runs / f"{method}.npz", **res)
        info = {"labels": labels(backend.classical), "dt": backend.dt, "steps": args.steps,
                "num_envs": args.num_envs, "seed": args.seed, "backend": backend.label, "wall_s": wall,
                "checkpoint": getattr(backend, "checkpoint", None)}
        (runs / f"{method}.json").write_text(json.dumps(info, indent=2))
        merge(out, order)
        if frames:
            save_replay(videos / "replays" / f"{method}.npz", frames, backend.mesh, backend.centers, backend.dt)
        f = res
        print(f"[COMPARE] {method:13s} {wall:6.1f} s | spots reached "
              f"{f['final/zones_reached'].mean():.2f}/{f['final/zones'].mean():.2f}, all reached in "
              f"{100 * f['final/all_reached'].mean():.0f}% of forests, burned {f['final/burned'].mean():.0f} cells, "
              f"coverage {100 * f['final/coverage'].mean():.0f}%", flush=True)
    done = merge(out, order)
    if not done:
        raise SystemExit("[COMPARE] every method failed")
    missing = [m for m in methods if m not in done]
    print(f"[COMPARE] done: {', '.join(done)}" + (f"; still to run: {', '.join(missing)}" if missing else ""),
          flush=True)
    if args.no_post:
        print(f"[COMPARE] runs saved to {root}; graphs and videos come from the CPU job")
        return
    post(root, args.no_videos)


if __name__ == "__main__":
    main()
    if args_cli.backend == "isaac" and not args_cli.post_only:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
