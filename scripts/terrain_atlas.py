import argparse
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource

ROOT = Path(__file__).resolve().parents[1]
SWARM = ROOT / "source/narrow_corridor_robot/narrow_corridor_robot/tasks/direct/swarm"
COLORS = {"birch": "#b7d98b", "spruce": "#1f5a2a", "pine": "#5f7f2a"}


def load_forest():
    spec = importlib.util.spec_from_file_location("ncr_forest", SWARM / "forest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def terrain_cfg():
    tree = ast.parse((SWARM / "swarm_env_cfg.py").read_text(encoding="utf-8"))
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("TILE", "START_XY")}
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ForestTerrainCfg")
    values = {}
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if isinstance(node.value, ast.Name) and node.value.id in consts:
                values[node.target.id] = consts[node.value.id]
                continue
            try:
                values[node.target.id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    values["size"] = (float(consts["TILE"]), float(consts["TILE"]))
    return SimpleNamespace(**values)


def generate(forest, cfg, seed, rows, cols):
    np.random.seed(seed)
    rng = np.random.default_rng(np.random.get_state()[1][0])
    for index in range(rows * cols):
        rng.choice(1, p=[1.0])
        difficulty = rng.uniform(0.0, 1.0)
        meshes, _ = forest.forest_tile(difficulty, cfg)
        yield index, difficulty, meshes


def describe(forest, meshes):
    trees, rocks = [], []
    for m in meshes[1:]:
        (x0, y0, z0), (x1, y1, z1) = m.bounds
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2
        if z1 - z0 > 2.0:
            h = z1 - z0 - 0.2
            species = min(forest.TRUNK_RATIO, key=lambda k: abs(r / h - forest.TRUNK_RATIO[k]))
            trees.append((cx, cy, h, species))
        else:
            rocks.append((cx, cy, r))
    return trees, rocks


def draw(ax, forest, cfg, index, difficulty, meshes):
    ground = meshes[0]
    n = int(round(np.sqrt(len(ground.vertices))))
    height = ground.vertices[:, 2].reshape(n, n).T
    sx, sy = cfg.size
    shade = LightSource(azdeg=315, altdeg=40).shade(height, cmap=plt.cm.gist_earth, vert_exag=4.0, blend_mode="soft",
                                                    vmin=-2.0, vmax=3.0)
    ax.imshow(shade, origin="lower", extent=(0, sx, 0, sy))
    ax.contour(np.linspace(0, sx, n), np.linspace(0, sy, n), height, levels=np.arange(-2.0, 2.01, 0.5),
               colors="k", linewidths=0.3, alpha=0.5)
    trees, rocks = describe(forest, meshes)
    for x, y, h, species in trees:
        ax.add_patch(plt.Circle((x, y), 0.25 * h, color=COLORS[species], ec="k", lw=0.3, alpha=0.9))
    for x, y, r in rocks:
        ax.add_patch(plt.Circle((x, y), max(r, 0.3), color="#8a8a8a", ec="k", lw=0.3))
    ox, oy = getattr(cfg, "clearing_offset", (0.0, 0.0))
    ax.add_patch(plt.Circle((sx / 2 + ox, sy / 2 + oy), cfg.clearing_radius, fill=False, ls="--", lw=0.6, color="w"))
    relief = height.max() - height.min()
    ax.set_title(f"tile {index}  d={difficulty:.2f}\n{relief:.1f} m hills, {len(trees)} trees, {len(rocks)} rocks",
                 fontsize=7)
    ax.set_xlim(0, sx)
    ax.set_ylim(0, sy)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    parser = argparse.ArgumentParser(description="Draw every forest tile that training builds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--out", type=str, default="logs/terrain_atlas.png")
    args = parser.parse_args()

    forest, cfg = load_forest(), terrain_cfg()
    fig, axes = plt.subplots(args.rows, args.cols, figsize=(2.3 * args.cols, 2.5 * args.rows))
    for index, difficulty, meshes in generate(forest, cfg, args.seed, args.rows, args.cols):
        row, col = np.unravel_index(index, (args.rows, args.cols))
        draw(axes[row, col], forest, cfg, index, difficulty, meshes)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=s) for s, c in COLORS.items()]
    handles.append(plt.Line2D([], [], marker="o", ls="", color="#8a8a8a", label="rock"))
    fig.legend(handles=handles, loc="upper right", ncol=4, fontsize=9)
    fig.suptitle(f"Training forest tiles, seed {args.seed}: row = terrain level, column = env group "
                 f"(each column holds 1/{args.cols} of the envs, spread over its rows)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print(f"[ATLAS] {args.rows * args.cols} tiles -> {args.out}")


if __name__ == "__main__":
    main()
