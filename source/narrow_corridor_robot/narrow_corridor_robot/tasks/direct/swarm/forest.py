from __future__ import annotations

import numpy as np
import trimesh


def trunk_count(difficulty: float, cfg) -> int:
    lo, hi = cfg.tree_density_range
    density = lo + (hi - lo) * float(np.clip(difficulty, 0.0, 1.0))
    return int(round(density * cfg.size[0] * cfg.size[1]))


def forest_tile(difficulty: float, cfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    sx, sy = cfg.size
    cx, cy = sx / 2.0, sy / 2.0

    ground = trimesh.creation.box(extents=(sx, sy, 0.2))
    ground.apply_translation((cx, cy, -0.1))
    meshes = [ground]

    r_lo, r_hi = cfg.trunk_radius_range
    h = cfg.trunk_height
    n = trunk_count(difficulty, cfg)
    placed = 0
    for _ in range(50 * max(n, 1)):
        if placed == n:
            break
        r = np.random.uniform(r_lo, r_hi)
        x = np.random.uniform(r, sx - r)
        y = np.random.uniform(r, sy - r)
        if np.hypot(x - cx, y - cy) < cfg.clearing_radius + r:
            continue
        trunk = trimesh.creation.cylinder(radius=r, height=h, sections=8)
        trunk.apply_translation((x, y, h / 2.0))
        meshes.append(trunk)
        placed += 1
    return meshes, np.array([cx, cy, 0.0])
