from __future__ import annotations

import numpy as np
import trimesh

SPECIES = ("birch", "spruce", "pine")
TRUNK_RATIO = {"birch": 0.020, "spruce": 0.035, "pine": 0.028}


def _lerp(lo_hi, t: float) -> float:
    lo, hi = lo_hi
    return lo + (hi - lo) * float(np.clip(t, 0.0, 1.0))


def _fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)


def gradient_noise(px: np.ndarray, py: np.ndarray, cells: int) -> np.ndarray:
    angle = np.random.uniform(0.0, 2.0 * np.pi, (cells + 2, cells + 2))
    gx, gy = np.cos(angle), np.sin(angle)
    x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
    dx, dy = px - x0, py - y0

    def corner(ox, oy):
        return gx[x0 + ox, y0 + oy] * (dx - ox) + gy[x0 + ox, y0 + oy] * (dy - oy)

    u, v = _fade(dx), _fade(dy)
    bottom = corner(0, 0) + u * (corner(1, 0) - corner(0, 0))
    top = corner(0, 1) + u * (corner(1, 1) - corner(0, 1))
    return bottom + v * (top - bottom)


def fbm_heightfield(n: int, octaves: int, persistence: float, lacunarity: float) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    px, py = np.meshgrid(s, s, indexing="ij")
    total = np.zeros((n, n))
    amplitude, frequency = 1.0, 1.0
    for _ in range(max(1, octaves)):
        cells = max(1, int(round(frequency)))
        total += amplitude * gradient_noise(px * cells, py * cells, cells)
        amplitude *= persistence
        frequency *= lacunarity
    span = total.max() - total.min()
    return (total - total.min()) / span - 0.5 if span > 1e-9 else np.zeros_like(total)


def ground_mesh(height: np.ndarray, spacing: float) -> trimesh.Trimesh:
    n = height.shape[0]
    xs = np.arange(n) * spacing
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    verts = np.stack([gx.ravel(), gy.ravel(), height.ravel()], axis=1)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    b, c, d = a + n, a + 1, a + n + 1
    faces = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def height_at(height: np.ndarray, spacing: float, x: float, y: float) -> float:
    n = height.shape[0]
    fx, fy = np.clip(x / spacing, 0, n - 1.001), np.clip(y / spacing, 0, n - 1.001)
    i, j = int(fx), int(fy)
    u, v = fx - i, fy - j
    return float((1 - u) * (1 - v) * height[i, j] + u * (1 - v) * height[i + 1, j]
                 + (1 - u) * v * height[i, j + 1] + u * v * height[i + 1, j + 1])


def trunk_count(difficulty: float, cfg) -> int:
    return int(round(_lerp(cfg.tree_density_range, difficulty) * cfg.size[0] * cfg.size[1] / 100.0))


def rock_count(difficulty: float, cfg) -> int:
    return int(round(_lerp(cfg.rock_density_range, difficulty) * cfg.size[0] * cfg.size[1] / 100.0))


def _free_spot(cfg, margin: float, placed: list, gap: float, radius: float = 0.0):
    sx, sy = cfg.size
    for _ in range(50):
        x, y = np.random.uniform(margin, sx - margin), np.random.uniform(margin, sy - margin)
        cx, cy = clearing_center(cfg)
        if np.hypot(x - cx, y - cy) < cfg.clearing_radius + margin:
            continue
        if all(np.hypot(x - px, y - py) >= gap + pr + radius for px, py, pr in placed):
            return x, y
    return None


def clearing_center(cfg) -> tuple[float, float]:
    ox, oy = getattr(cfg, "clearing_offset", (0.0, 0.0))
    return cfg.size[0] / 2 + ox, cfg.size[1] / 2 + oy


def rock_mesh(radius: float) -> trimesh.Trimesh:
    rock = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    v = rock.vertices * np.random.uniform(0.75, 1.15, (len(rock.vertices), 1))
    v *= radius * np.array([1.0, np.random.uniform(0.7, 1.0), np.random.uniform(0.45, 0.7)])
    return trimesh.Trimesh(vertices=v, faces=rock.faces, process=False)


def forest_tile(difficulty: float, cfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    sx, sy = cfg.size
    n = int(round(sx / cfg.grid_spacing)) + 1
    height = fbm_heightfield(n, cfg.octaves, cfg.persistence, cfg.lacunarity) * _lerp(cfg.roughness_range, difficulty)
    xs = np.arange(n) * cfg.grid_spacing
    cx, cy = clearing_center(cfg)
    d = np.hypot(*np.meshgrid(xs - cx, xs - cy, indexing="ij"))
    blend = np.clip((d - cfg.clearing_radius) / cfg.clearing_blend, 0.0, 1.0)
    height *= blend * blend * (3 - 2 * blend)
    meshes = [ground_mesh(height, cfg.grid_spacing)]

    placed = []
    lo_h, hi_h = cfg.tree_height_range
    p = np.array([cfg.species_mix[s] for s in SPECIES], dtype=float)
    for _ in range(trunk_count(difficulty, cfg)):
        species = SPECIES[np.random.choice(len(SPECIES), p=p / p.sum())]
        h = np.random.uniform(lo_h, hi_h)
        r = TRUNK_RATIO[species] * h
        spot = _free_spot(cfg, r + 0.5, placed, cfg.tree_gap, r)
        if spot is None:
            continue
        x, y = spot
        placed.append((x, y, r))
        trunk = trimesh.creation.cylinder(radius=r, height=h + 0.2, sections=12)
        trunk.apply_translation((x, y, height_at(height, cfg.grid_spacing, x, y) - 0.2 + (h + 0.2) / 2))
        meshes.append(trunk)

    lo_r, hi_r = cfg.rock_radius_range
    for _ in range(rock_count(difficulty, cfg)):
        radius = np.random.uniform(lo_r, hi_r)
        spot = _free_spot(cfg, radius + 0.3, placed, cfg.tree_gap, radius)
        if spot is None:
            continue
        x, y = spot
        placed.append((x, y, radius))
        rock = rock_mesh(radius)
        rock.apply_transform(trimesh.transformations.rotation_matrix(np.random.uniform(0, 2 * np.pi), (0, 0, 1)))
        rock.apply_translation((x, y, height_at(height, cfg.grid_spacing, x, y) - 0.15 * radius))
        meshes.append(rock)
    return meshes, np.array([sx / 2, sy / 2, 0.0])
