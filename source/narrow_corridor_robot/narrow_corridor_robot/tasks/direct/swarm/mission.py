"""Sensor post-processing and the shared map, in plain torch (no simulator needed, unit-tested)."""
from __future__ import annotations

import torch


def lidar_ranges(hits_w: torch.Tensor, pos_w: torch.Tensor, max_dist: float) -> torch.Tensor:
    """Ranges (E, R) from ray hits (E, R, 3) and sensor positions (E, 3); misses (inf) -> max_dist."""
    d = (hits_w - pos_w.unsqueeze(1)).norm(dim=-1)
    return torch.nan_to_num(d, nan=max_dist, posinf=max_dist).clamp(max=max_dist)


def thermal_readings(fire, hits_w: torch.Tensor, origins: torch.Tensor, ground_z_max: float = 0.5):
    """Fire intensity seen by downward thermal rays.

    hits_w (E, R, 3) world hits, origins (E, 3) env origins. A ray that hits a trunk (above ``ground_z_max``)
    or misses sees nothing. Returns readings (E, R), flat cell index (E, R) and valid mask (E, R).
    """
    local = hits_w - origins.unsqueeze(1)
    ground = torch.isfinite(local).all(-1) & (local[..., 2] < ground_z_max)
    xy = torch.where(ground.unsqueeze(-1), local[..., :2], torch.full_like(local[..., :2], 1e6))
    idx, inside = fire.cell_index(xy)
    valid = ground & inside
    readings = torch.where(valid, fire.sample(xy), torch.zeros_like(xy[..., 0]))
    return readings, idx[..., 0] * fire.n + idx[..., 1], valid


def update_map(map_heat: torch.Tensor, readings: torch.Tensor, flat: torch.Tensor, valid: torch.Tensor, thr: float):
    """Write valid readings into the shared map (E, n, n) in place. Returns newly found hot cells per env."""
    flat_map = map_heat.view(map_heat.shape[0], -1)
    prev = flat_map.gather(1, flat)
    new_hot = (valid & (readings > thr) & (prev <= thr)).sum(dim=1)
    e = torch.arange(map_heat.shape[0], device=map_heat.device).unsqueeze(1).expand_as(flat)
    flat_map[e[valid], flat[valid]] = readings[valid]
    return new_hot


def nearest_hotspot_dist(map_heat: torch.Tensor, centers: torch.Tensor, xy: torch.Tensor, thr: float) -> torch.Tensor:
    """Distance (E, K) from each robot xy (E, K, 2) to the nearest known hot cell; inf if none known."""
    hot = map_heat.flatten(1) > thr                                           # (E, n*n)
    d = (xy.unsqueeze(2) - centers.view(1, 1, -1, 2)).norm(dim=-1)            # (E, K, n*n)
    d = torch.where(hot.unsqueeze(1), d, torch.full_like(d, float("inf")))
    return d.min(dim=-1).values


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    """(w, x, y, z) quaternion for a rotation about z."""
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], dim=-1)
