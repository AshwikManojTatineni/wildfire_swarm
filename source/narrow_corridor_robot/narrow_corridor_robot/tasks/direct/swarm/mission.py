from __future__ import annotations

import torch


def lidar_ranges(hits_w: torch.Tensor, pos_w: torch.Tensor, max_dist: float) -> torch.Tensor:
    d = (hits_w - pos_w.unsqueeze(1)).norm(dim=-1)
    return torch.nan_to_num(d, nan=max_dist, posinf=max_dist).clamp(max=max_dist)


def thermal_readings(fire, hits_w: torch.Tensor, origins: torch.Tensor, ground_z_max: float = 0.5):
    local = hits_w - origins.unsqueeze(1)
    ground = torch.isfinite(local).all(-1) & (local[..., 2] < ground_z_max)
    xy = torch.where(ground.unsqueeze(-1), local[..., :2], torch.full_like(local[..., :2], 1e6))
    idx, inside = fire.cell_index(xy)
    valid = ground & inside
    readings = torch.where(valid, fire.sample(xy), torch.zeros_like(xy[..., 0]))
    return readings, idx[..., 0] * fire.n + idx[..., 1], valid


def update_map(map_heat: torch.Tensor, readings: torch.Tensor, flat: torch.Tensor, valid: torch.Tensor, thr: float):
    flat_map = map_heat.view(map_heat.shape[0], -1)
    prev = flat_map.gather(1, flat)
    new_hot = (valid & (readings > thr) & (prev <= thr)).sum(dim=1)
    e = torch.arange(map_heat.shape[0], device=map_heat.device).unsqueeze(1).expand_as(flat)
    flat_map[e[valid], flat[valid]] = readings[valid]
    return new_hot


def nearest_hotspot_dist(map_heat: torch.Tensor, centers: torch.Tensor, xy: torch.Tensor, thr: float) -> torch.Tensor:
    hot = map_heat.flatten(1) > thr
    d = (xy.unsqueeze(2) - centers.view(1, 1, -1, 2)).norm(dim=-1)
    d = torch.where(hot.unsqueeze(1), d, torch.full_like(d, float("inf")))
    return d.min(dim=-1).values


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], dim=-1)


def update_coverage(cover: torch.Tensor, xy: torch.Tensor, tile: float) -> torch.Tensor:
    s = cover.shape[-1]
    idx = torch.floor((xy + tile / 2) / (tile / s)).long().clamp(0, s - 1)
    flat = cover.view(cover.shape[0], -1)
    before = flat.sum(dim=1)
    e = torch.arange(cover.shape[0], device=cover.device).unsqueeze(1).expand(-1, xy.shape[1])
    flat[e, idx[..., 0] * s + idx[..., 1]] = 1.0
    return flat.sum(dim=1) - before


def fire_reach(map_heat: torch.Tensor, centers: torch.Tensor, xy: torch.Tensor, thr: float) -> torch.Tensor:
    hot = map_heat.flatten(1) > thr
    d = (xy.unsqueeze(2) - centers.view(1, 1, -1, 2)).norm(dim=-1).min(dim=1).values
    return torch.where(hot, d, torch.zeros_like(d)).sum(dim=1) / hot.sum(dim=1).clamp(min=1)


def teammates(xy: torch.Tensor, scale: float) -> torch.Tensor:
    n = xy.shape[1]
    rel = (xy.unsqueeze(1) - xy.unsqueeze(2)) / scale
    keep = ~torch.eye(n, dtype=torch.bool, device=xy.device)
    return rel[:, keep].view(xy.shape[0], n, n - 1, 2).flatten(2)
