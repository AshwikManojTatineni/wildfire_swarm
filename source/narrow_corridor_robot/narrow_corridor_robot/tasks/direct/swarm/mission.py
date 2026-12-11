from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def lidar_ranges(hits_w: torch.Tensor, pos_w: torch.Tensor, max_dist: float) -> torch.Tensor:
    d = (hits_w - pos_w.unsqueeze(1)).norm(dim=-1)
    return torch.nan_to_num(d, nan=max_dist, posinf=max_dist).clamp(max=max_dist)


def solid_hits(low: torch.Tensor, high: torch.Tensor, tol: float) -> torch.Tensor:
    return (high - low).abs() < tol


def thermal_readings(fire, hits_w: torch.Tensor, origins: torch.Tensor, ground_z_max: float = 0.5):
    local = hits_w - origins.unsqueeze(1)
    ground = torch.isfinite(local).all(-1) & (local[..., 2] < ground_z_max)
    xy = torch.where(ground.unsqueeze(-1), local[..., :2], torch.full_like(local[..., :2], 1e6))
    idx, inside = fire.cell_index(xy)
    valid = ground & inside
    readings = torch.where(valid, fire.sample(xy), torch.zeros_like(xy[..., 0]))
    return readings, idx[..., 0] * fire.n + idx[..., 1], valid


def pool_grid(values: torch.Tensor, out: int) -> torch.Tensor:
    side = int(round(values.shape[-1] ** 0.5))
    grid = values.reshape(-1, 1, side, side)
    pooled = torch.nn.functional.adaptive_max_pool2d(grid, out)
    return pooled.reshape(*values.shape[:-1], out * out)


def thermal_evidence(local: torch.Tensor, ground_z_max: float, seen: torch.Tensor):
    ok = torch.isfinite(local).all(-1) & seen
    xy = torch.nan_to_num(local[..., :2], posinf=1e6, neginf=-1e6)
    top = ok & (local[..., 2] >= ground_z_max)
    return xy, top, ok & ~top


def lidar_evidence(xy: torch.Tensor, ranges: torch.Tensor, angles: torch.Tensor, solid: torch.Tensor, far: float,
                   cell: float, every: int = 2):
    r, a, s = ranges[..., ::every], angles[..., ::every], solid[..., ::every]
    d = torch.stack([torch.cos(a), torch.sin(a)], dim=-1)
    hit = xy.unsqueeze(-2) + r.unsqueeze(-1) * d
    hit_ok = s & (r < far - 0.05)
    t = (torch.arange(int(math.ceil(far / cell)), device=xy.device, dtype=torch.float32) + 0.5) * cell
    free = xy[..., None, None, :] + t[:, None] * d.unsqueeze(-2)
    free_ok = t < (r.unsqueeze(-1) - cell)
    return hit, hit_ok, free.flatten(-3, -2), free_ok.flatten(-2)


def canopy_mask(trees: torch.Tensor, m: int, size: float, crown: float, closed: float, gen: torch.Generator,
                patch: float = 1.0) -> torch.Tensor:
    cell = size / m
    c = (torch.arange(m, device=trees.device, dtype=torch.float32) + 0.5) * cell - size / 2
    gx, gy = torch.meshgrid(c, c, indexing="ij")
    under = torch.zeros(trees.shape[0], m, m, dtype=torch.bool, device=trees.device)
    for chunk in trees.split(64, dim=1):
        d = torch.hypot(gx - chunk[..., 0, None, None], gy - chunk[..., 1, None, None])
        under |= ((d < crown) & (chunk[..., 2, None, None] > 0)).any(dim=1)
    k = max(1, int(round(patch / cell)))
    coarse = torch.rand(trees.shape[0], 1, -(-m // k), -(-m // k), generator=gen, device=trees.device)
    noise = F.interpolate(coarse, scale_factor=k, mode="nearest")[:, 0, :m, :m]
    return under & (noise < closed)


def grid_value(grid: torch.Tensor, xy: torch.Tensor, size: float) -> torch.Tensor:
    m = grid.shape[-1]
    idx = torch.floor((xy + size / 2) / (size / m)).long()
    inside = ((idx >= 0) & (idx < m)).all(-1)
    idx = idx.clamp(0, m - 1)
    lin = (idx[..., 0] * m + idx[..., 1]).flatten(1)
    out = grid.flatten(1).gather(1, lin).view(idx.shape[:-1])
    return out & inside if out.dtype == torch.bool else out * inside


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


def fire_reach(map_heat: torch.Tensor, centers: torch.Tensor, xy: torch.Tensor, thr: float,
               weight: torch.Tensor | None = None) -> torch.Tensor:
    hot = (map_heat.flatten(1) > thr).float()
    w = hot if weight is None else hot * weight.flatten(1)
    d = (xy.unsqueeze(2) - centers.view(1, 1, -1, 2)).norm(dim=-1).min(dim=1).values
    return (w * d).sum(dim=1) / w.sum(dim=1).clamp(min=1e-6)


def exposure(ever: torch.Tensor, fuel: torch.Tensor) -> torch.Tensor:
    open_fuel = ((~ever) & (fuel > 0)).float().unsqueeze(1)
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], device=fuel.device).view(1, 1, 3, 3)
    return torch.nn.functional.conv2d(open_fuel, kernel, padding=1).squeeze(1) / 4.0


def spread_priority(heat: torch.Tensor, ever: torch.Tensor, fuel: torch.Tensor, thr: float,
                    exposed: torch.Tensor | None = None) -> torch.Tensor:
    exposed = exposure(ever, fuel) if exposed is None else exposed
    while exposed.dim() < heat.dim():
        exposed = exposed.unsqueeze(1)
    return torch.where(heat > thr, heat * (0.25 + exposed), torch.zeros_like(heat))


def zone_priority(priority: torch.Tensor, centers: torch.Tensor, zone_xy: torch.Tensor, radius: float) -> torch.Tensor:
    d = (centers.view(1, 1, -1, 2) - zone_xy.unsqueeze(2)).norm(dim=-1)
    return ((d <= radius).float() * priority.flatten(1).unsqueeze(1)).sum(dim=-1)


def teammates(xy: torch.Tensor, scale: float) -> torch.Tensor:
    n = xy.shape[1]
    rel = (xy.unsqueeze(1) - xy.unsqueeze(2)) / scale
    keep = ~torch.eye(n, dtype=torch.bool, device=xy.device)
    return rel[:, keep].view(xy.shape[0], n, n - 1, 2).flatten(2)


def smoke_step(smoke: torch.Tensor, source: torch.Tensor, wind: torch.Tensor, dt: float, size: float,
               tau: float = 15.0, diffusion: float = 0.3) -> torch.Tensor:
    n = smoke.shape[-1]
    c = (torch.arange(n, device=smoke.device, dtype=torch.float32) + 0.5) / n * 2 - 1
    gx, gy = torch.meshgrid(c, c, indexing="ij")
    shift = wind * dt / size * 2
    grid = torch.stack([gy[None] - shift[:, 1, None, None], gx[None] - shift[:, 0, None, None]], dim=-1)
    moved = torch.nn.functional.grid_sample(smoke.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros",
                                            align_corners=False)
    blur = torch.nn.functional.avg_pool2d(moved, 3, 1, 1, count_include_pad=False)
    moved = ((1 - diffusion) * moved + diffusion * blur).squeeze(1)
    return moved * math.exp(-dt / tau) + source * dt


def sample_field(field: torch.Tensor, xy: torch.Tensor, size: float) -> torch.Tensor:
    grid = torch.stack([xy[..., 1], xy[..., 0]], dim=-1) / (size / 2)
    out = torch.nn.functional.grid_sample(field.unsqueeze(1), grid.unsqueeze(2), mode="bilinear",
                                          padding_mode="zeros", align_corners=False)
    return out[:, 0, :, 0]


def smoke_sense(smoke: torch.Tensor, xy: torch.Tensor, size: float, baseline: float = 1.0) -> torch.Tensor:
    d = torch.tensor([[0.0, 0.0], [baseline, 0.0], [-baseline, 0.0], [0.0, baseline], [0.0, -baseline]],
                     device=xy.device)
    pts = (xy[:, :, None] + d).flatten(1, 2)
    s = torch.log1p(sample_field(smoke, pts, size).clamp(min=0.0)).view(*xy.shape[:2], 5)
    grad = torch.stack([s[..., 1] - s[..., 2], s[..., 3] - s[..., 4]], dim=-1) / (2 * baseline)
    return torch.cat([s[..., :1], grad], dim=-1)


def disk_offsets(radius: float, cell: float, device) -> torch.Tensor:
    r = int(math.ceil(radius / cell))
    k = torch.arange(-r, r + 1, device=device)
    off = torch.stack(torch.meshgrid(k, k, indexing="ij"), dim=-1).view(-1, 2)
    return off[(off.float() * cell).norm(dim=-1) <= radius]


def cells_around(xy: torch.Tensor, offsets: torch.Tensor, n: int, cell: float, size: float):
    idx = torch.floor((xy + size / 2) / cell).long()
    cells = idx[..., None, :] + offsets
    valid = ((cells >= 0) & (cells < n)).all(-1)
    cells = cells.clamp(0, n - 1)
    return cells[..., 0] * n + cells[..., 1], valid


def lidar_2d(xy: torch.Tensor, yaw: torch.Tensor, trees: torch.Tensor, rays: int, max_dist: float) -> torch.Tensor:
    ang = yaw[..., None] + torch.linspace(-math.pi, math.pi, rays + 1, device=xy.device)[:-1]
    d = torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
    best = torch.full(ang.shape, max_dist, device=xy.device)
    for chunk in trees.split(128, dim=1):
        rel = chunk[:, None, None, :, :2] - xy[:, :, None, None]
        proj = (rel * d[..., None, :]).sum(-1)
        perp2 = (rel * rel).sum(-1) - proj**2
        r2 = chunk[:, None, None, :, 2] ** 2
        hit = (perp2 < r2) & (proj > 0) & (chunk[:, None, None, :, 2] > 0)
        t = proj - (r2 - perp2).clamp(min=0).sqrt()
        best = torch.minimum(best, torch.where(hit & (t > 0), t, torch.full_like(t, max_dist)).min(-1).values)
    return best


def spot_risk(heat: torch.Tensor, wind: torch.Tensor, size: float, spot_dist: float, thr: float = 0.1,
              reaches: tuple = (1.0, 2.0, 3.0)) -> torch.Tensor:
    E, n = heat.shape[0], heat.shape[-1]
    hot = (heat > thr).float().unsqueeze(1)
    speed = wind.norm(dim=-1, keepdim=True)
    wdir = wind / speed.clamp(min=1e-6)
    lin = torch.linspace(-1.0, 1.0, n, device=heat.device)
    gx, gy = torch.meshgrid(lin, lin, indexing="ij")
    base = torch.stack([gy, gx], dim=-1).unsqueeze(0).expand(E, -1, -1, -1)
    risk = torch.zeros_like(heat)
    for k in reaches:
        back = (k * spot_dist * (1.0 + speed)) * wdir * (2.0 / size)
        grid = base - torch.stack([back[:, 1], back[:, 0]], dim=-1).view(E, 1, 1, 2)
        src = F.grid_sample(hot, grid, mode="bilinear", padding_mode="zeros", align_corners=True).squeeze(1)
        risk = torch.maximum(risk, src / k)
    return torch.where(heat > thr, torch.zeros_like(risk), risk)


def map_layers(team: torch.Tensor, ground: torch.Tensor, occ_at: int = 3, free_at: int = -2) -> torch.Tensor:
    out = torch.zeros(team.shape, dtype=torch.int8, device=team.device)
    out = torch.where(team <= free_at, torch.where(ground <= -1, -1, -2).to(torch.int8), out)
    return torch.where(team >= occ_at, torch.where(ground >= occ_at, 1, 2).to(torch.int8), out)


class StuckWatch:
    def __init__(self, num_envs: int, robots: int, device, move: float = 0.3, hold: float = 3.0):
        self.move, self.hold = move, hold
        self.anchor = torch.zeros(num_envs, robots, 2, device=device)
        self.still = torch.zeros(num_envs, robots, device=device)
        self.calling = torch.zeros(num_envs, robots, dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor, xy: torch.Tensor) -> None:
        self.anchor[env_ids] = xy
        self.still[env_ids] = 0.0
        self.calling[env_ids] = False

    def update(self, xy: torch.Tensor, active: torch.Tensor, dt: float) -> torch.Tensor:
        moved = (xy - self.anchor).norm(dim=-1) > self.move
        self.anchor = torch.where((moved | ~active).unsqueeze(-1), xy, self.anchor)
        self.still = torch.where(moved | ~active, torch.zeros_like(self.still), self.still + dt)
        new = self.still >= self.hold
        self.still = torch.where(new, torch.zeros_like(self.still), self.still)
        self.calling = (self.calling | new) & ~moved & active
        return new


def ahead_disc(xy: torch.Tensor, yaw: torch.Tensor, dist: float, radius: float, cell: float) -> torch.Tensor:
    k = torch.arange(-radius, radius + 1e-6, cell, device=xy.device)
    off = torch.stack(torch.meshgrid(k, k, indexing="ij"), dim=-1).view(-1, 2)
    off = off[off.norm(dim=-1) <= radius + 1e-6]
    centre = xy + dist * torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
    return centre.unsqueeze(-2) + off


def overhead(uav_xy: torch.Tensor, ugv_xy: torch.Tensor, canopy: torch.Tensor | None, size: float,
             radius: float) -> torch.Tensor:
    close = ((ugv_xy[:, :, None] - uav_xy[:, None]).norm(dim=-1) < radius).any(-1)
    if canopy is None:
        return close
    return close & ~grid_value(canopy, ugv_xy, size)
