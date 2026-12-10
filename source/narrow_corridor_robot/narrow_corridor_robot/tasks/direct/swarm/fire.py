from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class FireGrid:
    def __init__(
        self,
        num_envs: int,
        size_m: float,
        cell_m: float,
        device: str | torch.device,
        spread_prob: float = 0.15,
        tick_s: float = 1.0,
        growth_rate: float = 0.2,
        burn_rate: float = 0.01,
        cool_tau_s: float = 5.0,
        extinguish_below: float = 0.1,
        ignition_intensity: float = 0.3,
        model: str = "simple",
        p_h: float = 0.58,
        c1: float = 0.045,
        c2: float = 0.131,
        slope_a: float = 0.078,
        ca_period_s: float = 34.0,
        veg_levels: tuple = (-0.3, 0.0, 0.4),
        den_levels: tuple = (-0.4, 0.0, 0.3),
        spot_rate: float = 0.002,
        spot_dist: float = 1.5,
        spot_min_intensity: float = 0.6,
    ):
        self.n = int(round(size_m / cell_m))
        self.size_m, self.cell_m, self.device = float(size_m), float(cell_m), device
        self.spread_prob, self.tick_s = spread_prob, tick_s
        self.growth_rate, self.burn_rate = growth_rate, burn_rate
        self.cool_tau_s, self.extinguish_below = cool_tau_s, extinguish_below
        self.ignition_intensity = ignition_intensity
        self.model, self.p_h, self.c1, self.c2, self.slope_a = model, p_h, c1, c2, slope_a
        self.ca_period_s, self.veg_levels, self.den_levels = ca_period_s, veg_levels, den_levels
        self.spot_rate, self.spot_dist, self.spot_min_intensity = spot_rate, spot_dist, spot_min_intensity
        shape = (num_envs, self.n, self.n)
        self.elev = torch.zeros(shape, device=device)
        self.veg = torch.zeros(shape, device=device)
        self.den = torch.zeros(shape, device=device)
        self.wind = torch.zeros(num_envs, 2, device=device)
        self.spots = torch.zeros(shape, dtype=torch.bool, device=device)
        self.intensity = torch.zeros(shape, device=device)
        self.fuel = torch.ones(shape, device=device)
        self.heat = torch.zeros(shape, device=device)
        self.ever = torch.zeros(shape, dtype=torch.bool, device=device)
        self._tick_clock = 0.0
        self.gen: torch.Generator | None = None
        c = (torch.arange(self.n, device=device, dtype=torch.float32) + 0.5) * self.cell_m - self.size_m / 2
        self.centers = torch.stack(torch.meshgrid(c, c, indexing="ij"), dim=-1)

    def seed(self, seed: int) -> None:
        self.gen = torch.Generator(device=self.device).manual_seed(int(seed))

    def draw(self, *shape: int) -> torch.Tensor:
        return torch.rand(shape, device=self.device, generator=self.gen)

    def burning(self) -> torch.Tensor:
        return self.intensity > self.extinguish_below

    def total(self) -> torch.Tensor:
        return self.intensity.sum(dim=(1, 2))

    def cell_index(self, xy: torch.Tensor):
        idx = torch.floor((xy + self.size_m / 2) / self.cell_m).long()
        valid = (idx >= 0).all(-1) & (idx < self.n).all(-1)
        return idx.clamp(0, self.n - 1), valid

    def sample(self, xy: torch.Tensor) -> torch.Tensor:
        idx, valid = self.cell_index(xy)
        e = torch.arange(xy.shape[0], device=xy.device).unsqueeze(1).expand(-1, xy.shape[1])
        return torch.where(valid, self.intensity[e, idx[..., 0], idx[..., 1]], torch.zeros((), device=xy.device))

    def reset(self, env_ids: torch.Tensor, num_ignitions: int, clearing_radius: float, start=(0.0, 0.0),
              edge: float = 0.0):
        self.intensity[env_ids] = 0.0
        self.fuel[env_ids] = 1.0
        self.heat[env_ids] = 0.0
        self.ever[env_ids] = False
        self.spots[env_ids] = False
        if self.model == "ca":
            self.veg[env_ids] = self._patches(len(env_ids), self.veg_levels)
            self.den[env_ids] = self._patches(len(env_ids), self.den_levels)
        return self.ignite(env_ids, num_ignitions, clearing_radius, start, edge=edge)

    def ignite(self, env_ids: torch.Tensor, count: int, clearing_radius: float, start=(0.0, 0.0),
               score: torch.Tensor | None = None, edge: float = 0.0):
        if count <= 0 or len(env_ids) == 0:
            return torch.zeros(len(env_ids), max(count, 0), dtype=torch.long, device=self.device)
        origin = torch.tensor(start, device=self.device, dtype=torch.float32)
        far = (self.centers - origin).norm(dim=-1).flatten() >= clearing_radius
        far &= (self.centers.abs() <= self.size_m / 2 - edge).all(-1).flatten()
        fresh = (~self.ever[env_ids]).flatten(1) & (self.fuel[env_ids] > 0).flatten(1)
        score = torch.rand(len(env_ids), self.n * self.n, device=self.device) if score is None else score.clone()
        score[:, ~far] = -1.0
        score[~fresh] = -1.0
        pick = score.topk(count, dim=1).indices
        e = env_ids.view(-1, 1).expand_as(pick)
        ix, iy = pick // self.n, pick % self.n
        self.intensity[e, ix, iy] = self.ignition_intensity
        self.ever[e, ix, iy] = True
        return pick

    def take_spots(self) -> torch.Tensor:
        out, self.spots = self.spots, torch.zeros_like(self.spots)
        return out

    def _patches(self, k: int, levels: tuple) -> torch.Tensor:
        coarse = self.draw(k, 1, max(2, self.n // 5), max(2, self.n // 5))
        smooth = F.interpolate(coarse, size=(self.n, self.n), mode="bilinear", align_corners=True).squeeze(1)
        lv = torch.tensor(levels, device=self.device)
        return lv[(smooth * len(levels)).long().clamp(0, len(levels) - 1)]

    def set_terrain(self, env_ids: torch.Tensor, elev: torch.Tensor) -> None:
        self.elev[env_ids] = elev

    def spread_probability(self) -> torch.Tensor:
        E, n = self.intensity.shape[0], self.n
        lit = self.burning() & (self.fuel > 0)
        free = (~self.burning()) & (self.fuel > 0)
        speed = self.wind.norm(dim=-1).view(E, 1, 1)
        wdir = self.wind / speed.view(E, 1).clamp(min=1e-6)
        base = self.p_h * (1.0 + self.veg) * (1.0 + self.den)
        stay = torch.ones_like(self.intensity)
        pad_lit = F.pad(lit.float().unsqueeze(1), (1, 1, 1, 1)).squeeze(1)
        pad_z = F.pad(self.elev.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                src = pad_lit[:, 1 + dx:1 + dx + n, 1 + dy:1 + dy + n]
                src_z = pad_z[:, 1 + dx:1 + dx + n, 1 + dy:1 + dy + n]
                step = torch.tensor([-dx, -dy], device=self.device, dtype=torch.float32)
                dist = step.norm() * self.cell_m
                cos = (wdir @ (step / step.norm())).view(E, 1, 1)
                p_w = torch.exp(self.c1 * speed) * torch.exp(self.c2 * speed * (cos - 1.0))
                theta = torch.atan((self.elev - src_z) / dist)
                p_s = torch.exp(self.slope_a * torch.rad2deg(theta))
                p = (base * p_w * p_s).clamp(0.0, 1.0)
                if dx != 0 and dy != 0:
                    p = 1.0 - (1.0 - p) ** (1.0 / math.sqrt(2.0))
                stay = stay * torch.where(src > 0, 1.0 - p, torch.ones_like(p))
        p_ca = 1.0 - stay
        p_tick = 1.0 - (1.0 - p_ca.clamp(max=1.0 - 1e-6)) ** (self.tick_s / self.ca_period_s)
        return torch.where(free, p_tick, torch.zeros_like(p_tick))

    def _spot(self) -> None:
        E, n = self.intensity.shape[0], self.n
        src = (self.intensity > self.spot_min_intensity) & (self.fuel > 0)
        speed = self.wind.norm(dim=-1)
        rate = self.spot_rate * self.tick_s * (1.0 + speed).view(E, 1, 1)
        fly = src & (self.draw(E, n, n) < rate)
        if not fly.any():
            return
        e, ix, iy = fly.nonzero(as_tuple=True)
        ang = torch.atan2(self.wind[e, 1], self.wind[e, 0]) + 0.5 * (self.draw(len(e)) - 0.5)
        far = -torch.log(self.draw(len(e)).clamp(min=1e-6)) * self.spot_dist * (1.0 + speed[e]) + 2.0 * self.cell_m
        tx = (ix + torch.round(far * torch.cos(ang) / self.cell_m).long())
        ty = (iy + torch.round(far * torch.sin(ang) / self.cell_m).long())
        ok = (tx >= 0) & (tx < n) & (ty >= 0) & (ty < n)
        e, tx, ty = e[ok], tx[ok], ty[ok]
        land = (self.fuel[e, tx, ty] > 0) & ~self.ever[e, tx, ty]
        e, tx, ty = e[land], tx[land], ty[land]
        self.intensity[e, tx, ty] = self.ignition_intensity
        self.ever[e, tx, ty] = True
        self.spots[e, tx, ty] = True

    def _spread(self) -> None:
        if self.model == "ca":
            p = self.spread_probability()
            new = self.draw(*p.shape) < p
            self.intensity[new] = self.ignition_intensity
            self.ever |= new
            self._spot()
            return
        lit = self.burning().float().unsqueeze(1)
        kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], device=self.device)
        k = F.conv2d(lit, kernel.view(1, 1, 3, 3), padding=1).squeeze(1)
        p = 1.0 - (1.0 - self.spread_prob) ** k
        new = (~self.burning()) & (self.fuel > 0) & (k > 0) & (self.draw(*p.shape) < p)
        self.intensity[new] = self.ignition_intensity
        self.ever |= new

    def step(self, dt: float, wind: torch.Tensor | None = None) -> None:
        if wind is not None:
            self.wind = wind
        self._tick_clock += dt
        while self._tick_clock >= self.tick_s - 1e-9:
            self._tick_clock -= self.tick_s
            self._spread()
        burning = self.burning()
        has_fuel = self.fuel > 0
        grow = burning & has_fuel
        self.intensity = torch.where(grow, self.intensity + self.growth_rate * dt * (1.0 - self.intensity), self.intensity)
        self.fuel = torch.where(grow, (self.fuel - self.burn_rate * self.intensity * dt).clamp(min=0.0), self.fuel)
        dying = burning & (self.fuel <= 0)
        self.intensity = torch.where(dying, (self.intensity - self.growth_rate * dt).clamp(min=0.0), self.intensity)
        self.intensity = torch.where(self.intensity < self.extinguish_below, torch.zeros_like(self.intensity), self.intensity)
        alpha = 1.0 - math.exp(-dt / self.cool_tau_s)
        target = torch.maximum(self.intensity, torch.zeros_like(self.intensity))
        self.heat = torch.where(target > self.heat, target, self.heat + (target - self.heat) * alpha)

    def suppress(self, xy: torch.Tensor, active: torch.Tensor, radius: float, amount: float) -> torch.Tensor:
        d = (self.centers.view(1, 1, self.n, self.n, 2) - xy.view(xy.shape[0], xy.shape[1], 1, 1, 2)).norm(dim=-1)
        hit = ((d <= radius + 1e-6) & active.view(*active.shape, 1, 1)).any(dim=1)
        before = self.intensity
        after = torch.where(hit, (before - amount).clamp(min=0.0), before)
        after = torch.where(hit & (after < self.extinguish_below), torch.zeros_like(after), after)
        self.intensity = after
        return (before - after).sum(dim=(1, 2))
