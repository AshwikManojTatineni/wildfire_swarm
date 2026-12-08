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
    ):
        self.n = int(round(size_m / cell_m))
        self.size_m, self.cell_m, self.device = float(size_m), float(cell_m), device
        self.spread_prob, self.tick_s = spread_prob, tick_s
        self.growth_rate, self.burn_rate = growth_rate, burn_rate
        self.cool_tau_s, self.extinguish_below = cool_tau_s, extinguish_below
        self.ignition_intensity = ignition_intensity
        shape = (num_envs, self.n, self.n)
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

    def _spread(self) -> None:
        lit = self.burning().float().unsqueeze(1)
        kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], device=self.device)
        k = F.conv2d(lit, kernel.view(1, 1, 3, 3), padding=1).squeeze(1)
        p = 1.0 - (1.0 - self.spread_prob) ** k
        new = (~self.burning()) & (self.fuel > 0) & (k > 0) & (self.draw(*p.shape) < p)
        self.intensity[new] = self.ignition_intensity
        self.ever |= new

    def step(self, dt: float) -> None:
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
