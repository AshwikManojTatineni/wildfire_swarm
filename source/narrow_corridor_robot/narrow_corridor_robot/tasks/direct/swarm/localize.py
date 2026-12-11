from __future__ import annotations

import torch


class Localizer:
    def __init__(self, num_envs: int, robots: int, device, gps_sigma: float = 1.5, gps_period: float = 1.0,
                 gps_gain: float = 0.15, odom_noise: float = 0.05, match_step: float = 0.25, match_gain: float = 0.5,
                 match_min: int = 4, seed: int = 0):
        self.xy = torch.zeros(num_envs, robots, 2, device=device)
        self.clock = torch.zeros(num_envs, device=device)
        self.gps_sigma, self.gps_period, self.gps_gain = gps_sigma, gps_period, gps_gain
        self.odom_noise, self.match_gain, self.match_min = odom_noise, match_gain, match_min
        k = torch.arange(-2, 3, device=device, dtype=torch.float32) * match_step
        self.offsets = torch.stack(torch.meshgrid(k, k, indexing="ij"), dim=-1).view(-1, 2)
        self.gen = torch.Generator(device=device).manual_seed(int(seed) + 101)

    def _noise(self, *shape: int) -> torch.Tensor:
        return torch.randn(shape, device=self.xy.device, generator=self.gen)

    def reset(self, env_ids: torch.Tensor, xy: torch.Tensor) -> None:
        self.xy[env_ids] = xy
        self.clock[env_ids] = 0.0

    def predict(self, vel: torch.Tensor, dt: float) -> None:
        scale = 1.0 + self.odom_noise * self._noise(*vel.shape[:2], 1)
        drift = 0.2 * self.odom_noise * vel.norm(dim=-1, keepdim=True) * self._noise(*vel.shape)
        self.xy = self.xy + (vel * scale + drift) * dt

    def gps(self, true_xy: torch.Tensor, dt: float) -> None:
        self.clock += dt
        fix = self.clock >= self.gps_period - 1e-6
        reading = true_xy + self.gps_sigma * self._noise(*true_xy.shape)
        blended = self.xy + self.gps_gain * (reading - self.xy)
        self.xy = torch.where(fix[:, None, None], blended, self.xy)
        self.clock = torch.where(fix, torch.zeros_like(self.clock), self.clock)

    def match(self, occ: torch.Tensor, rel: torch.Tensor, valid: torch.Tensor, cell: float,
              size: float) -> torch.Tensor:
        m = occ.shape[-1]
        cand = self.xy[:, :, None] + self.offsets
        pts = cand[:, :, :, None] + rel[:, :, None]
        idx = torch.floor((pts + size / 2) / cell).long()
        inside = ((idx >= 0) & (idx < m)).all(-1)
        idx = idx.clamp(0, m - 1)
        lin = (idx[..., 0] * m + idx[..., 1]).flatten(2)
        hit = occ.flatten(2).gather(2, lin).view(inside.shape) & inside & valid[:, :, None]
        score = hit.sum(-1)
        best, j = score.max(dim=-1)
        centre = score[..., self.offsets.shape[0] // 2]
        move = (best >= self.match_min) & (best > centre)
        shift = self.offsets[j] * self.match_gain
        self.xy = torch.where(move.unsqueeze(-1), self.xy + shift, self.xy)
        return move

    def fix(self, true_xy: torch.Tensor, seen: torch.Tensor, sigma: float, gain: float) -> None:
        reading = true_xy + sigma * self._noise(*true_xy.shape)
        self.xy = torch.where(seen.unsqueeze(-1), self.xy + gain * (reading - self.xy), self.xy)

    def error(self, true_xy: torch.Tensor) -> torch.Tensor:
        return (self.xy - true_xy).norm(dim=-1).mean(dim=1)
