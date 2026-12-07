from __future__ import annotations

import torch


class ConsensusMaps:
    def __init__(self, num_envs: int, robots: int, n: int, size: float, occ_cell: float, device):
        self.E, self.R, self.n, self.size = num_envs, robots, n, size
        self.cell = size / n
        self.m = int(round(size / occ_cell))
        self.occ_cell = occ_cell
        shape = (num_envs, robots, n, n)
        self.heat = torch.zeros(shape, device=device)
        self.heat_t = torch.full(shape, -1.0, device=device)
        self.smoke = torch.zeros(shape, device=device)
        self.smoke_t = torch.full(shape, -1.0, device=device)
        self.occ = torch.zeros(num_envs, robots, self.m, self.m, dtype=torch.bool, device=device)
        self.links = torch.zeros(num_envs, robots, robots, dtype=torch.bool, device=device)
        self.rows = torch.arange(num_envs, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.heat[env_ids] = 0.0
        self.heat_t[env_ids] = -1.0
        self.smoke[env_ids] = 0.0
        self.smoke_t[env_ids] = -1.0
        self.occ[env_ids] = False
        self.links[env_ids] = False

    def write(self, layer: str, robot: int, flat: torch.Tensor, values: torch.Tensor, valid: torch.Tensor,
              now: torch.Tensor) -> None:
        value, stamp = getattr(self, layer), getattr(self, f"{layer}_t")
        e = self.rows[:, None].expand_as(flat)[valid]
        i, j = flat[valid] // self.n, flat[valid] % self.n
        value[e, robot, i, j] = values[valid]
        stamp[e, robot, i, j] = now[e]

    def mark_occupied(self, robot: int, xy: torch.Tensor, valid: torch.Tensor) -> None:
        idx = torch.floor((xy + self.size / 2) / self.occ_cell).long()
        valid = valid & ((idx >= 0) & (idx < self.m)).all(-1)
        idx = idx.clamp(0, self.m - 1)
        e = self.rows[:, None].expand(-1, xy.shape[1])[valid]
        self.occ[e, robot, idx[..., 0][valid], idx[..., 1][valid]] = True

    def connect(self, xy: torch.Tensor, ranges: torch.Tensor, drop: torch.Tensor | None = None) -> torch.Tensor:
        d = (xy[:, :, None] - xy[:, None]).norm(dim=-1)
        adj = d < ranges
        if drop is not None:
            adj &= ~drop
        adj = adj & adj.transpose(1, 2)
        adj &= ~torch.eye(self.R, dtype=torch.bool, device=xy.device)
        self.links = adj
        return adj

    def exchange(self) -> None:
        adj = self.links
        for layer in ("heat", "smoke"):
            value, stamp = getattr(self, layer), getattr(self, f"{layer}_t")
            new_v, new_t = value.clone(), stamp.clone()
            for j in range(self.R):
                take = adj[:, :, j, None, None] & (stamp[:, j:j + 1] > new_t)
                new_t = torch.where(take, stamp[:, j:j + 1], new_t)
                new_v = torch.where(take, value[:, j:j + 1], new_v)
            setattr(self, layer, new_v)
            setattr(self, f"{layer}_t", new_t)
        occ = self.occ.clone()
        for j in range(self.R):
            occ |= adj[:, :, j, None, None] & self.occ[:, j:j + 1]
        self.occ = occ

    def fused(self, layer: str, robots: slice | None = None) -> torch.Tensor:
        value, stamp = getattr(self, layer), getattr(self, f"{layer}_t")
        if robots is not None:
            value, stamp = value[:, robots], stamp[:, robots]
        best = stamp.argmax(dim=1, keepdim=True)
        return value.gather(1, best).squeeze(1)

    def fused_occ(self, robots: slice | None = None) -> torch.Tensor:
        occ = self.occ if robots is None else self.occ[:, robots]
        return occ.any(dim=1)

    def connectivity(self) -> torch.Tensor:
        return self.links.float().sum(-1) / max(self.R - 1, 1)
