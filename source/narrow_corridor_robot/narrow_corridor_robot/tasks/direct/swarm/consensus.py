from __future__ import annotations

import torch
import torch.nn.functional as F


class ConsensusMaps:
    def __init__(self, num_envs: int, robots: int, n: int, size: float, occ_cell: float, device, goals: int = 0,
                 occ_min: int = 1, decay: float = 1.0, aerial_min: int = 1):
        self.E, self.R, self.n, self.size = num_envs, robots, n, size
        self.cell = size / n
        self.m = int(round(size / occ_cell))
        self.occ_cell = occ_cell
        shape = (num_envs, robots, n, n)
        self.heat = torch.zeros(shape, device=device)
        self.heat_t = torch.full(shape, -1.0, device=device)
        self.smoke = torch.zeros(shape, device=device)
        self.smoke_t = torch.full(shape, -1.0, device=device)
        self.occ_min, self.occ_decay = occ_min, decay
        self.hits = torch.zeros(num_envs, robots, self.m, self.m, device=device)
        self.aerial_n = torch.zeros(num_envs, robots, self.m, self.m, device=device)
        self.aerial_min = aerial_min
        self.links = torch.zeros(num_envs, robots, robots, dtype=torch.bool, device=device)
        self.rows = torch.arange(num_envs, device=device)
        self.goal = torch.zeros(num_envs, robots, goals, 2, device=device)
        self.goal_t = torch.full((num_envs, robots, goals), -1.0, device=device)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.heat[env_ids] = 0.0
        self.heat_t[env_ids] = -1.0
        self.smoke[env_ids] = 0.0
        self.smoke_t[env_ids] = -1.0
        self.hits[env_ids] = 0.0
        self.aerial_n[env_ids] = 0.0
        self.links[env_ids] = False
        self.goal[env_ids] = 0.0
        self.goal_t[env_ids] = -1.0

    def write(self, layer: str, robot: int, flat: torch.Tensor, values: torch.Tensor, valid: torch.Tensor,
              now: torch.Tensor) -> None:
        value, stamp = getattr(self, layer), getattr(self, f"{layer}_t")
        e = self.rows[:, None].expand_as(flat)[valid]
        i, j = flat[valid] // self.n, flat[valid] % self.n
        value[e, robot, i, j] = values[valid]
        stamp[e, robot, i, j] = now[e]

    def post_goals(self, robot: int, xy: torch.Tensor, valid: torch.Tensor, now: torch.Tensor) -> None:
        stamp = torch.where(valid, now[:, None].expand_as(valid), torch.full_like(self.goal_t[:, robot], -1.0))
        take = stamp > self.goal_t[:, robot]
        self.goal[:, robot] = torch.where(take.unsqueeze(-1), xy, self.goal[:, robot])
        self.goal_t[:, robot] = torch.where(take, stamp, self.goal_t[:, robot])

    def own_goals(self, first: int, now: torch.Tensor,
                  ttl: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.arange(self.goal.shape[2], device=self.goal.device)
        xy, stamp = self.goal[:, first + g, g], self.goal_t[:, first + g, g]
        age = now[:, None] - stamp
        return xy, (stamp >= 0) & (age < ttl), age

    def decay(self) -> None:
        self.hits *= self.occ_decay

    def mark_occupied(self, robot: int, xy: torch.Tensor, valid: torch.Tensor, persistent: bool = False) -> None:
        idx = torch.floor((xy + self.size / 2) / self.occ_cell).long()
        valid = valid & ((idx >= 0) & (idx < self.m)).all(-1)
        idx = idx.clamp(0, self.m - 1)
        e = self.rows[:, None].expand(-1, xy.shape[1])[valid]
        if persistent:
            r = torch.full_like(e, robot)
            self.aerial_n.index_put_((e, r, idx[..., 0][valid], idx[..., 1][valid]),
                                     torch.ones_like(e, dtype=self.aerial_n.dtype), accumulate=True)
            self.aerial_n.clamp_(max=1e3)
            return
        r = torch.full_like(e, robot)
        self.hits.index_put_((e, r, idx[..., 0][valid], idx[..., 1][valid]), torch.ones_like(e, dtype=self.hits.dtype),
                             accumulate=True)
        self.hits.clamp_(max=50.0)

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
        goal, goal_t = self.goal.clone(), self.goal_t.clone()
        for j in range(self.R):
            take = adj[:, :, j, None] & (self.goal_t[:, j:j + 1] > goal_t)
            goal_t = torch.where(take, self.goal_t[:, j:j + 1], goal_t)
            goal = torch.where(take.unsqueeze(-1), self.goal[:, j:j + 1], goal)
        self.goal, self.goal_t = goal, goal_t
        hits = self.hits.clone()
        for j in range(self.R):
            hits = torch.where(adj[:, :, j, None, None], torch.maximum(hits, self.hits[:, j:j + 1]), hits)
        self.hits = hits
        aerial = self.aerial_n.clone()
        for j in range(self.R):
            aerial = torch.where(adj[:, :, j, None, None], torch.maximum(aerial, self.aerial_n[:, j:j + 1]), aerial)
        self.aerial_n = aerial

    @property
    def aerial(self) -> torch.Tensor:
        n = self.aerial_n
        peak = F.max_pool2d(n.flatten(0, 1).unsqueeze(1), 3, 1, 1).view_as(n)
        return (n >= self.aerial_min) & (n >= peak)

    @property
    def occ(self) -> torch.Tensor:
        return self.aerial | (self.hits >= self.occ_min)

    def fused(self, layer: str, robots: slice | None = None) -> torch.Tensor:
        value, stamp = getattr(self, layer), getattr(self, f"{layer}_t")
        if robots is not None:
            value, stamp = value[:, robots], stamp[:, robots]
        best = stamp.argmax(dim=1, keepdim=True)
        return value.gather(1, best).squeeze(1)

    def age(self, layer: str, now: torch.Tensor, robots: slice | None = None, never: float = 1e3) -> torch.Tensor:
        stamp = getattr(self, f"{layer}_t")
        stamp = (stamp if robots is None else stamp[:, robots]).amax(dim=1)
        return torch.where(stamp >= 0, now[:, None, None] - stamp, torch.full_like(stamp, never))

    def own_age(self, layer: str, now: torch.Tensor, never: float = 1e3) -> torch.Tensor:
        stamp = getattr(self, f"{layer}_t")
        return torch.where(stamp >= 0, now[:, None, None, None] - stamp, torch.full_like(stamp, never))

    def fused_occ(self, robots: slice | None = None) -> torch.Tensor:
        occ = self.occ if robots is None else self.occ[:, robots]
        return occ.any(dim=1)

    def connectivity(self) -> torch.Tensor:
        return self.links.float().sum(-1) / max(self.R - 1, 1)
