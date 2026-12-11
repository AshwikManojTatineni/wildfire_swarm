from __future__ import annotations

import torch

LIMIT = 12.0
FREE_LIMIT = 3.0
OCC_AT = 3
FREE_AT = -2


class ConsensusMaps:
    def __init__(self, num_envs: int, robots: int, n: int, size: float, occ_cell: float, device, goals: int = 0,
                 trail: int = 0):
        self.E, self.R, self.n, self.size = num_envs, robots, n, size
        self.cell = size / n
        self.m = int(round(size / occ_cell))
        self.occ_cell = occ_cell
        shape = (num_envs, robots, n, n)
        self.heat = torch.zeros(shape, device=device)
        self.heat_t = torch.full(shape, -1.0, device=device)
        self.smoke = torch.zeros(shape, device=device)
        self.smoke_t = torch.full(shape, -1.0, device=device)
        self.own = torch.zeros(num_envs, robots, self.m, self.m, device=device)
        self.own_t = torch.full((num_envs, robots), -1.0, device=device)
        self.layer = torch.zeros(num_envs, robots, robots, self.m, self.m, dtype=torch.int8, device=device)
        self.layer_t = torch.full((num_envs, robots, robots), -1.0, device=device)
        self.links = torch.zeros(num_envs, robots, robots, dtype=torch.bool, device=device)
        self.rows = torch.arange(num_envs, device=device)
        self.goal = torch.zeros(num_envs, robots, goals, 2, device=device)
        self.goal_t = torch.full((num_envs, robots, goals), -1.0, device=device)
        self.pose = torch.zeros(num_envs, robots, goals, 2, device=device)
        self.pose_t = torch.full((num_envs, robots, goals), -1.0, device=device)
        self.trail = torch.zeros(num_envs, robots, goals, max(trail, 1), 2, device=device)
        self.trail_t = torch.full((num_envs, robots, goals), -1.0, device=device)
        self.help = torch.zeros(num_envs, robots, goals, 2, device=device)
        self.help_t = torch.full((num_envs, robots, goals), -1.0, device=device)
        self.dirty = False

    def reset(self, env_ids: torch.Tensor) -> None:
        self.heat[env_ids] = 0.0
        self.heat_t[env_ids] = -1.0
        self.smoke[env_ids] = 0.0
        self.smoke_t[env_ids] = -1.0
        self.own[env_ids] = 0.0
        self.own_t[env_ids] = -1.0
        self.layer[env_ids] = 0
        self.layer_t[env_ids] = -1.0
        self.links[env_ids] = False
        self.goal[env_ids] = 0.0
        self.goal_t[env_ids] = -1.0
        self.pose[env_ids] = 0.0
        self.pose_t[env_ids] = -1.0
        self.trail[env_ids] = 0.0
        self.trail_t[env_ids] = -1.0
        self.help[env_ids] = 0.0
        self.help_t[env_ids] = -1.0
        self.dirty = True

    def reset_poses(self, env_ids: torch.Tensor, xy: torch.Tensor) -> None:
        self.pose[env_ids] = xy[:, None].expand(-1, self.R, -1, -1)
        self.pose_t[env_ids] = 0.0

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

    def post_poses(self, first: int, xy: torch.Tensor, now: torch.Tensor) -> None:
        g = torch.arange(xy.shape[1], device=xy.device)
        self.pose[:, first + g, g] = xy
        self.pose_t[:, first + g, g] = now[:, None]

    def post_help(self, first: int, xy: torch.Tensor, stuck: torch.Tensor, now: torch.Tensor) -> None:
        g = torch.arange(xy.shape[1], device=xy.device)
        self.help[:, first + g, g] = torch.where(stuck.unsqueeze(-1), xy, self.help[:, first + g, g])
        self.help_t[:, first + g, g] = torch.where(stuck, now[:, None], self.help_t[:, first + g, g])

    def help_calls(self, robots: slice, now: torch.Tensor, ttl: float) -> tuple[torch.Tensor, torch.Tensor]:
        stamp = self.help_t[:, robots]
        newest = stamp.argmax(dim=1, keepdim=True)
        xy = self.help[:, robots].gather(1, newest[..., None].expand(-1, -1, -1, 2)).squeeze(1)
        t = stamp.gather(1, newest).squeeze(1)
        return xy, (t >= 0) & (now[:, None] - t < ttl)

    def post_trails(self, robot: int, pts: torch.Tensor, valid: torch.Tensor, now: torch.Tensor) -> None:
        stamp = torch.where(valid, now[:, None].expand_as(valid), torch.full_like(self.trail_t[:, robot], -1.0))
        take = stamp > self.trail_t[:, robot]
        self.trail[:, robot] = torch.where(take[..., None, None], pts, self.trail[:, robot])
        self.trail_t[:, robot] = torch.where(take, stamp, self.trail_t[:, robot])

    def own_trails(self, first: int, now: torch.Tensor, ttl: float) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.arange(self.trail.shape[2], device=self.trail.device)
        stamp = self.trail_t[:, first + g, g]
        return self.trail[:, first + g, g], (stamp >= 0) & (now[:, None] - stamp < ttl)

    def observe(self, robot: int, xy: torch.Tensor, valid: torch.Tensor, weight: float, now: torch.Tensor) -> None:
        idx = torch.floor((xy + self.size / 2) / self.occ_cell).long()
        valid = valid & ((idx >= 0) & (idx < self.m)).all(-1)
        idx = idx.clamp(0, self.m - 1)
        e = self.rows[:, None].expand(-1, xy.shape[1])[valid]
        r = torch.full_like(e, robot)
        self.own.index_put_((e, r, idx[..., 0][valid], idx[..., 1][valid]),
                            torch.full(e.shape, float(weight), device=self.own.device), accumulate=True)
        self.own[:, robot].clamp_(-FREE_LIMIT, LIMIT)
        self.own_t[:, robot] = now
        self.dirty = True

    def _publish(self) -> None:
        if not self.dirty:
            return
        self.dirty = False
        r = torch.arange(self.R, device=self.own.device)
        fresh = self.own_t >= 0
        self.layer[:, r, r] = torch.where(fresh[..., None, None], self.own.round().to(torch.int8), self.layer[:, r, r])
        self.layer_t[:, r, r] = torch.where(fresh, self.own_t, self.layer_t[:, r, r])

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
        for name in ("pose", "trail", "help"):
            value, stamp = getattr(self, name), getattr(self, f"{name}_t")
            new_v, new_t = value.clone(), stamp.clone()
            for j in range(self.R):
                take = adj[:, :, j, None] & (stamp[:, j:j + 1] > new_t)
                new_t = torch.where(take, stamp[:, j:j + 1], new_t)
                extra = take.view(*take.shape, *([1] * (value.dim() - take.dim())))
                new_v = torch.where(extra, value[:, j:j + 1], new_v)
            setattr(self, name, new_v)
            setattr(self, f"{name}_t", new_t)
        self._publish()
        lay, lay_t = self.layer.clone(), self.layer_t.clone()
        for j in range(self.R):
            take = adj[:, :, j, None] & (self.layer_t[:, j:j + 1] > lay_t)
            lay_t = torch.where(take, self.layer_t[:, j:j + 1], lay_t)
            lay = torch.where(take[..., None, None], self.layer[:, j:j + 1], lay)
        self.layer, self.layer_t = lay, lay_t

    def evidence(self, robots: slice | None = None) -> torch.Tensor:
        self._publish()
        lay = self.layer if robots is None else self.layer[:, robots]
        return lay.sum(dim=2, dtype=torch.int16)

    def team_evidence(self, robots: slice | None = None) -> torch.Tensor:
        self._publish()
        lay = self.layer if robots is None else self.layer[:, robots]
        stamp = self.layer_t if robots is None else self.layer_t[:, robots]
        best = stamp.argmax(dim=1)
        pick = lay.gather(1, best[:, None, :, None, None].expand(-1, 1, -1, self.m, self.m)).squeeze(1)
        return pick.sum(dim=1, dtype=torch.int16)

    def occ_of(self, robots: slice) -> torch.Tensor:
        return self.evidence(robots) >= OCC_AT

    @property
    def occ(self) -> torch.Tensor:
        return self.evidence() >= OCC_AT

    @property
    def free(self) -> torch.Tensor:
        return self.evidence() <= FREE_AT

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
        return self.team_evidence(robots) >= OCC_AT

    def fused_free(self, robots: slice | None = None) -> torch.Tensor:
        return self.team_evidence(robots) <= FREE_AT

    def map_of(self, robot: int) -> tuple[torch.Tensor, torch.Tensor]:
        ev = self.evidence(slice(robot, robot + 1))[:, 0]
        return ev >= OCC_AT, ev <= FREE_AT

    def connectivity(self) -> torch.Tensor:
        return self.links.float().sum(-1) / max(self.R - 1, 1)
