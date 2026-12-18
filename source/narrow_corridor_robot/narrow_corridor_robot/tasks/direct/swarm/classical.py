from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

GRID = 0.25
ROBOT_R = 0.45
CLEARANCE = 0.4
UNKNOWN_COST = 2.0
TRAIL_LEN = 16
TRAIL_STEP = 0.75
TRAIL_DISCOUNT = 0.5
MATE_R = 0.45
STUCK_STEPS = 30
STUCK_MOVE = 0.3
BLOCK_R = 0.4
BLOCK_STEPS = 100
BACK_STEPS = 8
BACK_SPEED = 0.4
K_TARGETS = 8
MONITOR_AGE = 20.0
EDGE = 2.0
MASS_PER_ROBOT = 1.5
UNSEEN = 1.2
SEEK_HOLD = 30
FENCE = 1.5
SPOT_WEIGHT = 2.0
FIRE_FLOOR = 0.5
KEEP_RADIUS = 3.0
KEEP_GAIN = 2.5
ENGAGE_R = 3.0
STANDOFF = 1.5
ENTRY_GAP = 1.5
FIRE_COST = 4.0

METHODS = {
    "apf": "Artificial potential field",
    "harmonic": "Harmonic potential field (Laplace)",
    "dijkstra": "Dijkstra wavefront + pure pursuit",
    "dijkstra_rvo": "Dijkstra + reciprocal velocity obstacles",
    "dwa": "Dijkstra + dynamic window approach",
    "prm": "Probabilistic roadmap",
    "boids": "Reynolds boids + goal seeking",
    "consensus": "Laplacian consensus leader-follower",
}


@dataclass
class Team:
    ugv_xy: torch.Tensor
    ugv_yaw: torch.Tensor
    ugv_vel: torch.Tensor
    uav_xy: torch.Tensor
    heat: torch.Tensor
    priority: torch.Tensor
    cover: torch.Tensor
    centers: torch.Tensor
    occ: torch.Tensor
    tile: float
    uav_smoke: torch.Tensor
    wind: torch.Tensor
    goal: torch.Tensor | None = None
    goal_ok: torch.Tensor | None = None
    uav_heat: torch.Tensor | None = None
    uav_age: torch.Tensor | None = None
    risk: torch.Tensor | None = None
    free: torch.Tensor | None = None
    trail: torch.Tensor | None = None
    trail_ok: torch.Tensor | None = None
    help: torch.Tensor | None = None
    help_ok: torch.Tensor | None = None


@dataclass
class Limits:
    ugv_speed: float = 1.0
    ugv_yaw_rate: float = 2.0
    uav_speed: float = 2.0


def occupancy(trees: torch.Tensor, tile: float) -> torch.Tensor:
    m = int(round(tile / GRID))
    c = (torch.arange(m, device=trees.device, dtype=torch.float32) + 0.5) * GRID - tile / 2
    gx, gy = torch.meshgrid(c, c, indexing="ij")
    occ = torch.zeros(trees.shape[0], m, m, dtype=torch.bool, device=trees.device)
    for chunk in trees.split(64, dim=1):
        d = torch.hypot(gx[None, None] - chunk[..., 0, None, None], gy[None, None] - chunk[..., 1, None, None])
        occ |= (d < chunk[..., 2, None, None] * (chunk[..., 2, None, None] > 0)).any(dim=1)
    return occ


def inflate(occ: torch.Tensor, radius: float = CLEARANCE) -> torch.Tensor:
    k = int(math.floor(radius / GRID))
    r = torch.arange(-k, k + 1, device=occ.device, dtype=torch.float32) * GRID
    disk = (torch.hypot(r[:, None], r[None]) <= radius + 1e-6).float()[None, None]
    return F.conv2d(occ.float().unsqueeze(1), disk, padding=k).squeeze(1) > 0


def step_cost(occ: torch.Tensor, free: torch.Tensor | None) -> torch.Tensor:
    if free is None:
        return torch.ones(occ.shape, device=occ.device)
    return 1.0 + UNKNOWN_COST * (~free & ~occ).float()


def wavefront(blocked: torch.Tensor, goal: torch.Tensor, cost: torch.Tensor, iters: int) -> torch.Tensor:
    m = goal.shape[-1]
    big = 1e6
    blocked = blocked & ~goal
    dist = torch.where(goal, torch.zeros(goal.shape, device=goal.device), torch.full(goal.shape, big,
                                                                                    device=goal.device))
    shifts = [(di, dj, GRID * math.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    for _ in range(iters):
        pad = F.pad(dist, (1, 1, 1, 1), value=big)
        best = dist
        for di, dj, w in shifts:
            best = torch.minimum(best, pad[..., 1 + di:1 + di + m, 1 + dj:1 + dj + m] + w * cost)
        new = torch.where(blocked, torch.full_like(best, big), best)
        if torch.equal(new, dist):
            break
        dist = new
    return dist


def goal_mask(goals: torch.Tensor, m: int, tile: float) -> torch.Tensor:
    idx = cell_of(goals, m, tile)
    mask = torch.zeros(*goals.shape[:2], m, m, dtype=torch.bool, device=goals.device)
    e = torch.arange(goals.shape[0], device=goals.device)[:, None].expand(-1, goals.shape[1])
    g = torch.arange(goals.shape[1], device=goals.device)[None].expand(goals.shape[0], -1)
    mask[e, g, idx[..., 0], idx[..., 1]] = True
    return F.max_pool2d(mask.float(), 3, 1, 1) > 0


def fire_cost(fire: torch.Tensor | None, m: int) -> torch.Tensor | float:
    if fire is None:
        return 1.0
    k = m // fire.shape[-1]
    hot = (fire > 0).repeat_interleave(k, dim=-2).repeat_interleave(k, dim=-1)
    return 1.0 + (FIRE_COST - 1.0) * hot.float()


def trails(occ: torch.Tensor, free: torch.Tensor | None, starts: torch.Tensor, goals: torch.Tensor, tile: float,
           length: int = TRAIL_LEN, spacing: float = TRAIL_STEP,
           fire: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    m = occ.shape[-1]
    blocked = inflate(occ)[:, None].expand(-1, goals.shape[1], -1, -1)
    cost = (step_cost(occ, free) * fire_cost(fire, m))[:, None]
    field = wavefront(blocked, goal_mask(goals, m, tile), cost, 3 * m)
    c = (torch.arange(m, device=occ.device, dtype=torch.float32) + 0.5) * GRID - tile / 2
    grid = torch.stack(torch.meshgrid(c, c, indexing="ij"), dim=-1)
    idx = cell_of(starts, m, tile)
    start_val = grid_lookup(field, idx)
    moves = torch.tensor([(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj], device=occ.device)
    pts = torch.zeros(*starts.shape[:2], length, 2, device=occ.device)
    run = torch.zeros(starts.shape[:2], device=occ.device)
    slot = torch.zeros(starts.shape[:2], dtype=torch.long, device=occ.device)
    prev = starts.clone()
    for _ in range(3 * m):
        nb = (idx[..., None, :] + moves).clamp(0, m - 1)
        val = grid_lookup(field, nb)
        best, j = val.min(dim=-1)
        here = grid_lookup(field, idx)
        go = best < here
        idx = torch.where(go.unsqueeze(-1), nb.gather(2, j[..., None, None].expand(-1, -1, 1, 2)).squeeze(2), idx)
        xy = grid[idx[..., 0], idx[..., 1]]
        run = run + (xy - prev).norm(dim=-1)
        prev = xy
        drop = go & (run >= spacing) & (slot < length)
        e, p = drop.nonzero(as_tuple=True)
        pts[e, p, slot[e, p]] = xy[e, p]
        slot = slot + drop.long()
        run = torch.where(drop, torch.zeros_like(run), run)
        if not go.any():
            break
    end = torch.where((slot < length).unsqueeze(-1), goals, pts[:, :, -1])
    fill = torch.arange(length, device=occ.device)[None, None] >= slot.unsqueeze(-1)
    pts = torch.where(fill.unsqueeze(-1), end.unsqueeze(2), pts)
    return pts, start_val < 1e5


def trail_corridor(trail: torch.Tensor | None, ok: torch.Tensor | None, goal: torch.Tensor, m: int,
                   tile: float, width: int = 2) -> torch.Tensor | None:
    if trail is None or ok is None:
        return None
    pts = torch.cat([trail, goal.unsqueeze(2)], dim=2)
    a, b = pts[:, :, :-1], pts[:, :, 1:]
    s = torch.linspace(0.0, 1.0, 8, device=goal.device)[:, None]
    line = (a.unsqueeze(3) + (b - a).unsqueeze(3) * s).flatten(2, 3)
    idx = cell_of(line, m, tile)
    mask = torch.zeros(*goal.shape[:2], m * m, device=goal.device)
    mask.scatter_(2, idx[..., 0] * m + idx[..., 1], 1.0)
    k = 2 * width + 1
    mask = F.max_pool2d(mask.view(*goal.shape[:2], m, m), k, 1, width) > 0
    toward = (trail[:, :, -1] - goal).norm(dim=-1) < (trail[:, :, 0] - goal).norm(dim=-1)
    return mask & (ok & toward)[..., None, None]


def teammates_grid(xy: torch.Tensor, grid: torch.Tensor, radius: float = MATE_R) -> torch.Tensor:
    d = (grid[None, None] - xy[:, :, None, None]).norm(dim=-1)
    disc = d < radius
    n = xy.shape[1]
    other = ~torch.eye(n, dtype=torch.bool, device=xy.device)
    mates = (other[None, :, :, None, None] & disc[:, None]).any(dim=2)
    return mates & ~(d < radius + 0.1)


def cell_of(xy: torch.Tensor, m: int, tile: float) -> torch.Tensor:
    return torch.floor((xy + tile / 2) / GRID).long().clamp(0, m - 1)


def grid_lookup(field: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    lead = field.dim() - 2
    lin = idx[..., 0] * field.shape[-1] + idx[..., 1]
    shape = lin.shape
    out = field.flatten(-2).gather(-1, lin.reshape(*shape[:lead], -1))
    return out.reshape(shape)


def tile_of(centers: torch.Tensor) -> float:
    return float(centers[-1, 0, 0] - centers[0, 0, 0]) * centers.shape[0] / max(centers.shape[0] - 1, 1)


def fire_mass(p: torch.Tensor, window: int = 5) -> torch.Tensor:
    return F.avg_pool2d(p.unsqueeze(1), window, 1, window // 2, count_include_pad=True).squeeze(1) * window**2


def fire_targets(p: torch.Tensor, centers: torch.Tensor, k: int = K_TARGETS):
    mass = fire_mass(p)
    peak = (p > 0) & (mass >= F.max_pool2d(mass.unsqueeze(1), 5, 1, 2).squeeze(1))
    score = torch.where(peak, mass, torch.full_like(mass, -1.0)).flatten(1)
    w, idx = score.topk(min(k, score.shape[1]), dim=1)
    half = tile_of(centers) / 2 - EDGE
    xy = centers.view(-1, 2)[idx].clamp(-half, half)
    return xy, w.clamp(min=0.0), w > 0


def section_centers(tile: float, sections: int, device) -> torch.Tensor:
    c = (torch.arange(sections, device=device, dtype=torch.float32) + 0.5) * tile / sections - tile / 2
    return torch.stack(torch.meshgrid(c, c, indexing="ij"), dim=-1).view(-1, 2)


def allocate(xy: torch.Tensor, tgt: torch.Tensor, weight: torch.Tensor, valid: torch.Tensor,
             keep: torch.Tensor | None = None, fixed: torch.Tensor | None = None,
             dist: torch.Tensor | None = None) -> torch.Tensor:
    e, n, k = xy.shape[0], xy.shape[1], tgt.shape[1]
    d = (xy[:, :, None] - tgt[:, None]).norm(dim=-1) if dist is None else dist
    d = torch.where(torch.isfinite(d), d, (xy[:, :, None] - tgt[:, None]).norm(dim=-1))
    base = weight[:, None] / (d + 2.0)
    reach = d
    if keep is not None:
        base = torch.where(keep, KEEP_GAIN * base, base)
        reach = torch.where(keep, d - KEEP_RADIUS, d)
    w = torch.where(valid, weight, torch.zeros_like(weight))
    share = (n * w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)).floor()
    cap = torch.minimum(share, (w / MASS_PER_ROBOT).ceil()).clamp(min=1.0)
    out = torch.full((e, n), -1, dtype=torch.long, device=xy.device)
    load = torch.zeros(e, k, device=xy.device)
    rows = torch.arange(e, device=xy.device)
    if fixed is not None:
        at = fixed.clamp(min=0)
        near = torch.where(fixed >= 0, d.gather(2, at.unsqueeze(-1)).squeeze(-1), torch.full_like(d[..., 0], float("inf")))
        for _ in range(n):
            room = (load.gather(1, at) < cap.gather(1, at)) & (out < 0)
            best, i = torch.where(room, near, torch.full_like(near, float("inf"))).min(dim=1)
            ok = torch.isfinite(best)
            if not ok.any():
                break
            out[rows[ok], i[ok]] = at[rows[ok], i[ok]]
            load[rows[ok], at[rows[ok], i[ok]]] += 1
    for _ in range(n):
        need = valid & (load == 0)
        cost = torch.where(need[:, None] & (out[..., None] < 0), reach, torch.full_like(reach, float("inf")))
        best, flat = cost.flatten(1).min(dim=1)
        ok = torch.isfinite(best)
        if not ok.any():
            break
        i, j = flat // k, flat % k
        out[rows[ok], i[ok]] = j[ok]
        load[rows[ok], j[ok]] += 1
    for _ in range(n):
        score = base / (1.0 + load[:, None]) ** 2
        free = valid & (load < cap)
        score = torch.where(free[:, None] & (out[..., None] < 0), score, torch.full_like(score, -1.0))
        best, flat = score.flatten(1).max(dim=1)
        ok = best > 0
        i, j = flat // k, flat % k
        out[rows[ok], i[ok]] = j[ok]
        load[rows[ok], j[ok]] += 1
    return out


def explore_goals(xy: torch.Tensor, cover: torch.Tensor, tile: float) -> torch.Tensor:
    centers = section_centers(tile, cover.shape[-1], xy.device)
    open_ = cover.flatten(1) < 0.5
    d = (xy[:, :, None] - centers[None, None]).norm(dim=-1)
    taken = torch.zeros_like(open_)
    goals = torch.zeros_like(xy)
    rows = torch.arange(xy.shape[0], device=xy.device)
    for i in range(xy.shape[1]):
        cost = torch.where(open_ & ~taken, d[:, i], d[:, i] + 1e3)
        j = cost.argmin(dim=1)
        goals[:, i] = centers[j]
        taken[rows, j] = True
    return goals


def fire_members(priority: torch.Tensor, centers: torch.Tensor, tgt: torch.Tensor,
                 valid: torch.Tensor) -> torch.Tensor:
    cells = centers.view(-1, 2)
    dk = (cells[None, :, None] - tgt[:, None]).norm(dim=-1)
    dk = torch.where(valid[:, None], dk, torch.full_like(dk, float("inf")))
    near, owner = dk.min(dim=-1)
    owned = (priority.flatten(1) > 0) & (near < 5.0)
    k = torch.arange(tgt.shape[1], device=tgt.device)
    return owned[..., None] & (owner[..., None] == k)


def edge_distance(xy: torch.Tensor, cells: torch.Tensor, member: torch.Tensor) -> torch.Tensor:
    d = (xy[:, :, None] - cells[None, None]).norm(dim=-1)
    d = torch.where(member[:, None], d[..., None], torch.full_like(d[..., None], float("inf")))
    return d.min(dim=2).values


def fire_goals(priority: torch.Tensor, centers: torch.Tensor, xy: torch.Tensor,
               previous: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    tgt, w, valid = fire_targets(priority, centers)
    cells = centers.view(-1, 2)
    member = fire_members(priority, centers, tgt, valid)
    dist = edge_distance(xy, cells, member)
    near, k = dist.min(dim=-1)
    fixed = torch.where(near < ENGAGE_R, k, torch.full_like(k, -1))
    keep = None if previous is None else edge_distance(previous, cells, member) < KEEP_RADIUS
    assign = allocate(xy, tgt, w, valid, keep, fixed, dist)
    return entry_points(xy, assign, cells, member, tgt, tile_of(centers)), assign


def dispatch(priority: torch.Tensor, centers: torch.Tensor, ugv_xy: torch.Tensor,
             previous: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    goal, assign = fire_goals(priority, centers, ugv_xy, previous)
    return goal, assign >= 0


def entry_points(xy: torch.Tensor, assign: torch.Tensor, cells: torch.Tensor, member: torch.Tensor,
                 tgt: torch.Tensor, tile: float) -> torch.Tensor:
    e, n = assign.shape
    rows = torch.arange(e, device=xy.device)
    goal = tgt.gather(1, assign.clamp(min=0).unsqueeze(-1).expand(-1, -1, 2)).clone()
    mine = member.gather(2, assign.clamp(min=0)[:, None].expand(-1, cells.shape[0], -1)).transpose(1, 2)
    mine = mine & (assign >= 0)[..., None]
    dc = (xy[:, :, None] - cells[None, None]).norm(dim=-1)
    dc = torch.where(mine, dc, torch.full_like(dc, float("inf")))
    order = dc.min(dim=-1).values.argsort(dim=1)
    taken = torch.zeros(e, cells.shape[0], dtype=torch.bool, device=xy.device)
    half = tile / 2 - EDGE / 2
    for r in range(n):
        i = order[:, r]
        cand = mine[rows, i]
        free = cand & ~taken
        use = torch.where(free.any(-1, keepdim=True), free, cand)
        c = torch.where(use, dc[rows, i], torch.full_like(dc[rows, i], float("inf"))).argmin(dim=-1)
        has = use.any(-1)
        at = cells[c]
        away = xy[rows, i] - at
        dist = away.norm(dim=-1, keepdim=True)
        stand = at + away / dist.clamp(min=1e-6) * dist.clamp(max=STANDOFF)
        goal[rows, i] = torch.where(has.unsqueeze(-1), stand.clamp(-half, half), goal[rows, i])
        taken |= has.unsqueeze(-1) & ((cells[None] - at[:, None]).norm(dim=-1) < ENTRY_GAP)
    return goal


def ugv_goals(team: Team, previous: torch.Tensor | None = None):
    chosen, assign = fire_goals(team.priority, team.centers, team.ugv_xy, previous)
    explore = explore_goals(team.ugv_xy, team.cover, team.tile)
    goals = torch.where((assign >= 0).unsqueeze(-1), chosen, explore)
    if team.goal is not None:
        goals = torch.where(team.goal_ok.unsqueeze(-1), team.goal, goals)
        cell = (team.goal.unsqueeze(2) - team.centers.view(1, 1, -1, 2)).norm(dim=-1).argmin(dim=-1)
        assign = torch.where(team.goal_ok, K_TARGETS + cell, assign)
    return goals, assign


def monitor_value(heat: torch.Tensor, age: torch.Tensor, unknown: float = 0.2) -> torch.Tensor:
    stale = (age / MONITOR_AGE).clamp(0.0, 1.0)
    fire = torch.where(heat > 0.1, heat, torch.zeros_like(heat))
    unseen = (age > 10 * MONITOR_AGE).float() * UNSEEN
    return stale * unknown + 4.0 * fire * stale.clamp(min=FIRE_FLOOR) + unseen


def geofence(xy: torch.Tensor, v: torch.Tensor, half: float, margin: float = FENCE) -> torch.Tensor:
    out = (xy.abs() > half - margin) & (xy * v > 0)
    v = torch.where(out, torch.zeros_like(v), v)
    back = (xy.abs() > half - margin / 2).float() * -torch.sign(xy)
    return v + back


def uav_goals(team: Team, previous: torch.Tensor | None = None, spacing: float = 6.0, block: int = 5,
              keep: float = 3.0) -> torch.Tensor:
    heat = team.uav_heat if team.uav_heat is not None else team.heat
    age = team.uav_age if team.uav_age is not None else torch.full_like(heat, MONITOR_AGE)
    value = monitor_value(heat, age)
    if team.risk is not None:
        value = value + SPOT_WEIGHT * team.risk * (age / MONITOR_AGE).clamp(0.0, 1.0)
    value = F.avg_pool2d(value.unsqueeze(1), block, 1, block // 2,
                         count_include_pad=False).squeeze(1).flatten(1)
    pts = team.centers.view(-1, 2)
    half = team.tile / 2 - EDGE
    inside = (pts.abs() <= half).all(-1)
    value = torch.where(inside, value, torch.zeros_like(value))
    goals = torch.zeros_like(team.uav_xy)
    e, u, p = team.uav_xy.shape[0], team.uav_xy.shape[1], pts.shape[0]
    d = (team.uav_xy[:, :, None] - pts[None, None]).norm(dim=-1)
    bonus = torch.ones_like(d)
    if previous is not None:
        here = (team.uav_xy - previous).norm(dim=-1, keepdim=True) > 1.5
        near = (pts[None, None] - previous[:, :, None]).norm(dim=-1) < spacing / 2
        bonus = torch.where(near & here, torch.full_like(d, keep), bonus)
    free = torch.ones(e, u, dtype=torch.bool, device=d.device)
    rows = torch.arange(e, device=d.device)
    for _ in range(u):
        score = value[:, None] / (d + 4.0) * bonus
        score = torch.where(free.unsqueeze(-1), score, torch.full_like(score, -1.0))
        flat = score.flatten(1).argmax(dim=1)
        i, j = flat // p, flat % p
        goals[rows, i] = pts[j]
        free[rows, i] = False
        near = (pts[None] - pts[j][:, None]).norm(dim=-1) < spacing
        value = torch.where(near, torch.zeros_like(value), value)
    return goals


def help_goals(uav_xy: torch.Tensor, help: torch.Tensor | None, ok: torch.Tensor | None,
               helpers: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    goal = uav_xy.clone()
    busy = torch.zeros(uav_xy.shape[:2], dtype=torch.bool, device=uav_xy.device)
    if help is None or ok is None:
        return goal, busy
    e, u = uav_xy.shape[:2]
    rows = torch.arange(e, device=uav_xy.device)
    d = (uav_xy[:, :, None] - help[:, None]).norm(dim=-1)
    open_ = ok.clone()
    for _ in range(min(helpers, u)):
        cost = torch.where(~busy[..., None] & open_[:, None], d, torch.full_like(d, float("inf")))
        best, flat = cost.flatten(1).min(dim=1)
        go = torch.isfinite(best)
        i, j = flat // help.shape[1], flat % help.shape[1]
        goal[rows[go], i[go]] = help[rows[go], j[go]]
        busy[rows[go], i[go]] = True
        open_[rows[go], j[go]] = False
    return goal, busy


def smoke_goal(team: Team, smell: float = 0.05, slope: float = 0.02, step: float = 4.0, radius: float = 4.0):
    level, grad = team.uav_smoke[..., 0], team.uav_smoke[..., 1:]
    climb = grad / grad.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    half = team.tile / 2 - EDGE
    target = (team.uav_xy + step * climb).clamp(-half, half)
    heat = team.uav_heat if team.uav_heat is not None else team.heat
    hot = heat.flatten(1) > 0.1
    d = (target.unsqueeze(2) - team.centers.view(1, 1, -1, 2)).norm(dim=-1)
    known = torch.where(hot.unsqueeze(1), d, torch.full_like(d, 1e6)).min(dim=-1).values < radius
    moves = (target - team.uav_xy).norm(dim=-1) > 1.0
    return target, (level > smell) & (grad.norm(dim=-1) > slope) & ~known & moves


def uav_velocity(team: Team, lim: Limits, goals: torch.Tensor | None = None) -> torch.Tensor:
    goals = uav_goals(team) if goals is None else goals
    v = goals - team.uav_xy
    v = v / v.norm(dim=-1, keepdim=True).clamp(min=1.0) * lim.uav_speed
    v = v + Planner._separation(team.uav_xy, 4.0, 0.3)
    return geofence(team.uav_xy, v, team.tile / 2)


class Planner:
    def __init__(self, method: str, tile: float, device, lim: Limits | None = None, replan_every: int = 10,
                 seed: int = 0):
        if method not in METHODS:
            raise ValueError(f"unknown method {method}, choose from {list(METHODS)}")
        self.method, self.tile, self.seed = method, tile, seed
        self.lim = lim or Limits()
        self.replan_every, self.count = replan_every, 0
        self.m = int(round(tile / GRID))
        c = (torch.arange(self.m, device=device, dtype=torch.float32) + 0.5) * GRID - tile / 2
        self.grid_xy = torch.stack(torch.meshgrid(c, c, indexing="ij"), dim=-1)
        self.border = (self.grid_xy.abs() > tile / 2 - 0.75).any(-1)
        self.uav_goal = None
        self.seek_goal = None
        self.seek_left = None
        k = int(math.ceil(1.2 / GRID))
        r = torch.arange(-k, k + 1, device=device)
        self.window = torch.stack(torch.meshgrid(r, r, indexing="ij"), dim=-1).view(-1, 2)
        self.field = None
        self.goals = None
        self.final = None
        self.anchor = None
        self.still = None
        self.block = None
        self.back = None
        self.stuck_events = 0
        self.assign = None
        self.nodes = None

    def act(self, team: Team) -> tuple[torch.Tensor, torch.Tensor]:
        self.sensed = team.occ | self.border
        self.occ = inflate(self.sensed)
        self.cost = step_cost(team.occ, team.free) * fire_cost(team.priority, self.m)
        self.safe = F.max_pool2d(self.sensed.float().unsqueeze(1), 3, 1, 1).squeeze(1) > 0
        if self.method == "prm" and self.nodes is None:
            self._build_roadmap(self.seed)
        stuck = self._watch(team)
        if self.count % self.replan_every == 0 or self.goals is None or bool(stuck):
            self.final, self.assign = ugv_goals(team, self.final)
            self.goals = self.final
            corridor = trail_corridor(team.trail, team.trail_ok, self.final, self.m, self.tile)
            self.ugv_cost = self.cost[:, None].expand(-1, self.goals.shape[1], -1, -1)
            if corridor is not None:
                self.ugv_cost = torch.where(corridor, self.ugv_cost * TRAIL_DISCOUNT, self.ugv_cost)
            self.ugv_block = self.occ[:, None] | teammates_grid(team.ugv_xy, self.grid_xy) | (self.block > 0)
            if self.method in ("harmonic", "dijkstra", "dijkstra_rvo", "dwa", "consensus"):
                self.field = (self._harmonic(self.goals) if self.method == "harmonic"
                              else self._wavefront(self.goals))
            if self.method == "prm":
                self.edges = self._visible(self.nodes, self.nodes, self.radius)
                w = (self.nodes[:, :, None] - self.nodes[:, None]).norm(dim=-1)
                self.weight = torch.where(self.edges, w, torch.full_like(w, float("inf")))
                self._route(self.goals)
        self.count += 1
        if self.method == "dwa":
            ugv = self._dwa(team)
        else:
            velocity = {"apf": self._apf, "harmonic": self._harmonic_v, "dijkstra": self._dijkstra,
                        "dijkstra_rvo": self._dijkstra_rvo, "prm": self._prm, "boids": self._boids,
                        "consensus": self._consensus}[self.method]
            ugv = self.track(team, velocity(team))
        self.uav_goal = self._uav_plan(team)
        uav = uav_velocity(team, self.lim, goals=self.uav_goal) / self.lim.uav_speed
        ugv = self._fence_ugv(team, ugv)
        head = torch.stack([torch.cos(team.ugv_yaw), torch.sin(team.ugv_yaw)], dim=-1)
        behind = cell_of(team.ugv_xy - 0.6 * head, self.m, self.tile)
        wall = grid_lookup(self.sensed[:, None].expand(-1, behind.shape[1], -1, -1), behind[..., None, :])
        wall = wall.squeeze(-1).bool()
        reverse = torch.stack([torch.where(wall, torch.zeros_like(wall, dtype=ugv.dtype),
                                           torch.full_like(wall, -BACK_SPEED, dtype=ugv.dtype)),
                               torch.where(wall, torch.ones_like(wall, dtype=ugv.dtype),
                                           torch.zeros_like(wall, dtype=ugv.dtype))], dim=-1)
        ugv = torch.where((self.back > 0).unsqueeze(-1), reverse, ugv)
        self.back = (self.back - 1).clamp(min=0)
        return ugv.clamp(-1, 1), uav.clamp(-1, 1)

    def _uav_plan(self, team: Team) -> torch.Tensor:
        target, seek = smoke_goal(team)
        if self.seek_goal is None or self.seek_goal.shape != target.shape:
            self.seek_goal = target.clone()
            self.seek_left = torch.zeros(seek.shape, dtype=torch.long, device=seek.device)
        self.seek_goal = torch.where(seek.unsqueeze(-1), target, self.seek_goal)
        self.seek_left = torch.where(seek, torch.full_like(self.seek_left, SEEK_HOLD), self.seek_left - 1)
        arrived = (self.seek_goal - team.uav_xy).norm(dim=-1) < 1.0
        self.seek_left = torch.where(arrived & ~seek, torch.zeros_like(self.seek_left), self.seek_left)
        sweep = uav_goals(team, self.uav_goal)
        goal = torch.where((self.seek_left > 0).unsqueeze(-1), self.seek_goal, sweep)
        assist, busy = help_goals(team.uav_xy, team.help, team.help_ok)
        return torch.where(busy.unsqueeze(-1), assist, goal)

    def _fence_ugv(self, team: Team, ugv: torch.Tensor) -> torch.Tensor:
        heading = torch.stack([torch.cos(team.ugv_yaw), torch.sin(team.ugv_yaw)], dim=-1)
        out = ((team.ugv_xy.abs() > self.tile / 2 - FENCE) & (team.ugv_xy * heading > 0)).any(-1)
        forward = torch.where(out & (ugv[..., 0] > 0), torch.zeros_like(ugv[..., 0]), ugv[..., 0])
        return torch.stack([forward, ugv[..., 1]], dim=-1)

    def track(self, team: Team, v: torch.Tensor) -> torch.Tensor:
        speed = v.norm(dim=-1).clamp(max=self.lim.ugv_speed)
        err = torch.atan2(v[..., 1], v[..., 0]) - team.ugv_yaw
        err = torch.atan2(torch.sin(err), torch.cos(err))
        forward = speed * torch.cos(err).clamp(min=0.0) ** 2
        turn = (2.0 * err).clamp(-self.lim.ugv_yaw_rate, self.lim.ugv_yaw_rate)
        turn = torch.where(speed > 1e-3, turn, torch.zeros_like(turn))
        return torch.stack([forward / self.lim.ugv_speed, turn / self.lim.ugv_yaw_rate], dim=-1)

    def _repulsion(self, xy: torch.Tensor, d0: float = 1.2, eta: float = 0.6) -> torch.Tensor:
        cells = cell_of(xy, self.m, self.tile)[:, :, None] + self.window
        inside = ((cells >= 0) & (cells < self.m)).all(-1)
        cells = cells.clamp(0, self.m - 1)
        occupied = grid_lookup(self.sensed[:, None].expand(-1, xy.shape[1], -1, -1), cells).bool() & inside
        rel = xy[:, :, None] - self.grid_xy[cells[..., 0], cells[..., 1]]
        dist = (rel.norm(dim=-1) - GRID / 2).clamp(min=0.05)
        on = (dist < d0) & occupied
        mag = torch.where(on, eta * (GRID / 0.5) ** 2 * (1.0 / dist - 1.0 / d0) / dist**2, torch.zeros_like(dist))
        push = (mag.unsqueeze(-1) * rel / rel.norm(dim=-1, keepdim=True).clamp(min=1e-6)).sum(dim=2)
        return push + self._separation(xy, 0.8, 0.4)

    @staticmethod
    def _separation(xy: torch.Tensor, d0: float, gain: float) -> torch.Tensor:
        rel = xy[:, :, None] - xy[:, None]
        dist = rel.norm(dim=-1)
        on = (dist < d0) & (dist > 1e-6)
        mag = torch.where(on, gain * (d0 - dist) / dist.clamp(min=1e-3), torch.zeros_like(dist))
        return (mag.unsqueeze(-1) * rel).sum(dim=2)

    def _attract(self, xy: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        to = goal - xy
        return to / to.norm(dim=-1, keepdim=True).clamp(min=1.0) * self.lim.ugv_speed

    def _apf(self, team: Team) -> torch.Tensor:
        return self._attract(team.ugv_xy, self.goals) + self._repulsion(team.ugv_xy)

    def _goal_mask(self, goals: torch.Tensor) -> torch.Tensor:
        return goal_mask(goals, self.m, self.tile)

    def _wavefront(self, goals: torch.Tensor, iters: int | None = None) -> torch.Tensor:
        goal = self._goal_mask(goals)
        return wavefront(self.ugv_block, goal, self.ugv_cost, iters or 3 * self.m)

    def _watch(self, team: Team) -> torch.Tensor:
        xy = team.ugv_xy
        if self.anchor is None or self.anchor.shape != xy.shape:
            self.anchor = xy.clone()
            self.still = torch.zeros(xy.shape[:2], dtype=torch.long, device=xy.device)
            self.block = torch.zeros(*xy.shape[:2], self.m, self.m, dtype=torch.long, device=xy.device)
            self.back = torch.zeros(xy.shape[:2], dtype=torch.long, device=xy.device)
            return torch.zeros((), dtype=torch.bool, device=xy.device)
        self.block = (self.block - 1).clamp(min=0)
        moved = (xy - self.anchor).norm(dim=-1) > STUCK_MOVE
        self.anchor = torch.where(moved.unsqueeze(-1), xy, self.anchor)
        self.still = torch.where(moved, torch.zeros_like(self.still), self.still + 1)
        far = (self.final - xy).norm(dim=-1) > 2.0 if self.final is not None else torch.zeros_like(moved)
        stuck = (self.still >= STUCK_STEPS) & far
        if stuck.any():
            ahead = xy + 0.6 * torch.stack([torch.cos(team.ugv_yaw), torch.sin(team.ugv_yaw)], dim=-1)
            disc = (self.grid_xy[None, None] - ahead[:, :, None, None]).norm(dim=-1) < BLOCK_R
            self.block = torch.where(stuck[..., None, None] & disc, torch.full_like(self.block, BLOCK_STEPS),
                                     self.block)
            self.still = torch.where(stuck, torch.zeros_like(self.still), self.still)
            self.back = torch.where(stuck, torch.full_like(self.back, BACK_STEPS), self.back)
            self.stuck_events += int(stuck.sum())
        return stuck.any()

    def _harmonic(self, goals: torch.Tensor, iters: int | None = None) -> torch.Tensor:
        iters = iters or 6 * self.m
        goal = self._goal_mask(goals)
        wall = self.ugv_block & ~goal
        psi = goal.double()
        for _ in range(iters):
            psi = F.avg_pool2d(F.pad(psi, (1, 1, 1, 1)), 3, 1, 0) * 9 / 8 - psi / 8
            psi = torch.where(goal, torch.ones_like(psi), torch.where(wall, torch.zeros_like(psi), psi))
        return (-torch.log(psi.clamp(min=1e-300))).float()

    def _descent(self, team: Team, field: torch.Tensor) -> torch.Tensor:
        idx = cell_of(team.ugv_xy, self.m, self.tile)
        own = field
        best_val = grid_lookup(own, idx)
        best_xy = team.ugv_xy.clone()
        for di in (-2, -1, 0, 1, 2):
            for dj in (-2, -1, 0, 1, 2):
                if not (di or dj):
                    continue
                nb = idx + torch.tensor([di, dj], device=idx.device)
                inside = ((nb >= 0) & (nb < self.m)).all(-1)
                val = grid_lookup(own, nb.clamp(0, self.m - 1)) + (~inside) * 1e9
                if abs(di) == 2 or abs(dj) == 2:
                    mid = idx + torch.tensor([int(di / 2), int(dj / 2)], device=idx.device)
                    val = val + grid_lookup(self.occ.float().unsqueeze(1).expand_as(own),
                                            mid.clamp(0, self.m - 1)) * 1e9
                better = val < best_val
                best_val = torch.where(better, val, best_val)
                xy = self.grid_xy[nb[..., 0].clamp(0, self.m - 1), nb[..., 1].clamp(0, self.m - 1)]
                best_xy = torch.where(better.unsqueeze(-1), xy, best_xy)
        near = (self.goals - team.ugv_xy).norm(dim=-1, keepdim=True) < 1.0
        lost = (grid_lookup(own, idx) >= 1e5).unsqueeze(-1)
        aim = torch.where(near | lost, self.goals, best_xy)
        return self._attract(team.ugv_xy, aim)

    def _harmonic_v(self, team: Team) -> torch.Tensor:
        return self._descent(team, self.field) + 0.5 * self._repulsion(team.ugv_xy)

    def _dijkstra(self, team: Team) -> torch.Tensor:
        return self._descent(team, self.field) + 0.5 * self._repulsion(team.ugv_xy)

    def _dijkstra_rvo(self, team: Team) -> torch.Tensor:
        pref = self._descent(team, self.field)
        return self._velocity_obstacles(team, pref)

    def _velocity_obstacles(self, team: Team, pref: torch.Tensor, horizon: float = 2.0) -> torch.Tensor:
        ang = torch.linspace(0, 2 * math.pi, 25, device=pref.device)[:-1]
        speeds = torch.tensor([0.25, 0.6, 1.0], device=pref.device) * self.lim.ugv_speed
        cand = torch.stack([torch.cos(ang)[:, None] * speeds, torch.sin(ang)[:, None] * speeds], -1).view(-1, 2)
        cand = torch.cat([cand, torch.zeros(1, 2, device=pref.device)])
        v = cand[None, None] + torch.zeros_like(pref)[:, :, None]
        own = team.ugv_vel[:, :, None]
        rel_p = team.ugv_xy[:, None] - team.ugv_xy[:, :, None]
        mates = team.ugv_vel[:, None]
        avoid = 2 * ROBOT_R + 0.15
        hit = torch.zeros(v.shape[:3], dtype=torch.bool, device=v.device)
        for t in torch.linspace(0.25, horizon, 8, device=v.device):
            rvo = 0.5 * (v + own)
            pos = rel_p[:, :, None] + (mates[:, :, None] - rvo[:, :, :, None]) * t
            d = pos.norm(dim=-1)
            self_pair = torch.eye(rel_p.shape[1], dtype=torch.bool, device=v.device)[None, :, None, :]
            hit |= ((d < avoid) & ~self_pair).any(dim=-1)
            p = team.ugv_xy[:, :, None] + v * t
            idx = cell_of(p, self.m, self.tile)
            hit |= grid_lookup(self.occ[:, None].expand(-1, p.shape[1], -1, -1), idx).bool()
        cost = (v - pref[:, :, None]).norm(dim=-1) + hit * 100.0
        return v.gather(2, cost.argmin(dim=2, keepdim=True)[..., None].expand(-1, -1, 1, 2)).squeeze(2)

    def _dwa(self, team: Team, horizon: float = 1.5, steps: int = 6) -> torch.Tensor:
        lin = torch.linspace(0.0, 1.0, 5, device=team.ugv_xy.device) * self.lim.ugv_speed
        rot = torch.linspace(-1.0, 1.0, 9, device=team.ugv_xy.device) * self.lim.ugv_yaw_rate
        vv, ww = torch.meshgrid(lin, rot, indexing="ij")
        vv, ww = vv.reshape(-1), ww.reshape(-1)
        x = team.ugv_xy[:, :, None].expand(-1, -1, len(vv), -1).clone()
        yaw = team.ugv_yaw[:, :, None].expand(-1, -1, len(vv)).clone()
        dt = horizon / steps
        clear = torch.full(yaw.shape, 10.0, device=yaw.device)
        own = self.field
        crash = torch.zeros(yaw.shape, dtype=torch.bool, device=yaw.device)
        close = torch.zeros(yaw.shape, device=yaw.device)
        for _ in range(steps):
            yaw = yaw + ww * dt
            x = x + torch.stack([torch.cos(yaw), torch.sin(yaw)], -1) * vv[:, None] * dt
            idx = cell_of(x, self.m, self.tile)
            crash |= grid_lookup(self.sensed[:, None].expand(-1, x.shape[1], -1, -1), idx).bool()
            close += grid_lookup(self.safe[:, None].expand(-1, x.shape[1], -1, -1), idx).float()
            rel = x[:, :, :, None] - team.ugv_xy[:, None, None]
            d = rel.norm(dim=-1)
            mate = ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)[None, :, None, :]
            clear = torch.minimum(clear, torch.where(mate, d, torch.full_like(d, 10.0)).min(dim=-1).values)
        goal_cost = grid_lookup(own, cell_of(x, self.m, self.tile))
        start = grid_lookup(own, cell_of(team.ugv_xy, self.m, self.tile).unsqueeze(2)).squeeze(2)
        cost = goal_cost - start[..., None] - 0.2 * clear.clamp(max=1.0) - 0.1 * vv + crash * 1e3 + 5.0 * close
        cost = cost + (clear < 2 * ROBOT_R + 0.1) * 1e3
        best = cost.argmin(dim=2)
        near = (self.final - team.ugv_xy).norm(dim=-1) < 1.0
        out = torch.stack([vv[best] / self.lim.ugv_speed, ww[best] / self.lim.ugv_yaw_rate], dim=-1)
        return torch.where(near.unsqueeze(-1), torch.zeros_like(out), out)

    def _boids(self, team: Team) -> torch.Tensor:
        xy, vel = team.ugv_xy, team.ugv_vel
        same = (self.assign[:, :, None] == self.assign[:, None]) & (self.assign[:, :, None] >= 0)
        d = (xy[:, :, None] - xy[:, None]).norm(dim=-1)
        flock = (same & (d < 4.0) & (d > 1e-6)).float()
        count = flock.sum(-1, keepdim=True).clamp(min=1.0)
        cohesion = (flock @ xy) / count - xy
        alignment = (flock @ vel) / count - vel
        has = flock.sum(-1, keepdim=True) > 0
        flocking = torch.where(has, 0.3 * cohesion + 0.3 * alignment, torch.zeros_like(xy))
        return self._attract(xy, self.goals) + flocking + self._separation(xy, 1.0, 0.8) + self._repulsion(xy)

    def _consensus(self, team: Team) -> torch.Tensor:
        xy = team.ugv_xy
        lead_v = self._descent(team, self.field)
        same = (self.assign[:, :, None] == self.assign[:, None]) & (self.assign[:, :, None] >= 0)
        dist_goal = (self.goals - xy).norm(dim=-1)
        rank = (same & (dist_goal[:, None, :] < dist_goal[:, :, None])).sum(-1)
        leader = rank == 0
        n = xy.shape[1]
        slot = torch.arange(n, device=xy.device, dtype=torch.float32)
        offset = 1.0 * torch.stack([torch.cos(2 * math.pi * slot / n), torch.sin(2 * math.pi * slot / n)], -1)
        adj = (same & ~torch.eye(n, dtype=torch.bool, device=xy.device)[None]).float()
        deg = adj.sum(-1, keepdim=True)
        rel = (xy - offset)[:, :, None] - (xy - offset)[:, None]
        lap = -(adj.unsqueeze(-1) * rel).sum(2)
        group_v = (adj @ (lead_v * leader.unsqueeze(-1).float())) / deg.clamp(min=1.0)
        follow = 0.8 * lap + group_v + 0.5 * lead_v
        v = torch.where((leader | (deg.squeeze(-1) == 0)).unsqueeze(-1), lead_v, follow)
        return v + self._repulsion(xy)

    def _build_roadmap(self, seed: int, nodes: int = 400, radius: float = 6.0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        free = (~self.occ).flatten(1).float()
        idx = torch.multinomial(free.cpu() + 1e-9, nodes, replacement=False, generator=g).to(self.grid_xy.device)
        self.nodes = self.grid_xy.view(-1, 2)[idx]
        self.radius = radius

    def _visible(self, a: torch.Tensor, b: torch.Tensor, radius: float, samples: int = 12) -> torch.Tensor:
        seg = b[:, None] - a[:, :, None]
        ok = seg.norm(dim=-1) <= radius
        occ = self.occ.float()
        length = seg.norm(dim=-1)
        for s in torch.linspace(0.0, 1.0, samples, device=a.device):
            p = a[:, :, None] + seg * s
            idx = cell_of(p, self.m, self.tile)
            free = grid_lookup(occ[:, None].expand(-1, p.shape[1], -1, -1), idx) < 0.5
            ok &= free | (length * (1 - s) < 0.8) | (length * s < 0.4)
        return ok

    def _route(self, goals: torch.Tensor, iters: int = 40):
        direct = self._visible(self.nodes, goals, self.radius)
        dist = torch.where(direct, (self.nodes[:, :, None] - goals[:, None]).norm(dim=-1),
                           torch.full(direct.shape, float("inf"), device=goals.device)).transpose(1, 2)
        for _ in range(iters):
            dist = torch.minimum(dist, (self.weight[:, None] + dist[:, :, None, :]).min(dim=-1).values)
        self.node_dist = dist

    def _prm(self, team: Team) -> torch.Tensor:
        xy = team.ugv_xy
        see = self._visible(xy, self.nodes, self.radius)
        cost = (xy[:, :, None] - self.nodes[:, None]).norm(dim=-1) + self.node_dist
        cost = torch.where(see, cost, torch.full_like(cost, float("inf")))
        best = cost.argmin(dim=-1)
        way = self.nodes.gather(1, best.unsqueeze(-1).expand(-1, -1, 2))
        stuck = ~torch.isfinite(cost.min(dim=-1).values)
        direct = self._visible(xy, self.goals, self.radius + 2.0).diagonal(dim1=1, dim2=2)
        aim = torch.where((direct | stuck).unsqueeze(-1), self.goals, way)
        return self._attract(xy, aim) + 0.5 * self._repulsion(xy)
