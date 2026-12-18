import argparse
import glob
import heapq
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scene import fire_zones, ground_lookup, split_scene

HOT = 0.1
SECTIONS = 4
GRID = 0.5
COST_WEIGHT = 5.0
REACH = 2.5
COMM_RANGE = {"air": 60.0, "mixed": 30.0, "ground": 10.0}
FOOTPRINT = 12.0
UAV_COLOR, UGV_COLOR = (255, 214, 0), (0, 200, 255)
W, H, MAP = 1280, 720, 720


def font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


class Planner:
    def __init__(self, trees, size):
        self.size, self.n = size, int(round(size / GRID))
        c = (np.arange(self.n) + 0.5) * GRID - size / 2
        gx, gy = np.meshgrid(c, c, indexing="ij")
        self.blocked = np.zeros((self.n, self.n), bool)
        for _, xy, _, _, r in trees:
            self.blocked |= np.hypot(gx - xy[0], gy - xy[1]) < r + 0.25
        self.centers = np.stack([gx, gy], axis=-1)

    def cell(self, xy):
        return tuple(np.clip(np.floor((np.asarray(xy) + self.size / 2) / GRID).astype(int), 0, self.n - 1))

    def plan(self, start, goal, cost):
        s, g = self.cell(start), self.cell(goal)
        step_cost = 1.0 + COST_WEIGHT * np.kron(cost / 100.0, np.ones((int(round(1 / GRID)),) * 2))[:self.n, :self.n]
        reach = REACH / GRID
        best, prev, frontier = {s: 0.0}, {}, [(0.0, s)]
        moves = [(di, dj, math.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
        while frontier:
            _, cur = heapq.heappop(frontier)
            if math.hypot(cur[0] - g[0], cur[1] - g[1]) <= reach:
                path = [cur]
                while path[-1] in prev:
                    path.append(prev[path[-1]])
                return self.centers[tuple(np.array(path[::-1]).T)]
            for di, dj, d in moves:
                nxt = (cur[0] + di, cur[1] + dj)
                if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or (self.blocked[nxt] and nxt != s):
                    continue
                new = best[cur] + d * GRID * step_cost[nxt]
                if new < best.get(nxt, math.inf):
                    best[nxt], prev[nxt] = new, cur
                    heapq.heappush(frontier, (new + math.hypot(nxt[0] - g[0], nxt[1] - g[1]) * GRID, nxt))
        return np.array([start, goal])


def assign(robots, targets):
    if not len(targets):
        return [-1] * len(robots)
    d = np.linalg.norm(robots[:, None] - np.asarray(targets)[None], axis=-1)
    out, load = [-1] * len(robots), [0] * len(targets)
    for cap in range(1, len(robots) + 1):
        for flat in np.argsort(d, axis=None):
            i, j = divmod(int(flat), len(targets))
            if out[i] < 0 and load[j] < cap:
                out[i], load[j] = j, load[j] + 1
        if min(out) >= 0:
            break
    return out


def section_centers(size):
    c = (np.arange(SECTIONS) + 0.5) * size / SECTIONS - size / 2
    return np.stack(np.meshgrid(c, c, indexing="ij"), axis=-1).reshape(-1, 2)


def hillshade(height):
    gx, gy = np.gradient(height)
    shade = np.clip(0.75 + 1.2 * (-gx - gy) / np.sqrt(2), 0.35, 1.1)
    base = np.array([96, 120, 70]) * shade[..., None]
    return np.clip(base, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="Draw the team's live map and plans from a replay.")
    parser.add_argument("--replay", default="logs/replay/replay.npz")
    parser.add_argument("--out", default="logs/replay/map.mp4")
    parser.add_argument("--replan", type=int, default=6, help="Replan every N frames.")
    parser.add_argument("--title", default="Learned MAPPO policy")
    parser.add_argument("--no_encode", action="store_true")
    args = parser.parse_args()
    render(args.replay, args.out, args.title, args.replan, not args.no_encode)


def linked(i, j, nu, dist):
    kind = "air" if i < nu and j < nu else ("mixed" if i < nu or j < nu else "ground")
    return dist < COMM_RANGE[kind]


def render(replay, out, title="", replan=6, encode=True):
    rp = np.load(replay)
    verts, faces = rp["verts"], rp["faces"]
    ground, trees, _ = split_scene(verts, faces)
    centers = rp["fire_centers"]
    n = centers.shape[0]
    cell = float(centers[1, 0, 0] - centers[0, 0, 0])
    size = n * cell
    px = MAP / size
    uav = rp["uav_pos"] if rp["uav_pos"].ndim == 3 else rp["uav_pos"][:, None]
    ugv = rp["ugv_pos"]
    nu, ng = uav.shape[1], ugv.shape[1]
    frames = len(ugv)
    has = {k: k in rp.files for k in ("cost", "smoke", "known", "cover", "dose", "flux", "svc_t", "svc_ms", "t",
                                      "occ", "links", "ugv_goal", "uav_goal", "ugv_est", "map", "ugv_trail", "ugv_help")}
    planner = Planner(trees, size)

    g = np.linspace(-size / 2, size / 2, 160)
    gxy = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    relief = ground_lookup(verts, ground)(gxy).reshape(160, 160)
    background = Image.fromarray(np.transpose(hillshade(relief), (1, 0, 2))[::-1]).resize((MAP, MAP))
    canopy = Image.new("RGBA", (MAP, MAP))
    cd = ImageDraw.Draw(canopy)

    def to_px(xy):
        xy = np.asarray(xy, dtype=float)
        return np.stack([(xy[..., 0] + size / 2) * px, (size / 2 - xy[..., 1]) * px], axis=-1)

    for species, xy, _, h, r in trees:
        u, v = to_px(xy)
        if has["map"]:
            rt = max(r * px, 2.0)
            cd.ellipse((u - rt, v - rt, u + rt, v + rt), outline=(255, 255, 255, 70), width=1)
            continue
        rc = 0.22 * h * px
        shade = {"birch": (150, 190, 100, 120), "spruce": (25, 80, 35, 150), "pine": (80, 110, 40, 140)}[species]
        cd.ellipse((u - rc, v - rc, u + rc, v + rc), fill=shade)
        cd.ellipse((u - 1.5, v - 1.5, u + 1.5, v + 1.5), fill=(50, 30, 15, 255))
    if has["map"]:
        background = Image.blend(background.convert("RGB"), Image.new("RGB", (MAP, MAP), (20, 22, 20)), 0.6)
        ref = canopy
    else:
        background = Image.alpha_composite(background.convert("RGBA"), canopy)

    big, small = font(18), font(13)
    frame_dir = os.path.splitext(out)[0] + "_frames"
    os.makedirs(frame_dir, exist_ok=True)
    for f in glob.glob(f"{frame_dir}/*.png"):
        os.remove(f)
    burned = np.zeros((n, n), bool)
    paths, targets, labels = [None] * ng, [None] * ng, [""] * ng
    uav_goal = [None] * nu
    sections = section_centers(size)
    dt = float(rp["dt"])

    for k in range(frames):
        heat = rp["fire"][k].astype(np.float32)
        burned |= heat > HOT
        known = rp["known"][k].astype(np.float32) if has["known"] else heat
        cost = rp["cost"][k].astype(np.float32) if has["cost"] else np.zeros((n, n))
        cover = rp["cover"][k] if has["cover"] else np.zeros((SECTIONS, SECTIONS))
        team_xy = np.concatenate([uav[k, :, :2], ugv[k, :, :2]])

        zones = sorted(fire_zones(known, centers, HOT), key=lambda z: -z[1].sum())
        if k % replan == 0:
            goals = [z[0][np.argmin(np.linalg.norm(z[0] - z[2], axis=1))] for z in zones]
            pick = assign(ugv[k, :, :2], goals)
            for i, j in enumerate(pick):
                targets[i] = None if j < 0 else j
                labels[i] = "explore" if j < 0 else f"F{j + 1}"
                if has["ugv_goal"] and rp["ugv_goal_ok"][k][i]:
                    targets[i] = None
                    gx, gy = rp["ugv_goal"][k][i]
                    labels[i] = f"({gx:+.0f},{gy:+.0f})"
                    if has["ugv_trail"]:
                        paths[i] = (np.r_[ugv[k, i:i + 1, :2], rp["ugv_trail"][k][i]]
                                    if rp["ugv_trail_ok"][k][i] else None)
                    else:
                        paths[i] = planner.plan(ugv[k, i, :2], rp["ugv_goal"][k][i], cost)
                elif has["ugv_goal"]:
                    targets[i], labels[i], paths[i] = None, "explore", None
                elif j >= 0:
                    hot = zones[j][0]
                    goal = hot[np.argmin(np.linalg.norm(hot - ugv[k, i, :2], axis=1))]
                    paths[i] = planner.plan(ugv[k, i, :2], goal, cost)
                else:
                    paths[i] = None
            open_sections = [s for s in range(SECTIONS**2) if cover.reshape(-1)[s] < 0.5]
            taken = []
            for i in range(nu):
                if has["uav_goal"]:
                    g = rp["uav_goal"][k][i]
                    uav_goal[i] = None if not np.isfinite(g).all() else g
                    continue
                free = [s for s in open_sections if s not in taken]
                pick_s = min(free, key=lambda s: np.linalg.norm(sections[s] - uav[k, i, :2])) if free else None
                taken.append(pick_s)
                uav_goal[i] = None if pick_s is None else sections[pick_s]

        img = Image.new("RGBA", (W, H), (18, 20, 24, 255))
        img.paste(background, (0, 0))
        if has["map"]:
            team = rp["map"][k]
            rgba = np.zeros((*team.shape, 4), np.uint8)
            rgba[team == -1] = (176, 160, 120, 210)
            rgba[team == -2] = (120, 150, 105, 190)
            rgba[team == 1] = (25, 12, 4, 255)
            rgba[team == 2] = (20, 70, 30, 255)
            layer = Image.fromarray(np.transpose(rgba, (1, 0, 2))[::-1].copy()).resize((MAP, MAP), Image.NEAREST)
            img.alpha_composite(layer, (0, 0))
            img.alpha_composite(ref, (0, 0))
        over = Image.new("RGBA", (MAP, MAP))
        d = ImageDraw.Draw(over)
        sw = size / SECTIONS * px
        for i in range(SECTIONS):
            for j in range(SECTIONS):
                x0, y0 = i * sw, (SECTIONS - 1 - j) * sw
                if cover[i, j] > 0.5:
                    d.rectangle((x0, y0, x0 + sw, y0 + sw), fill=(60, 140, 255, 40))
                d.rectangle((x0, y0, x0 + sw, y0 + sw), outline=(220, 230, 255, 90), width=1)
        if has["smoke"]:
            smoke = rp["smoke"][k].astype(np.float32)
            a = (np.clip(smoke, 0, 1) * 170).astype(np.uint8)
            rgba = np.dstack([np.full_like(a, 190), np.full_like(a, 190), np.full_like(a, 195), a])
            over.alpha_composite(Image.fromarray(np.transpose(rgba, (1, 0, 2))[::-1]).resize((MAP, MAP)))
        a = (np.clip(cost / 100.0, 0, 1) * 150).astype(np.uint8)
        rgba = np.dstack([np.full_like(a, 255), np.full_like(a, 60), np.zeros_like(a), a])
        over.alpha_composite(Image.fromarray(np.transpose(rgba, (1, 0, 2))[::-1]).resize((MAP, MAP), Image.BILINEAR))
        d = ImageDraw.Draw(over)
        cs = cell * px
        for (i, j) in zip(*np.nonzero(burned & (heat <= HOT))):
            u, v = to_px(centers[i, j])
            d.rectangle((u - cs / 2, v - cs / 2, u + cs / 2, v + cs / 2), fill=(35, 30, 28, 200))
        for (i, j) in zip(*np.nonzero(heat > HOT)):
            u, v = to_px(centers[i, j])
            c = int(120 + 135 * min(heat[i, j], 1.0))
            d.rectangle((u - cs / 2, v - cs / 2, u + cs / 2, v + cs / 2), fill=(255, c // 2, 0, 230))
        for (i, j) in zip(*np.nonzero(known > HOT)):
            u, v = to_px(centers[i, j])
            d.rectangle((u - cs / 2, v - cs / 2, u + cs / 2, v + cs / 2), outline=(255, 255, 120, 220), width=1)
        if has["occ"] and not has["map"]:
            occ = rp["occ"][k]
            og = size / occ.shape[0]
            for (i, j) in zip(*np.nonzero(occ)):
                u, v = to_px(((i + 0.5) * og - size / 2, (j + 0.5) * og - size / 2))
                d.rectangle((u - 1.5, v - 1.5, u + 1.5, v + 1.5), fill=(235, 235, 255, 150))
        img.alpha_composite(over, (0, 0))

        d = ImageDraw.Draw(img, "RGBA")
        for i in range(len(team_xy)):
            for j in range(i + 1, len(team_xy)):
                on = (rp["links"][k][i, j] if has["links"]
                      else linked(i, j, nu, np.linalg.norm(team_xy[i] - team_xy[j])))
                if on:
                    d.line([tuple(to_px(team_xy[i])), tuple(to_px(team_xy[j]))], fill=(255, 255, 255, 45), width=1)
        for i in range(nu):
            u, v = to_px(uav[k, i, :2])
            half = FOOTPRINT / 2 * px
            d.rectangle((u - half, v - half, u + half, v + half), outline=(*UAV_COLOR, 90), width=1)
            if uav_goal[i] is not None:
                gu, gv = to_px(uav_goal[i])
                d.line([(u, v), (gu, gv)], fill=(*UAV_COLOR, 160), width=2)
                d.ellipse((gu - 4, gv - 4, gu + 4, gv + 4), outline=(*UAV_COLOR, 220), width=2)
        for i in range(ng):
            if paths[i] is not None and len(paths[i]) > 1:
                pts = [tuple(p) for p in to_px(paths[i])]
                if has["ugv_trail"]:
                    d.line(pts, fill=(*UGV_COLOR, 230), width=3)
                    for q in pts[1:]:
                        d.ellipse((q[0] - 3, q[1] - 3, q[0] + 3, q[1] + 3), fill=(*UGV_COLOR, 255))
                    continue
                for a0, a1 in zip(pts[:-1:2], pts[1::2]):
                    d.line([a0, a1], fill=(*UGV_COLOR, 230), width=3)
        for z_i, z in enumerate(zones):
            u, v = to_px(z[2])
            d.polygon([(u, v - 9), (u + 9, v), (u, v + 9), (u - 9, v)], fill=(255, 40, 40, 255), outline=(0, 0, 0, 255))
            d.text((u + 10, v - 8), f"F{z_i + 1}", font=small, fill=(255, 255, 255, 255))
        for i in range(ng):
            trail = to_px(ugv[max(0, k - 150):k + 1, i, :2])
            if len(trail) > 1:
                d.line([tuple(p) for p in trail], fill=(*UGV_COLOR, 110), width=1)
            u, v = to_px(ugv[k, i, :2])
            if targets[i] is not None and targets[i] < len(zones):
                d.line([(u, v), tuple(to_px(zones[targets[i]][2]))], fill=(255, 255, 255, 70), width=1)
            if has["ugv_est"]:
                eu, ev = to_px(rp["ugv_est"][k][i])
                d.line([(u, v), (eu, ev)], fill=(255, 255, 255, 160), width=1)
                d.ellipse((eu - 4, ev - 4, eu + 4, ev + 4), outline=(255, 255, 255, 220), width=1)
            if has["ugv_help"] and rp["ugv_help"][k][i]:
                d.ellipse((u - 13, v - 13, u + 13, v + 13), outline=(255, 90, 60, 255), width=3)
                d.text((u - 4, v - 30), "!", font=big, fill=(255, 90, 60, 255))
            d.ellipse((u - 7, v - 7, u + 7, v + 7), fill=(*UGV_COLOR, 255), outline=(0, 0, 0, 255), width=2)
            d.text((u + 8, v + 4), f"A{i}", font=small, fill=(255, 255, 255, 255))
        for i in range(nu):
            trail = to_px(uav[max(0, k - 150):k + 1, i, :2])
            if len(trail) > 1:
                d.line([tuple(p) for p in trail], fill=(*UAV_COLOR, 90), width=1)
            u, v = to_px(uav[k, i, :2])
            d.polygon([(u, v - 10), (u + 9, v + 7), (u - 9, v + 7)], fill=(*UAV_COLOR, 255), outline=(0, 0, 0, 255))
            d.text((u + 10, v - 14), f"U{i}", font=small, fill=(255, 255, 255, 255))

        x = MAP + 24
        t = float(rp["t"][k]) if has["t"] else k * dt
        d.text((x, 18), title or "Live team map and plans", font=big, fill=(255, 255, 255, 255))
        burning = int((heat > HOT).sum())
        lines = [
            f"time {t:6.1f} s",
            f"burning cells {burning:4d}   burned area {int(burned.sum()):4d} m2 "
            f"({100.0 * burned.mean():4.1f} % of forest)",
            f"known fire zones {len(zones)}   sections reached {int(cover.sum())}/{SECTIONS ** 2}",
        ]
        if has["map"]:
            team = rp["map"][k]
            lines.append(f"team map: {100.0 * (team != 0).mean():4.1f} % mapped, {int((team == 1).sum())} LiDAR "
                         f"obstacle cells, {int((team == 2).sum())} seen only from the air")
        if has["svc_t"]:
            lag = t - float(rp["svc_t"][k]) if rp["svc_t"][k] >= 0 else float("nan")
            lines.append(f"fire service: {float(rp['svc_ms'][k]):4.1f} ms per update, answer lag {lag:4.2f} s")
        for row, line in enumerate(lines):
            d.text((x, 52 + 22 * row), line, font=small, fill=(220, 225, 235, 255))
        y = 52 + 22 * len(lines) + 14
        d.text((x, y), "robot  target    path m   flux kW/m2   dose kJ/m2", font=small, fill=(160, 170, 185, 255))
        flux = rp["flux"][k] if has["flux"] else np.zeros(nu + ng)
        dose = rp["dose"][k] if has["dose"] else np.zeros(nu + ng)
        for i in range(nu):
            y += 20
            goal = "-" if uav_goal[i] is None else f"({uav_goal[i][0]:+.0f},{uav_goal[i][1]:+.0f})"
            d.text((x, y), f"U{i}     {goal:8s}  {'':7s}  {flux[i]:9.2f}   {dose[i]:9.1f}", font=small,
                   fill=(*UAV_COLOR, 255))
        for i in range(ng):
            y += 20
            length = 0.0 if paths[i] is None else float(np.linalg.norm(np.diff(paths[i], axis=0), axis=1).sum())
            d.text((x, y), f"A{i}     {labels[i]:8s}  {length:7.1f}  {flux[nu + i]:9.2f}   {dose[nu + i]:9.1f}",
                   font=small, fill=(*UGV_COLOR, 255))
        y += 34
        notes = [
            "tan: free by Carter LiDAR   sage: free seen only from the air   dark: still unknown",
            "black: obstacle by Carter LiDAR   dark green: tree top seen only by Iris thermal",
            "red ring + !: Carter stuck and calling for help (nearest Iris flies over it)",
            "faint rings: true trunks (not given to the robots)",
        ] if has["map"] else []
        notes += [
            "orange: burning (true fire)   yellow outline: fire the team has mapped",
            "red haze: fire-service heat-flux costmap (0-100 = 0-83 kW/m2)",
            "grey haze: smoke drifting with the wind   dark: burned forest",
            ("blue tint: sections reached   cyan line + dots: drone-scanned trail and waypoints" if has["map"]
             else "blue tint: sections reached   cyan dashes: A* path to the AMR's drone-issued goal"),
            "yellow line: where each UAV is heading (stale hotspot or unseen area)",
            "white ring: where the AMR thinks it is (IMU odometry + LiDAR map match)",
            "white lines: radio links (60 m air, 30 m air-ground, 10 m ground)",
        ]
        notes.append("squares: UAV thermal view" if has["map"]
                     else "white dots: team obstacle map (UAV depth + AMR LiDAR)   squares: UAV view")
        for row, line in enumerate(notes):
            d.text((x, y + 18 * row), line, font=small, fill=(150, 160, 175, 255))
        img.convert("RGB").save(os.path.join(frame_dir, f"{k:05d}.png"))
        if k % 200 == 0:
            print(f"[MAP] frame {k}/{frames}", flush=True)

    print(f"[MAP] {frames} frames saved to {frame_dir}")
    if encode:
        write_video(sorted(glob.glob(f"{frame_dir}/*.png")), out, round(1 / dt))
    return frame_dir


def write_video(files, out, fps):
    try:
        from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
    except ImportError:
        import imageio

        with imageio.get_writer(str(out), fps=fps, codec="libx264", quality=7, macro_block_size=8) as writer:
            for f in files:
                writer.append_data(np.asarray(Image.open(f).convert("RGB")))
    else:
        ImageSequenceClip(files, fps=fps).write_videofile(str(out), codec="libx264", audio=False, logger=None)
    print(f"[MAP] video -> {out}")


if __name__ == "__main__":
    main()
