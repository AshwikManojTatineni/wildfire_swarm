import os
import shutil
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "render"))

import map_video  # noqa: E402

TILE_PX, COLS, MAP = 360, 3, 720


def render_one(replay, out, title):
    try:
        return map_video.render(str(replay), str(out), title)
    except Exception as exc:
        print(f"[VIDEOS] {title} failed: {exc!r}", flush=True)
        return None


def mosaic(videos, methods, labels, frame_dirs, fps):
    out_dir = videos / "all_methods_frames"
    out_dir.mkdir(exist_ok=True)
    files = {m: sorted(Path(frame_dirs[m]).glob("*.png")) for m in methods}
    stats = {m: np.load(videos / "replays" / f"{m}.npz") for m in methods}
    frames = max(len(f) for f in files.values())
    rows = -(-len(methods) // COLS)
    font, small = map_video.font(17), map_video.font(14)
    written = []
    for k in range(frames):
        canvas = Image.new("RGB", (COLS * TILE_PX, rows * (TILE_PX + 44)), (18, 20, 24))
        d = ImageDraw.Draw(canvas)
        for i, m in enumerate(methods):
            j = min(k, len(files[m]) - 1)
            tile = Image.open(files[m][j]).crop((0, 0, MAP, MAP)).resize((TILE_PX, TILE_PX), Image.BILINEAR)
            x, y = (i % COLS) * TILE_PX, (i // COLS) * (TILE_PX + 44)
            canvas.paste(tile, (x, y + 44))
            s = stats[m]
            ended = " (episode over)" if k >= len(files[m]) else ""
            colour = (255, 214, 0) if m == "policy" else (235, 240, 255)
            d.text((x + 8, y + 4), labels.get(m, m), font=font, fill=colour)
            d.text((x + 8, y + 24), f"t {float(s['t'][j]):5.1f} s   spots {int(s['zones_reached'][j])}/"
                   f"{int(s['zones'][j])}   burned {int(s['burned'][j])} m2{ended}", font=small, fill=(190, 200, 215))
        path = out_dir / f"{k:05d}.png"
        canvas.save(path)
        written.append(str(path))
    map_video.write_video(written, videos / "all_methods.mp4", fps)
    shutil.rmtree(out_dir, ignore_errors=True)


def make(videos, methods, labels, keep_frames=False):
    videos = Path(videos)
    jobs = [(videos / "replays" / f"{m}.npz", videos / f"{m}.mp4", labels.get(m, m)) for m in methods
            if (videos / "replays" / f"{m}.npz").exists()]
    if not jobs:
        return
    workers = max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    with get_context("spawn").Pool(workers) as pool:
        dirs = pool.starmap(render_one, jobs)
    done = {job[0].stem: d for job, d in zip(jobs, dirs) if d}
    fps = round(1 / float(np.load(jobs[0][0])["dt"]))
    if done:
        mosaic(videos, list(done), labels, done, fps)
    if not keep_frames:
        for d in done.values():
            shutil.rmtree(d, ignore_errors=True)
    print(f"[VIDEOS] {len(done)} method videos and all_methods.mp4 -> {videos}", flush=True)
