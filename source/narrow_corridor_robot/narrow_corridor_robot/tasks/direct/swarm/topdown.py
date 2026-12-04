"""Top-down video of one environment, drawn from logged state (no RTX rendering needed).

A100/H100/H200 GPUs have no RT cores, so Isaac Sim cannot render camera video there. Instead the
environment logs positions and the fire grid every step and this module draws the frames:
fire intensity (red), cells seen by the UAV's thermal rays (blue tint), trunks (dark green), the
UAV (orange) and the four UGVs (white, with a heading line).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

GROUND = (46, 74, 38)
TRUNK = (20, 36, 18)
UAV = (255, 160, 0)
UGV = (240, 240, 240)


def render_frame(fire, size_m, trunks, uav_xy, ugv_xy, ugv_yaw, seen=None, px=480, caption=""):
    """Return an (px, px, 3) uint8 image. Grids are [ix, iy] over env-local x, y in [-size/2, size/2)."""
    n = fire.shape[0]
    scale = px / size_m

    def to_img(x, y):  # env-local metres -> image (col, row), +y up
        return (x + size_m / 2) * scale, (size_m / 2 - y) * scale

    rgb = np.empty((n, n, 3), dtype=np.float32)
    rgb[:] = GROUND
    if seen is not None:
        rgb[:, :, 2] += 60.0 * np.clip(seen, 0, 1)
    f = np.clip(fire, 0, 1)[..., None]
    rgb = rgb * (1 - f) + np.array([230.0, 40.0, 20.0]) * f
    img_grid = np.rot90(rgb.astype(np.uint8))               # [ix, iy] -> image rows top = +y
    img = Image.fromarray(np.ascontiguousarray(img_grid)).resize((px, px), Image.NEAREST)
    draw = ImageDraw.Draw(img)

    for x, y, r in trunks:
        cx, cy = to_img(x, y)
        rr = max(2.0, r * scale)
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=TRUNK)
    for (x, y), yaw in zip(ugv_xy, ugv_yaw):
        cx, cy = to_img(x, y)
        rr = max(3.0, 0.35 * scale)
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=UGV)
        draw.line([cx, cy, cx + 2 * rr * np.cos(yaw), cy - 2 * rr * np.sin(yaw)], fill=(0, 0, 0), width=2)
    ux, uy = to_img(*uav_xy)
    s = max(4.0, 0.5 * scale)
    draw.polygon([(ux, uy - s), (ux + s, uy), (ux, uy + s), (ux - s, uy)], fill=UAV)
    if caption:
        draw.text((6, 6), caption, fill=(255, 255, 255))
    return np.asarray(img, dtype=np.uint8)


def write_video(frames, path, fps: int = 10) -> None:
    import imageio.v2 as imageio  # provided in the Isaac Lab container (moviepy dependency)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), frames, fps=fps, codec="libx264", quality=7, macro_block_size=8)
