"""Top-down frame renderer (no GPU rendering needed) and MP4 writer."""
import numpy as np

from conftest import topdown


def frame(**kw):
    n = 40
    base = dict(fire=np.zeros((n, n)), size_m=40.0, trunks=np.zeros((0, 3)), uav_xy=np.array([0.0, 0.0]),
                ugv_xy=np.zeros((4, 2)), ugv_yaw=np.zeros(4), seen=None, px=400, caption="t=0.0 s")
    base.update(kw)
    return topdown.render_frame(**base)


def to_px(xy, size=40.0, px=400):
    """World (env-local) metres -> image (row, col); +y is up in the image."""
    return int((size / 2 - xy[1]) / size * px), int((xy[0] + size / 2) / size * px)


def test_frame_shape_and_dtype():
    f = frame()
    assert f.shape == (400, 400, 3) and f.dtype == np.uint8


def test_burning_cell_is_red_and_cold_cell_is_not():
    fire = np.zeros((40, 40))
    fire[30, 30] = 1.0                       # cell centre at (10.5, 10.5) m
    f = frame(fire=fire)
    r, c = to_px((10.5, 10.5))
    red = f[r, c]
    assert red[0] > 180 and red[1] < 120 and red[2] < 120
    r2, c2 = to_px((-10.5, -10.5))
    assert not (f[r2, c2][0] > 180 and f[r2, c2][1] < 120)


def test_trunk_and_robots_are_drawn():
    f = frame(trunks=np.array([[5.0, -5.0, 0.3]]), uav_xy=np.array([-8.0, 8.0]),
              ugv_xy=np.array([[8.0, 8.0], [0, 0], [0, 0], [0, 0]]))
    bg = frame()
    for xy in [(5.0, -5.0), (-8.0, 8.0), (8.0, 8.0)]:
        r, c = to_px(xy)
        assert (f[r, c] != bg[r, c]).any(), xy


def test_write_video_creates_mp4(tmp_path):
    frames = [frame(caption=f"t={i}") for i in range(10)]
    out = tmp_path / "v.mp4"
    topdown.write_video(frames, out, fps=10)
    assert out.is_file() and out.stat().st_size > 1000
