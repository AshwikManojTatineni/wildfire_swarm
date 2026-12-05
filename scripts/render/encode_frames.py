import glob
import sys

from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

frames, out = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"{frames}/*.png"))
ImageSequenceClip(files, fps=30).write_videofile(out, codec="libx264", audio=False, logger=None)
print(f"[ENCODE] {len(files)} frames -> {out}")
