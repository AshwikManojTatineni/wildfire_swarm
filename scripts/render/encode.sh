#!/usr/bin/env bash
set -euo pipefail

FRAMES="${1:-logs/replay/swarm_frames}"
OUT="${2:-logs/replay/swarm.mp4}"
[ -d "$FRAMES" ] || { echo "No frames in $FRAMES; run ./train.sh render first." >&2; exit 1; }
apptainer exec --containall --env PYTHONUNBUFFERED=1 \
  -B "$PWD:/workspace/run:rw" \
  "/scratch/$USER/ncr_work/isaac-lab_2.3.2.sif" \
  bash -c "cd /workspace/run && /workspace/isaaclab/isaaclab.sh -p scripts/render/encode_frames.py $FRAMES $OUT"
ls -lh "$OUT"
