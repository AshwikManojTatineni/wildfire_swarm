#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32GB
#SBATCH --time=01:30:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/post_%j.out
#SBATCH --error=logs/post_%j.err

set -euo pipefail

RESULTS="${RESULTS:?set RESULTS=logs/results/<date>}"
WORK="/scratch/$USER/ncr_work"
SIF_IMAGE="$WORK/isaac-lab_2.3.2.sif"
PYLIB="$WORK/pylib"
mkdir -p "$PYLIB" "$WORK/tmp"
export APPTAINER_TMPDIR="${SLURM_TMPDIR:-$WORK/tmp}"

apptainer exec --containall --env PYTHONUNBUFFERED=1 --env RESULTS="$RESULTS" \
  -B "${SLURM_SUBMIT_DIR}:/workspace/run:rw" -B "$PYLIB:/workspace/pylib:rw" -B "$WORK/tmp:/tmp:rw" \
  "$SIF_IMAGE" bash -c '
set -uo pipefail
cd /workspace/run
PY="/workspace/isaaclab/isaaclab.sh -p"
export PYTHONPATH=/workspace/pylib
$PY -c "import matplotlib, moviepy" 2>/dev/null || $PY -m pip install --target /workspace/pylib matplotlib moviepy
[ -f "$RESULTS/comparison/meta.json" ] && $PY scripts/eval/compare.py --post_only --results "$RESULTS"
TITLE="Learned MAPPO policy"
case "$RESULTS" in *_preview) TITLE="Random actions" ;; esac
[ -f "$RESULTS/replay.npz" ] && $PY scripts/render/map_video.py --replay "$RESULTS/replay.npz" --out "$RESULTS/map.mp4"   --title "$TITLE"
if [ -d "$RESULTS/swarm_frames" ]; then
  $PY scripts/render/encode_frames.py "$RESULTS/swarm_frames" "$RESULTS/swarm.mp4" && rm -rf "$RESULTS/swarm_frames"
fi
true
'
echo "Results in ${SLURM_SUBMIT_DIR}/${RESULTS}:"
find "${SLURM_SUBMIT_DIR}/${RESULTS}" -maxdepth 2 \( -name "*.mp4" -o -name "*.png" -o -name "*.md" -o -name "*.csv" \) \
  -print 2>/dev/null | sort || true
