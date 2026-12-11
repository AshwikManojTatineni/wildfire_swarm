#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32GB
#SBATCH --time=01:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/pegasus_%j.out
#SBATCH --error=logs/pegasus_%j.err

set -euo pipefail

METHOD="${1:-dijkstra}"
[ "$#" -gt 0 ] && shift
WORK="/scratch/$USER/ncr_work"
SIF_IMAGE="$WORK/isaac_pegasus62.sif"
ASSET_DIR="$WORK/assets62"
LARIAD_DIR="$WORK/assets/lariad/terrain.generator/data"
[ -f "$SIF_IMAGE" ] || { echo "Missing $SIF_IMAGE; run ./install.sh pegasus first." >&2; exit 1; }
[ -d "$LARIAD_DIR" ] || { echo "LARIAD forest models missing at $LARIAD_DIR; run ./install.sh." >&2; exit 1; }
[ -s "$ASSET_DIR/Isaac/Robots/NVIDIA/NovaCarter/nova_carter.usd" ] || { echo "Nova Carter missing; run ./install.sh pegasus." >&2; exit 1; }

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
RESULTS="${RESULTS:-logs/results/pegasus_${SLURM_JOB_ID}}"
mkdir -p "$PROJECT_DIR/$RESULTS"
if [ "$METHOD" = "policy" ] && [[ " $* " != *" --checkpoint "* ]]; then
  CKPT=$(ls -t "$PROJECT_DIR"/logs/skrl/ncr_swarm/*/checkpoints/best_agent.pt 2>/dev/null | head -1 || true)
  [ -n "$CKPT" ] || { echo "No trained checkpoint under logs/skrl/ncr_swarm; run ./train.sh train first." >&2; exit 1; }
  set -- "$@" --checkpoint "${CKPT#"$PROJECT_DIR"/}"
fi
NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
CACHE="$NODE_TMP/isaac62-$SLURM_JOB_ID"
for d in main computecache logs config data pkg hub kit/cache kit/data tmp vartmp home; do mkdir -p "$CACHE/$d"; done
trap 'rm -rf "$CACHE"' EXIT

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
apptainer inspect "$SIF_IMAGE" | grep -E "pegasus|base" || true
git -C "$PROJECT_DIR" rev-parse HEAD > "$PROJECT_DIR/$RESULTS/commit.txt" 2>/dev/null || true
echo "$0 $METHOD $*" > "$PROJECT_DIR/$RESULTS/command.txt"

apptainer exec --nv --containall --cleanenv --writable-tmpfs --home "$CACHE/home:/home/$USER" \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=N --env PYTHONUNBUFFERED=1 \
  --env WARP_CACHE_PATH=/isaac-sim/.cache/warp \
  --env NCR_ASSET_ROOT=/workspace/assets/Isaac \
  --env NCR_LARIAD_ROOT=/workspace/lariad \
  --env PYTHONPATH=/opt/PegasusSimulator/extensions/pegasus.simulator \
  -B "$CACHE/main:/isaac-sim/.cache:rw" \
  -B "$CACHE/computecache:/isaac-sim/.nv/ComputeCache:rw" \
  -B "$CACHE/logs:/isaac-sim/.nvidia-omniverse/logs:rw" \
  -B "$CACHE/config:/isaac-sim/.nvidia-omniverse/config:rw" \
  -B "$CACHE/data:/isaac-sim/.local/share/ov/data:rw" \
  -B "$CACHE/pkg:/isaac-sim/.local/share/ov/pkg:rw" \
  -B "$CACHE/hub:/var/cache/hub:rw" \
  -B "$CACHE/kit/cache:/isaac-sim/kit/cache:rw" \
  -B "$CACHE/kit/data:/isaac-sim/kit/data:rw" \
  -B "$CACHE/tmp:/tmp:rw" \
  -B "$CACHE/vartmp:/var/tmp:rw" \
  -B "$PROJECT_DIR:/workspace/run:rw" \
  -B "$ASSET_DIR:/workspace/assets:ro" \
  -B "$LARIAD_DIR:/workspace/lariad:ro" \
  "$SIF_IMAGE" bash -c "cd /workspace/run && rc=0 && /isaac-sim/python.sh scripts/pegasus/swarm_pegasus.py \
    --method '$METHOD' --out '$RESULTS' $* || rc=\$?; /isaac-sim/python.sh scripts/eval/pegasus_table.py '$RESULTS' || true; exit \$rc" || true

cp "$CACHE"/kit/data/Kit/*/*/*.py.txt "$PROJECT_DIR/logs/" 2>/dev/null || true
if [ ! -f "$PROJECT_DIR/$RESULTS/pegasus_$METHOD.json" ]; then
  echo "No metrics written; see $RESULTS/error_$METHOD.txt and this job's .err" >&2
  cat "$PROJECT_DIR/$RESULTS/error_$METHOD.txt" >&2 2>/dev/null || true
  exit 1
fi
echo "Saved to $PROJECT_DIR/$RESULTS"
