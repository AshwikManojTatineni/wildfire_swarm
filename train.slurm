#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=20GB
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

set -euo pipefail


MODE="${1:-train}"
[ "$#" -gt 0 ] && shift
export APPTAINERENV_TRAIN_ARGS="$*"
export APPTAINERENV_MODE="$MODE"
export APPTAINERENV_TASK="Isaac-NCR-Swarm-Direct-v0"
RESULTS="${RESULTS:-logs/results/job_${SLURM_JOB_ID}}"
export APPTAINERENV_RESULTS="$RESULTS"
mkdir -p "${SLURM_SUBMIT_DIR}/${RESULTS}"

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
SIF_IMAGE="/scratch/$USER/ncr_work/isaac-lab_2.3.2.sif"
{ [ "$MODE" = "render" ] || [ "$MODE" = "rtx3" ]; } && SIF_IMAGE="/scratch/$USER/ncr_work/isaac-lab_3.0.0.sif"
[ -f "$SIF_IMAGE" ] || { echo "Missing $SIF_IMAGE; run ./install.sh (or ./install.sh render for 3.0.0) first." >&2; exit 1; }
ASSET_DIR="/scratch/$USER/ncr_work/assets"
[ -d "$ASSET_DIR/Isaac" ] || { echo "Robot models missing in $ASSET_DIR; run ./install.sh first." >&2; exit 1; }

DOCKER_ISAACSIM_ROOT_PATH="/isaac-sim"
DOCKER_USER_HOME="/root"

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
CACHE_ROOT="${NODE_TMP}/docker-isaac-sim-$SLURM_JOB_ID"
mkdir -p \
  "${CACHE_ROOT}/cache/kit" \
  "${CACHE_ROOT}/cache/ov" \
  "${CACHE_ROOT}/cache/pip" \
  "${CACHE_ROOT}/cache/glcache" \
  "${CACHE_ROOT}/cache/computecache" \
  "${CACHE_ROOT}/cache/warp" \
  "${CACHE_ROOT}/tmp" \
  "${CACHE_ROOT}/logs" \
  "${CACHE_ROOT}/data" \
  "${CACHE_ROOT}/documents" \
  "${CACHE_ROOT}/kit-data"

export APPTAINER_TMPDIR="${NODE_TMP}"
export APPTAINER_CACHEDIR="${NODE_TMP}/apptainer-cache"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \
  > "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv" 2>/dev/null &
GPU_LOG=$!
trap 'kill $GPU_LOG 2>/dev/null || true' EXIT
if { [ "$MODE" = "render" ] || [ "$MODE" = "rtx3" ]; } && nvidia-smi --query-gpu=name --format=csv,noheader | grep -qE "A100|H100|H200|B200"; then
  echo "$MODE renders with RTX and needs an RT-core GPU (L4, L40S, RTX 6000); this node has none." >&2
  exit 1
fi

apptainer exec \
  --nv --containall \
  --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=N --env PYTHONUNBUFFERED=1 \
  --env NCR_ASSET_ROOT=/workspace/assets/Isaac \
  --env NCR_LARIAD_ROOT=/workspace/assets/lariad/terrain.generator/data \
  --env WARP_CACHE_PATH=${DOCKER_USER_HOME}/.cache/warp \
  -B "${CACHE_ROOT}/cache/warp:${DOCKER_USER_HOME}/.cache/warp:rw" \
  -B "${CACHE_ROOT}/tmp:/tmp:rw" \
  -B "${CACHE_ROOT}/kit-data:${DOCKER_ISAACSIM_ROOT_PATH}/kit/data:rw" \
  -B "${CACHE_ROOT}/cache/kit:${DOCKER_ISAACSIM_ROOT_PATH}/kit/cache:rw" \
  -B "${CACHE_ROOT}/cache/ov:${DOCKER_USER_HOME}/.cache/ov:rw" \
  -B "${CACHE_ROOT}/cache/pip:${DOCKER_USER_HOME}/.cache/pip:rw" \
  -B "${CACHE_ROOT}/cache/glcache:${DOCKER_USER_HOME}/.cache/nvidia/GLCache:rw" \
  -B "${CACHE_ROOT}/cache/computecache:${DOCKER_USER_HOME}/.nv/ComputeCache:rw" \
  -B "${CACHE_ROOT}/logs:${DOCKER_USER_HOME}/.nvidia-omniverse/logs:rw" \
  -B "${CACHE_ROOT}/data:${DOCKER_USER_HOME}/.local/share/ov/data:rw" \
  -B "${CACHE_ROOT}/documents:${DOCKER_USER_HOME}/Documents:rw" \
  -B "${PROJECT_DIR}:/workspace/run:rw" \
  -B "${ASSET_DIR}:/workspace/assets:ro" \
  "${SIF_IMAGE}" bash -lc '
set -euo pipefail
cd /workspace/run
ISAACLAB=/workspace/isaaclab/isaaclab.sh
sim() {
  local start=$SECONDS rc=0
  $ISAACLAB -p "$@" || rc=$?
  if [ "$rc" -ne 0 ] && [ $((SECONDS - start)) -lt 180 ]; then
    echo "Isaac Sim crashed at startup (exit $rc); trying once more" >&2
    rc=0; $ISAACLAB -p "$@" || rc=$?
  fi
  return "$rc"
}

export PYTHONPATH="/workspace/run/source/narrow_corridor_robot${PYTHONPATH:+:$PYTHONPATH}"
$ISAACLAB -p -m pip install --no-deps --no-build-isolation -e /workspace/run/source/narrow_corridor_robot \
  || echo "pip install skipped; using PYTHONPATH"

if [ "$MODE" = "smoke" ]; then
  sim scripts/skrl/play.py --task "$TASK" --random --num_envs 2048 --steps 600 --headless
elif [ "$MODE" = "rtx3" ]; then
  sim scripts/render/rtx_probe.py --out logs/rtx_probe
elif [ "$MODE" = "preview" ]; then
  sim scripts/skrl/play.py --task "$TASK" --random --num_envs 16 --steps 300 --record "$RESULTS/replay.npz" \
    --headless $TRAIN_ARGS
elif [ "$MODE" = "record" ]; then
  sim scripts/skrl/play.py --task "$TASK" --algorithm MAPPO --num_envs 16 --steps 900 \
    --record "$RESULTS/replay.npz" --headless $TRAIN_ARGS
elif [ "$MODE" = "compare" ] || [ "$MODE" = "evaluate" ]; then
  if [ "$MODE" = "evaluate" ] && [ ! -f "$RESULTS/replay.npz" ]; then
    timeout -k 60 20m $ISAACLAB -p scripts/skrl/play.py --task "$TASK" --algorithm MAPPO --num_envs 16 \
      --steps 900 --record "$RESULTS/replay.npz" --headless \
      || echo "Policy recording failed or passed 20 min; comparing anyway" >&2
  fi
  shopt -s nullglob
  RUNS=("$RESULTS"/comparison/runs/*.json)
  shopt -u nullglob
  if [ "${#RUNS[@]}" -ge 9 ]; then
    echo "All 9 methods already compared in $RESULTS; nothing to do"
  else
    sim scripts/eval/compare.py --task "$TASK" --headless --results "$RESULTS" --no_post $TRAIN_ARGS
  fi
elif [ "$MODE" = "render" ]; then
  [ -f "$RESULTS/replay.npz" ] || { echo "No $RESULTS/replay.npz to render" >&2; exit 1; }
  sim scripts/render/render_replay.py --replay "$RESULTS/replay.npz" --out "$RESULTS/swarm.mp4"
else
  sim scripts/skrl/train.py --task "$TASK" --algorithm MAPPO --headless $TRAIN_ARGS
fi
'

cp "${CACHE_ROOT}"/kit-data/Kit/Isaac-Sim/*/*.py.txt "${PROJECT_DIR}/logs/" 2>/dev/null \
  && echo "Isaac Sim crash traces copied to logs/*.py.txt" >&2 || true
rm -rf "${CACHE_ROOT}"
kill $GPU_LOG 2>/dev/null || true
awk -F', ' 'NR > 1 { gsub(/ %/, "", $2); s += $2; n++ } END { if (n) printf "Mean GPU use %.0f %% over %d min\n", s / n, n }' \
  "${SLURM_SUBMIT_DIR}/logs/gpu_${SLURM_JOB_ID}.csv" || true
echo "Saved to ${PROJECT_DIR}/${RESULTS}; graphs and videos come from the CPU job (post.slurm)."
