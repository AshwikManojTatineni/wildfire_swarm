#!/bin/bash

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96GB
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:l40s:1
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/pegasus_%j.out
#SBATCH --error=logs/pegasus_%j.err

set -euo pipefail

WHAT="${1:-dijkstra}"
[ "$#" -gt 0 ] && shift
PARALLEL="${PARALLEL:-4}"
CLASSICAL="apf harmonic dijkstra dijkstra_rvo dwa prm boids consensus"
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

CKPT=""
if [[ " $* " != *" --checkpoint "* ]]; then
  CKPT=$(ls -t "$PROJECT_DIR"/logs/skrl/ncr_swarm/*/checkpoints/best_agent.pt 2>/dev/null | head -1 || true)
  CKPT="${CKPT#"$PROJECT_DIR"/}"
fi
case "$WHAT" in
  all) METHODS="policy $CLASSICAL" ;;
  classical) METHODS="$CLASSICAL" ;;
  *) METHODS="${WHAT//,/ }" ;;
esac
RUN=()
for m in $METHODS; do
  if [ "$m" = policy ] && [ -z "$CKPT" ] && [[ " $* " != *" --checkpoint "* ]]; then
    echo "No trained checkpoint under logs/skrl/ncr_swarm; skipping the policy" >&2
    continue
  fi
  RUN+=("$m")
done
[ "${#RUN[@]}" -gt 0 ] || { echo "Nothing to run" >&2; exit 1; }

NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
CACHE_ROOT="$NODE_TMP/isaac62-$SLURM_JOB_ID"
trap 'kill $(jobs -p) 2>/dev/null || true; rm -rf "$CACHE_ROOT"' EXIT

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
  > "$PROJECT_DIR/logs/gpu_${SLURM_JOB_ID}.csv" 2>/dev/null &
MONITOR=$!
apptainer inspect "$SIF_IMAGE" | grep -E "pegasus|base" || true
git -C "$PROJECT_DIR" rev-parse HEAD > "$PROJECT_DIR/$RESULTS/commit.txt" 2>/dev/null || true
echo "$0 $WHAT $* (methods: ${RUN[*]}; $PARALLEL at a time; checkpoint ${CKPT:--})" > "$PROJECT_DIR/$RESULTS/command.txt"
cat "$PROJECT_DIR/$RESULTS/command.txt"

in_container() {
  local cache="$1"
  shift
  for d in main computecache logs config data pkg hub kit/cache kit/data tmp vartmp home; do mkdir -p "$cache/$d"; done
  apptainer exec --nv --containall --cleanenv --writable-tmpfs --home "$cache/home:/home/$USER" \
    --env ACCEPT_EULA=Y --env PRIVACY_CONSENT=N --env PYTHONUNBUFFERED=1 \
    --env WARP_CACHE_PATH=/isaac-sim/.cache/warp \
    --env NCR_ASSET_ROOT=/workspace/assets/Isaac \
    --env NCR_LARIAD_ROOT=/workspace/lariad \
    --env PYTHONPATH=/opt/PegasusSimulator/extensions/pegasus.simulator \
    -B "$cache/main:/isaac-sim/.cache:rw" \
    -B "$cache/computecache:/isaac-sim/.nv/ComputeCache:rw" \
    -B "$cache/logs:/isaac-sim/.nvidia-omniverse/logs:rw" \
    -B "$cache/config:/isaac-sim/.nvidia-omniverse/config:rw" \
    -B "$cache/data:/isaac-sim/.local/share/ov/data:rw" \
    -B "$cache/pkg:/isaac-sim/.local/share/ov/pkg:rw" \
    -B "$cache/hub:/var/cache/hub:rw" \
    -B "$cache/kit/cache:/isaac-sim/kit/cache:rw" \
    -B "$cache/kit/data:/isaac-sim/kit/data:rw" \
    -B "$cache/tmp:/tmp:rw" \
    -B "$cache/vartmp:/var/tmp:rw" \
    -B "$PROJECT_DIR:/workspace/run:rw" \
    -B "$ASSET_DIR:/workspace/assets:ro" \
    -B "$LARIAD_DIR:/workspace/lariad:ro" \
    "$SIF_IMAGE" bash -c "cd /workspace/run && $*"
}

run_method() {
  local m="$1" extra="" start=$SECONDS
  shift
  [ "$m" = policy ] && [ -n "$CKPT" ] && extra="--checkpoint '$CKPT'"
  rm -f "$PROJECT_DIR/$RESULTS/error_$m.txt"
  in_container "$CACHE_ROOT/$m" "/isaac-sim/python.sh scripts/pegasus/swarm_pegasus.py --method '$m' \
    --seed '${SEED:-0}' --out '$RESULTS' $extra $*" > "$PROJECT_DIR/$RESULTS/log_$m.txt" 2>&1 || true
  cp "$CACHE_ROOT/$m"/kit/data/Kit/*/*/*.py.txt "$PROJECT_DIR/$RESULTS/" 2>/dev/null || true
  rm -rf "${CACHE_ROOT:?}/$m"
  if [ -f "$PROJECT_DIR/$RESULTS/pegasus_$m.json" ]; then
    echo "[PEGASUS] $m done in $(( (SECONDS - start) / 60 )) min"
  else
    echo "[PEGASUS] $m FAILED after $(( (SECONDS - start) / 60 )) min; see $RESULTS/error_$m.txt and log_$m.txt" >&2
    tail -n 20 "$PROJECT_DIR/$RESULTS/error_$m.txt" >&2 2>/dev/null || tail -n 20 "$PROJECT_DIR/$RESULTS/log_$m.txt" >&2
  fi
}

running() { jobs -rp | grep -vx "$MONITOR" | wc -l; }

for m in "${RUN[@]}"; do
  while [ "$(running)" -ge "$PARALLEL" ]; do wait -n || true; done
  echo "[PEGASUS] start $m"
  run_method "$m" "$@" &
  sleep 20
done
while [ "$(running)" -gt 0 ]; do wait -n || true; done
kill "$MONITOR" 2>/dev/null || true

in_container "$CACHE_ROOT/table" "/isaac-sim/python.sh scripts/eval/pegasus_table.py '$RESULTS'" || true
DONE=0
for m in "${RUN[@]}"; do [ -f "$PROJECT_DIR/$RESULTS/pegasus_$m.json" ] && DONE=$((DONE + 1)); done
echo "$DONE of ${#RUN[@]} methods finished; results in $PROJECT_DIR/$RESULTS"
[ "$DONE" -gt 0 ] || exit 1
