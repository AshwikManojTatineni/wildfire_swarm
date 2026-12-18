#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/install_%j.out
#SBATCH --error=logs/install_%j.err

set -euo pipefail

WORK="/scratch/$USER/ncr_work"
TAGS="2.3.2"
[ "${1:-}" = "render" ] && TAGS="$TAGS 3.0.0"
[ "${1:-}" = "pegasus" ] && TAGS=""

export APPTAINER_CACHEDIR="$WORK/apptainer-cache"
unset SINGULARITY_CACHEDIR
NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
export APPTAINER_TMPDIR="$NODE_TMP/apptainer-$SLURM_JOB_ID"
mkdir -p "$WORK" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR" "$WORK"/*.sif.part' EXIT
df -h "$APPTAINER_TMPDIR" "$WORK"

for TAG in $TAGS; do
  SIF_IMAGE="$WORK/isaac-lab_$TAG.sif"
  if [ ! -f "$SIF_IMAGE" ]; then
    apptainer build --mksquashfs-args "-mem 8G -processors ${SLURM_CPUS_PER_TASK:-10}"       "$SIF_IMAGE.part" "docker://nvcr.io/nvidia/isaac-lab:$TAG"
    mv "$SIF_IMAGE.part" "$SIF_IMAGE"
  fi
  ls -lh "$SIF_IMAGE"
done

ASSETS="$WORK/assets/Isaac"
BASE="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac"
for f in \
  Robots/Bitcraze/Crazyflie/cf2x.usd \
  Robots/Bitcraze/Crazyflie/configuration/cf2x_robot_schema.usd; do
  [ -s "$ASSETS/$f" ] || curl -fsSL --create-dirs -o "$ASSETS/$f" "$BASE/$f"
done
USDENV="$WORK/usdenv"
[ -x "$USDENV/bin/python" ] || { python3 -m venv "$USDENV" && "$USDENV/bin/pip" install -q "usd-core>=24,<27"; }
"$USDENV/bin/python" scripts/fetch_usd.py "$BASE" Robots/NVIDIA/NovaCarter/nova_carter.usd "$ASSETS"
ls -lh "$ASSETS/Robots/NVIDIA/NovaCarter/nova_carter.usd" "$ASSETS/Robots/Bitcraze/Crazyflie/cf2x.usd"

LARIAD="$WORK/assets/lariad"
LARIAD_COMMIT=69640cf19eec1d90214ed4a3615788dd5dc1e3c4
if [ "$(git -C "$LARIAD" rev-parse HEAD 2>/dev/null)" != "$LARIAD_COMMIT" ]; then
  rm -rf "$LARIAD"
  git clone --filter=blob:none --no-checkout https://github.com/LARIAD/Offroad-Nav.git "$LARIAD"
  git -C "$LARIAD" sparse-checkout set --no-cone '/terrain.generator/data/' '!/terrain.generator/data/textures/*_8k.exr'
  git -C "$LARIAD" checkout -q "$LARIAD_COMMIT"
fi
du -sh "$LARIAD/terrain.generator/data"

if [ "${1:-}" = "pegasus" ]; then
  BASE_SIF="$WORK/isaac-sim_6.2.0.sif"
  if [ ! -f "$BASE_SIF" ]; then
    apptainer build --mksquashfs-args "-mem 8G -processors ${SLURM_CPUS_PER_TASK:-10}" "$BASE_SIF.part"       docker://nvcr.io/nvidia/isaac-sim:6.2.0
    mv "$BASE_SIF.part" "$BASE_SIF"
  fi
  PEG_SIF="$WORK/isaac_pegasus62.sif"
  if [ ! -f "$PEG_SIF" ]; then
    apptainer build --fakeroot --build-arg BASE_SIF="$BASE_SIF"       --build-arg PORT_DIR="$SLURM_SUBMIT_DIR/containers/pegasus_port" "$PEG_SIF.part" containers/isaac_pegasus.def
    mv "$PEG_SIF.part" "$PEG_SIF"
  fi
  ls -lh "$PEG_SIF"
  ASSETS62="$WORK/assets62/Isaac"
  BASE62="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac"
  "$USDENV/bin/python" scripts/fetch_usd.py "$BASE62" Robots/NVIDIA/NovaCarter/nova_carter.usd "$ASSETS62"
  ls -lh "$ASSETS62/Robots/NVIDIA/NovaCarter/nova_carter.usd"
fi
