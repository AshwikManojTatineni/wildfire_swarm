#!/bin/bash

#SBATCH --requeue
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=20GB
#SBATCH --time=04:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --account=torch_pr_742_tandon_advanced
#SBATCH --output=logs/install_%j.out
#SBATCH --error=logs/install_%j.err

set -euo pipefail

# -------------------------------
# Hardcode your cluster paths
# -------------------------------
PROJECT_DIR="${SLURM_SUBMIT_DIR}"
WORK="/scratch/$USER/ncr_work"
SIF_DIR="$WORK/sif"
ASSETS="$WORK/assets"
FOREST_SRC="/scratch/$USER/Nvidia-Isaac-Sim-Procedual-Forest-Generator"   # cloned by install.sh

export APPTAINER_CACHEDIR="$WORK/apptainer-cache"
export APPTAINER_TMPDIR="$WORK/tmp/$SLURM_JOB_ID"
mkdir -p "$SIF_DIR" "$ASSETS" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"

cd "$PROJECT_DIR"

# Isaac Sim 5.1.0 base image
if [ ! -f "$SIF_DIR/isaac-sim_5.1.0.sif" ]; then
  apptainer pull "$SIF_DIR/isaac-sim_5.1.0.sif" docker://nvcr.io/nvidia/isaac-sim:5.1.0
fi

# Isaac Sim + Pegasus v5.1.0 image
if [ ! -f "$SIF_DIR/isaac_pegasus.sif" ]; then
  apptainer build --fakeroot --build-arg BASE_SIF="$SIF_DIR/isaac-sim_5.1.0.sif" \
    "$SIF_DIR/isaac_pegasus.sif" containers/isaac_pegasus.def
fi

# ROS 2 Humble image
if [ ! -f "$SIF_DIR/humble_ws.sif" ]; then
  apptainer build --fakeroot "$SIF_DIR/humble_ws.sif" containers/humble_ws.def
fi

# Forest + Nova Carter assets
apptainer exec --containall --cleanenv \
  --env PYTHONPATH=/workspace/src/source/narrow_corridor_robot \
  -B "$PROJECT_DIR:/workspace/src:ro" \
  -B "$ASSETS:/workspace/assets:rw" \
  -B "$FOREST_SRC:/workspace/srccache/forest_generator:ro" \
  -B "$APPTAINER_TMPDIR:/workspace/run:rw" \
  "$SIF_DIR/humble_ws.sif" python3 /workspace/src/scripts/cluster/prepare_assets.py

rm -rf "$APPTAINER_TMPDIR"
