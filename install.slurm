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
SIF_IMAGE="$WORK/isaac-lab_2.3.2.sif"

export APPTAINER_CACHEDIR="$WORK/apptainer-cache"
unset SINGULARITY_CACHEDIR
NODE_TMP="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
export APPTAINER_TMPDIR="$NODE_TMP/apptainer-$SLURM_JOB_ID"
mkdir -p "$WORK" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
trap 'rm -rf "$APPTAINER_TMPDIR" "$SIF_IMAGE.part"' EXIT
df -h "$APPTAINER_TMPDIR" "$WORK"

if [ ! -f "$SIF_IMAGE" ]; then
  apptainer build --mksquashfs-args "-mem 8G -processors ${SLURM_CPUS_PER_TASK:-10}"     "$SIF_IMAGE.part" docker://nvcr.io/nvidia/isaac-lab:2.3.2
  mv "$SIF_IMAGE.part" "$SIF_IMAGE"
fi
ls -lh "$SIF_IMAGE"
