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
  Robots/NVIDIA/Jetbot/jetbot.usd \
  Robots/NVIDIA/Jetbot/configuration/jetbot_robot_schema.usd \
  Robots/Bitcraze/Crazyflie/cf2x.usd \
  Robots/Bitcraze/Crazyflie/configuration/cf2x_robot_schema.usd; do
  [ -s "$ASSETS/$f" ] || curl -fsSL --create-dirs -o "$ASSETS/$f" "$BASE/$f"
done
find "$ASSETS" -name "*.usd" -exec ls -lh {} +

TREES="$WORK/assets/Vegetation/Trees"
VEG="https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Vegetation/Trees"
for f in \
  Gray_Birch.usd \
  Norway_Spruce.usd \
  Douglas_Fir.usd \
  materials/Gray_Birch_Bark_Mat.mdl \
  materials/Gray_Birch_Leaves_Mat.mdl \
  materials/sprucebark_mat.mdl \
  materials/spruceneedles_v1_mat.mdl \
  materials/spruceneedles_v2_mat.mdl \
  materials/spruceneedles_v3_mat.mdl \
  materials/spruceneedles_v4_mat.mdl \
  materials/Pine_needles.mdl \
  materials/TreeBark_10.mdl \
  materials/textures/alter49_tree4_basecolor.png \
  materials/textures/alter49_tree4_normal.png \
  materials/textures/alter49_tree4_roughness.png \
  materials/textures/alter49_tree7_basecolor.png \
  materials/textures/alter49_tree7_normal.png \
  materials/textures/alter49_tree7_roughness.png \
  materials/textures/alter49_tree10_basecolor.png \
  materials/textures/alter49_tree10_normal.png \
  materials/textures/alter49_tree10_roughness.png \
  materials/textures/hollyprivet_basecolor.png \
  materials/textures/hollyprivet_normal.png \
  materials/textures/hollyprivet_roughness.png \
  materials/textures/spruceneedles_basecolor.png \
  materials/textures/spruceneedles_normal.png \
  materials/textures/spruceneedles_roughness.png \
  materials/textures/pine_needles.png; do
  [ -s "$TREES/$f" ] || curl -fsSL --create-dirs -o "$TREES/$f" "$VEG/$f"
done
du -sh "$TREES"
