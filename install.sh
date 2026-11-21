#!/usr/bin/env bash
mkdir -p logs
sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu" install.slurm "$@"
cd /scratch/$USER || exit 1
[ -d Nvidia-Isaac-Sim-Procedual-Forest-Generator ] || git clone https://github.com/joevento/Nvidia-Isaac-Sim-Procedual-Forest-Generator.git
git -C Nvidia-Isaac-Sim-Procedual-Forest-Generator -c advice.detachedHead=false checkout -q 9e5fcbe3fd11974f7b72f1781d522ae6e2b8734d
