#!/usr/bin/env bash

mkdir -p logs
sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu" install.slurm "$@"
