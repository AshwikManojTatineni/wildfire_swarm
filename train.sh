#!/usr/bin/env bash

mkdir -p logs
EXTRA=()
if [ "${1:-}" = "play" ]; then
  read -r -a EXTRA <<< "${RENDER_OPTS:---partition=g2-standard-12 --mem=32GB --time=00:30:00}"
fi
sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu" "${EXTRA[@]}" train.slurm "$@"
