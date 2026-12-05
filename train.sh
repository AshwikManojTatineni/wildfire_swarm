#!/usr/bin/env bash

mkdir -p logs
EXTRA=()
if [ "${1:-}" = "play" ] || [ "${1:-}" = "rtxcheck" ] || [ "${1:-}" = "rtx3" ]; then
  read -r -a EXTRA <<< "${RENDER_OPTS:---gres=gpu:l40s:1 --mem=32GB --time=00:30:00}"
fi
sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu" "${EXTRA[@]}" train.slurm "$@"
