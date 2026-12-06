#!/usr/bin/env bash

mkdir -p logs
SUBMIT=(sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu")
read -r -a RENDER <<< "${RENDER_OPTS:---gres=gpu:l40s:1 --mem=32GB --time=01:30:00}"
case "${1:-}" in
  video|preview)
    STEP=record
    [ "$1" = "preview" ] && STEP=preview
    shift
    ID=$("${SUBMIT[@]}" --parsable --time=00:30:00 train.slurm "$STEP" "$@")
    ID="${ID%%;*}"
    echo "Submitted $STEP job $ID"
    "${SUBMIT[@]}" --dependency=afterok:"$ID" "${RENDER[@]}" train.slurm render
    ;;
  encode)
    sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu" --mail-type=END,FAIL \
      --account=torch_pr_742_tandon_advanced --cpus-per-task=4 --mem=8GB --time=00:15:00 \
      --output=logs/encode_%j.out --error=logs/encode_%j.err --wrap "bash scripts/render/encode.sh"
    ;;
  render|rtx3)
    "${SUBMIT[@]}" "${RENDER[@]}" train.slurm "$@"
    ;;
  *)
    "${SUBMIT[@]}" train.slurm "$@"
    ;;
esac
