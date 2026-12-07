#!/usr/bin/env bash

mkdir -p logs
SUBMIT=(sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu")
read -r -a RENDER <<< "${RENDER_OPTS:---gres=gpu:l40s:1 --mem=32GB --time=02:00:00}"
case "${1:-}" in
  video|preview)
    STEP=record
    [ "$1" = "preview" ] && STEP=preview
    shift
    ID=$("${SUBMIT[@]}" --parsable --time=00:45:00 train.slurm "$STEP" "$@")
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
  ""|train)
    [ "${1:-}" = "train" ] && shift
    ID=$("${SUBMIT[@]}" --parsable train.slurm train "$@")
    ID="${ID%%;*}"
    echo "Submitted training job $ID; the policy vs classical comparison runs after it"
    "${SUBMIT[@]}" --dependency=afterok:"$ID" train.slurm compare
    ;;
  *)
    "${SUBMIT[@]}" train.slurm "$@"
    ;;
esac
