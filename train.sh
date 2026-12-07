#!/usr/bin/env bash

mkdir -p logs
SUBMIT=(sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu")
read -r -a RENDER <<< "${RENDER_OPTS:---gres=gpu:l40s:1 --mem=32GB --time=02:00:00}"
case "${1:-}" in
  video|preview)
    STEP=record
    [ "$1" = "preview" ] && STEP=preview
    shift
    RUN="logs/results/$(date +%Y-%m-%d_%H-%M-%S)_$STEP"
    mkdir -p "$RUN"
    ID=$("${SUBMIT[@]}" --export="ALL,RESULTS=$RUN" --parsable --time=00:45:00 train.slurm "$STEP" "$@")
    ID="${ID%%;*}"
    echo "Submitted $STEP job $ID; videos land in $RUN"
    "${SUBMIT[@]}" --export="ALL,RESULTS=$RUN" --dependency=afterok:"$ID" "${RENDER[@]}" train.slurm render
    ;;
  encode)
    sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu" --mail-type=END,FAIL \
      --account=torch_pr_742_tandon_advanced --cpus-per-task=4 --mem=8GB --time=00:15:00 \
      --output=logs/encode_%j.out --error=logs/encode_%j.err \
      --wrap "bash scripts/render/encode.sh ${2:+$2/swarm_frames $2/swarm.mp4}"
    ;;
  render|rtx3)
    "${SUBMIT[@]}" "${RENDER[@]}" train.slurm "$@"
    ;;
  ""|all)
    [ "${1:-}" = "all" ] && shift
    RUN="logs/results/$(date +%Y-%m-%d_%H-%M-%S)"
    mkdir -p "$RUN"
    EXPORT=(--export="ALL,RESULTS=$RUN")
    T=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable train.slurm train "$@")
    E=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable --time=03:00:00 --dependency=afterany:"${T%%;*}" \
      train.slurm evaluate)
    R=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable "${RENDER[@]}" --dependency=afterok:"${E%%;*}" \
      train.slurm render)
    echo "Submitted train ${T%%;*} -> evaluate ${E%%;*} -> render ${R%%;*}"
    echo "Everything lands in $RUN"
    ;;
  train)
    shift
    "${SUBMIT[@]}" train.slurm train "$@"
    ;;
  *)
    "${SUBMIT[@]}" train.slurm "$@"
    ;;
esac
