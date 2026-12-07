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
    R=$("${SUBMIT[@]}" --export="ALL,RESULTS=$RUN" --parsable --dependency=afterok:"$ID" "${RENDER[@]}" \
      train.slurm render)
    P=$("${SUBMIT[@]}" --export="ALL,RESULTS=$RUN" --parsable --dependency=afterany:"${R%%;*}" post.slurm)
    echo "Submitted $STEP $ID -> render ${R%%;*} -> videos (CPU) ${P%%;*}; results in $RUN"
    ;;
  resume)
    [ -d "${2:-}" ] || { echo "Usage: ./train.sh resume logs/results/<date>" >&2; exit 1; }
    EXPORT=(--export="ALL,RESULTS=$2")
    E=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable train.slurm evaluate)
    R=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable "${RENDER[@]}" --dependency=afterok:"${E%%;*}" train.slurm render)
    P=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable --dependency=afterany:"${R%%;*}" post.slurm)
    echo "Submitted evaluate ${E%%;*} -> render ${R%%;*} -> graphs and videos (CPU) ${P%%;*}; results in $2"
    ;;
  post|encode)
    [ -n "${2:-}" ] || { echo "Usage: ./train.sh post logs/results/<date>" >&2; exit 1; }
    "${SUBMIT[@]}" --export="ALL,RESULTS=$2" post.slurm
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
    E=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable --time=02:00:00 --dependency=afterany:"${T%%;*}" \
      train.slurm evaluate)
    R=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable "${RENDER[@]}" --dependency=afterok:"${E%%;*}" \
      train.slurm render)
    P=$("${SUBMIT[@]}" "${EXPORT[@]}" --parsable --dependency=afterany:"${R%%;*}" post.slurm)
    echo "Submitted train ${T%%;*} -> evaluate ${E%%;*} -> render ${R%%;*} -> graphs and videos (CPU) ${P%%;*}"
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
