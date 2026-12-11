#!/usr/bin/env bash

mkdir -p logs
SUBMIT=(sbatch --job-name="ncr_${USER}" --mail-user="${USER}@nyu.edu")
read -r -a RENDER <<< "${RENDER_OPTS:---gres=gpu:l40s:1 --mem=32GB --time=02:00:00}"

evaluate_chain() {
  local run="$1" dep="$2" ids=() id render=""
  local export=(--export="ALL,RESULTS=$run")
  for _ in 1 2 3; do
    id=$("${SUBMIT[@]}" "${export[@]}" --parsable ${dep:+--dependency=afterany:$dep} train.slurm evaluate)
    dep="${id%%;*}"
    ids+=("$dep")
  done
  if [ "${3:-}" != "norender" ]; then
    id=$("${SUBMIT[@]}" "${export[@]}" --parsable "${RENDER[@]}" --dependency=afterany:"$dep" train.slurm render)
    render="${id%%;*}"
    dep="$render"
  fi
  id=$("${SUBMIT[@]}" "${export[@]}" --parsable --dependency=afterany:"$dep" post.slurm)
  echo "Submitted evaluate ${ids[*]} -> render ${render:-skipped} -> graphs and videos (CPU) ${id%%;*}"
  echo "Everything lands in $run"
}

pegasus_chain() {
  local run="$1/pegasus" dep="$2" ids=() id m
  shift 2
  mkdir -p "$run"
  for m in policy apf harmonic dijkstra dijkstra_rvo dwa prm boids consensus; do
    if [ "$m" = policy ] && [ -z "$dep" ] && ! ls logs/skrl/ncr_swarm/*/checkpoints/best_agent.pt >/dev/null 2>&1; then
      echo "No trained checkpoint yet; Pegasus comparison runs the classical methods only"
      continue
    fi
    id=$("${SUBMIT[@]}" --export="ALL,RESULTS=$run" --parsable ${dep:+--dependency=afterany:$dep} pegasus.slurm "$m" "$@")
    dep="${id%%;*}"
    ids+=("$dep")
  done
  echo "Submitted Pegasus runs one after another: ${ids[*]}"
  echo "Table and chart update after each run: $run/pegasus_comparison.md and .png"
}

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
    evaluate_chain "$2" "" "${3:-}"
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
    T=$("${SUBMIT[@]}" --export="ALL,RESULTS=$RUN" --parsable train.slurm train "$@")
    echo "Submitted train ${T%%;*}"
    evaluate_chain "$RUN" "${T%%;*}"
    read -r -a PEG <<< "${PEGASUS_ARGS:-}"
    pegasus_chain "$RUN" "${T%%;*}" "${PEG[@]}"
    ;;
  pegasus)
    shift
    RUN="logs/results/$(date +%Y-%m-%d_%H-%M-%S)"
    [ -d "${1:-}" ] && { RUN="$1"; shift; }
    pegasus_chain "$RUN" "" "$@"
    ;;
  train)
    shift
    "${SUBMIT[@]}" train.slurm train "$@"
    ;;
  *)
    "${SUBMIT[@]}" train.slurm "$@"
    ;;
esac
