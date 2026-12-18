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
    mkdir -p "$RUN/pegasus"
    T=$("${SUBMIT[@]}" --export="ALL,RESULTS=$RUN" --parsable train.slurm train "$@")
    read -r -a PEG <<< "${PEGASUS_ARGS:-}"
    P=$("${SUBMIT[@]}" --export="ALL,RESULTS=$RUN/pegasus" --parsable pegasus.slurm classical "${PEG[@]}")
    echo "Submitted 2 jobs, running side by side:"
    echo "  ${T%%;*}  MAPPO policy training (Isaac Lab)"
    echo "  ${P%%;*}  all 8 classical methods in one Pegasus job (${PARALLEL:-4} Isaac Sim processes at a time)"
    echo "Results in $RUN. When training is done, add the policy to the same table with:"
    echo "  ./train.sh pegasus $RUN policy"
    ;;
  pegasus)
    shift
    RUN="logs/results/$(date +%Y-%m-%d_%H-%M-%S)_pegasus"
    [ -d "${1:-}" ] && { RUN="$1/pegasus"; shift; }
    WHAT=all
    case "${1:-}" in all|classical|policy|apf*|harmonic*|dijkstra*|dwa*|prm*|boids*|consensus*) WHAT="$1"; shift ;; esac
    mkdir -p "$RUN"
    ID=$("${SUBMIT[@]}" --export="ALL,RESULTS=$RUN" --parsable pegasus.slurm "$WHAT" "$@")
    echo "Submitted one Pegasus job ${ID%%;*} ($WHAT, ${PARALLEL:-4} methods at a time); results in $RUN"
    ;;
  train)
    shift
    "${SUBMIT[@]}" train.slurm train "$@"
    ;;
  *)
    "${SUBMIT[@]}" train.slurm "$@"
    ;;
esac
