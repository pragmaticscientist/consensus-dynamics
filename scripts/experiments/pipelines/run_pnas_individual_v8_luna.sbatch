#!/usr/bin/env bash
#SBATCH --job-name=pnas-v8-luna
#SBATCH --partition=cpucourt
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
set -euo pipefail

PROJECT_DIR="${AMOS_PROJECT_DIR:-$PWD}"
RUNNER_PYTHON="${AMOS_RUNNER_PYTHON:-$PROJECT_DIR/.venv/bin/python}"
STAGE="${1:?usage: run_pnas_individual_v8_luna.sbatch STAGE TAG MAX_COST MAX_GAME_COST [BASELINE_LEDGER_ROOT] [OUTPUT_ROOT]}"
TAG="${2:?missing V8 campaign tag}"
MAX_COST="${3:?missing stage cost ceiling}"
MAX_GAME_COST="${4:?missing per-game cost ceiling}"
BASELINE_LEDGER_ROOT="${5:-${AMOS_PNAS_V8_BASELINE_LEDGER_ROOT:-}}"
OUTPUT_ROOT="${6:-${AMOS_PNAS_V8_OUTPUT_ROOT:-}}"

case "$STAGE" in
    baseline|baseline-remaining) ;;
    *) echo "unsupported PNAS V8 stage: $STAGE" >&2; exit 2 ;;
esac
if [[ "$STAGE" == baseline-remaining && -z "$BASELINE_LEDGER_ROOT" ]]; then
    echo "baseline-remaining requires the original baseline ledger root" >&2
    exit 2
fi

cd "$PROJECT_DIR"
runner_args=(
    --stage "$STAGE"
    --campaign-tag "$TAG"
    --max-cost-usd "$MAX_COST"
    --max-cost-per-game-usd "$MAX_GAME_COST"
    --job-id "${SLURM_JOB_ID:?expected Slurm job ID}"
)
if [[ -n "$BASELINE_LEDGER_ROOT" ]]; then
    runner_args+=(--baseline-ledger-root "$BASELINE_LEDGER_ROOT")
fi
if [[ -n "$OUTPUT_ROOT" ]]; then
    runner_args+=(--output-root "$OUTPUT_ROOT")
fi


# Recheck the exact schedule and any parent ledger on the allocated CPU node.
# This step is write-free and never loads credentials or contacts the API.
"$RUNNER_PYTHON" -m scripts.experiments.pipelines.run_pnas_individual_v8_luna \
    "${runner_args[@]}" --preflight

exec "$RUNNER_PYTHON" -m scripts.experiments.pipelines.run_pnas_individual_v8_luna \
    "${runner_args[@]}"
