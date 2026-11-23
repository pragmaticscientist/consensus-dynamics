#!/usr/bin/env bash
#SBATCH --job-name=pnas-v8-local
#SBATCH --partition=gpu
#SBATCH --gpus=h100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
set -euo pipefail

FAMILY="${1:?usage: run_pnas_individual_v8_local.sbatch FAMILY MODEL_KEY CONDITION TAG OUTPUT_ROOT [SHARD_INDEX] [SHARD_COUNT]}"
MODEL_KEY="${2:?missing registered model key}"
CONDITION="${3:-none}"
TAG="${4:?missing V8 campaign tag}"
OUTPUT_ROOT="${5:?missing V8 campaign output parent}"
SHARD_INDEX="${6:-0}"
SHARD_COUNT="${7:-1}"
DRIVER="${AMOS_PNAS_V8_DRIVER:-local}"
FORK_ELIGIBILITY="${AMOS_PNAS_V8_FORK_ELIGIBILITY:-all}"
COLLECTION_WINDOW="${AMOS_PNAS_V8_COLLECTION_WINDOW:-full}"
PROJECT_DIR="${AMOS_PROJECT_DIR:-$PWD}"

[[ "$CONDITION" == none ]] && CONDITION=""
[[ "$OUTPUT_ROOT" == /* ]] || { echo "OUTPUT_ROOT must be absolute" >&2; exit 2; }
[[ "$SHARD_INDEX" =~ ^[0-9]+$ && "$SHARD_COUNT" =~ ^[1-9][0-9]*$ ]] || {
    echo "shard index/count must be non-negative/positive integers" >&2; exit 2;
}
(( SHARD_INDEX < SHARD_COUNT )) || { echo "shard index is outside shard count" >&2; exit 2; }

case "$DRIVER" in local|controls|hybrid) ;; *) echo "unsupported V8 driver: $DRIVER" >&2; exit 2 ;; esac
case "$FORK_ELIGIBILITY" in all|focal-incorrect) ;; *) echo "unsupported V8 fork eligibility: $FORK_ELIGIBILITY" >&2; exit 2 ;; esac
case "$COLLECTION_WINDOW" in full|figure2) ;; *) echo "unsupported V8 collection window: $COLLECTION_WINDOW" >&2; exit 2 ;; esac
if [[ "$FORK_ELIGIBILITY" != all && ( "$DRIVER" != controls || "$FAMILY" != arrivals ) ]]; then
    echo "non-default V8 fork eligibility is only supported for controls:arrivals" >&2
    exit 2
fi
case "$DRIVER:$FAMILY" in
    local:scripted-mixtures|local:disclosed-mixtures|local:risk-random-mixtures|local:risk-majority-mixtures)
        SERVING_PROFILE=gemma_online_mixture_h100_serial_v1
        MAX_PARALLEL_GAMES=1
        ;;
    controls:fixed-shadow|controls:belief-probes|controls:rationale-probes|hybrid:gemma-luna-mixtures)
        SERVING_PROFILE=gemma_online_mixture_h100_serial_v1
        MAX_PARALLEL_GAMES=1
        ;;
    controls:scripted-parents|controls:arrivals|controls:withdrawals)
        SERVING_PROFILE=
        MAX_PARALLEL_GAMES=20
        ;;
    *)
        SERVING_PROFILE=open_weight_comparison_h100_compiled_v1
        MAX_PARALLEL_GAMES=2
        ;;
esac

export AMOS_PNAS_V8_DRIVER="$DRIVER"
export AMOS_PNAS_V8_FAMILY="$FAMILY"
export AMOS_PNAS_V8_CONDITION="$CONDITION"
export AMOS_PNAS_V8_TAG="$TAG"
export AMOS_PNAS_V8_OUTPUT_ROOT="$OUTPUT_ROOT"
export AMOS_PNAS_V8_SHARD_INDEX="$SHARD_INDEX"
export AMOS_PNAS_V8_SHARD_COUNT="$SHARD_COUNT"
export AMOS_PNAS_V8_PARENT_MANIFEST="${AMOS_PNAS_V8_PARENT_MANIFEST:-}"
export AMOS_PNAS_V8_TASK_CELLS="${AMOS_PNAS_V8_TASK_CELLS:-}"
export AMOS_PNAS_V8_TASK_IDS_FILE="${AMOS_PNAS_V8_TASK_IDS_FILE:-}"
export AMOS_PNAS_V8_PROBE_VERSION="${AMOS_PNAS_V8_PROBE_VERSION:-v2}"
export AMOS_PNAS_V8_FORK_ELIGIBILITY="$FORK_ELIGIBILITY"
export AMOS_PNAS_V8_COLLECTION_WINDOW="$COLLECTION_WINDOW"
export AMOS_PNAS_V8_MAX_COST_USD="${AMOS_PNAS_V8_MAX_COST_USD:-}"
export AMOS_PNAS_V8_MAX_COST_PER_GAME_USD="${AMOS_PNAS_V8_MAX_COST_PER_GAME_USD:-}"
export AMOS_SERVING_PROFILE="$SERVING_PROFILE"
export MAX_PARALLEL_GAMES
export MAX_NUM_SEQS=10
export AMOS_VLLM_EXECUTION_MODE=compiled
export AMOS_WANDB_MODE=disabled
export AMOS_RUN_POSTGAME_PSEUDOCODE=false

if [[ "$DRIVER" == hybrid ]]; then
    [[ -n "$AMOS_PNAS_V8_MAX_COST_USD" && -n "$AMOS_PNAS_V8_MAX_COST_PER_GAME_USD" ]] || {
        echo "hybrid V8 jobs require explicit AMOS_PNAS_V8_MAX_COST_USD and AMOS_PNAS_V8_MAX_COST_PER_GAME_USD" >&2
        exit 2
    }
fi

exec bash "$PROJECT_DIR/vllm/assigned_support_grid_campaign.sbatch" \
    "$MODEL_KEY" individual_goal "" \
    pnas_v8_baseline_wrong_majority_40_v1 v8 none 10 "$TAG" \
    none none model_recommended enabled
