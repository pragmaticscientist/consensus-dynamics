#!/bin/bash
#SBATCH --job-name=amos-assigned-grid
#SBATCH --gpus=h100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00

set -euo pipefail

MODEL_KEY="${1:?usage: assigned_support_grid_campaign.sbatch MODEL_KEY [INSTRUCTION_VARIANT] [EXECUTION_PROFILE] [CAMPAIGN_DESIGN] [PROMPT_VERSION] [ACTIVATION_CAPTURE_PROFILE] [REPLICATES_OVERRIDE] [CAMPAIGN_TAG] [CONTROL_SUITE] [REQUEST_RETRY_PROFILE] [SAMPLING_MODE] [PREFIX_CACHE_MODE]}"
INSTRUCTION_VARIANT="${2:-individual_goal}"
EXECUTION_PROFILE="${3:-}"
CAMPAIGN_DESIGN="${4:-support_grid}"
PROMPT_VERSION="${5:-v10}"
[[ "$PROMPT_VERSION" == v10 ]] || { echo "This versioned launcher accepts only the V10 prompt" >&2; exit 2; }
ACTIVATION_CAPTURE_PROFILE="${6:-none}"
REPLICATES_OVERRIDE="${7:-}"
CAMPAIGN_TAG="${8:-}"
TASK_CELLS="${AMOS_TASK_CELLS:-}"
CONTROL_SUITE="${9:-none}"
REQUEST_RETRY_PROFILE="${10:-failure-aware-6-attempt-policy-1}"
SAMPLING_MODE="${11:-model_recommended}"
if (( $# >= 12 )); then
    PREFIX_CACHE_MODE="${12}"
elif [[ "$CAMPAIGN_TAG" == v2-pipeline-20260905-dedicated-gpu-r4 ]]; then
    # Jobs from this already-running campaign were submitted before cache mode
    # became explicit. Preserve their original vLLM model defaults.
    PREFIX_CACHE_MODE=auto
else
    PREFIX_CACHE_MODE=enabled
fi
PSEUDOCODE_CONDITIONS_CSV="${13:-}"
PROJECT_DIR="${AMOS_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
OFFLINE_ELICITATION_HELPER=
for helper_candidate in \
    "$PROJECT_DIR/vllm/offline_elicitation_controls.sh" \
    "$(dirname -- "${BASH_SOURCE[0]}")/offline_elicitation_controls.sh" \
    "$PWD/vllm/offline_elicitation_controls.sh"; do
    if [[ -f "$helper_candidate" ]]; then
        OFFLINE_ELICITATION_HELPER="$helper_candidate"
        break
    fi
done
if [[ -z "$OFFLINE_ELICITATION_HELPER" ]]; then
    echo "offline elicitation helper not found beside project or launcher" >&2
    exit 2
fi
source "$OFFLINE_ELICITATION_HELPER"
case "${AMOS_RUN_POSTGAME_PSEUDOCODE:-false}" in
  false) ;;
  true)
    POSTGAME_PSEUDOCODE_HELPER=
    for helper_candidate in \
        "$PROJECT_DIR/vllm/postgame_pseudocode.sh" \
        "$(dirname -- "${BASH_SOURCE[0]}")/postgame_pseudocode.sh" \
        "$PWD/vllm/postgame_pseudocode.sh"; do
        if [[ -f "$helper_candidate" ]]; then
            POSTGAME_PSEUDOCODE_HELPER="$helper_candidate"
            break
        fi
    done
    if [[ -z "$POSTGAME_PSEUDOCODE_HELPER" ]]; then
        echo "post-game pseudocode helper not found beside project or launcher" >&2
        exit 2
    fi
    source "$POSTGAME_PSEUDOCODE_HELPER"
    ;;
  *) echo "AMOS_RUN_POSTGAME_PSEUDOCODE must be true or false" >&2; exit 2 ;;
esac
PROMPT_CONDITION="${AMOS_PROMPT_CONDITION:-}"
MEMORY_TREATMENT_BUNDLE="${AMOS_MEMORY_TREATMENT_BUNDLE:-false}"
ELEVEN_AGENT_FIRST_WAVE="${AMOS_ELEVEN_AGENT_FIRST_WAVE:-false}"
GEMMA_MIXTURE=false
case "$CAMPAIGN_DESIGN" in
    gemma4_online_policy_mixture_v1|gemma4_online_policy_mixture_seeds6to10_v1|gemma4_risk_random_mixture_v1) GEMMA_MIXTURE=true ;;
esac
GEMMA_DISCLOSED_MIXTURE=false
[[ "$CAMPAIGN_DESIGN" != gemma4_online_policy_mixture_disclosed_v1 ]] || GEMMA_DISCLOSED_MIXTURE=true
GEMMA_LUNA_MIXTURE=false
[[ "$CAMPAIGN_DESIGN" != gemma4_gpt6_luna_online_mixture_v1 && "$CAMPAIGN_DESIGN" != gemma4_gpt6_luna_online_mixture_seeds6to10_v1 ]] || GEMMA_LUNA_MIXTURE=true
GEMMA_MASKED_EXPLORER=false
[[ "$CAMPAIGN_DESIGN" != gemma4_masked_explorer_v1 ]] || GEMMA_MASKED_EXPLORER=true
GEMMA_ONLINE_MIXTURE=false
[[ "$GEMMA_MIXTURE" != true && "$GEMMA_DISCLOSED_MIXTURE" != true && "$GEMMA_LUNA_MIXTURE" != true && "$GEMMA_MASKED_EXPLORER" != true ]] || GEMMA_ONLINE_MIXTURE=true
GEMMA_SHARED_OBJECTIVE=false
[[ "$CAMPAIGN_DESIGN" != gemma4_shared_objective_clue_50_v1 ]] || GEMMA_SHARED_OBJECTIVE=true
POPULATION_SCALING=false
case "$CAMPAIGN_DESIGN" in v2_population_n20_90_v1|v2_population_n30_90_v1) POPULATION_SCALING=true ;; esac
POPULATION_SIZES="${AMOS_POPULATION_SIZES:-20 30}"
V2_CORRECT_MAJORITY=false
[[ "$CAMPAIGN_DESIGN" != v2_correct_majority_40_v1 ]] || V2_CORRECT_MAJORITY=true
GEMMA_MIXTURE_RESUME="${AMOS_GEMMA_MIXTURE_RESUME:-false}"
GEMMA_MIXTURE_RECOVER_FAILED="${AMOS_GEMMA_MIXTURE_RECOVER_FAILED:-false}"
GEMMA_MIXTURE_SHARD_INDEX="${AMOS_GEMMA_MIXTURE_SHARD_INDEX:-0}"
GEMMA_MIXTURE_OBJECTIVES="${AMOS_GEMMA_MIXTURE_OBJECTIVES:-individual}"
GEMMA_DISCLOSED_RESUME="${AMOS_GEMMA_DISCLOSED_MIXTURE_RESUME:-false}"
GEMMA_DISCLOSED_SHARD_INDEX="${AMOS_GEMMA_DISCLOSED_MIXTURE_SHARD_INDEX:-0}"
GEMMA_DISCLOSED_OBJECTIVES="${AMOS_GEMMA_DISCLOSED_MIXTURE_OBJECTIVES:-individual}"
GEMMA_TASK_RESUME="$GEMMA_MIXTURE_RESUME"
GEMMA_TASK_SHARD_INDEX="$GEMMA_MIXTURE_SHARD_INDEX"
GEMMA_TASK_OBJECTIVES="$GEMMA_MIXTURE_OBJECTIVES"
GEMMA_TASK_SHARD_COUNT=2
[[ "$CAMPAIGN_DESIGN" != gemma4_risk_random_mixture_v1 ]] || GEMMA_TASK_SHARD_COUNT=1
if [[ "$GEMMA_DISCLOSED_MIXTURE" == true ]]; then
    GEMMA_TASK_RESUME="$GEMMA_DISCLOSED_RESUME"
    GEMMA_TASK_SHARD_INDEX="$GEMMA_DISCLOSED_SHARD_INDEX"
    GEMMA_TASK_OBJECTIVES="$GEMMA_DISCLOSED_OBJECTIVES"
fi
if [[ "$GEMMA_LUNA_MIXTURE" == true ]]; then
    GEMMA_TASK_RESUME="${AMOS_GEMMA_LUNA_RESUME:-false}"
    GEMMA_TASK_SHARD_INDEX=0
    GEMMA_TASK_SHARD_COUNT=1
    GEMMA_TASK_OBJECTIVES="${AMOS_GEMMA_LUNA_OBJECTIVES:-individual}"
fi
if [[ "$GEMMA_MASKED_EXPLORER" == true ]]; then
    GEMMA_TASK_RESUME="${AMOS_MASKED_RESUME:-false}"
    GEMMA_TASK_SHARD_INDEX=0
    GEMMA_TASK_SHARD_COUNT=1
    GEMMA_TASK_OBJECTIVES=individual
    [[ "$INSTRUCTION_VARIANT" == individual_goal && "$GEMMA_MIXTURE_RECOVER_FAILED" == false ]] || {
        echo "masked explorer study requires individual objective and its explicit recovery interface" >&2; exit 2;
    }
fi
ELEVEN_AGENT_PROBES_ONLY="${AMOS_ELEVEN_AGENT_PROBES_ONLY:-false}"
ELEVEN_AGENT_RECOVERY_CELLS="${AMOS_ELEVEN_AGENT_RECOVERY_CELLS:-}"
BASELINE_BELIEF_PROBE_OUTPUT_DIR="${AMOS_BASELINE_BELIEF_PROBE_OUTPUT_DIR:-$PROJECT_DIR/results/v2-baseline-belief-strategy-probes-v1/$CAMPAIGN_TAG/$MODEL_KEY}"
BASELINE_BELIEF_PROBE_MAX_COST_PER_REQUEST="${AMOS_BASELINE_BELIEF_PROBE_MAX_COST_PER_REQUEST:-0.20}"
BASELINE_BELIEF_PROBE_MAX_COST="${AMOS_BASELINE_BELIEF_PROBE_MAX_COST:-176.00}"
BASELINE_BELIEF_PROBE_RECOVERY_PARENT="${AMOS_PROBE_RETRY_FAILED_FROM:-}"
BASELINE_BELIEF_PROBE_INSTRUCTION_VERSION="${AMOS_PROBE_INSTRUCTION_VERSION:-legacy_v1}"
MEMORY_TREATMENT_CAMPAIGN_FAMILY="prompt_v2_memory_treatments_50_v1"
TENSOR_PARALLEL_OVERRIDE="${AMOS_TENSOR_PARALLEL_SIZE:-}"
ABLATION_SCHEDULE="${AMOS_ABLATION_SCHEDULE:-full-v1}"
ABLATION_FULL_SUITE="${AMOS_ABLATION_FULL_SUITE:-false}"
ABLATION_SHARD_INDEX="${AMOS_ABLATION_SHARD_INDEX:-0}"
ABLATION_SHARD_COUNT="${AMOS_ABLATION_SHARD_COUNT:-1}"
ABLATION_RESUME="${AMOS_ABLATION_RESUME:-false}"
ABLATION_RESULTS_ROOT="${AMOS_ABLATION_RESULTS_ROOT:-$PROJECT_DIR/results/prompt-ablations}"
ROBUSTNESS_PROMPT=false
ABLATION_DRY_RUN="${AMOS_ABLATION_DRY_RUN:-false}"
ABLATION_STARTUP_ONLY="${AMOS_ABLATION_STARTUP_ONLY:-false}"
ABLATION_FOLLOWUP_INDICES="${AMOS_ABLATION_FOLLOWUP_INDICES:-}"
EXISTING_VLLM_BASE_URL="${AMOS_EXISTING_VLLM_BASE_URL:-}"
SERVING_PROFILE="${AMOS_SERVING_PROFILE:-}"
PNAS_V7_DRIVER="${AMOS_PNAS_V10_DRIVER:-none}"
PNAS_V7_FAMILY="${AMOS_PNAS_V10_FAMILY:-}"
PNAS_V7_CONDITION="${AMOS_PNAS_V10_CONDITION:-}"
PNAS_V7_TAG="${AMOS_PNAS_V10_TAG:-$CAMPAIGN_TAG}"
PNAS_V7_OUTPUT_ROOT="${AMOS_PNAS_V10_OUTPUT_ROOT:-}"
PNAS_V7_SHARD_INDEX="${AMOS_PNAS_V10_SHARD_INDEX:-0}"
PNAS_V7_SHARD_COUNT="${AMOS_PNAS_V10_SHARD_COUNT:-1}"
PNAS_V7_PARENT_MANIFEST="${AMOS_PNAS_V10_PARENT_MANIFEST:-}"
PNAS_V7_TASK_CELLS="${AMOS_PNAS_V10_TASK_CELLS:-}"
PNAS_V7_CLUE_BATCH_FILE="${AMOS_PNAS_V10_CLUE_BATCH_FILE:-}"
PNAS_V7_TASK_IDS_FILE="${AMOS_PNAS_V10_TASK_IDS_FILE:-}"
PNAS_V7_PROBE_VERSION="${AMOS_PNAS_V10_PROBE_VERSION:-v1}"
PNAS_V7_FORK_ELIGIBILITY="${AMOS_PNAS_V10_FORK_ELIGIBILITY:-all}"
PNAS_V7_COLLECTION_WINDOW="${AMOS_PNAS_V10_COLLECTION_WINDOW:-full}"
PNAS_V7_MAX_COST_USD="${AMOS_PNAS_V10_MAX_COST_USD:-}"
PNAS_V7_MAX_COST_PER_GAME_USD="${AMOS_PNAS_V10_MAX_COST_PER_GAME_USD:-}"
# Versioned V10 dispatch reuses the serving-only plumbing. V7 defaults stay frozen.
PNAS_DISPATCH_VERSION=v7
if [[ "$PROMPT_VERSION" == v10 ]]; then
    PNAS_DISPATCH_VERSION=v10
    for setting in DRIVER FAMILY CONDITION TAG OUTPUT_ROOT SHARD_INDEX SHARD_COUNT PARENT_MANIFEST TASK_CELLS TASK_IDS_FILE PROBE_VERSION FORK_ELIGIBILITY COLLECTION_WINDOW MAX_COST_USD MAX_COST_PER_GAME_USD; do
        source_setting="AMOS_PNAS_V10_$setting"
        target_setting="PNAS_V7_$setting"
        if [[ -v "$source_setting" ]]; then printf -v "$target_setting" '%s' "${!source_setting}"; fi
    done
fi
RUN_PSEUDOCODE="${AMOS_RUN_PSEUDOCODE:-false}"
PSEUDOCODE_PROMPT_VERSION="${AMOS_PSEUDOCODE_PROMPT_VERSION:-v2}"
PSEUDOCODE_SEED_NAMESPACE="${AMOS_PSEUDOCODE_SEED_NAMESPACE:-}"
AMOS_WANDB_MODE="${AMOS_WANDB_MODE:-disabled}"
MAX_PARALLEL_GAMES="${MAX_PARALLEL_GAMES:-1}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-10}"
GPU_TELEMETRY_INTERVAL_SECONDS="${GPU_TELEMETRY_INTERVAL_SECONDS:-5}"
REQUIRE_ASSIGNED_GPU_FREE="${REQUIRE_ASSIGNED_GPU_FREE:-false}"
AMOS_VLLM_EXECUTION_MODE="${AMOS_VLLM_EXECUTION_MODE:-auto}"
PSEUDOCODE_RESUME="${AMOS_PSEUDOCODE_RESUME:-false}"
PSEUDOCODE_CAMPAIGN_TAG_BASE="${AMOS_PSEUDOCODE_CAMPAIGN_TAG_BASE:-open-weight-v2-pseudocode-h100-v1}"
PSEUDOCODE_OBJECTIVES_CSV="${AMOS_PSEUDOCODE_OBJECTIVES:-collective,individual}"
PSEUDOCODE_ATTEMPTS_CSV="${AMOS_PSEUDOCODE_ATTEMPTS:-}"
PSEUDOCODE_SELECTIONS_CSV="${AMOS_PSEUDOCODE_SELECTIONS:-}"
SERVER_STARTUP_TIMEOUT_SECONDS="${SERVER_STARTUP_TIMEOUT_SECONDS:-2400}"
for positive_setting in MAX_PARALLEL_GAMES MAX_NUM_SEQS GPU_TELEMETRY_INTERVAL_SECONDS SERVER_STARTUP_TIMEOUT_SECONDS; do
    value="${!positive_setting}"
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "$positive_setting must be a positive integer" >&2
        exit 2
    fi
done
case "$RUN_PSEUDOCODE" in
    true|false) ;;
    *) echo "AMOS_RUN_PSEUDOCODE must be true or false" >&2; exit 2 ;;
esac
case "$PSEUDOCODE_PROMPT_VERSION" in
    v2|v3|v4|v5) ;;
    *) echo "AMOS_PSEUDOCODE_PROMPT_VERSION must be v2, v3, or v4" >&2; exit 2 ;;
esac
case "$PSEUDOCODE_SEED_NAMESPACE" in
    ""|v2|v3|v4|v5) ;;
    *) echo "AMOS_PSEUDOCODE_SEED_NAMESPACE must be v2, v3, or v4" >&2; exit 2 ;;
esac
if [[ "$RUN_PSEUDOCODE" == true ]]; then
    case "$PSEUDOCODE_PROMPT_VERSION:$PROMPT_VERSION:$CAMPAIGN_DESIGN:$SERVING_PROFILE:$INSTRUCTION_VARIANT" in
        v3:v3:open_weight_v3_comparison_50_v1:open_weight_comparison_h100_compiled_v1:baseline|\
        v4:v4:open_weight_v4_comparison_50_v1:open_weight_comparison_h100_compiled_v1:baseline|\
        v5:v5:open_weight_v5_comparison_50_v1:open_weight_comparison_h100_compiled_v1:baseline) ;;
        *)
            if [[ "$PSEUDOCODE_PROMPT_VERSION" == v3 || "$PSEUDOCODE_PROMPT_VERSION" == v4 || "$PSEUDOCODE_PROMPT_VERSION" == v5 ]]; then
                echo "versioned pseudocode requires its matching frozen comparison design and serving profile" >&2
                exit 2
            fi
            ;;
    esac
    if [[ -n "$PROMPT_CONDITION" &&
          ( "$PSEUDOCODE_PROMPT_VERSION" != v2 || "$PROMPT_VERSION" != v2 ||
            "$CAMPAIGN_DESIGN" != open_weight_v2_ablation_50_v1 ||
            "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ) ]]; then
        echo "ablation pseudocode requires the registered v2 ablation design and serving profile" >&2
        exit 2
    fi
    if [[ -n "$PSEUDOCODE_CONDITIONS_CSV" ]]; then
        IFS=',' read -r -a PSEUDOCODE_CONDITIONS <<< "$PSEUDOCODE_CONDITIONS_CSV"
        if (( ${#PSEUDOCODE_CONDITIONS[@]} == 0 )) ||
           [[ "${PSEUDOCODE_CONDITIONS[0]}" != "$PROMPT_CONDITION" ]]; then
            echo "the first pseudocode condition must match AMOS_PROMPT_CONDITION" >&2
            exit 2
        fi
        declare -A SEEN_PSEUDOCODE_CONDITIONS=()
        for condition in "${PSEUDOCODE_CONDITIONS[@]}"; do
            case "$condition" in
                v2_parallel_plain_objective|v2_faithful_timing|v2_switch_first|v2_game_setup_paraphrase) ;;
                *) echo "unregistered pseudocode ablation condition: $condition" >&2; exit 2 ;;
            esac
            [[ -z "${SEEN_PSEUDOCODE_CONDITIONS[$condition]:-}" ]] || {
                echo "duplicate pseudocode ablation condition: $condition" >&2; exit 2;
            }
            SEEN_PSEUDOCODE_CONDITIONS[$condition]=true
        done
    elif [[ -n "$PROMPT_CONDITION" ]]; then
        PSEUDOCODE_CONDITIONS=("$PROMPT_CONDITION")
    else
        PSEUDOCODE_CONDITIONS=("")
    fi
    offline_elicitation_configure || exit $?
fi
case "$PSEUDOCODE_RESUME" in
    true|false) ;;
    *) echo "AMOS_PSEUDOCODE_RESUME must be true or false" >&2; exit 2 ;;
esac
case "$AMOS_WANDB_MODE" in
    disabled|online) ;;
    *) echo "AMOS_WANDB_MODE must be disabled or online" >&2; exit 2 ;;
esac
PSEUDOCODE_OBJECTIVES_ARRAY=()
PSEUDOCODE_ATTEMPTS_ARRAY=()
PSEUDOCODE_SELECTIONS=()
if [[ "$RUN_PSEUDOCODE" == true ]]; then
    IFS=',' read -r -a PSEUDOCODE_OBJECTIVES_ARRAY <<< "$PSEUDOCODE_OBJECTIVES_CSV"
    if (( ${#PSEUDOCODE_OBJECTIVES_ARRAY[@]} == 0 )); then
        echo "AMOS_PSEUDOCODE_OBJECTIVES must select at least one objective" >&2
        exit 2
    fi
    for objective in "${PSEUDOCODE_OBJECTIVES_ARRAY[@]}"; do
        case "$objective" in
            collective|individual) ;;
            *) echo "unsupported pseudocode objective: $objective" >&2; exit 2 ;;
        esac
    done
    if [[ -n "$PSEUDOCODE_ATTEMPTS_CSV" ]]; then
        IFS=',' read -r -a PSEUDOCODE_ATTEMPTS_ARRAY <<< "$PSEUDOCODE_ATTEMPTS_CSV"
        for attempt_index in "${PSEUDOCODE_ATTEMPTS_ARRAY[@]}"; do
            if [[ ! "$attempt_index" =~ ^[1-9][0-9]*$ ]] || (( attempt_index > 10 )); then
                echo "AMOS_PSEUDOCODE_ATTEMPTS entries must be integers in 1..10" >&2
                exit 2
            fi
        done
    fi
    if [[ -n "$PSEUDOCODE_SELECTIONS_CSV" ]]; then
        if [[ "$PSEUDOCODE_PROMPT_VERSION" != v2 || "$PROMPT_VERSION" != v2 ||
              "$CAMPAIGN_DESIGN" != open_weight_v2_ablation_50_v1 ||
              "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
              "$PSEUDOCODE_ELICITATION_MODE" == true || "$PSEUDOCODE_RESUME" == true ]]; then
            echo "pseudocode recovery selections require fresh V2 ablation roots and the registered serving profile" >&2
            exit 2
        fi
        IFS=';' read -r -a PSEUDOCODE_SELECTIONS <<< "$PSEUDOCODE_SELECTIONS_CSV"
        declare -A SEEN_PSEUDOCODE_SELECTIONS=()
        for selection in "${PSEUDOCODE_SELECTIONS[@]}"; do
            IFS=: read -r condition objective attempts extra <<< "$selection"
            case "$condition" in
                v2_parallel_plain_objective|v2_faithful_timing|v2_switch_first|v2_game_setup_paraphrase) ;;
                *) echo "unregistered pseudocode recovery condition: $condition" >&2; exit 2 ;;
            esac
            [[ " ${PSEUDOCODE_RUN_CONDITIONS[*]} " == *" $condition "* ]] || {
                echo "pseudocode recovery condition is missing from the selected condition list: $condition" >&2; exit 2;
            }
            case "$objective" in collective|individual) ;; *) echo "unsupported pseudocode recovery objective: $objective" >&2; exit 2 ;; esac
            [[ -n "$attempts" && -z "${extra:-}" ]] || { echo "recovery selection must be condition:objective:attempts" >&2; exit 2; }
            if [[ ! "$attempts" =~ ^([1-9]|10)(,([1-9]|10))*$ ]]; then
                echo "recovery attempts must be a comma-separated list in 1..10" >&2
                exit 2
            fi
            selection_key="$condition:$objective"
            [[ -z "${SEEN_PSEUDOCODE_SELECTIONS[$selection_key]:-}" ]] || {
                echo "duplicate pseudocode recovery selection: $selection_key" >&2; exit 2;
            }
            SEEN_PSEUDOCODE_SELECTIONS[$selection_key]=true
            IFS=',' read -r -a selected_attempts <<< "$attempts"
            declare -A SEEN_RECOVERY_ATTEMPTS=()
            for attempt_index in "${selected_attempts[@]}"; do
                [[ -z "${SEEN_RECOVERY_ATTEMPTS[$attempt_index]:-}" ]] || {
                    echo "duplicate attempt in pseudocode recovery selection: $attempt_index" >&2; exit 2;
                }
                SEEN_RECOVERY_ATTEMPTS[$attempt_index]=true
            done
            unset SEEN_RECOVERY_ATTEMPTS
        done
    fi
    if [[ ! "$PSEUDOCODE_CAMPAIGN_TAG_BASE" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$ ]]; then
        echo "AMOS_PSEUDOCODE_CAMPAIGN_TAG_BASE must be a simple campaign label" >&2
        exit 2
    fi
fi
case "$SERVING_PROFILE" in
    ""|open_weight_comparison_h100_compiled_v1|gemma_online_mixture_h100_serial_v1) ;;
    *) echo "unsupported serving profile: $SERVING_PROFILE" >&2; exit 2 ;;
esac
case "$PNAS_V7_DRIVER" in none|local|controls|hybrid) ;; *) echo "unsupported AMOS_PNAS_V10_DRIVER: $PNAS_V7_DRIVER" >&2; exit 2 ;; esac
if [[ "$PNAS_DISPATCH_VERSION" == v7 && -n "$PNAS_V7_TASK_CELLS" && ( "$PNAS_V7_DRIVER" != local || ( "$PNAS_V7_FAMILY" != memory && "$PNAS_V7_FAMILY" != caution-punishment && "$PNAS_V7_FAMILY" != clues ) ) ]]; then
    echo "V7 task-cell recovery requires a local memory, clue or caution-punishment campaign" >&2
    exit 2
fi
if [[ -n "$PNAS_V7_CLUE_BATCH_FILE" && ( "$PNAS_V7_DRIVER" != local || "$PNAS_V7_FAMILY" != clues || "$MODEL_KEY" != gemma4-31b || -n "$PNAS_V7_CONDITION" || -n "$PNAS_V7_TASK_CELLS" || "$PNAS_V7_CLUE_BATCH_FILE" != /* ) ]]; then
    echo "V7 clue retry batches require an explicit absolute selection file and unconditioned local Gemma clue dispatch" >&2
    exit 2
fi
if [[ "$PNAS_DISPATCH_VERSION" == v7 && -n "$PNAS_V7_TASK_IDS_FILE" && ( "$PNAS_V7_DRIVER" != controls || ( "$PNAS_V7_FAMILY" != fixed-shadow && "$PNAS_V7_FAMILY" != belief-probes ) ) ]]; then
    echo "V7 exact task IDs require the fixed-shadow or belief-probes control driver" >&2
    exit 2
fi
if [[ "$PNAS_V7_FAMILY" == rationale-probes && "$PNAS_DISPATCH_VERSION" != v10 ]]; then
    echo "rationale-probes is registered only for the separate V10 protocol" >&2
    exit 2
fi
if [[ "$PNAS_DISPATCH_VERSION" == v10 && "$PNAS_V7_DRIVER" == controls && "$PNAS_V7_FAMILY" == belief-probes ]]; then
    [[ "$PNAS_V7_PROBE_VERSION" == v3 ]] || { echo "V10 Figure 2 probes require v3" >&2; exit 2; }
else
    case "$PNAS_V7_PROBE_VERSION" in v1|v2) ;; *) echo "unsupported probe version for this driver" >&2; exit 2 ;; esac
fi
case "$PNAS_V7_FORK_ELIGIBILITY" in all|focal-incorrect) ;; *) echo "unsupported AMOS_PNAS_V10_FORK_ELIGIBILITY: $PNAS_V7_FORK_ELIGIBILITY" >&2; exit 2 ;; esac
case "$PNAS_V7_COLLECTION_WINDOW" in full|figure2) ;; *) echo "unsupported AMOS_PNAS_V10_COLLECTION_WINDOW: $PNAS_V7_COLLECTION_WINDOW" >&2; exit 2 ;; esac
if [[ "$PNAS_V7_COLLECTION_WINDOW" != full && ( "$PNAS_V7_DRIVER" != controls || ( "$PNAS_V7_FAMILY" != arrivals && "$PNAS_V7_FAMILY" != withdrawals ) ) ]]; then
    echo "Figure 2 observation windows require the controls arrival/withdrawal driver" >&2
    exit 2
fi
if [[ "$PNAS_V7_FORK_ELIGIBILITY" != all && ( "$PNAS_V7_DRIVER" != controls || "$PNAS_V7_FAMILY" != arrivals ) ]]; then
    echo "non-default V7 fork eligibility is only supported for controls:arrivals" >&2
    exit 2
fi
if [[ "$PNAS_V7_DRIVER" != none ]]; then
    if [[ -z "$PNAS_V7_FAMILY" || -z "$PNAS_V7_OUTPUT_ROOT" ||
          ( "$PROMPT_VERSION" != v7 && "$PROMPT_VERSION" != v10 ) || "$INSTRUCTION_VARIANT" != individual_goal ||
          "$CAMPAIGN_DESIGN" != "pnas_${PNAS_DISPATCH_VERSION}_baseline_wrong_majority_40_v1" ||
          "$ACTIVATION_CAPTURE_PROFILE" != none || "$REQUEST_RETRY_PROFILE" != none ||
          "$SAMPLING_MODE" != model_recommended || "$PREFIX_CACHE_MODE" != enabled ||
          ( "$PNAS_DISPATCH_VERSION" == v7 && "$EXECUTION_PROFILE" != standard ) ||
          ( "$PNAS_DISPATCH_VERSION" == v10 && -n "$EXECUTION_PROFILE" ) || "$RUN_PSEUDOCODE" != false ||
          "$CONTROL_SUITE" != none || "$AMOS_WANDB_MODE" != disabled ||
          "$MEMORY_TREATMENT_BUNDLE" != false || "$ELEVEN_AGENT_FIRST_WAVE" != false ||
          "$ABLATION_FULL_SUITE" != false || -n "$PROMPT_CONDITION" ||
          -n "$EXISTING_VLLM_BASE_URL" || -n "$TASK_CELLS" || -n "$TENSOR_PARALLEL_OVERRIDE" ||
          ! "$PNAS_V7_SHARD_INDEX" =~ ^[0-9]+$ || ! "$PNAS_V7_SHARD_COUNT" =~ ^[1-9][0-9]*$ ||
          ! "$PNAS_V7_TAG" =~ ^[a-z0-9][a-z0-9-]{0,95}$ ||
          "$PNAS_V7_TAG" != *"$PNAS_DISPATCH_VERSION"* ]]; then
        echo "V7 driver dispatch requires a clean individual-goal compiled local-model campaign" >&2
        exit 2
    fi
    (( PNAS_V7_SHARD_INDEX < PNAS_V7_SHARD_COUNT )) || { echo "V7 shard index is outside shard count" >&2; exit 2; }
    [[ "$PNAS_V7_OUTPUT_ROOT" == /* ]] || { echo "AMOS_PNAS_V10_OUTPUT_ROOT must be absolute" >&2; exit 2; }
    case "$PNAS_V7_DRIVER:$PNAS_V7_FAMILY:$PNAS_V7_TAG" in
        controls:fixed-shadow:pnas-v10-multi-focal-shadow-20261130)
            [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 &&
               "$MODEL_KEY" == gemma4-31b && "$MAX_PARALLEL_GAMES" == 2 &&
               "${VLLM_BATCH_INVARIANT:-}" == 1 ]] || {
                echo "multi-focal V10 shadows require two-game batch-invariant Gemma serving" >&2; exit 2;
            }
            ;;
        local:disclosed-mixtures:*|local:risk-random-mixtures:*|local:risk-majority-mixtures:*|controls:unmasked-baseline:*|controls:fixed-shadow:*|controls:belief-probes:*|controls:rationale-probes:*|hybrid:gemma-luna-mixtures:*)
            [[ "$SERVING_PROFILE" == gemma_online_mixture_h100_serial_v1 && "$MAX_PARALLEL_GAMES" == 1 ]] || {
                echo "this V7 local family requires the registered serial Gemma serving profile" >&2; exit 2;
            }
            ;;
        controls:scripted-parents:*|controls:arrivals:*|controls:withdrawals:*)
            [[ -z "$SERVING_PROFILE" && "$MAX_PARALLEL_GAMES" == 20 ]] || {
                echo "scripted-parent and arrival/withdrawal controls require twenty parallel focal games" >&2; exit 2;
            }
            ;;
        *)
            [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 && "$MAX_PARALLEL_GAMES" == 2 ]] || {
                echo "this V7 local family requires the compiled comparison profile with two parallel games" >&2; exit 2;
            }
            ;;
    esac
    [[ "$MAX_NUM_SEQS" == 10 && "$AMOS_VLLM_EXECUTION_MODE" == compiled ]] || {
        echo "V7 local serving requires compiled mode and max_num_seqs=10" >&2; exit 2;
    }
fi
if [[ "$GEMMA_ONLINE_MIXTURE" == true || ( "$SERVING_PROFILE" == gemma_online_mixture_h100_serial_v1 && "$PNAS_V7_DRIVER" == none ) ]]; then
    if [[ "$GEMMA_ONLINE_MIXTURE" != true || "$MODEL_KEY" != gemma4-31b ||
          "$SERVING_PROFILE" != gemma_online_mixture_h100_serial_v1 ||
          "$PROMPT_VERSION" != v2 || "$EXECUTION_PROFILE" != standard ||
          "$ACTIVATION_CAPTURE_PROFILE" != none || "$REQUEST_RETRY_PROFILE" != none ||
          "$SAMPLING_MODE" != model_recommended || "$PREFIX_CACHE_MODE" != enabled ||
          "$MAX_PARALLEL_GAMES" != 1 || "$MAX_NUM_SEQS" != 10 ||
          "$AMOS_VLLM_EXECUTION_MODE" != compiled || -n "$PROMPT_CONDITION" ||
          "$MEMORY_TREATMENT_BUNDLE" != false || "$ELEVEN_AGENT_FIRST_WAVE" != false ||
          "$ABLATION_FULL_SUITE" != false || "$RUN_PSEUDOCODE" != false ||
          "$CONTROL_SUITE" != none || "$AMOS_WANDB_MODE" != disabled ||
          -n "$EXISTING_VLLM_BASE_URL" || -n "$TASK_CELLS" || -n "$TENSOR_PARALLEL_OVERRIDE" ||
          ! "$GEMMA_TASK_SHARD_INDEX" =~ ^[01]$ ||
          ( "$GEMMA_TASK_RESUME" != true && "$GEMMA_TASK_RESUME" != false ) ||
          ( "$GEMMA_MIXTURE_RECOVER_FAILED" != true && "$GEMMA_MIXTURE_RECOVER_FAILED" != false ) ||
          ( "$GEMMA_TASK_OBJECTIVES" != individual && "$GEMMA_TASK_OBJECTIVES" != collective && "$GEMMA_TASK_OBJECTIVES" != both ) ||
          ( ( "$GEMMA_DISCLOSED_MIXTURE" == true || "$GEMMA_LUNA_MIXTURE" == true ) && "$GEMMA_MIXTURE_RECOVER_FAILED" == true ) ]]; then
        echo "Gemma mixture requires its isolated canonical-v2 serial compiled profile" >&2
        exit 2
    fi
fi
if [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 ]]; then
    if [[ ( "$CAMPAIGN_DESIGN" == open_weight_comparison_50_v1 && "$PROMPT_VERSION" != v2 ) ||
          ( "$CAMPAIGN_DESIGN" == open_weight_v3_comparison_50_v1 && "$PROMPT_VERSION" != v3 ) ||
          ( "$CAMPAIGN_DESIGN" == open_weight_v4_comparison_50_v1 && "$PROMPT_VERSION" != v4 ) ||
          ( "$CAMPAIGN_DESIGN" == open_weight_v5_comparison_50_v1 && "$PROMPT_VERSION" != v5 ) ||
          ( "$CAMPAIGN_DESIGN" == gemma4_shared_objective_clue_50_v1 && "$PROMPT_VERSION" != v6 ) ||
          ( "$CAMPAIGN_DESIGN" == open_weight_v2_ablation_50_v1 && "$PROMPT_VERSION" != v2 ) ||
          ( ( "$CAMPAIGN_DESIGN" == pnas_v7_baseline_wrong_majority_40_v1 || "$CAMPAIGN_DESIGN" == pnas_v7_baseline_remaining_50_v1 ) && "$PROMPT_VERSION" != v7 ) ||
          ( ( "$CAMPAIGN_DESIGN" == pnas_v10_baseline_wrong_majority_40_v1 || "$CAMPAIGN_DESIGN" == pnas_v10_baseline_remaining_50_v1 ) && "$PROMPT_VERSION" != v10 ) ||
          ( ( "$CAMPAIGN_DESIGN" == v2_correct_majority_40_v1 || "$POPULATION_SCALING" == true ) && "$PROMPT_VERSION" != v2 ) ||
          ( "$CAMPAIGN_DESIGN" != open_weight_comparison_50_v1 && "$CAMPAIGN_DESIGN" != open_weight_v3_comparison_50_v1 && "$CAMPAIGN_DESIGN" != open_weight_v4_comparison_50_v1 && "$CAMPAIGN_DESIGN" != open_weight_v5_comparison_50_v1 && "$CAMPAIGN_DESIGN" != gemma4_shared_objective_clue_50_v1 && "$CAMPAIGN_DESIGN" != open_weight_v2_ablation_50_v1 && "$CAMPAIGN_DESIGN" != eleven_agent_tie_observation_v1 && "$CAMPAIGN_DESIGN" != v2_correct_majority_40_v1 && "$CAMPAIGN_DESIGN" != pnas_v7_baseline_wrong_majority_40_v1 && "$CAMPAIGN_DESIGN" != pnas_v7_baseline_remaining_50_v1 && "$CAMPAIGN_DESIGN" != pnas_v10_baseline_wrong_majority_40_v1 && "$CAMPAIGN_DESIGN" != pnas_v10_baseline_remaining_50_v1 && "$POPULATION_SCALING" != true ) ||
          ( "$INSTRUCTION_VARIANT" != individual_goal &&
            "$INSTRUCTION_VARIANT" != baseline ) ]]; then
        echo "the open-weight comparison serving profile requires a registered comparison or v2-ablation design" >&2
        exit 2
    fi
    if [[ ( "$CAMPAIGN_DESIGN" == pnas_v7_baseline_wrong_majority_40_v1 || "$CAMPAIGN_DESIGN" == pnas_v7_baseline_remaining_50_v1 ) &&
          ( "$INSTRUCTION_VARIANT" != individual_goal ||
            "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
            "$ACTIVATION_CAPTURE_PROFILE" != none ||
            "$RUN_PSEUDOCODE" != false ||
            "$PROMPT_VERSION" != v7 ||
            -n "$PROMPT_CONDITION" ||
            "$MEMORY_TREATMENT_BUNDLE" != false ||
            "$CONTROL_SUITE" != none ||
            "$AMOS_WANDB_MODE" != disabled ||
            "$ABLATION_FULL_SUITE" != false ) ]]; then
        echo "PNAS V7 baseline designs require the individual-goal V7 compiled H100 baseline profile" >&2
        exit 2
    fi
    if [[ ( "$CAMPAIGN_DESIGN" == pnas_v10_baseline_wrong_majority_40_v1 || "$CAMPAIGN_DESIGN" == pnas_v10_baseline_remaining_50_v1 ) &&
          ( "$INSTRUCTION_VARIANT" != individual_goal ||
            "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
            "$ACTIVATION_CAPTURE_PROFILE" != none ||
            "$RUN_PSEUDOCODE" != false ||
            "$PROMPT_VERSION" != v10 ||
            -n "$PROMPT_CONDITION" ||
            "$MEMORY_TREATMENT_BUNDLE" != false ||
            "$CONTROL_SUITE" != none ||
            "$AMOS_WANDB_MODE" != disabled ||
            "$ABLATION_FULL_SUITE" != false ) ]]; then
        echo "PNAS V10 baseline designs require the individual-goal V10 compiled H100 baseline profile" >&2
        exit 2
    fi
    if [[ "$ACTIVATION_CAPTURE_PROFILE" != none ||
          "$REQUEST_RETRY_PROFILE" != none ||
          "$SAMPLING_MODE" != model_recommended ||
          "$PREFIX_CACHE_MODE" != enabled ]]; then
        echo "the open-weight comparison profile requires capture=none, retry=none, model-recommended sampling, and prefix caching" >&2
        exit 2
    fi
    if [[ "$MAX_PARALLEL_GAMES" != 2 ||
          "$MAX_NUM_SEQS" != 10 ||
          "$AMOS_VLLM_EXECUTION_MODE" != compiled ]]; then
        echo "the open-weight comparison profile requires compiled serving with max_parallel_games=2 and max_num_seqs=10" >&2
        exit 2
    fi
    if [[ -n "$EXISTING_VLLM_BASE_URL" ]]; then
        echo "the open-weight comparison profile requires a local server started by this job" >&2
        exit 2
    fi
fi
if [[ "$POPULATION_SCALING" == true ]]; then
    if [[ "$MODEL_KEY" != gemma4-31b || "$PROMPT_VERSION" != v2 ||
          "$INSTRUCTION_VARIANT" != individual_goal || "$EXECUTION_PROFILE" != standard ||
          "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
          -z "$CAMPAIGN_TAG" || -n "$PROMPT_CONDITION" ||
          "$RUN_PSEUDOCODE" != false || "$CONTROL_SUITE" != none ||
          "$MEMORY_TREATMENT_BUNDLE" != false || "$ELEVEN_AGENT_FIRST_WAVE" != false ||
          "$ABLATION_FULL_SUITE" != false || "$AMOS_WANDB_MODE" != disabled ||
          ! "$POPULATION_SIZES" =~ ^(20|30)(\ (20|30))?$ || "$POPULATION_SIZES" == "20 20" || "$POPULATION_SIZES" == "30 30" ||
          ( -n "$TASK_CELLS" && "$POPULATION_SIZES" == *" "* ) ]]; then
        echo "population scaling requires its registered individual V2 Gemma bundle" >&2
        exit 2
    fi
fi
if [[ "$V2_CORRECT_MAJORITY" == true ]]; then
    if [[ "$MODEL_KEY" != gemma4-31b || "$PROMPT_VERSION" != v2 ||
          "$EXECUTION_PROFILE" != standard || "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
          -z "$CAMPAIGN_TAG" || -n "$PROMPT_CONDITION" ||
          "$RUN_PSEUDOCODE" != false || "$CONTROL_SUITE" != none ||
          "$MEMORY_TREATMENT_BUNDLE" != false || "$ELEVEN_AGENT_FIRST_WAVE" != false ||
          "$ABLATION_FULL_SUITE" != false || "$AMOS_WANDB_MODE" != disabled ]]; then
        echo "correct-majority requires its separate canonical-v2 Gemma baseline bundle" >&2
        exit 2
    fi
fi
if [[ "$GEMMA_SHARED_OBJECTIVE" == true &&
      ( "$MODEL_KEY" != gemma4-31b || "$PROMPT_VERSION" != v6 ||
        "$INSTRUCTION_VARIANT" != individual_goal ||
        "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
        "$EXECUTION_PROFILE" != standard || "$ACTIVATION_CAPTURE_PROFILE" != none ||
        "$REQUEST_RETRY_PROFILE" != none || "$SAMPLING_MODE" != model_recommended ||
        "$PREFIX_CACHE_MODE" != enabled || "$MAX_PARALLEL_GAMES" != 2 ||
        "$MAX_NUM_SEQS" != 10 || "$AMOS_VLLM_EXECUTION_MODE" != compiled ||
        "$CONTROL_SUITE" != none || "$RUN_PSEUDOCODE" == true ||
        "$MEMORY_TREATMENT_BUNDLE" == true || "$ELEVEN_AGENT_FIRST_WAVE" == true ||
        "$ABLATION_FULL_SUITE" == true || -n "$PROMPT_CONDITION" ||
        -n "$EXISTING_VLLM_BASE_URL" || -n "$TENSOR_PARALLEL_OVERRIDE" ||
        -z "$CAMPAIGN_TAG" ) ]]; then
    echo "Gemma shared-objective clue requires the registered Gemma4-31B V6 comparison profile" >&2
    exit 2
fi
case "$MEMORY_TREATMENT_BUNDLE" in
    true|false) ;;
    *) echo "AMOS_MEMORY_TREATMENT_BUNDLE must be true or false" >&2; exit 2 ;;
esac
case "$ELEVEN_AGENT_FIRST_WAVE" in
    true|false) ;;
    *) echo "AMOS_ELEVEN_AGENT_FIRST_WAVE must be true or false" >&2; exit 2 ;;
esac
case "$ELEVEN_AGENT_PROBES_ONLY" in
    true|false) ;;
    *) echo "AMOS_ELEVEN_AGENT_PROBES_ONLY must be true or false" >&2; exit 2 ;;
esac
if [[ "$ELEVEN_AGENT_FIRST_WAVE" == true &&
      ( "$CAMPAIGN_DESIGN" != eleven_agent_tie_observation_v1 ||
        "$PROMPT_VERSION" != v2 || "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
        "$INSTRUCTION_VARIANT" != baseline || "$MEMORY_TREATMENT_BUNDLE" == true ||
        "$RUN_PSEUDOCODE" == true || "$CONTROL_SUITE" != none ) ]]; then
    echo "eleven-agent first-wave bundle requires its registered v2 design and baseline serving profile" >&2
    exit 2
fi
if [[ "$ELEVEN_AGENT_PROBES_ONLY" == true && "$ELEVEN_AGENT_FIRST_WAVE" != true ]]; then
    echo "baseline probe-only mode requires the registered first-wave v2 design" >&2
    exit 2
fi
if [[ "$BASELINE_BELIEF_PROBE_INSTRUCTION_VERSION" != legacy_v1 &&
      ( "$ELEVEN_AGENT_FIRST_WAVE" != true || "$ELEVEN_AGENT_PROBES_ONLY" != true ||
        -z "${AMOS_BASELINE_BELIEF_PROBE_OUTPUT_DIR:-}" ) ]]; then
    echo "versioned diagnostic instructions require independent probe-only mode and an explicit output root" >&2
    exit 2
fi
if [[ -n "$BASELINE_BELIEF_PROBE_RECOVERY_PARENT" &&
      ( "$ELEVEN_AGENT_FIRST_WAVE" != true || "$ELEVEN_AGENT_PROBES_ONLY" != true ) ]]; then
    echo "failed belief-probe recovery requires first-wave probe-only mode" >&2
    exit 2
fi
if [[ -n "$ELEVEN_AGENT_RECOVERY_CELLS" ]]; then
    if [[ "$ELEVEN_AGENT_FIRST_WAVE" != true || "$ELEVEN_AGENT_PROBES_ONLY" == true ]]; then
        echo "eleven-agent recovery cells require first-wave game mode" >&2
        exit 2
    fi
    declare -A ELEVEN_AGENT_RECOVERY_SELECTION=()
    IFS=',' read -r -a recovery_cells <<< "$ELEVEN_AGENT_RECOVERY_CELLS"
    for recovery_cell in "${recovery_cells[@]}"; do
        IFS=: read -r recovery_objective recovery_support recovery_replicate extra <<< "$recovery_cell"
        if [[ -n "${extra:-}" ||
              ( "$recovery_objective" != collective && "$recovery_objective" != individual ) ||
              ( "$recovery_support" != 5 && "$recovery_support" != 6 ) ||
              ! "$recovery_replicate" =~ ^([1-9]|10)$ ]]; then
            echo "invalid eleven-agent recovery cell: $recovery_cell (expected objective:support:replicate)" >&2
            exit 2
        fi
        if [[ -n "${ELEVEN_AGENT_RECOVERY_SELECTION[$recovery_cell]:-}" ]]; then
            echo "duplicate eleven-agent recovery cell: $recovery_cell" >&2
            exit 2
        fi
        ELEVEN_AGENT_RECOVERY_SELECTION["$recovery_cell"]=true
    done
fi
if [[ "$MEMORY_TREATMENT_BUNDLE" == true ]]; then
    if [[ "$CAMPAIGN_DESIGN" != open_weight_comparison_50_v1 ||
          "$PROMPT_VERSION" != v2 || -n "$PROMPT_CONDITION" ||
          "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
          "$ACTIVATION_CAPTURE_PROFILE" != none ||
          "$REQUEST_RETRY_PROFILE" != none ||
          "$SAMPLING_MODE" != model_recommended ||
          "$PREFIX_CACHE_MODE" != enabled ||
          "$MAX_PARALLEL_GAMES" != 2 || "$MAX_NUM_SEQS" != 10 ||
          "$AMOS_VLLM_EXECUTION_MODE" != compiled ||
          "$CONTROL_SUITE" != none || "$RUN_PSEUDOCODE" == true ]]; then
        echo "memory-treatment bundle requires canonical v2 comparison serving without other treatments" >&2
        exit 2
    fi
    [[ "$CAMPAIGN_TAG" =~ ^[a-z0-9][a-z0-9-]{0,63}$ ]] || {
        echo "memory-treatment bundle requires a registered campaign tag" >&2; exit 2;
    }
fi
case "$ABLATION_STARTUP_ONLY" in
    true|false) ;;
    *) echo "AMOS_ABLATION_STARTUP_ONLY must be true or false" >&2; exit 2 ;;
esac
case "$REQUIRE_ASSIGNED_GPU_FREE" in
    true|false) ;;
    *) echo "REQUIRE_ASSIGNED_GPU_FREE must be true or false" >&2; exit 2 ;;
esac
case "$AMOS_VLLM_EXECUTION_MODE" in
    auto|compiled|eager) ;;
    *) echo "AMOS_VLLM_EXECUTION_MODE must be auto, compiled, or eager" >&2; exit 2 ;;
esac
case "$ABLATION_SCHEDULE" in
    full-v1|wrong-majority-3-v1) ;;
    *) echo "unsupported ablation schedule: $ABLATION_SCHEDULE" >&2; exit 2 ;;
esac
case "$ABLATION_FULL_SUITE:$ABLATION_RESUME" in
    true:true|true:false|false:true|false:false) ;;
    *) echo "invalid ablation suite or resume flag" >&2; exit 2 ;;
esac
if [[ ! "$ABLATION_SHARD_INDEX" =~ ^[0-9]+$ || ! "$ABLATION_SHARD_COUNT" =~ ^[1-9][0-9]*$ ]]; then
    echo "ablation shard index/count must be non-negative/positive integers" >&2
    exit 2
fi
if (( ABLATION_SHARD_INDEX >= ABLATION_SHARD_COUNT )); then
    echo "ablation shard index is outside the registered range" >&2
    exit 2
fi
if [[ "$ABLATION_STARTUP_ONLY" == true && -z "$PROMPT_CONDITION" ]]; then
    echo "startup-only mode is restricted to prompt ablations" >&2
    exit 2
fi
if [[ -n "$EXISTING_VLLM_BASE_URL" ]]; then
    [[ -n "$PROMPT_CONDITION" ]] || { echo "server reuse is restricted to prompt ablations" >&2; exit 2; }
    [[ -z "$ABLATION_FOLLOWUP_INDICES" ]] || { echo "a reused server cannot schedule nested follow-up grids" >&2; exit 2; }
    [[ "$EXISTING_VLLM_BASE_URL" =~ ^http://127\.0\.0\.1:[0-9]+/v1$ ]] || { echo "reused vLLM URL must be a loopback /v1 endpoint" >&2; exit 2; }
fi
if [[ -n "$PROMPT_CONDITION" ]]; then
    case "$PROMPT_CONDITION" in
        v2_plain_objective|v2_v1_objective|v2_no_horizon|v2_v1_timing) ;;
        v2_parallel_plain_objective|v2_faithful_timing|v2_switch_first|v2_game_setup_paraphrase) ROBUSTNESS_PROMPT=true ;;
        v2_faithful_plain_objective|v2_round_count_objective|v2_total_reward_objective|v2_signed_reward_objective|v2_risk_avoidance_cue) ROBUSTNESS_PROMPT=true ;;
        *) echo "unregistered prompt ablation" >&2; exit 2 ;;
    esac
    if [[ ( "$PROMPT_CONDITION" == v2_signed_reward_objective || "$PROMPT_CONDITION" == v2_risk_avoidance_cue ) &&
          ( "$MODEL_KEY" != gemma4-31b || "$INSTRUCTION_VARIANT" != individual_goal ||
            "$CAMPAIGN_DESIGN" != open_weight_v2_ablation_50_v1 || "$RUN_PSEUDOCODE" == true ) ]]; then
        echo "$PROMPT_CONDITION is restricted to the explicit Gemma individual 50-game campaign" >&2; exit 2
    fi
    if [[ "$ROBUSTNESS_PROMPT" == true ]]; then
        if [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 &&
              "$CAMPAIGN_DESIGN" != open_weight_v2_ablation_50_v1 ]]; then
            echo "the compiled v2 ablation profile requires open_weight_v2_ablation_50_v1" >&2
            exit 2
        fi
        if [[ "$CAMPAIGN_DESIGN" == support_grid ]]; then
            EXPECTED_PROMPT_REPLICATES=3
        elif [[ "$ABLATION_SCHEDULE" == full-v1 ]]; then
            EXPECTED_PROMPT_REPLICATES=10
        else
            EXPECTED_PROMPT_REPLICATES=3
        fi
        if [[ "$PROMPT_VERSION" != v2 || "$ACTIVATION_CAPTURE_PROFILE" != none || "$REPLICATES_OVERRIDE" != "$EXPECTED_PROMPT_REPLICATES" || "$CONTROL_SUITE" != none ]]; then
            echo "robustness ablations require the registered capture-free v2 schedule" >&2
            exit 2
        fi
    elif [[ "$CAMPAIGN_DESIGN" != support_grid || "$PROMPT_VERSION" != v2 || "$ACTIVATION_CAPTURE_PROFILE" != none || "$REPLICATES_OVERRIDE" != 3 || "$CONTROL_SUITE" != none ]]; then
        echo "ablations require a capture-free three-replicate v2 support grid without controls" >&2
        exit 2
    fi
fi
if [[ "$CAMPAIGN_DESIGN" == open_weight_v2_ablation_50_v1 &&
      ( "$ROBUSTNESS_PROMPT" != true || "$PROMPT_VERSION" != v2 ||
        "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ) ]]; then
    echo "the v2 ablation 50 design requires a registered v2 condition and compiled comparison profile" >&2
    exit 2
fi
MODEL_ROOT="${AMOS_MODEL_ROOT:-$PROJECT_DIR/checkpoints}"
[[ "$GEMMA_ONLINE_MIXTURE" != true ]] || MODEL_ROOT="${AMOS_MODEL_ROOT:-$MODEL_ROOT}"
RUNTIME_DIR="${AMOS_INFERENCE_ENV:-$PROJECT_DIR/.venv-vllm}"
# vLLM may build CUDA extensions lazily during compiled startup. Keep the
# selected environment's helper executables (notably ninja) discoverable by
# those subprocesses even when vLLM itself is invoked by absolute path.
export PATH="$RUNTIME_DIR/bin:$PATH"
RUNNER_PYTHON="${AMOS_RUNNER_PYTHON:-$RUNTIME_DIR/bin/python}"
# The default keeps the historical shared log location. Recovery jobs may
# override this with node-local storage because compiled vLLM/CuTe can close
# inherited log descriptors during JIT warmup, which is unreliable on BeeGFS.
LOG_DIR="${AMOS_LOG_DIR:-$PROJECT_DIR/vllm-logs}"
PORT="$((20000 + SLURM_JOB_ID % 20000))"
SERVER_STARTUP_POLL_SECONDS=10
VLLM_ENGINE_READY_TIMEOUT_SECONDS=1800
if [[ -n "$PROMPT_CONDITION" && "$MODEL_KEY" == gemma4-31b ]]; then
    # Gemma's 58-GiB checkpoint can take much longer to read when BeeGFS is
    # congested. Give loading and post-load KV initialization a 90-minute
    # window; follow-up grids reuse the same live server below.
    SERVER_STARTUP_TIMEOUT_SECONDS=5400
    VLLM_ENGINE_READY_TIMEOUT_SECONDS=5400
fi
SERVER_STARTUP_ATTEMPTS="$((
    (SERVER_STARTUP_TIMEOUT_SECONDS + SERVER_STARTUP_POLL_SECONDS - 1)
    / SERVER_STARTUP_POLL_SECONDS
))"

if [[ -z "$EXECUTION_PROFILE" ]]; then
    if [[ "$MODEL_KEY" == gpt-oss-20b || "$MODEL_KEY" == gpt-oss-120b ]]; then
        EXECUTION_PROFILE=gpt_oss_thinking_budget_2048_v1
    elif [[ "$MODEL_KEY" == qwen3.8-27b ]]; then
        EXECUTION_PROFILE=qwen38_thinking_history_eos_guard_2048_v1
    elif [[ "$MODEL_KEY" == qwen3.6-27b ]]; then
        EXECUTION_PROFILE=qwen36_27b_thinking_history_compat_2048_v1
    elif [[ "$MODEL_KEY" == qwen3.5-4b || "$MODEL_KEY" == qwen3.6-35b-a3b ]]; then
        EXECUTION_PROFILE=qwen_thinking_history_eos_guard_2048_v1
    else
        EXECUTION_PROFILE=standard
    fi
fi

case "$CAMPAIGN_DESIGN" in
    gemma4_masked_explorer_v1)
        CAMPAIGN_SCOPE="gemma4-masked-explorer-v1"
        REPLICATES=10
        ;;
    gemma4_gpt6_luna_online_mixture_v1|gemma4_gpt6_luna_online_mixture_seeds6to10_v1)
        CAMPAIGN_SCOPE="gemma4-gpt6-luna-online-mixture-v1"
        REPLICATES=5
        ;;
    gemma4_online_policy_mixture_disclosed_v1)
        CAMPAIGN_SCOPE="gemma4-online-policy-mixture-disclosed-v1"
        REPLICATES=5
        ;;
    gemma4_risk_random_mixture_v1)
        CAMPAIGN_SCOPE="gemma4-risk-random-mixture-v1"
        REPLICATES=5
        ;;
    gemma4_online_policy_mixture_v1)
        CAMPAIGN_SCOPE="gemma4-online-policy-mixture-v1"
        REPLICATES=5
        ;;
    gemma4_online_policy_mixture_seeds6to10_v1)
        CAMPAIGN_SCOPE="gemma4-online-policy-mixture-seeds6to10-v1"
        REPLICATES=5
        ;;
    gemma4_shared_objective_clue_50_v1)
        CAMPAIGN_SCOPE="gemma4-shared-objective-clue"
        REPLICATES=10
        ;;
    support_grid)
        CAMPAIGN_SCOPE="assigned-support-grid"
        REPLICATES=3
        ;;
    wrong_majority_6_4)
        CAMPAIGN_SCOPE="assigned-wrong-majority-6-4"
        REPLICATES=30
        ;;
    wrong_majority_7_3)
        CAMPAIGN_SCOPE="assigned-wrong-majority-7-3"
        REPLICATES=10
        ;;
    wrong_majority_8_2)
        CAMPAIGN_SCOPE="assigned-wrong-majority-8-2"
        REPLICATES=10
        ;;
    wrong_majority_9_1)
        CAMPAIGN_SCOPE="assigned-wrong-majority-9-1"
        REPLICATES=10
        ;;
    wrong_majority_sweep)
        CAMPAIGN_SCOPE="assigned-wrong-majority-sweep"
        REPLICATES=10
        ;;
    open_weight_comparison_50_v1)
        CAMPAIGN_SCOPE="open-weight-v2-comparison-50-fixed-horizon-v1"
        REPLICATES=10
        ;;
    pnas_v7_baseline_wrong_majority_40_v1)
        CAMPAIGN_SCOPE="pnas-v7-baseline-wrong-majority-40"
        REPLICATES=10
        ;;
    pnas_v10_baseline_wrong_majority_40_v1)
        CAMPAIGN_SCOPE="pnas-v10-baseline-wrong-majority-40"
        REPLICATES=10
        ;;
    pnas_v7_baseline_remaining_50_v1)
        CAMPAIGN_SCOPE="pnas-v7-baseline-remaining-50"
        REPLICATES=10
        ;;
    pnas_v10_baseline_remaining_50_v1)
        CAMPAIGN_SCOPE="pnas-v10-baseline-remaining-50"
        REPLICATES=10
        ;;
    v2_population_n20_90_v1|v2_population_n30_90_v1)
        CAMPAIGN_SCOPE="v2-population-scaling"
        REPLICATES=10
        ;;
    v2_correct_majority_40_v1)
        CAMPAIGN_SCOPE="v2-correct-majority"
        REPLICATES=10
        ;;
    open_weight_v3_comparison_50_v1)
        CAMPAIGN_SCOPE="open-weight-v3-comparison-50-fixed-horizon-v1"
        REPLICATES=10
        ;;
    open_weight_v4_comparison_50_v1)
        CAMPAIGN_SCOPE="open-weight-v4-comparison-50-fixed-horizon-v1"
        REPLICATES=10
        ;;
    open_weight_v5_comparison_50_v1)
        CAMPAIGN_SCOPE="open-weight-v5-comparison-50-fixed-horizon-v1"
        REPLICATES=10
        ;;
    open_weight_v2_ablation_50_v1)
        CAMPAIGN_SCOPE="open-weight-v2-ablation-50-fixed-horizon-v1"
        REPLICATES=10
        ;;
    eleven_agent_tie_observation_v1)
        CAMPAIGN_SCOPE="eleven-agent-tie-observation-first-wave-v1"
        REPLICATES=10
        ;;
    *)
        echo "unsupported campaign design: $CAMPAIGN_DESIGN" >&2
        exit 2
        ;;
esac
if [[ -n "$REPLICATES_OVERRIDE" ]]; then
    if [[ ! "$REPLICATES_OVERRIDE" =~ ^[1-9][0-9]*$ ]] || (( REPLICATES_OVERRIDE > REPLICATES )); then
        echo "replicates override must be between 1 and $REPLICATES for $CAMPAIGN_DESIGN" >&2
        exit 2
    fi
    REPLICATES="$REPLICATES_OVERRIDE"
fi
if [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 &&
      "$REPLICATES" != 10 ]]; then
    echo "the open-weight comparison profile requires exactly 10 replicates" >&2
    exit 2
fi
case "$INSTRUCTION_VARIANT" in
    individual_goal)
        CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-open-weight-v1"
        if [[ "$CAMPAIGN_DESIGN" == support_grid ]]; then
            if [[ "$PROMPT_VERSION" == v7 ]]; then
                CAMPAIGN_ID="assigned-support-grid-individual-goal-pnas"
            else
                CAMPAIGN_ID="assigned-support-grid-individual-goal-open-weight-v3"
            fi
        fi
        ;;
    baseline)
        CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-open-weight-v1"
        if [[ "$CAMPAIGN_DESIGN" == support_grid ]]; then
            if [[ "$PROMPT_VERSION" == v7 ]]; then
                CAMPAIGN_ID="assigned-support-grid-group-goal-pnas"
            else
                CAMPAIGN_ID="assigned-support-grid-group-goal-open-weight-v3"
            fi
        fi
        ;;
    *)
        echo "unsupported instruction variant: $INSTRUCTION_VARIANT" >&2
        exit 2
        ;;
esac
case "$EXECUTION_PROFILE" in
    standard)
        ;;
    gpt_oss_thinking_budget_2048_v1)
        if [[ "$MODEL_KEY" != gpt-oss-20b && "$MODEL_KEY" != gpt-oss-120b ]]; then
            echo "GPT-OSS thinking-budget profile requires a registered GPT-OSS model" >&2
            exit 2
        fi
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-gpt-oss-thinking-budget-2048-v1"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-gpt-oss-thinking-budget-2048-v1"
        fi
        ;;
    qwen_thinking_history_2048_v1)
        case "$MODEL_KEY" in
            qwen3.5-4b|qwen3.6-27b|qwen3.6-35b-a3b|qwen3.8-27b)
                ;;
            *)
                echo "Qwen thinking-history profile requires a Qwen model" >&2
                exit 2
                ;;
        esac
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-qwen-thinking-history-2048-v1"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-qwen-thinking-history-2048-v1"
        fi
        ;;
    qwen36_27b_thinking_history_compat_2048_v1)
        if [[ "$MODEL_KEY" != qwen3.6-27b ]]; then
            echo "Qwen3.6-27B compatibility profile requires qwen3.6-27b" >&2
            exit 2
        fi
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-qwen36-27b-thinking-history-compat-2048-v1"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-qwen36-27b-thinking-history-compat-2048-v1"
        fi
        ;;
    qwen_thinking_history_eos_guard_2048_v1)
        case "$MODEL_KEY" in
            qwen3.5-4b|qwen3.6-27b|qwen3.6-35b-a3b)
                ;;
            *)
                echo "Qwen EOS-guard profile requires a registered Qwen model" >&2
                exit 2
                ;;
        esac
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-qwen-thinking-history-eos-guard-2048-v1"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-qwen-thinking-history-eos-guard-2048-v1"
        fi
        ;;
    qwen38_thinking_history_eos_guard_2048_v1)
        if [[ "$MODEL_KEY" != qwen3.8-27b ]]; then
            echo "Qwen3.8 EOS-guard profile requires qwen3.8-27b" >&2
            exit 2
        fi
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-qwen38-thinking-history-eos-guard-2048-v1"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-qwen38-thinking-history-eos-guard-2048-v1"
        fi
        ;;
    nemotron_thinking_history_force_nonempty_content_2048_v1)
        case "$MODEL_KEY" in
            nemotron-nano-9b-v2|nemotron-super-49b-v1-5-fp8|nemotron-cascade-2-30b-a3b) ;;
            *) echo "Nemotron reasoning profile requires an NVIDIA Nemotron model" >&2; exit 2 ;;
        esac
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-nemotron-history-force-content-2048-v1"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-nemotron-history-force-content-2048-v1"
        fi
        ;;
    nemotron_text_boundary_compat_force_nonempty_content_2048_v1)
        case "$MODEL_KEY" in
            nemotron-nano-9b-v2|nemotron-super-49b-v1-5-fp8) ;;
            *) echo "Nemotron text-boundary compatibility profile requires Nano v2 or Super v1.5" >&2; exit 2 ;;
        esac
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-nemotron-text-boundary-compat-force-content-2048-v1"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-nemotron-text-boundary-compat-force-content-2048-v1"
        fi
        ;;
    nemotron_super_structured_output_in_reasoning_force_nonempty_content_2048_v1)
        echo "Retired diagnostic profile suppressed reasoning; use nemotron_thinking_boundary_budget_2048_v3" >&2
        exit 2
        ;;
    nemotron_thinking_boundary_budget_2048_v2)
        echo "Retired profile; its smoke exposed early unclosed reasoning. Use nemotron_thinking_boundary_budget_2048_v3" >&2
        exit 2
        ;;
    nemotron_thinking_boundary_budget_2048_v3)
        case "$MODEL_KEY" in
            nemotron-nano-9b-v2|nemotron-super-49b-v1-5-fp8) ;;
            *) echo "Nemotron thinking compatibility requires Nano or Super" >&2; exit 2 ;;
        esac
        if [[ "$ACTIVATION_CAPTURE_PROFILE" != none ]]; then
            echo "Nemotron thinking compatibility does not support activation capture" >&2; exit 2
        fi
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-nemotron-thinking-boundary-budget-2048-v3"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-nemotron-thinking-boundary-budget-2048-v3"
        fi
        ;;
    nemotron_thinking_boundary_budget_2048_v4)
        if [[ "$MODEL_KEY" != nemotron-super-49b-v1-5-fp8 ||
              "$MEMORY_TREATMENT_BUNDLE" != true || "$PROMPT_VERSION" != v2 ||
              "$CAMPAIGN_DESIGN" != open_weight_comparison_50_v1 ]]; then
            echo "Nemotron handoff v4 is restricted to Super canonical-v2 memory campaigns" >&2
            exit 2
        fi
        if [[ "$ACTIVATION_CAPTURE_PROFILE" != none ]]; then
            echo "Nemotron handoff v4 does not support activation capture" >&2; exit 2
        fi
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-goal-nemotron-thinking-boundary-budget-2048-v4"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-group-goal-nemotron-thinking-boundary-budget-2048-v4"
        fi
        ;;
    *)
        echo "unsupported execution profile: $EXECUTION_PROFILE" >&2
        exit 2
        ;;
esac
if [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 ]]; then
    if [[ "$CAMPAIGN_DESIGN" == open_weight_comparison_50_v1 ]]; then
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-objective-v2"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-collective-objective-v2"
        fi
    elif [[ "$CAMPAIGN_DESIGN" == open_weight_v3_comparison_50_v1 ]]; then
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-objective-v3"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-collective-objective-v3"
        fi
    elif [[ "$CAMPAIGN_DESIGN" == open_weight_v4_comparison_50_v1 ]]; then
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-objective-v4"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-collective-objective-v4"
        fi
    elif [[ "$CAMPAIGN_DESIGN" == open_weight_v5_comparison_50_v1 ]]; then
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-objective-v5"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-collective-objective-v5"
        fi
    elif [[ "$CAMPAIGN_DESIGN" == gemma4_shared_objective_clue_50_v1 ]]; then
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-objective-v6"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-collective-objective-v6"
        fi
    elif [[ "$CAMPAIGN_DESIGN" == pnas_v7_baseline_wrong_majority_40_v1 ||
            "$CAMPAIGN_DESIGN" == pnas_v7_baseline_remaining_50_v1 ]]; then
        CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-objective-v7"
    elif [[ "$CAMPAIGN_DESIGN" == pnas_v10_baseline_wrong_majority_40_v1 ||
            "$CAMPAIGN_DESIGN" == pnas_v10_baseline_remaining_50_v1 ]]; then
        CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-objective-v10"
    else
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-individual-objective-v2"
        else
            CAMPAIGN_ID="$CAMPAIGN_SCOPE-collective-objective-v2"
        fi
    fi
fi
case "$PROMPT_VERSION" in
    v1)
        ;;
    v2|v3|v4|v5|v6|v7|v10)
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            CAMPAIGN_ID="${CAMPAIGN_ID/-individual-goal-/-individual-objective-${PROMPT_VERSION}-}"
        else
            CAMPAIGN_ID="${CAMPAIGN_ID/-group-goal-/-collective-objective-${PROMPT_VERSION}-}"
        fi
        ;;
    *)
        echo "unsupported prompt version: $PROMPT_VERSION" >&2
        exit 2
        ;;
esac
case "$ACTIVATION_CAPTURE_PROFILE" in
    none)
        ;;
    pre_action_residual_stream_bf16_v1)
        if [[ "$PROMPT_VERSION" != v2 && "$PROMPT_VERSION" != v3 && "$PROMPT_VERSION" != v4 ]]; then
            echo "activation capture is supported only for prompt v2, v3, and v4" >&2
            exit 2
        fi
        CAMPAIGN_ID="$CAMPAIGN_ID-activations-pre-action-residual-stream-bf16-v1"
        ;;
    prompt_end_and_pre_action_residual_stream_bf16_v1)
        if [[ "$PROMPT_VERSION" != v2 && "$PROMPT_VERSION" != v3 && "$PROMPT_VERSION" != v4 ]]; then
            echo "activation capture is supported only for prompt v2, v3, and v4" >&2
            exit 2
        fi
        CAMPAIGN_ID="$CAMPAIGN_ID-activations-prompt-end-and-pre-action-residual-stream-bf16-v1"
        ;;
    *)
        echo "unsupported activation capture profile: $ACTIVATION_CAPTURE_PROFILE" >&2
        exit 2
        ;;
esac
case "$REQUEST_RETRY_PROFILE" in
    none)
        ;;
    failure-aware-6-attempt-policy-1)
        CAMPAIGN_ID="$CAMPAIGN_ID-retry-fa6-policy1"
        ;;
    *)
        echo "unsupported request retry profile: $REQUEST_RETRY_PROFILE" >&2
        exit 2
        ;;
esac
case "$SAMPLING_MODE" in
    model_recommended)
        CAMPAIGN_ID="$CAMPAIGN_ID-sampling-model-recommended"
        ;;
    uniform)
        ;;
    *)
        echo "unsupported sampling mode: $SAMPLING_MODE" >&2
        exit 2
        ;;
esac
case "$PREFIX_CACHE_MODE" in
    auto|disabled)
        ;;
    enabled)
        CAMPAIGN_ID="$CAMPAIGN_ID-prefix-cache"
        ;;
    *)
        echo "unsupported prefix cache mode: $PREFIX_CACHE_MODE" >&2
        exit 2
        ;;
esac
if [[ -n "$CAMPAIGN_TAG" ]]; then
    if [[ ! "$CAMPAIGN_TAG" =~ ^[a-z0-9][a-z0-9-]{0,63}$ ]]; then
        echo "campaign tag must be 1-64 lowercase letters, digits, or hyphens" >&2
        exit 2
    fi
    CAMPAIGN_ID="$CAMPAIGN_ID-$CAMPAIGN_TAG"
fi
if [[ ( "$PROMPT_VERSION" == v3 || "$PROMPT_VERSION" == v4 || "$PROMPT_VERSION" == v5 || "$PROMPT_VERSION" == v6 ) && "$CONTROL_SUITE" != none ]]; then
    echo "prompt v3/v4/v5/v6 does not support registered control suites" >&2
    exit 2
elif [[ "$CAMPAIGN_DESIGN" == wrong_majority_sweep && "$ROBUSTNESS_PROMPT" != true ]]; then
    echo "wrong_majority_sweep requires a registered robustness prompt condition" >&2
    exit 2
fi
case "$CONTROL_SUITE" in
    none|v2_model_control_suite) ;;
    *)
        echo "unsupported control suite: $CONTROL_SUITE" >&2
        exit 2
        ;;
esac
OUTPUT_ROOT="$PROJECT_DIR/vllm-results/$CAMPAIGN_ID"
OUTPUT_DIR="$OUTPUT_ROOT/$MODEL_KEY"
if [[ ( "$PROMPT_VERSION" == v7 || "$PROMPT_VERSION" == v10 ) && -n "$PNAS_V7_OUTPUT_ROOT" ]]; then
    OUTPUT_ROOT="$PNAS_V7_OUTPUT_ROOT"
    OUTPUT_DIR="$OUTPUT_ROOT/$MODEL_KEY"
    # The native hybrid planner already supplies the complete model root.
    # Keep startup's mkdir from making an unjournaled child before preflight.
    if [[ "$PNAS_V7_DRIVER" == hybrid ]]; then
        OUTPUT_DIR="$OUTPUT_ROOT"
    fi
    case "$PNAS_DISPATCH_VERSION:$PNAS_V7_DRIVER:$PNAS_V7_FAMILY" in
        v10:controls:arrivals|v10:controls:withdrawals)
            # The fork runner creates the model subdirectory after startup preflight.
            OUTPUT_DIR="$OUTPUT_ROOT"
            ;;
    esac
fi
if [[ "$GEMMA_ONLINE_MIXTURE" == true ]]; then
    CAMPAIGN_ID="$CAMPAIGN_DESIGN-$CAMPAIGN_TAG"
    OUTPUT_ROOT="$PROJECT_DIR/vllm-results/$CAMPAIGN_DESIGN/$CAMPAIGN_TAG"
    OUTPUT_DIR="$OUTPUT_ROOT"
fi
if [[ "$GEMMA_SHARED_OBJECTIVE" == true ]]; then
    OUTPUT_ROOT="$PROJECT_DIR/vllm-results/$CAMPAIGN_DESIGN/$CAMPAIGN_TAG/$MODEL_KEY"
    OUTPUT_DIR="$OUTPUT_ROOT"
fi
if [[ "$POPULATION_SCALING" == true ]]; then
    OUTPUT_ROOT="$PROJECT_DIR/vllm-results/v2_population_scaling_v1/$CAMPAIGN_TAG/$MODEL_KEY"
    OUTPUT_DIR="$OUTPUT_ROOT"
fi
if [[ "$V2_CORRECT_MAJORITY" == true ]]; then
    OUTPUT_ROOT="$PROJECT_DIR/results/v2-correct-majority-40-v1/$CAMPAIGN_TAG/$MODEL_KEY"
    OUTPUT_DIR="$OUTPUT_ROOT"
fi
if [[ -n "$PROMPT_CONDITION" ]]; then
    CAMPAIGN_ID="${CAMPAIGN_ID}-${PROMPT_CONDITION//_/-}"
    OBJECTIVE=collective
    [[ "$INSTRUCTION_VARIANT" == individual_goal ]] && OBJECTIVE=individual
    if [[ "$ABLATION_FULL_SUITE" == true ]]; then
        OUTPUT_DIR="$ABLATION_RESULTS_ROOT/$CAMPAIGN_TAG/$MODEL_KEY/$OBJECTIVE/$PROMPT_CONDITION"
    else
        OUTPUT_DIR="$PROJECT_DIR/results/prompt-ablations/$CAMPAIGN_TAG/$MODEL_KEY/$OBJECTIVE/$PROMPT_CONDITION"
    fi
    OUTPUT_ROOT="$OUTPUT_DIR"
fi
if [[ "$MEMORY_TREATMENT_BUNDLE" == true ]]; then
    CAMPAIGN_ID="$MEMORY_TREATMENT_CAMPAIGN_FAMILY-$CAMPAIGN_TAG-$MODEL_KEY"
    OUTPUT_ROOT="$PROJECT_DIR/vllm-results/$MEMORY_TREATMENT_CAMPAIGN_FAMILY/$CAMPAIGN_TAG/$MODEL_KEY"
    OUTPUT_DIR="$OUTPUT_ROOT"
fi
if [[ "$ELEVEN_AGENT_PROBES_ONLY" == true ]]; then
    OUTPUT_ROOT="$BASELINE_BELIEF_PROBE_OUTPUT_DIR"
    OUTPUT_DIR="$BASELINE_BELIEF_PROBE_OUTPUT_DIR"
fi
ACTIVATION_CAPTURE_DIR=
ACTIVATION_WORKER_CLASS=consensus_dynamics.vllm_activation_worker.ActivationCaptureWorker
if [[ "$ACTIVATION_CAPTURE_PROFILE" != none ]]; then
    ACTIVATION_CAPTURE_DIR="$OUTPUT_DIR/activation-captures-job-$SLURM_JOB_ID"
fi

TENSOR_PARALLEL=1
EXPECTED_GPUS=1
GPU_MEMORY_UTILIZATION=0.90
MAX_MODEL_LEN=65536
MAX_OUTPUT_TOKENS=8192
THINKING_MODE=native
THINKING_INTERFACE=qwen
THINKING_TOKEN_BUDGET=2048
REASONING_EFFORT=none
REASONING_HISTORY_MODE=all_turns
REASONING_HISTORY_TEMPLATE_SOURCE=
REASONING_HISTORY_TEMPLATE_SOURCE_KIND=raw
REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=
VLLM_REASONING_CONFIG=
VLLM_QWEN_REASONING_EOS_GUARD=false
VLLM_DISABLE_ANY_WHITESPACE=true
VLLM_MODEL_RUNNER=v1
VLLM_EXECUTION_MODE=compiled
SERVER_EXTRA=()
add_enforce_eager() {
    local option
    for option in "${SERVER_EXTRA[@]}"; do
        [[ "$option" == "--enforce-eager" ]] && return
    done
    SERVER_EXTRA+=(--enforce-eager)
}
remove_enforce_eager() {
    local option
    local filtered_server_extra=()
    for option in "${SERVER_EXTRA[@]}"; do
        [[ "$option" == "--enforce-eager" ]] || filtered_server_extra+=("$option")
    done
    SERVER_EXTRA=("${filtered_server_extra[@]}")
}

case "$MODEL_KEY" in
    gemma4-31b)
        MODEL_ID="google/gemma-4-31B-it"
        MODEL_PATH="$MODEL_ROOT/gemma-4-31B-it"
        MAX_MODEL_LEN=65536
        MAX_OUTPUT_TOKENS=4096
        THINKING_INTERFACE=legacy
        REASONING_EFFORT=medium
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=0aca37ec0d573b7478115a50a38d24cab3db73956841f86c454869a0be92dc33
        SERVER_EXTRA=(--language-model-only --reasoning-parser gemma4)
        ;;
    qwen3.5-4b)
        MODEL_ID="Qwen/Qwen3.5-4B"
        MODEL_PATH="$MODEL_ROOT/Qwen3.5-4B"
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=7041241d8b8a1041c732375d64e323bf7007f20967c9d9eba0056d37f675ba4c
        SERVER_EXTRA=(--language-model-only --reasoning-parser qwen3)
        ;;
    qwen3.6-27b)
        MODEL_ID="Qwen/Qwen3.6-27B"
        MODEL_PATH="$MODEL_ROOT/Qwen3.6-27B"
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=94674d8728d20bb387793508ebab6f44699acd377dd116901c364833a4d3b86f
        ;;
    llama3.1-70b)
        MODEL_ID="meta-llama/Llama-3.1-70B-Instruct"
        MODEL_PATH="$MODEL_ROOT/Llama-3.1-70B-Instruct"
        TENSOR_PARALLEL=2
        EXPECTED_GPUS=2
        GPU_MEMORY_UTILIZATION=0.88
        MAX_MODEL_LEN=65536
        MAX_OUTPUT_TOKENS=2048
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        VLLM_MODEL_RUNNER=v2
        VLLM_EXECUTION_MODE=eager
        SERVER_EXTRA=(--enforce-eager)
        ;;
    qwen3.6-35b-a3b)
        MODEL_ID="Qwen/Qwen3.6-35B-A3B"
        MODEL_PATH="$MODEL_ROOT/Qwen3.6-35B-A3B"
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=94674d8728d20bb387793508ebab6f44699acd377dd116901c364833a4d3b86f
        SERVER_EXTRA=(--language-model-only --reasoning-parser qwen3)
        ;;
    gpt-oss-120b)
        MODEL_ID="openai/gpt-oss-120b"
        MODEL_PATH="$MODEL_ROOT/gpt-oss-120b"
        GPU_MEMORY_UTILIZATION=0.88
        # The standard Harmony profile has no validated thinking-token budget.
        # Keep its truncation-free 8,192-token completion cap; the separately
        # versioned budgeted profile below supplies explicit Harmony boundaries.
        MAX_OUTPUT_TOKENS=8192
        THINKING_INTERFACE=gpt-oss
        THINKING_TOKEN_BUDGET=
        REASONING_EFFORT=medium
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=6ee0d58575da288b1a6b3584add7073f46f0c320f3b52a34eff980cfdad926be
        MAX_MODEL_LEN=65536
        SERVER_EXTRA=(--reasoning-parser openai_gptoss)
        ;;
    qwen3.8-27b)
        MODEL_ID="Qwen/Qwen3.8-27B"
        MODEL_PATH="$MODEL_ROOT/Qwen3.8-27B"
        REASONING_EFFORT=medium
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=92112442e8d70cd3aca2fd5d0d34d627b2d4daf85dacb0ec3b3933f59ae26ef2
        MAX_MODEL_LEN=65536
        SERVER_EXTRA=(--language-model-only --reasoning-parser qwen3)
        ;;
    gemma2-27b)
        MODEL_ID="google/gemma-2-27b-it"
        MODEL_PATH="$MODEL_ROOT/gemma-2-27b-it"
        MAX_MODEL_LEN=8192
        MAX_OUTPUT_TOKENS=2048
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        ;;
    qwen2.5-32b)
        MODEL_ID="Qwen/Qwen2.5-32B-Instruct"
        MODEL_PATH="$MODEL_ROOT/Qwen2.5-32B-Instruct"
        MAX_MODEL_LEN=32768
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        ;;
    llama3.3-70b)
        MODEL_ID="meta-llama/Llama-3.3-70B-Instruct"
        MODEL_PATH="$MODEL_ROOT/Llama-3.3-70B-Instruct"
        TENSOR_PARALLEL=2
        EXPECTED_GPUS=2
        GPU_MEMORY_UTILIZATION=0.88
        MAX_OUTPUT_TOKENS=2048
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        VLLM_MODEL_RUNNER=v2
        VLLM_EXECUTION_MODE=eager
        SERVER_EXTRA=(--enforce-eager)
        ;;
    gemma3-27b)
        MODEL_ID="google/gemma-3-27b-it"
        MODEL_PATH="$MODEL_ROOT/gemma-3-27b-it"
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        ;;
    gpt-oss-20b)
        MODEL_ID="openai/gpt-oss-20b"
        MODEL_PATH="$MODEL_ROOT/gpt-oss-20b"
        GPU_MEMORY_UTILIZATION=0.88
        if [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 ]]; then
            GPU_MEMORY_UTILIZATION=0.90
        fi
        MAX_OUTPUT_TOKENS=8192
        THINKING_INTERFACE=gpt-oss
        THINKING_TOKEN_BUDGET=
        REASONING_EFFORT=medium
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=6ee0d58575da288b1a6b3584add7073f46f0c320f3b52a34eff980cfdad926be
        SERVER_EXTRA=(--reasoning-parser openai_gptoss)
        ;;
    qwen3-vl-32b)
        MODEL_ID="Qwen/Qwen3-VL-32B-Instruct"
        MODEL_PATH="$MODEL_ROOT/Qwen3-VL-32B-Instruct"
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        SERVER_EXTRA=(--limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0)
        ;;
    qwen3.5-27b)
        MODEL_ID="Qwen/Qwen3.5-27B"
        MODEL_PATH="$MODEL_ROOT/Qwen3.5-27B"
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=7041241d8b8a1041c732375d64e323bf7007f20967c9d9eba0056d37f675ba4c
        SERVER_EXTRA=(--language-model-only --reasoning-parser qwen3)
        ;;
    gemma2-9b)
        MODEL_ID="google/gemma-2-9b-it"
        MODEL_PATH="$MODEL_ROOT/gemma-2-9b-it"
        MAX_MODEL_LEN=8192
        THINKING_MODE=disabled
        MAX_OUTPUT_TOKENS=2048
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        ;;
    llama3.1-8b)
        MODEL_ID="meta-llama/Llama-3.1-8B-Instruct"
        MODEL_PATH="$MODEL_ROOT/meta-llama--Llama-3.1-8B-Instruct"
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        ;;
    qwen2.5-7b)
        MODEL_ID="Qwen/Qwen2.5-7B-Instruct"
        MODEL_PATH="$MODEL_ROOT/Qwen2.5-7B-Instruct"
        MAX_MODEL_LEN=32768
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        ;;
    qwen3-8b)
        MODEL_ID="Qwen/Qwen3-8B"
        MODEL_PATH="$MODEL_ROOT/Qwen3-8B"
        MAX_MODEL_LEN=40960
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/tokenizer_config.json"
        REASONING_HISTORY_TEMPLATE_SOURCE_KIND=tokenizer_config
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=31742ff257613d853f000381a5edd1b123568400fd4720caa19be508373d0b3b
        SERVER_EXTRA=(--language-model-only --reasoning-parser qwen3)
        ;;
    qwen3-vl-8b)
        MODEL_ID="Qwen/Qwen3-VL-8B-Instruct"
        MODEL_PATH="$MODEL_ROOT/Qwen3-VL-8B-Instruct"
        THINKING_MODE=disabled
        THINKING_INTERFACE=legacy
        THINKING_TOKEN_BUDGET=
        REASONING_HISTORY_MODE=actions_only
        SERVER_EXTRA=(--limit-mm-per-prompt.image 0 --limit-mm-per-prompt.video 0)
        ;;
    gemma4-e4b)
        MODEL_ID="google/gemma-4-E4B-it"
        MODEL_PATH="$MODEL_ROOT/gemma-4-E4B-it"
        THINKING_INTERFACE=legacy
        REASONING_EFFORT=medium
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256=13c22bbd6bdc80a99d1ed60f535343fd2f4d82b3f1fdb07d3ca41307b26bc8a2
        SERVER_EXTRA=(--language-model-only --reasoning-parser gemma4)
        ;;
    nemotron-nano-9b-v2)
        MODEL_ID="nvidia/NVIDIA-Nemotron-Nano-9B-v2"
        MODEL_PATH="$MODEL_ROOT/NVIDIA-Nemotron-Nano-9B-v2"
        REVISION="6533e8de2c68e4536bf7c411d7a3ce5734111476"
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/tokenizer_config.json"
        REASONING_HISTORY_TEMPLATE_SOURCE_KIND=tokenizer_config
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256="?"
        SERVER_EXTRA=(--trust-remote-code --reasoning-parser nemotron_v3 --mamba-ssm-cache-dtype float32)
        ;;
    nemotron-super-49b-v1-5-fp8)
        MODEL_ID="nvidia/Llama-3_3-Nemotron-Super-49B-v1_5-FP8"
        MODEL_PATH="$MODEL_ROOT/Llama-3_3-Nemotron-Super-49B-v1_5-FP8"
        REVISION="04822723e77e036ddf2d24e83c6d469d3b009252"
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/tokenizer_config.json"
        REASONING_HISTORY_TEMPLATE_SOURCE_KIND=tokenizer_config
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256="?"
        SERVER_EXTRA=(--trust-remote-code --quantization modelopt --reasoning-parser nemotron_v3)
        ;;
    nemotron-cascade-2-30b-a3b)
        MODEL_ID="nvidia/Nemotron-Cascade-2-30B-A3B"
        MODEL_PATH="$MODEL_ROOT/Nemotron-Cascade-2-30B-A3B"
        REVISION="6327cdbcf907e1c7cec9cb29fb6e6cebdf8feaf7"
        REASONING_HISTORY_TEMPLATE_SOURCE="$MODEL_PATH/chat_template.jinja"
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256="?"
        SERVER_EXTRA=(--trust-remote-code --reasoning-parser nemotron_v3 --mamba-ssm-cache-dtype float32)
        ;;
    *)
        echo "unknown model key: $MODEL_KEY" >&2
        exit 2
        ;;
esac

if [[ -n "$TENSOR_PARALLEL_OVERRIDE" ]]; then
    if [[ ! "$TENSOR_PARALLEL_OVERRIDE" =~ ^[1-9][0-9]*$ ]]; then
        echo "AMOS_TENSOR_PARALLEL_SIZE must be a positive integer" >&2
        exit 2
    fi
    TENSOR_PARALLEL="$TENSOR_PARALLEL_OVERRIDE"
    EXPECTED_GPUS="$TENSOR_PARALLEL_OVERRIDE"
fi
if [[ ( "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 || "$GEMMA_ONLINE_MIXTURE" == true || "$PNAS_V7_DRIVER" != none ) &&
      "$TENSOR_PARALLEL_OVERRIDE" != "" ]]; then
    echo "the open-weight comparison profile does not accept a TP override" >&2
    exit 2
fi

if [[ "$EXECUTION_PROFILE" == gpt_oss_thinking_budget_2048_v1 ]]; then
    THINKING_TOKEN_BUDGET=2048
    VLLM_REASONING_CONFIG='{"reasoning_start_str":"<|channel|>analysis<|message|>","reasoning_end_str":"<|end|><|start|>assistant<|channel|>final<|message|>"}'
    SERVER_EXTRA+=(--reasoning-config "$VLLM_REASONING_CONFIG")
elif [[ "$EXECUTION_PROFILE" == qwen_thinking_history_2048_v1 ]]; then
    THINKING_TOKEN_BUDGET=2048
    VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
    SERVER_EXTRA+=(--reasoning-config "$VLLM_REASONING_CONFIG")
elif [[ "$EXECUTION_PROFILE" == qwen36_27b_thinking_history_compat_2048_v1 ]]; then
    THINKING_TOKEN_BUDGET=2048
    VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
    SERVER_EXTRA+=(
        --reasoning-parser qwen3
        --reasoning-config "$VLLM_REASONING_CONFIG"
    )
elif [[ "$EXECUTION_PROFILE" == qwen_thinking_history_eos_guard_2048_v1 || "$EXECUTION_PROFILE" == qwen38_thinking_history_eos_guard_2048_v1 ]]; then
    THINKING_TOKEN_BUDGET=2048
    VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
    VLLM_QWEN_REASONING_EOS_GUARD=true
    VLLM_DISABLE_ANY_WHITESPACE=false
    SERVER_EXTRA+=(
        --reasoning-config "$VLLM_REASONING_CONFIG"
        --logits-processors consensus_dynamics.qwen_reasoning_eos_guard:QwenReasoningEosGuard
    )
elif [[ "$EXECUTION_PROFILE" == nemotron_thinking_history_force_nonempty_content_2048_v1 ]]; then
    THINKING_MODE=native
    THINKING_INTERFACE=legacy
    THINKING_TOKEN_BUDGET=2048
    VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
    SERVER_EXTRA+=(--reasoning-config "$VLLM_REASONING_CONFIG")
elif [[ "$EXECUTION_PROFILE" == nemotron_text_boundary_compat_force_nonempty_content_2048_v1 ]]; then
    THINKING_MODE=native
    THINKING_INTERFACE=legacy
    THINKING_TOKEN_BUDGET=2048
    VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
    SERVER_EXTRA+=(
        --reasoning-config "$VLLM_REASONING_CONFIG"
        --reasoning-parser-plugin "$PROJECT_DIR/vllm/nemotron_v3_reasoning_end_compat.py"
    )
elif [[ "$EXECUTION_PROFILE" == nemotron_thinking_boundary_budget_2048_v3 ]]; then
    THINKING_MODE=native
    THINKING_INTERFACE=legacy
    THINKING_TOKEN_BUDGET=2048
    VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
    SERVER_EXTRA+=(
        --reasoning-config "$VLLM_REASONING_CONFIG"
        --reasoning-parser-plugin "$PROJECT_DIR/vllm/nemotron_thinking_compat_plugin.py"
        --worker-cls consensus_dynamics.nemotron_thinking_eos_guard_worker.NemotronThinkingEOSGuardWorker
    )
elif [[ "$EXECUTION_PROFILE" == nemotron_thinking_boundary_budget_2048_v4 ]]; then
    THINKING_MODE=native
    THINKING_INTERFACE=legacy
    THINKING_TOKEN_BUDGET=2048
    VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
    SERVER_EXTRA+=(
        --reasoning-config "$VLLM_REASONING_CONFIG"
        --reasoning-parser-plugin "$PROJECT_DIR/vllm/nemotron_thinking_handoff_plugin.py"
        --worker-cls consensus_dynamics.nemotron_thinking_eos_guard_worker.NemotronThinkingEOSGuardWorker
    )
fi

case "$PREFIX_CACHE_MODE" in
    enabled)
        SERVER_EXTRA+=(--enable-prefix-caching)
        ;;
    disabled)
        SERVER_EXTRA+=(--no-enable-prefix-caching)
        ;;
    auto)
        ;;
esac
case "$AMOS_VLLM_EXECUTION_MODE" in
    auto)
        ;;
    compiled)
        remove_enforce_eager
        VLLM_EXECUTION_MODE=compiled
        ;;
    eager)
        add_enforce_eager
        VLLM_EXECUTION_MODE=eager
        ;;
esac
if [[ ( "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 || "$GEMMA_ONLINE_MIXTURE" == true || "$PNAS_V7_DRIVER" != none ) &&
      "$VLLM_EXECUTION_MODE" != compiled ]]; then
    echo "the open-weight comparison profile requires compiled vLLM execution" >&2
    exit 2
fi

SERVER_EXTRA+=(--structured-outputs-config "{\"backend\":\"xgrammar\",\"disable_any_whitespace\":$VLLM_DISABLE_ANY_WHITESPACE}")

if [[ -n "$PROMPT_CONDITION" && "$ABLATION_FULL_SUITE" != true &&
      "$CAMPAIGN_DESIGN" != open_weight_v2_ablation_50_v1 ]]; then
    # Preserve the reference campaign's execution mode without capture hooks.
    VLLM_EXECUTION_MODE=eager
    add_enforce_eager
    SERVER_EXTRA+=(--no-async-scheduling)
    if [[ "$MODEL_KEY" == gemma4-31b ]]; then
        # vLLM does not auto-detect BeeGFS as a network filesystem. Explicit
        # prefetch avoids page-fault-driven random reads of the safetensors.
        SERVER_EXTRA+=(--safetensors-load-strategy prefetch)
    fi
fi

if [[ "$ACTIVATION_CAPTURE_PROFILE" != none ]]; then
    VLLM_EXECUTION_MODE=eager
    add_enforce_eager
    SERVER_EXTRA+=(
        --no-async-scheduling
        --worker-cls "$ACTIVATION_WORKER_CLASS"
    )
fi

if [[ "$VLLM_EXECUTION_MODE" == compiled && ( "$MODEL_KEY" == gemma4-31b || "$MODEL_KEY" == llama3.1-70b || "$MODEL_KEY" == llama3.3-70b ) ]]; then
    # On Azzurra H100s, vLLM's fused FlashInfer all-reduce RMSNorm path can
    # trigger an illegal memory access during compiled CUDA-graph profiling.
    # Keep these models compiled, but use the unfused equivalent for this
    # serving compatibility profile only.
    SERVER_EXTRA+=(--compilation-config '{"pass_config":{"fuse_allreduce_rms":false}}')
fi

if [[ "$ABLATION_DRY_RUN" != true ]]; then
    module purge
    module load cuda/13.0
fi
export CUDA_HOME=/softs/cuda-13.0
export HF_HOME="$MODEL_ROOT/.hf_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_CACHE_ROOT="$MODEL_ROOT/.vllm-cache"
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/amos-assigned-grid-$SLURM_JOB_ID"
IPC_TMP=
if [[ -n "$PROMPT_CONDITION" ]]; then
    ABLATION_CACHE="$PROJECT_DIR/.cache/ablations/${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
    # Keep downloaded/model metadata on the shared filesystem, but place every
    # runtime compilation cache on node-local XFS. Tensor-parallel workers may
    # compile the same Triton launcher concurrently, and BeeGFS does not provide
    # sufficiently immediate visibility for Triton's compile-then-import path.
    IPC_TMP="/tmp/amos-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}"
    export HF_HOME="$ABLATION_CACHE/huggingface"
    export VLLM_CACHE_ROOT="$ABLATION_CACHE/vllm"
    export TRITON_CACHE_DIR="$IPC_TMP/triton"
    export TORCHINDUCTOR_CACHE_DIR="$IPC_TMP/torchinductor"
    export TORCH_EXTENSIONS_DIR="$IPC_TMP/torch-extensions"
    export TORCH_HOME="$IPC_TMP/torch"
    export XDG_CACHE_HOME="$IPC_TMP/xdg"
    export CUDA_CACHE_PATH="$IPC_TMP/cuda"
    # vLLM creates a UUID-named ZeroMQ IPC socket below TMPDIR. Unix-domain
    # socket paths are limited to 107 bytes, so this path must remain short.
    export TMPDIR="$IPC_TMP/tmp"
fi
if [[ "$MEMORY_TREATMENT_BUNDLE" == true ]]; then
    IPC_TMP="/tmp/amos-v2mem-${SLURM_JOB_ID}"
    export VLLM_CACHE_ROOT="$IPC_TMP/vllm"
    export TRITON_CACHE_DIR="$IPC_TMP/triton"
    export TORCHINDUCTOR_CACHE_DIR="$IPC_TMP/torchinductor"
    export TORCH_EXTENSIONS_DIR="$IPC_TMP/torch-extensions"
    export TORCH_HOME="$IPC_TMP/torch"
    export XDG_CACHE_HOME="$IPC_TMP/xdg"
    export CUDA_CACHE_PATH="$IPC_TMP/cuda"
    export TMPDIR="$IPC_TMP/tmp"
fi
# Owner-authorized operational repair for the Figure5 zero-banner failures.
# No serving argument or scientific request is changed by this opt-in path.
# The six-model supplement first needs native full-horizon V10 evidence. This
# scope is diagnostic-only; the frozen design registry owns the model roster.
if [[ -n "${AMOS_PNAS_V10_SIX_MODEL_SMOKE_STARTUP:-}" ]]; then
    if [[ "$AMOS_PNAS_V10_SIX_MODEL_SMOKE_STARTUP" != 20261110 || "$PROMPT_VERSION" != v10 || "${AMOS_PNAS_V10_DRIVER:-}" != local || "${AMOS_PNAS_V10_FAMILY:-}" != other-models || -z "${AMOS_PNAS_V10_SIX_MODEL_READY_DIR:-}" || -n "${AMOS_PNAS_V10_FIGURE5_STARTUP_RECOVERY:-}" || -n "${AMOS_PNAS_V10_ABLATION_STARTUP:-}" || -n "${AMOS_PNAS_V10_TASK_IDS_FILE:-}" || "${AMOS_PNAS_V10_TASK_CELLS:-}" != 1:1 || "${AMOS_PNAS_V10_SHARD_COUNT:-1}" != 1 || -n "${AMOS_PNAS_V10_CONDITION:-}" || "-${AMOS_PNAS_V10_TAG:-}-" != *-smoke-* ]]; then
        echo "invalid six-model V10 smoke startup scope" >&2; exit 1
    fi
    "$RUNNER_PYTHON" - "$MODEL_KEY" <<'PYSIX'
import sys
from consensus_dynamics.pnas_individual_v10 import ADDITIONAL_MODELS
if sys.argv[1] not in ADDITIONAL_MODELS:
    raise SystemExit("six-model smoke model is outside the frozen registry")
PYSIX
    IPC_TMP="/tmp/amos-v10six-${SLURM_JOB_ID}"
    export VLLM_CACHE_ROOT="$IPC_TMP/vllm"
    export TRITON_CACHE_DIR="$IPC_TMP/triton"
    export TORCHINDUCTOR_CACHE_DIR="$IPC_TMP/torchinductor"
    export TORCH_EXTENSIONS_DIR="$IPC_TMP/torch-extensions"
    export TORCH_HOME="$IPC_TMP/torch"
    export XDG_CACHE_HOME="$IPC_TMP/xdg"
    export CUDA_CACHE_PATH="$IPC_TMP/cuda"
    export TMPDIR="$IPC_TMP/tmp"
    export PYTHONUNBUFFERED=1
    STARTUP_DURABLE_LOG_DIR="$LOG_DIR"
    STARTUP_READY_DIR="$AMOS_PNAS_V10_SIX_MODEL_READY_DIR"
    LOG_DIR="$IPC_TMP/logs"
    SERVER_STARTUP_TIMEOUT_SECONDS=3600
    VLLM_ENGINE_READY_TIMEOUT_SECONDS=3600
    SERVER_STARTUP_ATTEMPTS="$(((SERVER_STARTUP_TIMEOUT_SECONDS + SERVER_STARTUP_POLL_SECONDS - 1) / SERVER_STARTUP_POLL_SECONDS))"
fi
if [[ -n "${AMOS_PNAS_V10_SIX_MODEL_PRODUCTION_STARTUP:-}" ]]; then
    if [[ "$AMOS_PNAS_V10_SIX_MODEL_PRODUCTION_STARTUP" != 20261110 || "$PROMPT_VERSION" != v10 || "${AMOS_PNAS_V10_DRIVER:-}" != local || "${AMOS_PNAS_V10_FAMILY:-}" != other-models || -z "${AMOS_PNAS_V10_SIX_MODEL_PRODUCTION_READY_DIR:-}" || -z "${AMOS_PNAS_V10_SIX_MODEL_PRODUCTION_SMOKE:-}" || -n "${AMOS_PNAS_V10_SIX_MODEL_SMOKE_STARTUP:-}" || -n "${AMOS_PNAS_V10_FIGURE5_STARTUP_RECOVERY:-}" || -n "${AMOS_PNAS_V10_ABLATION_STARTUP:-}" || -n "${AMOS_PNAS_V10_TASK_IDS_FILE:-}" || -n "${AMOS_PNAS_V10_TASK_CELLS:-}" || "${AMOS_PNAS_V10_SHARD_COUNT:-1}" != 1 || "${AMOS_PNAS_V10_SHARD_INDEX:-0}" != 0 || -n "${AMOS_PNAS_V10_CONDITION:-}" || "-${AMOS_PNAS_V10_TAG:-}-" == *-smoke-* ]]; then
        echo "invalid six-model V10 production startup scope" >&2; exit 1
    fi
    "$RUNNER_PYTHON" -m scripts.experiments.pipelines.pnas_v10_six_model_production \
        --model "$MODEL_KEY" --smoke-evidence "$AMOS_PNAS_V10_SIX_MODEL_PRODUCTION_SMOKE" \
        --campaign-tag "$AMOS_PNAS_V10_TAG" --output-root "$AMOS_PNAS_V10_OUTPUT_ROOT" \
        --checkpoint "$MODEL_PATH"
    IPC_TMP="/tmp/amos-v10six-production-${SLURM_JOB_ID}"
    export VLLM_CACHE_ROOT="$IPC_TMP/vllm"
    export TRITON_CACHE_DIR="$IPC_TMP/triton"
    export TORCHINDUCTOR_CACHE_DIR="$IPC_TMP/torchinductor"
    export TORCH_EXTENSIONS_DIR="$IPC_TMP/torch-extensions"
    export TORCH_HOME="$IPC_TMP/torch"
    export XDG_CACHE_HOME="$IPC_TMP/xdg"
    export CUDA_CACHE_PATH="$IPC_TMP/cuda"
    export TMPDIR="$IPC_TMP/tmp"
    export PYTHONUNBUFFERED=1
    STARTUP_DURABLE_LOG_DIR="$LOG_DIR"
    STARTUP_READY_DIR="$AMOS_PNAS_V10_SIX_MODEL_PRODUCTION_READY_DIR"
    LOG_DIR="$IPC_TMP/logs"
    SERVER_STARTUP_TIMEOUT_SECONDS=3600
    VLLM_ENGINE_READY_TIMEOUT_SECONDS=3600
    SERVER_STARTUP_ATTEMPTS="$(((SERVER_STARTUP_TIMEOUT_SECONDS + SERVER_STARTUP_POLL_SECONDS - 1) / SERVER_STARTUP_POLL_SECONDS))"
fi
if [[ -n "${AMOS_PNAS_V10_ABLATION_STARTUP:-}" ]]; then
    if [[ "$AMOS_PNAS_V10_ABLATION_STARTUP" != 20261109 || "$MODEL_KEY" != gemma4-31b || "$PROMPT_VERSION" != v10 || "${AMOS_PNAS_V10_DRIVER:-}" != local || "${AMOS_PNAS_V10_FAMILY:-}" != ablations || -z "${AMOS_PNAS_V10_ABLATION_READY_DIR:-}" || -n "${AMOS_PNAS_V10_FIGURE5_STARTUP_RECOVERY:-}" || -n "${AMOS_PNAS_V10_TASK_IDS_FILE:-}" || -n "${AMOS_PNAS_V10_TASK_CELLS:-}" || "${AMOS_PNAS_V10_SHARD_COUNT:-1}" != 1 ]]; then
        echo "invalid initial V10 ablation startup scope" >&2; exit 1
    fi
    case "${AMOS_PNAS_V10_CONDITION:-}" in
        v10_game_setup_paraphrase|v10_plain_objective|v10_decision_procedure|v10_switch_first) ;;
        *) echo "initial V10 ablation startup requires a frozen approved condition" >&2; exit 1 ;;
    esac
    IPC_TMP="/tmp/amos-v10abl-${SLURM_JOB_ID}"
    export VLLM_CACHE_ROOT="$IPC_TMP/vllm"
    export TRITON_CACHE_DIR="$IPC_TMP/triton"
    export TORCHINDUCTOR_CACHE_DIR="$IPC_TMP/torchinductor"
    export TORCH_EXTENSIONS_DIR="$IPC_TMP/torch-extensions"
    export TORCH_HOME="$IPC_TMP/torch"
    export XDG_CACHE_HOME="$IPC_TMP/xdg"
    export CUDA_CACHE_PATH="$IPC_TMP/cuda"
    export TMPDIR="$IPC_TMP/tmp"
    export PYTHONUNBUFFERED=1
    STARTUP_DURABLE_LOG_DIR="$LOG_DIR"
    STARTUP_READY_DIR="$AMOS_PNAS_V10_ABLATION_READY_DIR"
    LOG_DIR="$IPC_TMP/logs"
    SERVER_STARTUP_TIMEOUT_SECONDS=3600
    VLLM_ENGINE_READY_TIMEOUT_SECONDS=3600
    SERVER_STARTUP_ATTEMPTS="$(((SERVER_STARTUP_TIMEOUT_SECONDS + SERVER_STARTUP_POLL_SECONDS - 1) / SERVER_STARTUP_POLL_SECONDS))"
fi
if [[ -n "${AMOS_PNAS_V10_FIGURE5_STARTUP_RECOVERY:-}" ]]; then
    if [[ "$AMOS_PNAS_V10_FIGURE5_STARTUP_RECOVERY" != 20261109 || "$MODEL_KEY" != gemma4-31b || "$PROMPT_VERSION" != v10 || "${AMOS_PNAS_V10_DRIVER:-}" != local || -z "${AMOS_PNAS_V10_FIGURE5_STARTUP_READY_DIR:-}" ]]; then
        echo "invalid Figure5 startup recovery scope" >&2; exit 1
    fi
    case "${AMOS_PNAS_V10_FAMILY:-}" in
        scripted-mixtures|disclosed-mixtures) ;;
        *) echo "Figure5 startup recovery requires a registered mixture family" >&2; exit 1 ;;
    esac
    IPC_TMP="/tmp/amos-fig5-recovery-${SLURM_JOB_ID}"
    export VLLM_CACHE_ROOT="$IPC_TMP/vllm"
    export TRITON_CACHE_DIR="$IPC_TMP/triton"
    export TORCHINDUCTOR_CACHE_DIR="$IPC_TMP/torchinductor"
    export TORCH_EXTENSIONS_DIR="$IPC_TMP/torch-extensions"
    export TORCH_HOME="$IPC_TMP/torch"
    export XDG_CACHE_HOME="$IPC_TMP/xdg"
    export CUDA_CACHE_PATH="$IPC_TMP/cuda"
    export TMPDIR="$IPC_TMP/tmp"
    export PYTHONUNBUFFERED=1
    STARTUP_DURABLE_LOG_DIR="$LOG_DIR"
    STARTUP_READY_DIR="$AMOS_PNAS_V10_FIGURE5_STARTUP_READY_DIR"
    LOG_DIR="$IPC_TMP/logs"
    SERVER_STARTUP_TIMEOUT_SECONDS=3600
    VLLM_ENGINE_READY_TIMEOUT_SECONDS=3600
    SERVER_STARTUP_ATTEMPTS="$(((SERVER_STARTUP_TIMEOUT_SECONDS + SERVER_STARTUP_POLL_SECONDS - 1) / SERVER_STARTUP_POLL_SECONDS))"
fi
export VLLM_ENGINE_READY_TIMEOUT_S="$VLLM_ENGINE_READY_TIMEOUT_SECONDS"
if [[ "$VLLM_MODEL_RUNNER" == v1 ]]; then
    export VLLM_USE_V2_MODEL_RUNNER=0
else
    unset VLLM_USE_V2_MODEL_RUNNER || true
fi
if [[ "$MODEL_KEY" == gpt-oss-120b ]]; then
    export VLLM_SYSTEM_START_DATE=2026-08-11
    export VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS=0
else
    unset VLLM_SYSTEM_START_DATE || true
    unset VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS || true
fi

if [[ "$ABLATION_DRY_RUN" != true ]]; then
mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR"
if [[ -n "${STARTUP_DURABLE_LOG_DIR:-}" ]]; then
    mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
        "$TORCH_EXTENSIONS_DIR" "$TORCH_HOME" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TMPDIR" "$STARTUP_DURABLE_LOG_DIR" "$STARTUP_READY_DIR"
    chmod 700 "$IPC_TMP" "$TMPDIR"
    RUNTIME_FS="$(stat -f -c %T "$IPC_TMP")"
    if [[ "$RUNTIME_FS" == fhgfs || "$RUNTIME_FS" == beegfs ]]; then
        echo "scoped startup runtime caches must be node-local" >&2; exit 1
    fi
    echo "scoped_startup_runtime_cache=$IPC_TMP filesystem=$RUNTIME_FS startup_bound_seconds=3600"
fi
if [[ -n "$PROMPT_CONDITION" ]]; then
    mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
        "$TORCH_EXTENSIONS_DIR" "$TORCH_HOME" "$XDG_CACHE_HOME" \
        "$CUDA_CACHE_PATH" "$TMPDIR"
    chmod 700 "$IPC_TMP" "$TMPDIR"
    RUNTIME_FS="$(stat -f -c %T "$IPC_TMP")"
    if [[ "$RUNTIME_FS" == fhgfs || "$RUNTIME_FS" == beegfs ]]; then
        echo "ablation runtime compilation cache must be node-local, got $RUNTIME_FS: $IPC_TMP" >&2
        exit 1
    fi
    echo "ablation_runtime_cache=$IPC_TMP filesystem=$RUNTIME_FS"
fi
if [[ "$MEMORY_TREATMENT_BUNDLE" == true ]]; then
    mkdir -p "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
        "$TORCH_EXTENSIONS_DIR" "$TORCH_HOME" "$XDG_CACHE_HOME" \
        "$CUDA_CACHE_PATH" "$TMPDIR"
    chmod 700 "$IPC_TMP" "$TMPDIR"
    RUNTIME_FS="$(stat -f -c %T "$IPC_TMP")"
    if [[ "$RUNTIME_FS" == fhgfs || "$RUNTIME_FS" == beegfs ]]; then
        echo "memory-treatment runtime caches must be node-local, got $RUNTIME_FS: $IPC_TMP" >&2
        exit 1
    fi
    echo "memory_treatment_runtime_cache=$IPC_TMP filesystem=$RUNTIME_FS"
fi
if [[ "$ACTIVATION_CAPTURE_PROFILE" != none ]]; then
    mkdir -p "$ACTIVATION_CAPTURE_DIR"
    export AMOS_VLLM_ACTIVATION_CAPTURE_DIR="$ACTIVATION_CAPTURE_DIR"
    export AMOS_VLLM_ACTIVATION_MODEL_KEY="$MODEL_KEY"
    export AMOS_VLLM_ACTIVATION_CAPTURE_PROFILE="$ACTIVATION_CAPTURE_PROFILE"
else
    unset AMOS_VLLM_ACTIVATION_CAPTURE_DIR || true
    unset AMOS_VLLM_ACTIVATION_MODEL_KEY || true
    unset AMOS_VLLM_ACTIVATION_CAPTURE_PROFILE || true
fi
test -x "$RUNTIME_DIR/bin/vllm"
test -x "$RUNTIME_DIR/bin/python"
if [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 || "$GEMMA_ONLINE_MIXTURE" == true ]]; then
    VLLM_VERSION="$("$RUNNER_PYTHON" -c 'import importlib.metadata; print(importlib.metadata.version("vllm"))')"
    if [[ "$VLLM_VERSION" != 0.26.0 ]]; then
        echo "the open-weight comparison profile requires vLLM 0.26.0, got $VLLM_VERSION" >&2
        exit 1
    fi
fi
command -v setsid >/dev/null
test -f "$MODEL_PATH/.download-complete"
test -s "$MODEL_PATH/config.json"
if [[ ! -s "$MODEL_PATH/model.safetensors.index.json" && ! -s "$MODEL_PATH/model.safetensors" ]]; then
    echo "model snapshot has neither an index nor a single safetensors file: $MODEL_PATH" >&2
    exit 1
fi
if find "$MODEL_PATH" -type f -name '*.incomplete' -print -quit | grep -q .; then
    echo "incomplete model snapshot: $MODEL_PATH" >&2
    exit 1
fi

case "$MODEL_KEY" in
    nemotron-nano-9b-v2|nemotron-super-49b-v1-5-fp8|nemotron-cascade-2-30b-a3b)
        "$RUNTIME_DIR/bin/python" "$PROJECT_DIR/vllm/validate_model_snapshot.py" \
            --model-key "$MODEL_KEY" "$MODEL_PATH"
        MODEL_REVISION="$("$RUNNER_PYTHON" - "$MODEL_PATH/.download-complete" <<'PYREV'
import json
import sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["revision"])
PYREV
)"
        if [[ "$MODEL_REVISION" != "$REVISION" ]]; then
            echo "snapshot revision $MODEL_REVISION does not match pinned revision $REVISION" >&2
            exit 1
        fi
        if [[ "$EXECUTION_PROFILE" != nemotron_text_boundary_compat_force_nonempty_content_2048_v1 && "$EXECUTION_PROFILE" != nemotron_thinking_boundary_budget_2048_v2 && "$EXECUTION_PROFILE" != nemotron_thinking_boundary_budget_2048_v3 && "$EXECUTION_PROFILE" != nemotron_thinking_boundary_budget_2048_v4 ]]; then
            "$RUNTIME_DIR/bin/python" "$PROJECT_DIR/vllm/verify_nemotron_parser.py" "$MODEL_PATH"
        fi
        ;;
esac

MODEL_REVISION="${MODEL_REVISION:-}"
if [[ "$RUN_PSEUDOCODE" == true ]]; then
    MODEL_REVISION="$("$RUNTIME_DIR/bin/python" - "$MODEL_PATH" "$MODEL_ID" <<'PYREV'
import json
import re
import sys
from pathlib import Path

model_path = Path(sys.argv[1])
model_id = sys.argv[2]
marker = model_path / ".download-complete"
record = None
if marker.is_file() and marker.stat().st_size:
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"snapshot marker is invalid JSON: {exc}") from exc
if record is not None:
    if record.get("model") != model_id:
        raise SystemExit("snapshot marker model does not match selected profile")
    revision = record.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise SystemExit("snapshot marker has no full immutable revision")
else:
    metadata_dir = model_path / ".cache" / "huggingface" / "download"
    config_metadata = metadata_dir / "config.json.metadata"
    if not config_metadata.is_file():
        raise SystemExit("snapshot has neither a JSON completion marker nor cache metadata")
    config_lines = config_metadata.read_text(encoding="utf-8").splitlines()
    if not config_lines or not re.fullmatch(r"[0-9a-f]{40}", config_lines[0].strip()):
        raise SystemExit("cache metadata has no full immutable revision")
    revision = config_lines[0].strip()
    cache_revisions = set()
    for metadata_path in metadata_dir.glob("*.metadata"):
        lines = metadata_path.read_text(encoding="utf-8").splitlines()
        if lines and re.fullmatch(r"[0-9a-f]{40}", lines[0].strip()):
            cache_revisions.add(lines[0].strip())
    if cache_revisions != {revision}:
        raise SystemExit("cache metadata contains mixed checkpoint revisions")
print(revision)
PYREV
)"
fi

if [[ -n "$REASONING_HISTORY_TEMPLATE_SOURCE" ]]; then
    REASONING_HISTORY_TEMPLATE="$TRITON_CACHE_DIR/$MODEL_KEY-reasoning-history.jinja"
    "$RUNTIME_DIR/bin/python" \
        "$PROJECT_DIR/vllm/prepare_reasoning_history_chat_template.py" \
        --model-key "$MODEL_KEY" \
        --source "$REASONING_HISTORY_TEMPLATE_SOURCE" \
        --source-kind "$REASONING_HISTORY_TEMPLATE_SOURCE_KIND" \
        --output "$REASONING_HISTORY_TEMPLATE"
    ACTUAL_TEMPLATE_SHA256="$(sha256sum "$REASONING_HISTORY_TEMPLATE" | cut -d' ' -f1)"
    if [[ "$REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256" == "?" ]]; then
        REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256="$ACTUAL_TEMPLATE_SHA256"
    elif [[ "$ACTUAL_TEMPLATE_SHA256" != "$REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256" ]]; then
        echo "unexpected reasoning-history template hash: $ACTUAL_TEMPLATE_SHA256" >&2
        exit 1
    fi
    SERVER_EXTRA+=(--chat-template "$REASONING_HISTORY_TEMPLATE")
fi

if [[ "$EXECUTION_PROFILE" == nemotron_text_boundary_compat_force_nonempty_content_2048_v1 ]]; then
    if [[ -z "$REASONING_HISTORY_TEMPLATE" || ! -s "$REASONING_HISTORY_TEMPLATE" ]]; then
        echo "Nemotron boundary compatibility requires its verified reasoning-history template" >&2
        exit 1
    fi
    if [[ "$MODEL_KEY" == nemotron-nano-9b-v2 ]]; then
        "$RUNTIME_DIR/bin/python" "$PROJECT_DIR/vllm/verify_nemotron_parser.py" \
            "$MODEL_PATH" \
            --compat-plugin "$PROJECT_DIR/vllm/nemotron_v3_reasoning_end_compat.py" \
            --chat-template "$REASONING_HISTORY_TEMPLATE"
    else
        "$RUNTIME_DIR/bin/python" "$PROJECT_DIR/vllm/verify_nemotron_parser.py" \
            "$MODEL_PATH" \
            --compat-plugin "$PROJECT_DIR/vllm/nemotron_v3_reasoning_end_compat.py"
    fi
elif [[ "$EXECUTION_PROFILE" == nemotron_thinking_boundary_budget_2048_v3 ]]; then
    "$RUNTIME_DIR/bin/python" "$PROJECT_DIR/vllm/verify_nemotron_thinking.py" \
        --model-key "$MODEL_KEY" --model-path "$MODEL_PATH" \
        --chat-template "$REASONING_HISTORY_TEMPLATE" --eos-guard
elif [[ "$EXECUTION_PROFILE" == nemotron_thinking_boundary_budget_2048_v4 ]]; then
    "$RUNTIME_DIR/bin/python" "$PROJECT_DIR/vllm/verify_nemotron_thinking.py" \
        --model-key "$MODEL_KEY" --model-path "$MODEL_PATH" \
        --chat-template "$REASONING_HISTORY_TEMPLATE" --eos-guard --handoff-v4
fi

IFS=',' read -r -a VISIBLE_GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
if (( ${#VISIBLE_GPUS[@]} < EXPECTED_GPUS )); then
    echo "expected $EXPECTED_GPUS GPUs, got CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" >&2
    exit 1
fi
if [[ "$PNAS_V7_DRIVER" != none && -z "$EXISTING_VLLM_BASE_URL" ]]; then
    for gpu in "${VISIBLE_GPUS[@]:0:EXPECTED_GPUS}"; do
        GPU_NAME="$(nvidia-smi --id="$gpu" --query-gpu=name --format=csv,noheader | xargs)"
        if [[ "$GPU_NAME" != *H100* ]]; then
            echo "the PNAS V7 compiled profile requires H100 GPUs, got $GPU_NAME on $gpu" >&2
            exit 1
        fi
    done
fi
if [[ -z "$EXISTING_VLLM_BASE_URL" ]]; then
    if [[ "$SERVING_PROFILE" == open_weight_comparison_h100_compiled_v1 || "$GEMMA_ONLINE_MIXTURE" == true || "$PNAS_V7_DRIVER" != none ]]; then
        for gpu in "${VISIBLE_GPUS[@]:0:EXPECTED_GPUS}"; do
            GPU_NAME="$(nvidia-smi --id="$gpu" --query-gpu=name --format=csv,noheader | xargs)"
            if [[ "$GPU_NAME" != *H100* ]]; then
                echo "the open-weight comparison profile requires H100 GPUs, got $GPU_NAME on $gpu" >&2
                exit 1
            fi
        done
    fi
    for gpu in "${VISIBLE_GPUS[@]:0:EXPECTED_GPUS}"; do
        IFS=',' read -r GPU_TOTAL_MIB GPU_FREE_MIB <<< "$(
            nvidia-smi --id="$gpu" \
                --query-gpu=memory.total,memory.free \
                --format=csv,noheader,nounits
        )"
        GPU_TOTAL_MIB="${GPU_TOTAL_MIB//[[:space:]]/}"
        GPU_FREE_MIB="${GPU_FREE_MIB//[[:space:]]/}"
        REQUIRED_FREE_MIB="$(awk -v total="$GPU_TOTAL_MIB" \
            -v utilization="$GPU_MEMORY_UTILIZATION" \
            'BEGIN { printf "%d", total * utilization + 0.999 }')"
        if (( GPU_FREE_MIB < REQUIRED_FREE_MIB )); then
            echo "allocated GPU $gpu has ${GPU_FREE_MIB} MiB free; ${REQUIRED_FREE_MIB} MiB required" >&2
            nvidia-smi --id="$gpu" >&2
            exit 1
        fi
    done
fi
fi

RUNNER_BASE_URL="${EXISTING_VLLM_BASE_URL:-http://127.0.0.1:$PORT/v1}"
RUNNER_ARGS=(
    --base-url "$RUNNER_BASE_URL"
    --model-key "$MODEL_KEY"
    --model-path "$MODEL_PATH"
    --campaign-id "$CAMPAIGN_ID"
    --request-retry-profile "$REQUEST_RETRY_PROFILE"
    --execution-profile "$EXECUTION_PROFILE"
    --output-dir "$OUTPUT_DIR"
    --job-id "$SLURM_JOB_ID"
    --instruction-variant "$INSTRUCTION_VARIANT"
    --prompt-version "$PROMPT_VERSION"
    --campaign-design "$CAMPAIGN_DESIGN"
    --replicates "$REPLICATES"
    --sampling-mode "$SAMPLING_MODE"
    --prefix-cache-mode "$PREFIX_CACHE_MODE"
    --max-output-tokens "$MAX_OUTPUT_TOKENS"
    --thinking "$THINKING_MODE"
    --thinking-interface "$THINKING_INTERFACE"
    --reasoning-effort "$REASONING_EFFORT"
    --reasoning-history-mode "$REASONING_HISTORY_MODE"
    --vllm-model-runner "$VLLM_MODEL_RUNNER"
    --vllm-execution-mode "$VLLM_EXECUTION_MODE"
    --vllm-max-model-len "$MAX_MODEL_LEN"
    --vllm-max-num-seqs "$MAX_NUM_SEQS"
    --vllm-tensor-parallel-size "$TENSOR_PARALLEL"
    --vllm-gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --vllm-structured-output-backend xgrammar
    --max-parallel-games "$MAX_PARALLEL_GAMES"
)
if [[ -n "$TASK_CELLS" ]]; then
    RUNNER_ARGS+=(--task-cells "$TASK_CELLS")
fi
if [[ "$VLLM_DISABLE_ANY_WHITESPACE" == true ]]; then
    RUNNER_ARGS+=(--vllm-disable-any-whitespace)
fi
if [[ -n "$THINKING_TOKEN_BUDGET" ]]; then
    RUNNER_ARGS+=(--thinking-token-budget "$THINKING_TOKEN_BUDGET")
fi
if [[ -n "$VLLM_REASONING_CONFIG" ]]; then
    RUNNER_ARGS+=(--vllm-reasoning-config "$VLLM_REASONING_CONFIG")
fi
if [[ "$VLLM_QWEN_REASONING_EOS_GUARD" == true ]]; then
    RUNNER_ARGS+=(--vllm-qwen-reasoning-eos-guard)
fi
if [[ -n "$REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256" ]]; then
    RUNNER_ARGS+=(
        --reasoning-history-template-override-sha256 \
        "$REASONING_HISTORY_TEMPLATE_OVERRIDE_SHA256"
    )
fi
if [[ -n "$SERVING_PROFILE" ]]; then
    RUNNER_ARGS+=(--serving-profile "$SERVING_PROFILE")
fi
if [[ "$ACTIVATION_CAPTURE_PROFILE" != none ]]; then
    RUNNER_ARGS+=(
        --activation-capture-profile "$ACTIVATION_CAPTURE_PROFILE"
        --activation-capture-dir "$ACTIVATION_CAPTURE_DIR"
    )
fi

cd "$PROJECT_DIR"
if [[ "$RUN_PSEUDOCODE" == true ]]; then
    PSEUDOCODE_SAFE_MODEL="${MODEL_KEY//./-}"
    source "$PROJECT_DIR/vllm/pseudocode_campaign_tag.sh"
    PSEUDOCODE_CAMPAIGN_TAG="$(pseudocode_campaign_tag \
        "$PSEUDOCODE_CAMPAIGN_TAG_BASE" "$MODEL_KEY" "$PROMPT_VERSION")"
    PSEUDOCODE_MODULE="scripts.experiments.other.run_${PSEUDOCODE_PROMPT_VERSION}_one_shoot_pseudocode"
    build_pseudocode_args() {
        local condition="$1"
        local selected_objective="${2:-}"
        local selected_attempts_csv="${3:-}"
        local resume_existing=false
        local campaign_tag="$PSEUDOCODE_CAMPAIGN_TAG"
        local -a request_objectives=("${PSEUDOCODE_OBJECTIVES_ARRAY[@]}")
        local -a request_attempts=("${PSEUDOCODE_ATTEMPTS_ARRAY[@]}")
        PSEUDOCODE_OUTPUT_DIR="$PROJECT_DIR/vllm-results/$PSEUDOCODE_CAMPAIGN_TAG_BASE"
        if [[ -n "$condition" ]]; then
            PSEUDOCODE_OUTPUT_DIR+="/$condition"
        fi
        PSEUDOCODE_OUTPUT_DIR+="/$MODEL_KEY"
        if [[ -n "$selected_objective" ]]; then
            request_objectives=("$selected_objective")
            request_attempts=()
            IFS=',' read -r -a request_attempts <<< "$selected_attempts_csv"
            PSEUDOCODE_OUTPUT_DIR+="/$selected_objective"
            campaign_tag="$(pseudocode_campaign_tag \
                "$PSEUDOCODE_CAMPAIGN_TAG_BASE-$condition-$selected_objective" "$MODEL_KEY" v2)"
        fi
        PSEUDOCODE_RUN_ARGS=(
            --models "$MODEL_KEY"
            --objectives "${request_objectives[@]}"
            --replicates 10
            --campaign-tag "$campaign_tag"
            --output-dir "$PSEUDOCODE_OUTPUT_DIR"
            --vllm-endpoint "$MODEL_KEY=http://127.0.0.1:$PORT/v1"
            --model-revision "$MODEL_KEY=$MODEL_REVISION"
            --serving-profile "$SERVING_PROFILE"
        )
        if [[ -n "$condition" ]]; then
            PSEUDOCODE_RUN_ARGS+=(--prompt-condition "$condition")
        fi
        if [[ -n "$PSEUDOCODE_SEED_NAMESPACE" ]]; then
            PSEUDOCODE_RUN_ARGS+=(--seed-namespace "$PSEUDOCODE_SEED_NAMESPACE")
        fi
        if (( ${#request_attempts[@]} > 0 )); then
            PSEUDOCODE_RUN_ARGS+=(--attempts "${request_attempts[@]}")
        fi
        if [[ "$PSEUDOCODE_RESUME" == true ]]; then
            if [[ -n "$PSEUDOCODE_CONDITIONS_CSV" ]]; then
                [[ ! -f "$PSEUDOCODE_OUTPUT_DIR/manifest.json" ]] || resume_existing=true
            else
                resume_existing=true
            fi
        fi
        [[ "$resume_existing" != true ]] || PSEUDOCODE_RUN_ARGS+=(--resume)
    }

    # Preflight every isolated condition/selection before model startup.
    if (( ${#PSEUDOCODE_SELECTIONS[@]} > 0 )); then
        for selection in "${PSEUDOCODE_SELECTIONS[@]}"; do
            IFS=: read -r condition objective attempts <<< "$selection"
            build_pseudocode_args "$condition" "$objective" "$attempts"
            "$RUNNER_PYTHON" -m "$PSEUDOCODE_MODULE" \
                "${PSEUDOCODE_RUN_ARGS[@]}" --preflight
        done
    else
        for condition in "${PSEUDOCODE_RUN_CONDITIONS[@]}"; do
            build_pseudocode_args "$condition"
            "$RUNNER_PYTHON" -m "$PSEUDOCODE_MODULE" \
                "${PSEUDOCODE_RUN_ARGS[@]}" --preflight
        done
    fi
fi
if [[ -n "$PROMPT_CONDITION" ]]; then
    RUNNER_ARGS+=(--prompt-condition "$PROMPT_CONDITION" --activation-capture-profile none)
fi
RUNNER_DRY_RUN_ARGS=("${RUNNER_ARGS[@]}")
run_population_scaling_grid() {
    local population="$1" dry_run="${2:-false}"
    local -a population_args=("${RUNNER_ARGS[@]}"
        --campaign-design "v2_population_n${population}_90_v1"
        --campaign-id "v2-population-n${population}-individual-$CAMPAIGN_TAG-$MODEL_KEY-sampling-model-recommended-prefix-cache"
        --output-dir "$OUTPUT_ROOT/n-$population/individual")
    [[ "$dry_run" != true ]] || population_args+=(--dry-run)
    "$RUNNER_PYTHON" vllm/run_pnas_v10_assigned_support_grid.py "${population_args[@]}"
}
run_correct_majority_grid() {
    local objective="$1" dry_run="${2:-false}"
    local variant=baseline
    [[ "$objective" != individual ]] || variant=individual_goal
    local -a objective_args=(
        "${RUNNER_ARGS[@]}"
        --instruction-variant "$variant"
        --campaign-id "v2-correct-majority-$objective-$CAMPAIGN_TAG-$MODEL_KEY-sampling-model-recommended-prefix-cache"
        --output-dir "$OUTPUT_DIR/$objective"
    )
    [[ "$dry_run" != true ]] || objective_args+=(--dry-run)
    "$RUNNER_PYTHON" vllm/run_pnas_v10_assigned_support_grid.py "${objective_args[@]}"
}
run_gemma_shared_objective_grid() {
    local objective="$1"
    local dry_run="${2:-false}"
    local instruction_variant=baseline
    [[ "$objective" != individual ]] || instruction_variant=individual_goal
    local objective_campaign_id="$CAMPAIGN_ID"
    if [[ "$objective" == collective ]]; then
        objective_campaign_id="${objective_campaign_id/individual-objective-v6/collective-objective-v6}"
    fi
    local -a objective_args=()
    local index
    for ((index = 0; index < ${#RUNNER_ARGS[@]}; index++)); do
        case "${RUNNER_ARGS[index]}" in
            --instruction-variant)
                objective_args+=(--instruction-variant "$instruction_variant")
                ((index += 1))
                ;;
            --campaign-id)
                objective_args+=(--campaign-id "$objective_campaign_id")
                ((index += 1))
                ;;
            --output-dir)
                objective_args+=(--output-dir "$OUTPUT_DIR/$objective")
                ((index += 1))
                ;;
            *) objective_args+=("${RUNNER_ARGS[index]}") ;;
        esac
    done
    [[ "$dry_run" != true ]] || objective_args+=(--dry-run)
    "$RUNNER_PYTHON" vllm/run_pnas_v10_assigned_support_grid.py "${objective_args[@]}"
}
if [[ "$GEMMA_ONLINE_MIXTURE" == true ]]; then
    RUNNER_ARGS+=(--objectives "$GEMMA_TASK_OBJECTIVES" --campaign-tag "$CAMPAIGN_TAG"
                  --shard-count "$GEMMA_TASK_SHARD_COUNT" --shard-index "$GEMMA_TASK_SHARD_INDEX")
    [[ "$GEMMA_TASK_RESUME" != true ]] || RUNNER_ARGS+=(--resume)
    if [[ "$GEMMA_MIXTURE" == true && "$GEMMA_MIXTURE_RECOVER_FAILED" == true ]]; then
        RUNNER_ARGS+=(--recover-failed)
    fi
fi
if [[ "$GEMMA_MASKED_EXPLORER" == true ]]; then
    RUNNER_ARGS+=(--source-project-dir "${AMOS_MASKED_SOURCE_PROJECT_DIR:-$PROJECT_DIR}")
    [[ -z "${AMOS_MASKED_RECOVER_TASK:-}" ]] || RUNNER_ARGS+=(--recover-task "$AMOS_MASKED_RECOVER_TASK")
    [[ -z "${AMOS_MASKED_ATTEMPT_TAG:-}" ]] || RUNNER_ARGS+=(--attempt-tag "$AMOS_MASKED_ATTEMPT_TAG")
fi
if [[ "$GEMMA_LUNA_MIXTURE" == true ]]; then
    [[ -z "${AMOS_GEMMA_LUNA_MAX_COST_USD:-}" ]] || RUNNER_ARGS+=(--max-cost-usd "$AMOS_GEMMA_LUNA_MAX_COST_USD")
    [[ -z "${AMOS_GEMMA_LUNA_MAX_COST_PER_GAME_USD:-}" ]] || RUNNER_ARGS+=(--max-cost-per-game-usd "$AMOS_GEMMA_LUNA_MAX_COST_PER_GAME_USD")
fi
if [[ "$EXECUTION_PROFILE" == nemotron_thinking_boundary_budget_2048_v4 ]]; then
    # The pre-server profile check must carry the canonical-v2 memory identity.
    RUNNER_DRY_RUN_ARGS+=(--memory-condition no_thinking_history)
fi
run_ablation_design() {
    local design="$1" replicates="$2"
    shift 2
    local design_dir="$OUTPUT_DIR/$design/shard-${ABLATION_SHARD_INDEX}-of-${ABLATION_SHARD_COUNT}"
    local design_campaign_id="${CAMPAIGN_ID}-${design//_/-}"
    local resume_arg=()
    [[ "$ABLATION_RESUME" == true ]] && resume_arg=(--resume)
    "$RUNNER_PYTHON" vllm/run_pnas_v10_assigned_support_grid.py "${RUNNER_ARGS[@]}" \
        --campaign-design "$design" \
        --replicates "$replicates" \
        --campaign-id "$design_campaign_id" \
        --output-dir "$design_dir" \
        --four-condition-schedule "$ABLATION_SCHEDULE" \
        --shard-index "$ABLATION_SHARD_INDEX" \
        --shard-count "$ABLATION_SHARD_COUNT" \
        "${resume_arg[@]}" "$@"
}
run_ablation_plan() {
    case "$ABLATION_SCHEDULE" in
        full-v1)
            run_ablation_design support_grid 3 "$@"
            run_ablation_design wrong_majority_sweep 10 "$@"
            ;;
        wrong-majority-3-v1)
            run_ablation_design wrong_majority_sweep 3 "$@"
            ;;
    esac
}
first_wave_cells_for_scope() {
    local objective="$1" support="$2" cell selected_objective selected_support selected_replicate
    local cells=""
    if [[ -n "$ELEVEN_AGENT_RECOVERY_CELLS" ]]; then
        for cell in "${recovery_cells[@]}"; do
            IFS=: read -r selected_objective selected_support selected_replicate <<< "$cell"
            if [[ "$selected_objective" == "$objective" && "$selected_support" == "$support" ]]; then
                [[ -z "$cells" ]] || cells+=,
                cells+="$support:$selected_replicate"
            fi
        done
    else
        for selected_replicate in {1..10}; do
            [[ -z "$cells" ]] || cells+=,
            cells+="$support:$selected_replicate"
        done
    fi
    printf '%s' "$cells"
}
first_wave_cell_args() {
    local objective="$1" support="$2" dry_run="$3" cells="${4:-}"
    local variant=baseline objective_label=collective
    [[ "$objective" == individual ]] && variant=individual_goal && objective_label=individual
    local campaign_id="$CAMPAIGN_ID"
    if [[ "$objective" == individual ]]; then
        campaign_id="${campaign_id/-collective-objective-v2-/-individual-objective-v2-}"
    fi
    campaign_id="$campaign_id-support-$support"
    local output_dir="$PROJECT_DIR/vllm-results/$CAMPAIGN_SCOPE/$CAMPAIGN_TAG/$MODEL_KEY/$objective_label/support-$support"
    [[ -n "$cells" ]] || cells="$(first_wave_cells_for_scope "$objective" "$support")"
    [[ -n "$cells" ]] || return 0
    local -a args=(
        "${RUNNER_ARGS[@]}"
        --instruction-variant "$variant"
        --campaign-id "$campaign_id"
        --output-dir "$output_dir"
        --task-cells "$cells"
    )
    if [[ "$dry_run" == true ]]; then
        args=(
            "${RUNNER_DRY_RUN_ARGS[@]}"
            --instruction-variant "$variant"
            --campaign-id "$campaign_id"
            --output-dir "$output_dir"
            --task-cells "$cells"
            --dry-run
        )
    fi
    printf '%s\0' "${args[@]}"
}
run_first_wave_preview() {
    local objective support cells
    for objective in collective individual; do
        for support in 5 6; do
            cells="$(first_wave_cells_for_scope "$objective" "$support")"
            [[ -n "$cells" ]] || continue
            mapfile -d '' -t PREVIEW_ARGS < <(first_wave_cell_args "$objective" "$support" true "$cells")
            "$RUNNER_PYTHON" vllm/run_pnas_v10_assigned_support_grid.py "${PREVIEW_ARGS[@]}"
        done
    done
}
run_first_wave_probe_preview() {
    local -a probe_args=(
        -m consensus_dynamics.baseline_belief_probe
        --model-key "$MODEL_KEY" \
        --campaign-tag "$CAMPAIGN_TAG" \
        --output-dir "$BASELINE_BELIEF_PROBE_OUTPUT_DIR" \
        --probe-instruction-version "$BASELINE_BELIEF_PROBE_INSTRUCTION_VERSION" \
        --max-cost-per-probe-usd "$BASELINE_BELIEF_PROBE_MAX_COST_PER_REQUEST" \
        --max-cost-usd "$BASELINE_BELIEF_PROBE_MAX_COST"
        --dry-run
    )
    if [[ -n "$BASELINE_BELIEF_PROBE_RECOVERY_PARENT" ]]; then
        probe_args+=(--retry-failed-from "$BASELINE_BELIEF_PROBE_RECOVERY_PARENT")
    fi
    "$RUNNER_PYTHON" "${probe_args[@]}"
}
run_first_wave_games() {
    local objective support cells status=0 cell_status
    RUNNER_STARTED_EPOCH="$(date +%s)"
    for objective in collective individual; do
        for support in 5 6; do
            cells="$(first_wave_cells_for_scope "$objective" "$support")"
            [[ -n "$cells" ]] || continue
            mapfile -d '' -t CELL_ARGS < <(first_wave_cell_args "$objective" "$support" false "$cells")
            cell_status=0
            "$RUNNER_PYTHON" vllm/run_pnas_v10_assigned_support_grid.py "${CELL_ARGS[@]}" || cell_status=$?
            if (( cell_status != 0 )); then
                status=1
                echo "eleven-agent game cell incomplete; continuing (objective=$objective support=$support exit=$cell_status)" >&2
            fi
        done
    done
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    return "$status"
}
run_first_wave_probes() {
    RUNNER_STARTED_EPOCH="$(date +%s)"
    local probe_status=0
    local -a probe_args=(
        -m consensus_dynamics.baseline_belief_probe
        --model-key "$MODEL_KEY" \
        --campaign-tag "$CAMPAIGN_TAG" \
        --base-url "$RUNNER_BASE_URL" \
        --output-dir "$BASELINE_BELIEF_PROBE_OUTPUT_DIR" \
        --probe-instruction-version "$BASELINE_BELIEF_PROBE_INSTRUCTION_VERSION" \
        --max-cost-per-probe-usd "$BASELINE_BELIEF_PROBE_MAX_COST_PER_REQUEST" \
        --max-cost-usd "$BASELINE_BELIEF_PROBE_MAX_COST"
    )
    if [[ -n "$BASELINE_BELIEF_PROBE_RECOVERY_PARENT" ]]; then
        probe_args+=(--retry-failed-from "$BASELINE_BELIEF_PROBE_RECOVERY_PARENT")
    fi
    "$RUNNER_PYTHON" "${probe_args[@]}" || probe_status=$?
    if (( probe_status != 0 )); then
        echo "baseline belief probes contain failed requests (exit=$probe_status)" >&2
    fi
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    return "$probe_status"
}
if [[ "$PNAS_V7_DRIVER" != none ]]; then
    PNAS_V7_MODULE=
    case "$PNAS_V7_DRIVER" in
        local) PNAS_V7_MODULE=scripts.experiments.pipelines.run_pnas_individual_${PNAS_DISPATCH_VERSION}_local ;;
        controls) PNAS_V7_MODULE=scripts.experiments.control.probes.run_pnas_${PNAS_DISPATCH_VERSION}_controls ;;
        hybrid) PNAS_V7_MODULE=scripts.experiments.pipelines.run_pnas_individual_${PNAS_DISPATCH_VERSION}_hybrid ;;
    esac
    PNAS_V7_PREFLIGHT_ARGS=(
        --family "$PNAS_V7_FAMILY" --model "$MODEL_KEY"
        --campaign-tag "$PNAS_V7_TAG" --job-id "$SLURM_JOB_ID"
        --output-root "$PNAS_V7_OUTPUT_ROOT" --base-url "$RUNNER_BASE_URL"
        --preflight
    )
    [[ -z "$PNAS_V7_CONDITION" ]] || PNAS_V7_PREFLIGHT_ARGS+=(--condition "$PNAS_V7_CONDITION")
    if [[ "$PNAS_V7_DRIVER" != hybrid ]]; then
        PNAS_V7_PREFLIGHT_ARGS+=(--checkpoint "$MODEL_PATH")
    fi
    if [[ "$PNAS_V7_DRIVER" == local || "$PNAS_V7_DRIVER" == controls ]]; then
        [[ -z "$PNAS_V7_PARENT_MANIFEST" ]] || PNAS_V7_PREFLIGHT_ARGS+=(--parent-manifest "$PNAS_V7_PARENT_MANIFEST")
    fi
    if [[ "$PNAS_V7_DRIVER" == controls && "$PNAS_V7_FAMILY" == arrivals ]]; then
        PNAS_V7_PREFLIGHT_ARGS+=(--fork-eligibility "$PNAS_V7_FORK_ELIGIBILITY")
    fi
    if [[ "$PNAS_V7_DRIVER" == controls && "$PNAS_V7_COLLECTION_WINDOW" != full ]]; then
        PNAS_V7_PREFLIGHT_ARGS+=(--collection-window "$PNAS_V7_COLLECTION_WINDOW")
    fi
    if [[ "$PNAS_DISPATCH_VERSION" == v10 && "$PNAS_V7_DRIVER" != controls && -n "$PNAS_V7_TASK_IDS_FILE" ]]; then
        PNAS_V7_PREFLIGHT_ARGS+=(--task-ids-file "$PNAS_V7_TASK_IDS_FILE")
    fi
    if [[ "$PNAS_V7_DRIVER" == controls ]]; then
        [[ -z "$PNAS_V7_TASK_IDS_FILE" ]] || PNAS_V7_PREFLIGHT_ARGS+=(--task-ids-file "$PNAS_V7_TASK_IDS_FILE")
        [[ "$PNAS_V7_FAMILY" != belief-probes ]] || PNAS_V7_PREFLIGHT_ARGS+=(--probe-version "$PNAS_V7_PROBE_VERSION")
    fi
    if [[ "$PNAS_V7_DRIVER" == local ]]; then
        PNAS_V7_PREFLIGHT_ARGS+=(--shard-index "$PNAS_V7_SHARD_INDEX" --shard-count "$PNAS_V7_SHARD_COUNT")
        [[ -z "$PNAS_V7_TASK_CELLS" ]] || PNAS_V7_PREFLIGHT_ARGS+=(--task-cells "$PNAS_V7_TASK_CELLS")
        [[ -z "$PNAS_V7_CLUE_BATCH_FILE" ]] || PNAS_V7_PREFLIGHT_ARGS+=(--clue-batch-file "$PNAS_V7_CLUE_BATCH_FILE")
    elif [[ "$PNAS_V7_DRIVER" == hybrid || ( "$PNAS_V7_DRIVER" == controls && "$PNAS_V7_FAMILY" == fixed-shadow ) ]]; then
        PNAS_V7_PREFLIGHT_ARGS+=(--shard-index "$PNAS_V7_SHARD_INDEX" --shard-count "$PNAS_V7_SHARD_COUNT")
    fi
    if [[ "$PNAS_V7_DRIVER" == hybrid ]]; then
        [[ -n "$PNAS_V7_MAX_COST_USD" && -n "$PNAS_V7_MAX_COST_PER_GAME_USD" ]] || {
            echo "hybrid V7 dispatch requires explicit API cost ceilings" >&2; exit 2;
        }
        PNAS_V7_PREFLIGHT_ARGS+=(--max-cost-usd "$PNAS_V7_MAX_COST_USD"
            --max-cost-per-game-usd "$PNAS_V7_MAX_COST_PER_GAME_USD")
    fi
    "$RUNNER_PYTHON" -m "$PNAS_V7_MODULE" "${PNAS_V7_PREFLIGHT_ARGS[@]}"
elif [[ "$GEMMA_MASKED_EXPLORER" == true ]]; then
    MASKED_PREFLIGHT_ARGS=(--preflight)
    [[ "$ABLATION_DRY_RUN" == true ]] || MASKED_PREFLIGHT_ARGS+=(--verify-action-grammar)
    "$RUNNER_PYTHON" -m scripts.experiments.robustness.run_gemma4_masked_explorer_v1 "${RUNNER_ARGS[@]}" "${MASKED_PREFLIGHT_ARGS[@]}"
elif [[ "$GEMMA_MIXTURE" == true ]]; then
    "$RUNNER_PYTHON" -m scripts.experiments.robustness.run_gemma4_online_mixture_v1 "${RUNNER_ARGS[@]}" --preflight
elif [[ "$GEMMA_DISCLOSED_MIXTURE" == true ]]; then
    "$RUNNER_PYTHON" -m scripts.experiments.robustness.run_gemma4_online_disclosed_mixture_v1 "${RUNNER_ARGS[@]}" --preflight
elif [[ "$GEMMA_LUNA_MIXTURE" == true ]]; then
    HYBRID_PREFLIGHT_ARGS=(--preflight)
    [[ "$ABLATION_DRY_RUN" == true ]] || HYBRID_PREFLIGHT_ARGS+=(--check-live-access)
    "$RUNNER_PYTHON" -m scripts.experiments.robustness.run_gemma4_luna_online_mixture_v1 "${RUNNER_ARGS[@]}" "${HYBRID_PREFLIGHT_ARGS[@]}"
elif [[ "$GEMMA_SHARED_OBJECTIVE" == true ]]; then
    run_gemma_shared_objective_grid individual true
    run_gemma_shared_objective_grid collective true
elif [[ "$POPULATION_SCALING" == true ]]; then
    for population in $POPULATION_SIZES; do run_population_scaling_grid "$population" true; done
elif [[ "$V2_CORRECT_MAJORITY" == true ]]; then
    run_correct_majority_grid individual true
    run_correct_majority_grid collective true
elif [[ "$ABLATION_FULL_SUITE" == true ]]; then
    run_ablation_plan --dry-run
elif [[ "$ELEVEN_AGENT_FIRST_WAVE" == true ]]; then
    if [[ "$ELEVEN_AGENT_PROBES_ONLY" == true ]]; then
        run_first_wave_probe_preview
    else
        run_first_wave_preview
    fi
else
    "$RUNNER_PYTHON" vllm/run_pnas_v10_assigned_support_grid.py "${RUNNER_DRY_RUN_ARGS[@]}" --dry-run
fi
if [[ "$ABLATION_DRY_RUN" == true ]]; then
    printf 'server_extra='; printf '%q ' "${SERVER_EXTRA[@]}"; printf '\n'
    printf 'max_model_len=%s output_cap=%s thinking_budget=%s runner=%s execution=%s startup_attempts=%s\n' "$MAX_MODEL_LEN" "$MAX_OUTPUT_TOKENS" "$THINKING_TOKEN_BUDGET" "$VLLM_MODEL_RUNNER" "$VLLM_EXECUTION_MODE" "$SERVER_STARTUP_ATTEMPTS"
    if [[ -n "${STARTUP_DURABLE_LOG_DIR:-}" ]]; then
        printf 'startup_runtime_cache=%s startup_log_dir=%s startup_durable_log_dir=%s readiness_seconds=%s health_marker_dir=%s\n' "$VLLM_CACHE_ROOT" "$LOG_DIR" "$STARTUP_DURABLE_LOG_DIR" "$SERVER_STARTUP_TIMEOUT_SECONDS" "$STARTUP_READY_DIR"
    fi
    if [[ -n "$ABLATION_FOLLOWUP_INDICES" ]]; then
        IFS=',' read -r -a FOLLOWUP_ARRAY <<< "$ABLATION_FOLLOWUP_INDICES"
        for followup_index in "${FOLLOWUP_ARRAY[@]}"; do
            AMOS_ABLATION_FOLLOWUP_INDICES= \
            AMOS_ABLATION_INDEX_OVERRIDE="$followup_index" \
            bash "$PROJECT_DIR/scripts/experiments/ablations/_run_prompt_ablations.sh" "$MODEL_KEY"
        done
    fi
    exit 0
fi

if [[ -n "$EXISTING_VLLM_BASE_URL" ]]; then
    curl -fsS "$EXISTING_VLLM_BASE_URL/models" >/dev/null || {
        echo "reused vLLM server is not healthy: $EXISTING_VLLM_BASE_URL" >&2
        exit 1
    }
    exec "$RUNTIME_DIR/bin/python" vllm/run_pnas_v10_assigned_support_grid.py "${RUNNER_ARGS[@]}"
fi

if [[ "$AMOS_WANDB_MODE" == online && "$RUN_PSEUDOCODE" == false &&
      -z "$PROMPT_CONDITION" ]]; then
    "$RUNNER_PYTHON" "$PROJECT_DIR/vllm/publish_campaign_wandb.py" \
        --project-root "$PROJECT_DIR" --preflight
fi

echo "[$(date --iso-8601=seconds)] job=$SLURM_JOB_ID node=$(hostname) model=$MODEL_ID"
echo "[$(date --iso-8601=seconds)] campaign=$CAMPAIGN_ID design=$CAMPAIGN_DESIGN sampling_mode=$SAMPLING_MODE prefix_cache_mode=$PREFIX_CACHE_MODE retry_profile=$REQUEST_RETRY_PROFILE replicates=$REPLICATES tp=$TENSOR_PARALLEL max_parallel_games=$MAX_PARALLEL_GAMES max_num_seqs=$MAX_NUM_SEQS server_startup_timeout_seconds=$SERVER_STARTUP_TIMEOUT_SECONDS GPUs=$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

require_assigned_gpu_memory() {
    [[ "$REQUIRE_ASSIGNED_GPU_FREE" == true ]] || return 0
    local gpu total_mib free_mib required_mib
    for gpu in "${VISIBLE_GPUS[@]}"; do
        IFS=',' read -r total_mib free_mib < <(
            nvidia-smi -i "$gpu" --query-gpu=memory.total,memory.free \
                --format=csv,noheader,nounits | tr -d ' '
        )
        required_mib=$(awk -v total="$total_mib" -v utilization="$GPU_MEMORY_UTILIZATION" \
            'BEGIN { printf "%d", total * utilization }')
        if (( free_mib < required_mib )); then
            echo "allocated GPU $gpu has ${free_mib} MiB free; vLLM requires ${required_mib} MiB at gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}" >&2
            return 75
        fi
    done
}
require_assigned_gpu_memory

if [[ "$RUN_PSEUDOCODE" == true && "$PSEUDOCODE_ELICITATION_MODE" == true ]]; then
    offline_elicitation_preflight
fi

SERVER_LOG="$LOG_DIR/server-${MODEL_KEY}-${PROMPT_VERSION}-${INSTRUCTION_VARIANT}-${CAMPAIGN_DESIGN}-${SLURM_JOB_ID}.log"
GPU_TELEMETRY_LOG="$LOG_DIR/gpu-telemetry-${MODEL_KEY}-${PROMPT_VERSION}-${INSTRUCTION_VARIANT}-${CAMPAIGN_DESIGN}-${SLURM_JOB_ID}.csv"
GPU_EFFICIENCY_SUMMARY="$OUTPUT_DIR/gpu-efficiency-job-${SLURM_JOB_ID}.json"
JOB_MANIFEST="$OUTPUT_DIR/run-campaign-job-${SLURM_JOB_ID}.json"
if [[ "$ELEVEN_AGENT_PROBES_ONLY" == true ]]; then
    JOB_MANIFEST="$OUTPUT_DIR/campaign.json"
fi
GPU_MONITOR_PID=
RUNNER_STARTED_EPOCH=
RUNNER_FINISHED_EPOCH=
printf '%s\n' 'timestamp,index,uuid,name,utilization_gpu_percent,utilization_memory_percent,memory_used_mib,memory_total_mib,power_draw_watts,temperature_gpu_c' >"$GPU_TELEMETRY_LOG"
(
    while true; do
        nvidia-smi -i "$CUDA_VISIBLE_DEVICES" \
            --query-gpu=timestamp,index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu \
            --format=csv,noheader,nounits >>"$GPU_TELEMETRY_LOG" 2>/dev/null || true
        sleep "$GPU_TELEMETRY_INTERVAL_SECONDS"
    done
) &
GPU_MONITOR_PID=$!
SERVER_ENTRY=("$RUNTIME_DIR/bin/vllm")
if [[ -n "${STARTUP_DURABLE_LOG_DIR:-}" ]]; then
    SERVER_ENTRY=("$RUNTIME_DIR/bin/python" "$PROJECT_DIR/vllm/diagnostic_vllm_start.py")
fi
(
PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" exec setsid "${SERVER_ENTRY[@]}" serve "$MODEL_PATH" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --served-model-name "$MODEL_ID" \
    --dtype bfloat16 \
    --tensor-parallel-size "$TENSOR_PARALLEL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --enable-prompt-tokens-details \
    "${SERVER_EXTRA[@]}" \
    >"$SERVER_LOG" 2>&1
) &
SERVER_PID=$!

stop_gpu_monitor() {
    if [[ -n "$GPU_MONITOR_PID" ]] && kill -0 "$GPU_MONITOR_PID" 2>/dev/null; then
        kill "$GPU_MONITOR_PID" 2>/dev/null || true
        wait "$GPU_MONITOR_PID" 2>/dev/null || true
    fi
    GPU_MONITOR_PID=
}

write_gpu_efficiency_summary() {
    local duration_args=()
    if [[ -n "$RUNNER_STARTED_EPOCH" && -n "$RUNNER_FINISHED_EPOCH" ]]; then
        duration_args=(--runner-elapsed-seconds "$((RUNNER_FINISHED_EPOCH - RUNNER_STARTED_EPOCH))")
    fi
    if [[ -s "$GPU_TELEMETRY_LOG" && -s "$SERVER_LOG" ]]; then
        "$RUNNER_PYTHON" "$PROJECT_DIR/vllm/summarize_gpu_telemetry.py" \
            --telemetry "$GPU_TELEMETRY_LOG" \
            --server-log "$SERVER_LOG" \
            --job-manifest "$JOB_MANIFEST" \
            "${duration_args[@]}" \
            --model-key "$MODEL_KEY" \
            --campaign-id "$CAMPAIGN_ID" \
            --job-id "$SLURM_JOB_ID" \
            --max-parallel-games "$MAX_PARALLEL_GAMES" \
            --vllm-max-num-seqs "$MAX_NUM_SEQS" \
            --output "$GPU_EFFICIENCY_SUMMARY" || true
    fi
}

cleanup() {
    stop_gpu_monitor
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do
            if ! kill -0 "$SERVER_PID" 2>/dev/null; then
                break
            fi
            sleep 1
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
        fi
    fi
    wait "$SERVER_PID" 2>/dev/null || true
    write_gpu_efficiency_summary
    if [[ -n "${STARTUP_DURABLE_LOG_DIR:-}" ]]; then
        cp -p -- "$SERVER_LOG" "$GPU_TELEMETRY_LOG" "$STARTUP_DURABLE_LOG_DIR/"
        echo "scoped_startup_durable_server_log=$STARTUP_DURABLE_LOG_DIR/$(basename "$SERVER_LOG")"
    fi
    if [[ -n "$IPC_TMP" && -d "$IPC_TMP" ]]; then
        rm -rf -- "$IPC_TMP"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

SERVER_READY=false
for attempt in $(seq 1 "$SERVER_STARTUP_ATTEMPTS"); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "vLLM server exited during startup" >&2
        tail -n 160 "$SERVER_LOG" >&2
        exit 1
    fi
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then
        SERVER_READY=true
        break
    fi
    if (( attempt % 6 == 0 )); then
        echo "[$(date --iso-8601=seconds)] waiting for vLLM ($attempt/$SERVER_STARTUP_ATTEMPTS)"
    fi
    sleep "$SERVER_STARTUP_POLL_SECONDS"
done
if [[ "$SERVER_READY" != true ]]; then
    echo "vLLM did not become healthy within ${SERVER_STARTUP_TIMEOUT_SECONDS} seconds" >&2
    tail -n 160 "$SERVER_LOG" >&2
    exit 1
fi

if [[ -n "${STARTUP_DURABLE_LOG_DIR:-}" ]]; then
    READY_MARKER="$STARTUP_READY_DIR/ready-${SLURM_JOB_ID}.json"
    if [[ -n "${AMOS_PNAS_V10_SIX_MODEL_SMOKE_STARTUP:-}" || -n "${AMOS_PNAS_V10_SIX_MODEL_PRODUCTION_STARTUP:-}" ]]; then
        printf '{"job_id":"%s","model_key":"%s","campaign_tag":"%s","family":"other-models","ready_epoch":%s,"health_verified":true}\n' "$SLURM_JOB_ID" "$MODEL_KEY" "$AMOS_PNAS_V10_TAG" "$(date +%s)" >"$READY_MARKER.tmp"
    else
    printf '{"job_id":"%s","ready_epoch":%s,"health_verified":true}\n' "$SLURM_JOB_ID" "$(date +%s)" >"$READY_MARKER.tmp"
    fi
    mv -- "$READY_MARKER.tmp" "$READY_MARKER"
    echo "[$(date --iso-8601=seconds)] scoped_startup_healthy_marker=$READY_MARKER"
fi
curl -fsS "http://127.0.0.1:$PORT/v1/models"
if [[ "$PNAS_V7_TAG" == pnas-v10-fig2a-batch-invariant-r1 || "$PNAS_V7_TAG" == pnas-v10-multi-focal-shadow-20261130 ]]; then
    export AMOS_PNAS_V10_BATCH_PROOF="$LOG_DIR/batch-invariant-$SLURM_JOB_ID.json"
    "$RUNNER_PYTHON" -B -m scripts.experiments.control.probes.pnas_v10_batch_invariant \
        --job-id "$SLURM_JOB_ID" --server-pid "$SERVER_PID" --server-log "$SERVER_LOG" \
        --output "$AMOS_PNAS_V10_BATCH_PROOF"
fi
if [[ "$ABLATION_STARTUP_ONLY" == true ]]; then
    echo "startup-only check passed; no experiment requests made"
    exit 0
fi
if [[ "$RUN_PSEUDOCODE" == true && "$PSEUDOCODE_ELICITATION_MODE" == true ]]; then
    if offline_elicitation_run; then
        PSEUDOCODE_STATUS=0
    else
        PSEUDOCODE_STATUS=$?
    fi
    exit "$PSEUDOCODE_STATUS"
fi
if [[ "$ELEVEN_AGENT_FIRST_WAVE" == true ]]; then
    FIRST_WAVE_STATUS=0
    if [[ "$ELEVEN_AGENT_PROBES_ONLY" == true ]]; then
        run_first_wave_probes || FIRST_WAVE_STATUS=$?
    else
        run_first_wave_games || FIRST_WAVE_STATUS=$?
    fi
    exit "$FIRST_WAVE_STATUS"
fi
if [[ "$PNAS_V7_DRIVER" != none ]]; then
    PNAS_V7_MODULE=
    case "$PNAS_V7_DRIVER" in
        local) PNAS_V7_MODULE=scripts.experiments.pipelines.run_pnas_individual_${PNAS_DISPATCH_VERSION}_local ;;
        controls) PNAS_V7_MODULE=scripts.experiments.control.probes.run_pnas_${PNAS_DISPATCH_VERSION}_controls ;;
        hybrid) PNAS_V7_MODULE=scripts.experiments.pipelines.run_pnas_individual_${PNAS_DISPATCH_VERSION}_hybrid ;;
    esac
    PNAS_V7_RUN_ARGS=(
        --family "$PNAS_V7_FAMILY" --model "$MODEL_KEY"
        --campaign-tag "$PNAS_V7_TAG" --job-id "$SLURM_JOB_ID"
        --output-root "$PNAS_V7_OUTPUT_ROOT" --base-url "$RUNNER_BASE_URL"
        --run
    )
    [[ -z "$PNAS_V7_CONDITION" ]] || PNAS_V7_RUN_ARGS+=(--condition "$PNAS_V7_CONDITION")
    if [[ "$PNAS_V7_DRIVER" != hybrid ]]; then
        PNAS_V7_RUN_ARGS+=(--checkpoint "$MODEL_PATH")
    fi
    if [[ "$PNAS_V7_DRIVER" == local || "$PNAS_V7_DRIVER" == controls ]]; then
        [[ -z "$PNAS_V7_PARENT_MANIFEST" ]] || PNAS_V7_RUN_ARGS+=(--parent-manifest "$PNAS_V7_PARENT_MANIFEST")
    fi
    if [[ "$PNAS_V7_DRIVER" == controls && "$PNAS_V7_FAMILY" == arrivals ]]; then
        PNAS_V7_RUN_ARGS+=(--fork-eligibility "$PNAS_V7_FORK_ELIGIBILITY")
    fi
    if [[ "$PNAS_V7_DRIVER" == controls && "$PNAS_V7_COLLECTION_WINDOW" != full ]]; then
        PNAS_V7_RUN_ARGS+=(--collection-window "$PNAS_V7_COLLECTION_WINDOW")
    fi
    if [[ "$PNAS_DISPATCH_VERSION" == v10 && "$PNAS_V7_DRIVER" != controls && -n "$PNAS_V7_TASK_IDS_FILE" ]]; then
        PNAS_V7_RUN_ARGS+=(--task-ids-file "$PNAS_V7_TASK_IDS_FILE")
    fi
    if [[ "$PNAS_V7_DRIVER" == controls ]]; then
        [[ -z "$PNAS_V7_TASK_IDS_FILE" ]] || PNAS_V7_RUN_ARGS+=(--task-ids-file "$PNAS_V7_TASK_IDS_FILE")
        [[ "$PNAS_V7_FAMILY" != belief-probes ]] || PNAS_V7_RUN_ARGS+=(--probe-version "$PNAS_V7_PROBE_VERSION")
    fi
    if [[ "$PNAS_V7_DRIVER" == local ]]; then
        PNAS_V7_RUN_ARGS+=(--shard-index "$PNAS_V7_SHARD_INDEX" --shard-count "$PNAS_V7_SHARD_COUNT")
        [[ -z "$PNAS_V7_TASK_CELLS" ]] || PNAS_V7_RUN_ARGS+=(--task-cells "$PNAS_V7_TASK_CELLS")
        [[ -z "$PNAS_V7_CLUE_BATCH_FILE" ]] || PNAS_V7_RUN_ARGS+=(--clue-batch-file "$PNAS_V7_CLUE_BATCH_FILE")
    elif [[ "$PNAS_V7_DRIVER" == hybrid || ( "$PNAS_V7_DRIVER" == controls && "$PNAS_V7_FAMILY" == fixed-shadow ) ]]; then
        PNAS_V7_RUN_ARGS+=(--shard-index "$PNAS_V7_SHARD_INDEX" --shard-count "$PNAS_V7_SHARD_COUNT")
    fi
    if [[ "$PNAS_V7_DRIVER" == hybrid ]]; then
        [[ -n "$PNAS_V7_MAX_COST_USD" && -n "$PNAS_V7_MAX_COST_PER_GAME_USD" ]] || {
            echo "hybrid V7 dispatch requires explicit API cost ceilings" >&2; exit 2;
        }
        PNAS_V7_RUN_ARGS+=(--max-cost-usd "$PNAS_V7_MAX_COST_USD"
            --max-cost-per-game-usd "$PNAS_V7_MAX_COST_PER_GAME_USD")
    fi
    RUNNER_STARTED_EPOCH="$(date +%s)"
    PNAS_V7_STATUS=0
    "$RUNTIME_DIR/bin/python" -m "$PNAS_V7_MODULE" "${PNAS_V7_RUN_ARGS[@]}" || PNAS_V7_STATUS=$?
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$PNAS_V7_STATUS"
fi
if [[ "$GEMMA_MASKED_EXPLORER" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    MASKED_STATUS=0
    "$RUNTIME_DIR/bin/python" -m scripts.experiments.robustness.run_gemma4_masked_explorer_v1 "${RUNNER_ARGS[@]}" || MASKED_STATUS=$?
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$MASKED_STATUS"
fi
if [[ "$GEMMA_MIXTURE" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    MIXTURE_STATUS=0
    "$RUNTIME_DIR/bin/python" -m scripts.experiments.robustness.run_gemma4_online_mixture_v1 \
        "${RUNNER_ARGS[@]}" || MIXTURE_STATUS=$?
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$MIXTURE_STATUS"
fi
if [[ "$GEMMA_DISCLOSED_MIXTURE" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    MIXTURE_STATUS=0
    "$RUNTIME_DIR/bin/python" -m scripts.experiments.robustness.run_gemma4_online_disclosed_mixture_v1 \
        "${RUNNER_ARGS[@]}" || MIXTURE_STATUS=$?
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$MIXTURE_STATUS"
fi
if [[ "$GEMMA_LUNA_MIXTURE" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    MIXTURE_STATUS=0
    "$RUNTIME_DIR/bin/python" -m scripts.experiments.robustness.run_gemma4_luna_online_mixture_v1 \
        "${RUNNER_ARGS[@]}" || MIXTURE_STATUS=$?
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$MIXTURE_STATUS"
fi
if [[ "$POPULATION_SCALING" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    POPULATION_STATUS=0
    for population in $POPULATION_SIZES; do
        slice_status=0
        run_population_scaling_grid "$population" || slice_status=$?
        if (( slice_status != 0 )); then
            POPULATION_STATUS=1
            slice_manifest="$OUTPUT_ROOT/n-$population/individual/run-campaign-job-$SLURM_JOB_ID.json"
            if [[ ! -f "$slice_manifest" ]] || ! "$RUNNER_PYTHON" -c \
                'import json,sys; data=json.load(open(sys.argv[1])); raise SystemExit(1 if data.get("stop_reason") else 0)' "$slice_manifest"; then
                echo "campaign-level error; stopping remaining population sizes" >&2
                break
            fi
        fi
        healthy=false
        for health_attempt in 1 2 3; do
            if curl --max-time 5 -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then healthy=true; break; fi
            sleep 1
        done
        if [[ "$healthy" != true ]]; then
            echo "vLLM unavailable; stopping remaining population sizes" >&2
            POPULATION_STATUS=1
            break
        fi
    done
    "$RUNNER_PYTHON" -m scripts.analysis.analyze_v2_population_scaling_v1 \
        --tag "$CAMPAIGN_TAG" --models "$MODEL_KEY" --population-sizes $POPULATION_SIZES --write || POPULATION_STATUS=1
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$POPULATION_STATUS"
fi
if [[ "$V2_CORRECT_MAJORITY" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    CORRECT_MAJORITY_STATUS=0
    for objective in individual collective; do
        objective_status=0
        run_correct_majority_grid "$objective" || objective_status=$?
        if (( objective_status != 0 )); then
            CORRECT_MAJORITY_STATUS=1
            echo "correct-majority objective incomplete (objective=$objective exit=$objective_status)" >&2
        fi
        healthy=false
        for health_attempt in 1 2 3; do
            if curl --max-time 5 -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then
                healthy=true
                break
            fi
            sleep 1
        done
        if [[ "$healthy" != true ]]; then
            echo "vLLM became unhealthy; stopping remaining correct-majority objectives" >&2
            CORRECT_MAJORITY_STATUS=1
            break
        fi
    done
    "$RUNNER_PYTHON" -m scripts.analysis.analyze_v2_correct_majority_v1 \
        --tag "$CAMPAIGN_TAG" --models "$MODEL_KEY" --write || CORRECT_MAJORITY_STATUS=1
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$CORRECT_MAJORITY_STATUS"
fi
if [[ "$GEMMA_SHARED_OBJECTIVE" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    GEMMA_SHARED_OBJECTIVE_STATUS=0
    for objective in individual collective; do
        objective_status=0
        run_gemma_shared_objective_grid "$objective" || objective_status=$?
        if (( objective_status != 0 )); then
            GEMMA_SHARED_OBJECTIVE_STATUS=1
            echo "Gemma V6 objective incomplete; continuing to next objective (objective=$objective exit=$objective_status)" >&2
        fi
    done
    "$RUNTIME_DIR/bin/python" -m scripts.analysis.analyze_gemma4_shared_objective_v1 \
        --raw-root "$OUTPUT_DIR" --campaign-tag "$CAMPAIGN_TAG" || GEMMA_SHARED_OBJECTIVE_STATUS=1
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$GEMMA_SHARED_OBJECTIVE_STATUS"
fi
if [[ "$RUN_PSEUDOCODE" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    PSEUDOCODE_STATUS=0
    if (( ${#PSEUDOCODE_SELECTIONS[@]} > 0 )); then
        PSEUDOCODE_EXECUTIONS=("${PSEUDOCODE_SELECTIONS[@]}")
    else
        PSEUDOCODE_EXECUTIONS=("${PSEUDOCODE_RUN_CONDITIONS[@]}")
    fi
    for execution in "${PSEUDOCODE_EXECUTIONS[@]}"; do
        condition="$execution"
        objective=""
        attempts=""
        if (( ${#PSEUDOCODE_SELECTIONS[@]} > 0 )); then
            IFS=: read -r condition objective attempts <<< "$execution"
            build_pseudocode_args "$condition" "$objective" "$attempts"
        else
            build_pseudocode_args "$condition"
        fi
        CONDITION_STATUS=0
        "$RUNTIME_DIR/bin/python" -m "$PSEUDOCODE_MODULE" \
            "${PSEUDOCODE_RUN_ARGS[@]}" || CONDITION_STATUS=$?
        if (( CONDITION_STATUS != 0 )); then
            PSEUDOCODE_STATUS=1
            echo "pseudocode condition incomplete; continuing to later conditions "\
                "(condition=${condition:-baseline}, objective=${objective:-all}, attempts=${attempts:-default}, exit=$CONDITION_STATUS)" >&2
        fi
        if [[ "$execution" != "${PSEUDOCODE_EXECUTIONS[-1]}" ]] &&
           ! curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then
            echo "vLLM became unhealthy; stopping remaining pseudocode conditions" >&2
            PSEUDOCODE_STATUS=1
            break
        fi
    done
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$PSEUDOCODE_STATUS"
fi
if [[ "$MEMORY_TREATMENT_BUNDLE" == true ]]; then
    RUNNER_STARTED_EPOCH="$(date +%s)"
    MEMORY_BUNDLE_STATUS=0
    for memory_condition in no_thinking_history last_state_only; do
        for objective_pair in collective:baseline individual:individual_goal; do
            IFS=: read -r objective instruction_variant <<< "$objective_pair"
            campaign_id="open-weight-v2-memory-${memory_condition//_/-}-${objective}-${CAMPAIGN_TAG}-${MODEL_KEY}"
            campaign_output="$PROJECT_DIR/vllm-results/$MEMORY_TREATMENT_CAMPAIGN_FAMILY/$CAMPAIGN_TAG/$MODEL_KEY/$memory_condition/$objective"
            cell_status=0
            "$RUNTIME_DIR/bin/python" vllm/run_pnas_v10_assigned_support_grid.py \
                "${RUNNER_ARGS[@]}" \
                --campaign-id "$campaign_id" \
                --output-dir "$campaign_output" \
                --instruction-variant "$instruction_variant" \
                --memory-condition "$memory_condition" || cell_status=$?
            if (( cell_status != 0 )); then
                MEMORY_BUNDLE_STATUS=1
                echo "memory campaign incomplete; continuing to later cells (condition=$memory_condition objective=$objective exit=$cell_status)" >&2
            fi
            if ! curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then
                echo "vLLM became unhealthy; stopping remaining memory campaigns" >&2
                MEMORY_BUNDLE_STATUS=1
                break 2
            fi
        done
    done
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$MEMORY_BUNDLE_STATUS"
fi
if [[ "$ABLATION_FULL_SUITE" == true ]]; then
    run_ablation_plan
    exit $?
fi
if [[ -n "$PROMPT_CONDITION" ]]; then
    # Each runner validates its own registered slots. A recovery allocation can
    # execute additional disjoint grids against this same stateless vLLM API,
    # avoiding repeated checkpoint loads without changing request contents.
    RUNNER_STARTED_EPOCH="$(date +%s)"
    RUNNER_STATUS=0
    "$RUNTIME_DIR/bin/python" vllm/run_pnas_v10_assigned_support_grid.py "${RUNNER_ARGS[@]}" || RUNNER_STATUS=$?
    if [[ -n "$ABLATION_FOLLOWUP_INDICES" ]]; then
        IFS=',' read -r -a FOLLOWUP_ARRAY <<< "$ABLATION_FOLLOWUP_INDICES"
        for followup_index in "${FOLLOWUP_ARRAY[@]}"; do
            FOLLOWUP_STATUS=0
            AMOS_ABLATION_FOLLOWUP_INDICES= \
            AMOS_ABLATION_INDEX_OVERRIDE="$followup_index" \
            AMOS_EXISTING_VLLM_BASE_URL="$RUNNER_BASE_URL" \
            bash "$PROJECT_DIR/scripts/experiments/ablations/_run_prompt_ablations.sh" "$MODEL_KEY" || FOLLOWUP_STATUS=$?
            if (( RUNNER_STATUS == 0 && FOLLOWUP_STATUS != 0 )); then
                RUNNER_STATUS=$FOLLOWUP_STATUS
            fi
        done
    fi
    RUNNER_FINISHED_EPOCH="$(date +%s)"
    exit "$RUNNER_STATUS"
fi
RUNNER_STARTED_EPOCH="$(date +%s)"
RUNNER_STATUS=0
"$RUNTIME_DIR/bin/python" vllm/run_pnas_v10_assigned_support_grid.py "${RUNNER_ARGS[@]}" || RUNNER_STATUS=$?
RUNNER_FINISHED_EPOCH="$(date +%s)"
VALIDATION_ARGS=(
    vllm/validate_pnas_v10_assigned_support_grid.py
    --campaign-id "$CAMPAIGN_ID"
    --request-retry-profile "$REQUEST_RETRY_PROFILE"
    --output-root "$OUTPUT_ROOT"
    --instruction-variant "$INSTRUCTION_VARIANT"
    --prompt-version "$PROMPT_VERSION"
    --campaign-design "$CAMPAIGN_DESIGN"
    --replicates "$REPLICATES"
    --execution-profile "$EXECUTION_PROFILE"
    --activation-capture-profile "$ACTIVATION_CAPTURE_PROFILE"
    --sampling-mode "$SAMPLING_MODE"
    --prefix-cache-mode "$PREFIX_CACHE_MODE"
    --max-parallel-games "$MAX_PARALLEL_GAMES"
    --vllm-max-num-seqs "$MAX_NUM_SEQS"
    --models "$MODEL_KEY"
)
if [[ -n "$TASK_CELLS" ]]; then
    VALIDATION_ARGS+=(--task-cells "$TASK_CELLS")
fi
VALIDATION_STATUS=0
if (( RUNNER_STATUS == 0 )); then
    "$RUNTIME_DIR/bin/python" "${VALIDATION_ARGS[@]}" || VALIDATION_STATUS=$?
fi
CONTROL_STATUS=0
if (( RUNNER_STATUS == 0 && VALIDATION_STATUS == 0 )) && [[ "$CONTROL_SUITE" == v2_model_control_suite ]]; then
    CONTROL_OBJECTIVE=collective
    if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
        CONTROL_OBJECTIVE=individual
    fi
    CONTROL_OUTPUT_DIR="$PROJECT_DIR/results/v2-pipeline/$MODEL_KEY/controls"
    if [[ "$SAMPLING_MODE" == model_recommended ]]; then
        CONTROL_OUTPUT_DIR="$PROJECT_DIR/results/v2-pipeline/$MODEL_KEY/sampling-model-recommended/controls"
    fi
    CONTROL_ARGS=(
        -m scripts.experiments.control.run_v2_model_control_suite
        --model-key "$MODEL_KEY"
        --instruction-variant "$INSTRUCTION_VARIANT"
        --output-dir "$CONTROL_OUTPUT_DIR"
        --sampling-mode "$SAMPLING_MODE"
        --max-workers 2
        --max-cost-usd 5.0
        --vllm-base-url "http://127.0.0.1:$PORT/v1"
        --thinking-interface "$THINKING_INTERFACE"
        --max-output-tokens "$MAX_OUTPUT_TOKENS"
        --activation-capture-dir "$ACTIVATION_CAPTURE_DIR"
        --activation-capture-namespace "${CAMPAIGN_ID}-controls-${CONTROL_OBJECTIVE}"
        --activation-capture-profile "$ACTIVATION_CAPTURE_PROFILE"
    )
    if [[ -n "$THINKING_TOKEN_BUDGET" ]]; then
        CONTROL_ARGS+=(--thinking-token-budget "$THINKING_TOKEN_BUDGET")
    fi
    "$RUNTIME_DIR/bin/python" "${CONTROL_ARGS[@]}" || CONTROL_STATUS=$?
fi
if [[ "$AMOS_WANDB_MODE" == online ]]; then
    REPORT_EXIT_CODE="$RUNNER_STATUS"
    (( REPORT_EXIT_CODE != 0 )) || REPORT_EXIT_CODE="$VALIDATION_STATUS"
    (( REPORT_EXIT_CODE != 0 )) || REPORT_EXIT_CODE="$CONTROL_STATUS"
    if ! "$RUNNER_PYTHON" "$PROJECT_DIR/vllm/publish_campaign_wandb.py" \
        --project-root "$PROJECT_DIR" \
        --manifest "$OUTPUT_DIR/run-campaign-job-${SLURM_JOB_ID}.json" \
        --runner-exit-code "$REPORT_EXIT_CODE" \
        --commit-sha "$(git -C "$PROJECT_DIR" rev-parse HEAD)"; then
        echo "W&B reporting failed; preserving the experiment exit status" >&2
    fi
fi
(( RUNNER_STATUS == 0 )) || exit "$RUNNER_STATUS"
(( VALIDATION_STATUS == 0 )) || exit "$VALIDATION_STATUS"
(( CONTROL_STATUS == 0 )) || exit "$CONTROL_STATUS"
echo "[$(date --iso-8601=seconds)] complete model=$MODEL_KEY campaign=$CAMPAIGN_ID"
