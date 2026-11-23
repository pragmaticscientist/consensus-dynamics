#!/bin/bash
#SBATCH --job-name=amos-assigned-grid-audit
#SBATCH --partition=cpucourt
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -euo pipefail

INSTRUCTION_VARIANT="${1:-individual_goal}"
PROMPT_VERSION="${2:-v1}"
ACTIVATION_CAPTURE_PROFILE="${3:-none}"
SAMPLING_MODE="${4:-model_recommended}"
REQUEST_RETRY_PROFILE="${5:-failure-aware-6-attempt-policy-1}"
PREFIX_CACHE_MODE="${6:-enabled}"
CAMPAIGN_TAG="${7:-}"
PROJECT_DIR="${AMOS_PROJECT_DIR:-$PWD}"
RUNTIME_DIR="/workspace/$USER/vll-serving/.venv"
case "$INSTRUCTION_VARIANT" in
    individual_goal)
        STANDARD_CAMPAIGN_ID="assigned-support-grid-individual-goal-open-weight-v3"
        if [[ "$PROMPT_VERSION" == v7 ]]; then
            STANDARD_CAMPAIGN_ID="assigned-support-grid-individual-goal-pnas"
        fi
        QWEN_CAMPAIGN_ID="assigned-support-grid-individual-goal-qwen-thinking-history-eos-guard-2048-v1"
        QWEN38_CAMPAIGN_ID="assigned-support-grid-individual-goal-qwen38-thinking-history-eos-guard-2048-v1"
        GPT_BUDGET_CAMPAIGN_ID="assigned-support-grid-individual-goal-gpt-oss-thinking-budget-2048-v1"
        ;;
    baseline)
        STANDARD_CAMPAIGN_ID="assigned-support-grid-group-goal-open-weight-v3"
        if [[ "$PROMPT_VERSION" == v7 ]]; then
            STANDARD_CAMPAIGN_ID="assigned-support-grid-group-goal-pnas"
        fi
        QWEN_CAMPAIGN_ID="assigned-support-grid-group-goal-qwen-thinking-history-eos-guard-2048-v1"
        QWEN38_CAMPAIGN_ID="assigned-support-grid-group-goal-qwen38-thinking-history-eos-guard-2048-v1"
        GPT_BUDGET_CAMPAIGN_ID="assigned-support-grid-group-goal-gpt-oss-thinking-budget-2048-v1"
        ;;
    *)
        echo "unsupported instruction variant: $INSTRUCTION_VARIANT" >&2
        exit 2
        ;;
esac

campaign_id_for_variants() {
    local campaign_id="$1"
    if [[ "$PROMPT_VERSION" == v2 || "$PROMPT_VERSION" == v3 || "$PROMPT_VERSION" == v4 || "$PROMPT_VERSION" == v5 || "$PROMPT_VERSION" == v6 || "$PROMPT_VERSION" == v7 ]]; then
        if [[ "$INSTRUCTION_VARIANT" == individual_goal ]]; then
            campaign_id="${campaign_id/-individual-goal-/-individual-objective-${PROMPT_VERSION}-}"
        else
            campaign_id="${campaign_id/-group-goal-/-collective-objective-${PROMPT_VERSION}-}"
        fi
    fi
    case "$ACTIVATION_CAPTURE_PROFILE" in
        none) ;;
        pre_action_residual_stream_bf16_v1)
            campaign_id="$campaign_id-activations-pre-action-residual-stream-bf16-v1"
            ;;
        prompt_end_and_pre_action_residual_stream_bf16_v1)
            campaign_id="$campaign_id-activations-prompt-end-and-pre-action-residual-stream-bf16-v1"
            ;;
    esac
    if [[ "$REQUEST_RETRY_PROFILE" == failure-aware-6-attempt-policy-1 ]]; then
        campaign_id="$campaign_id-retry-fa6-policy1"
    fi
    if [[ "$SAMPLING_MODE" == model_recommended ]]; then
        campaign_id="$campaign_id-sampling-model-recommended"
    fi
    if [[ "$PREFIX_CACHE_MODE" == enabled ]]; then
        campaign_id="$campaign_id-prefix-cache"
    fi
    if [[ -n "$CAMPAIGN_TAG" ]]; then
        campaign_id="$campaign_id-$CAMPAIGN_TAG"
    fi
    printf '%s\n' "$campaign_id"
}

case "$PROMPT_VERSION" in
    v1)
        ;;
    v2|v3|v4|v5|v6|v7)
        ;;
    *)
        echo "unsupported prompt version: $PROMPT_VERSION" >&2
        exit 2
        ;;
esac
case "$SAMPLING_MODE" in
    model_recommended|uniform) ;;
    *) echo "unsupported sampling mode: $SAMPLING_MODE" >&2; exit 2 ;;
esac
case "$REQUEST_RETRY_PROFILE" in
    none|failure-aware-6-attempt-policy-1) ;;
    *) echo "unsupported request retry profile: $REQUEST_RETRY_PROFILE" >&2; exit 2 ;;
esac
case "$PREFIX_CACHE_MODE" in
    auto|enabled|disabled) ;;
    *) echo "unsupported prefix cache mode: $PREFIX_CACHE_MODE" >&2; exit 2 ;;
esac
if [[ -n "$CAMPAIGN_TAG" ]] && [[ ! "$CAMPAIGN_TAG" =~ ^[a-z0-9][a-z0-9-]{0,63}$ ]]; then
    echo "invalid campaign tag: $CAMPAIGN_TAG" >&2
    exit 2
fi
case "$ACTIVATION_CAPTURE_PROFILE" in
    none)
        ;;
    pre_action_residual_stream_bf16_v1)
        if [[ "$PROMPT_VERSION" != v2 && "$PROMPT_VERSION" != v3 && "$PROMPT_VERSION" != v4 && "$PROMPT_VERSION" != v5 ]]; then
            echo "activation capture is supported only for prompt v2, v3, v4, and v5" >&2
            exit 2
        fi
        ;;
    prompt_end_and_pre_action_residual_stream_bf16_v1)
        if [[ "$PROMPT_VERSION" != v2 && "$PROMPT_VERSION" != v3 && "$PROMPT_VERSION" != v4 && "$PROMPT_VERSION" != v5 ]]; then
            echo "activation capture is supported only for prompt v2, v3, v4, and v5" >&2
            exit 2
        fi
        ;;
    *)
        echo "unsupported activation capture profile: $ACTIVATION_CAPTURE_PROFILE" >&2
        exit 2
        ;;
esac

cd "$PROJECT_DIR"

validate_group() {
    local campaign_id="$1"
    local execution_profile="$2"
    shift 2
    "$RUNTIME_DIR/bin/python" vllm/validate_assigned_support_grid.py \
        --campaign-id "$campaign_id" \
        --output-root "$PROJECT_DIR/vllm-results/$campaign_id" \
        --instruction-variant "$INSTRUCTION_VARIANT" \
        --prompt-version "$PROMPT_VERSION" \
        --activation-capture-profile "$ACTIVATION_CAPTURE_PROFILE" \
        --execution-profile "$execution_profile" \
        --sampling-mode "$SAMPLING_MODE" \
        --request-retry-profile "$REQUEST_RETRY_PROFILE" \
        --prefix-cache-mode "$PREFIX_CACHE_MODE" \
        --models "$@"
}

validate_activation_cohort() {
    "$RUNTIME_DIR/bin/python" vllm/validate_assigned_support_grid.py \
        --campaign-id "$STANDARD_CAMPAIGN_ID" \
        --output-root "$PROJECT_DIR/vllm-results/$STANDARD_CAMPAIGN_ID" \
        --instruction-variant "$INSTRUCTION_VARIANT" \
        --prompt-version "$PROMPT_VERSION" \
        --activation-capture-profile "$ACTIVATION_CAPTURE_PROFILE" \
        --execution-profile standard \
        --sampling-mode "$SAMPLING_MODE" \
        --request-retry-profile "$REQUEST_RETRY_PROFILE" \
        --prefix-cache-mode "$PREFIX_CACHE_MODE" \
        --models gemma4-31b llama3.1-70b \
        --additional-model-source gpt-oss-120b \
            gpt_oss_thinking_budget_2048_v1 "$GPT_BUDGET_CAMPAIGN_ID" \
            "$PROJECT_DIR/vllm-results/$GPT_BUDGET_CAMPAIGN_ID" \
        --additional-model-source qwen3.6-27b \
            qwen_thinking_history_eos_guard_2048_v1 "$QWEN_CAMPAIGN_ID" \
            "$PROJECT_DIR/vllm-results/$QWEN_CAMPAIGN_ID" \
        --additional-model-source qwen3.6-35b-a3b \
            qwen_thinking_history_eos_guard_2048_v1 "$QWEN_CAMPAIGN_ID" \
            "$PROJECT_DIR/vllm-results/$QWEN_CAMPAIGN_ID" \
        --additional-model-source qwen3.8-27b \
            qwen38_thinking_history_eos_guard_2048_v1 "$QWEN38_CAMPAIGN_ID" \
            "$PROJECT_DIR/vllm-results/$QWEN38_CAMPAIGN_ID"
}

STANDARD_CAMPAIGN_ID="$(campaign_id_for_variants "$STANDARD_CAMPAIGN_ID")"
QWEN_CAMPAIGN_ID="$(campaign_id_for_variants "$QWEN_CAMPAIGN_ID")"
QWEN38_CAMPAIGN_ID="$(campaign_id_for_variants "$QWEN38_CAMPAIGN_ID")"
GPT_BUDGET_CAMPAIGN_ID="$(campaign_id_for_variants "$GPT_BUDGET_CAMPAIGN_ID")"

if [[ "$ACTIVATION_CAPTURE_PROFILE" == none ]]; then
    validate_group "$STANDARD_CAMPAIGN_ID" standard \
        gemma4-31b llama3.1-70b gpt-oss-120b
    validate_group "$QWEN_CAMPAIGN_ID" qwen_thinking_history_eos_guard_2048_v1 \
        qwen3.6-27b qwen3.6-35b-a3b
    validate_group "$QWEN38_CAMPAIGN_ID" \
        qwen38_thinking_history_eos_guard_2048_v1 qwen3.8-27b
else
    validate_activation_cohort
fi
