#!/usr/bin/env bash
# V2 offline elicitation condition flow. The shared campaign launcher sources
# this file and remains the sole owner of vLLM/model/serving configuration.

PSEUDOCODE_ELICITATION_CONDITIONS_CSV="${AMOS_PSEUDOCODE_ELICITATION_CONDITIONS:-}"
PSEUDOCODE_ELICITATION_SELECTIONS_CSV="${AMOS_PSEUDOCODE_ELICITATION_SELECTIONS:-}"
PSEUDOCODE_ELICITATION_RECOVERY="${AMOS_PSEUDOCODE_ELICITATION_RECOVERY:-false}"
PSEUDOCODE_SMOKE_FIRST="${AMOS_PSEUDOCODE_SMOKE_FIRST:-false}"
PSEUDOCODE_ELICITATION_MODE=false
PSEUDOCODE_RUN_CONDITIONS=()

offline_elicitation_recovery_inventory_path() {
    local condition="$1"
    local source_tag_base=v2-offline-controls-h100-v1
    if [[ "$condition" == shared_protocol ]]; then
        source_tag_base=v2-offline-shared-protocol-h100-v1
    fi
    printf '%s/vllm-results/%s/%s/%s/inventory.json\n' \
        "$PROJECT_DIR" "$source_tag_base" "$condition" "$MODEL_KEY"
}

offline_elicitation_configure() {
    PSEUDOCODE_RUN_CONDITIONS=("${PSEUDOCODE_CONDITIONS[@]}")
    PSEUDOCODE_ELICITATION_MODE=false

    case "$PSEUDOCODE_SMOKE_FIRST" in
        true|false) ;;
        *) echo "AMOS_PSEUDOCODE_SMOKE_FIRST must be true or false" >&2; return 2 ;;
    esac
    case "$PSEUDOCODE_ELICITATION_RECOVERY" in
        true|false) ;;
        *) echo "AMOS_PSEUDOCODE_ELICITATION_RECOVERY must be true or false" >&2; return 2 ;;
    esac
    if [[ -z "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV" ]]; then
        if [[ "$PSEUDOCODE_SMOKE_FIRST" == true ]]; then
            echo "smoke-first requires the offline elicitation controls" >&2
            return 2
        fi
        return 0
    fi

    if [[ "$PSEUDOCODE_PROMPT_VERSION" != v2 || "$PROMPT_VERSION" != v2 ||
          "$CAMPAIGN_DESIGN" != open_weight_comparison_50_v1 ||
          "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
          "$INSTRUCTION_VARIANT" != baseline || -n "$PROMPT_CONDITION" ||
          -n "$PSEUDOCODE_CONDITIONS_CSV" ]]; then
        echo "offline elicitation controls require baseline v2, the frozen comparison serving profile, and no prompt ablation" >&2
        return 2
    fi
    if [[ "$PSEUDOCODE_SEED_NAMESPACE" != v2 ]]; then
        echo "offline elicitation controls require the v2 pseudocode seed namespace" >&2
        return 2
    fi

    IFS=',' read -r -a PSEUDOCODE_ELICITATION_CONDITIONS <<< \
        "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV"
    declare -A seen_conditions=()
    for condition in "${PSEUDOCODE_ELICITATION_CONDITIONS[@]}"; do
        case "$condition" in
            increased_budget|objective_review|mental_scenarios|shared_protocol|online_cumulative_budget) ;;
            *) echo "unregistered offline elicitation condition: $condition" >&2; return 2 ;;
        esac
        [[ -z "${seen_conditions[$condition]:-}" ]] || {
            echo "duplicate offline elicitation condition: $condition" >&2
            return 2
        }
        seen_conditions[$condition]=true
    done
    if [[ -n "${seen_conditions[online_cumulative_budget]:-}" &&
          "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV" != online_cumulative_budget ]]; then
        echo "online_cumulative_budget must be collected in its own condition root" >&2
        return 2
    fi
    if [[ "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV" == online_cumulative_budget &&
          "$PSEUDOCODE_ELICITATION_RECOVERY" == true ]]; then
        echo "online_cumulative_budget does not use the prior conditions' recovery profile" >&2
        return 2
    fi
    # Leave the generic V2/ablation preflight and runner loops empty for this
    # separate campaign; its own routines use the registered controls array.
    PSEUDOCODE_RUN_CONDITIONS=()
    PSEUDOCODE_ELICITATION_MODE=true

    if [[ -n "${PSEUDOCODE_SELECTIONS_CSV:-}" ]]; then
        echo "offline elicitation controls cannot be combined with recovery selections" >&2
        return 2
    fi
    if [[ "$PSEUDOCODE_ELICITATION_RECOVERY" == true ]]; then
        if [[ -z "$PSEUDOCODE_ELICITATION_SELECTIONS_CSV" ||
              "$PSEUDOCODE_RESUME" == true || -n "$PSEUDOCODE_ATTEMPTS_CSV" ||
              "$PSEUDOCODE_SMOKE_FIRST" == true ]]; then
            echo "extended-cap recovery requires explicit selections, fresh roots, and no smoke/resume/global attempts" >&2
            return 2
        fi
        IFS=';' read -r -a PSEUDOCODE_ELICITATION_SELECTIONS <<< \
            "$PSEUDOCODE_ELICITATION_SELECTIONS_CSV"
        declare -A selection_conditions=() selection_pairs=()
        for selection in "${PSEUDOCODE_ELICITATION_SELECTIONS[@]}"; do
            IFS=: read -r condition objective attempts extra <<< "$selection"
            [[ -z "${extra:-}" && -n "$attempts" ]] || {
                echo "recovery selection must be condition:objective:attempts" >&2; return 2;
            }
            [[ -n "${seen_conditions[$condition]:-}" ]] || {
                echo "recovery condition was not selected for this job: $condition" >&2; return 2;
            }
            case "$objective" in collective|individual) ;; *)
                echo "unsupported recovery objective: $objective" >&2; return 2 ;;
            esac
            [[ "$attempts" =~ ^([1-9]|10)(,([1-9]|10))*$ ]] || {
                echo "recovery attempts must be comma-separated indices in 1..10" >&2; return 2;
            }
            pair="$condition:$objective"
            [[ -z "${selection_pairs[$pair]:-}" ]] || {
                echo "duplicate recovery selection: $pair" >&2; return 2;
            }
            selection_pairs[$pair]=true
            selection_conditions[$condition]=true
            IFS=',' read -r -a recovery_attempts <<< "$attempts"
            declare -A attempt_seen=()
            for attempt in "${recovery_attempts[@]}"; do
                [[ -z "${attempt_seen[$attempt]:-}" ]] || {
                    echo "duplicate attempt in recovery selection: $attempt" >&2; return 2;
                }
                attempt_seen[$attempt]=true
            done
            unset attempt_seen
        done
        for condition in "${PSEUDOCODE_ELICITATION_CONDITIONS[@]}"; do
            [[ -n "${selection_conditions[$condition]:-}" ]] || {
                echo "selected condition has no exact recovery cells: $condition" >&2; return 2;
            }
        done
        for condition in "${!selection_conditions[@]}"; do
            [[ -n "${seen_conditions[$condition]:-}" ]] || {
                echo "recovery selector names an unselected condition: $condition" >&2; return 2;
            }
        done
    elif [[ -n "$PSEUDOCODE_ELICITATION_SELECTIONS_CSV" ]]; then
        echo "offline recovery selections require the extended-cap recovery profile" >&2
        return 2
    fi
    if [[ "$PSEUDOCODE_SMOKE_FIRST" == true ]] && {
        [[ "$MODEL_KEY" != gemma4-31b ||
           ( "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV" != "increased_budget,objective_review,mental_scenarios" &&
             "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV" != "shared_protocol" ) ||
           "$PSEUDOCODE_OBJECTIVES_CSV" != collective,individual ||
           -n "$PSEUDOCODE_ATTEMPTS_CSV" || "$PSEUDOCODE_RESUME" == true ]]
    }; then
        echo "smoke-first is restricted to a fresh Gemma4-31B two-objective campaign using either the original three conditions or shared_protocol alone" >&2
        return 2
    fi
}

offline_elicitation_build_args() {
    local condition="$1"
    local phase_tag_base="$2"
    local attempts_csv="${3:-}"
    local selected_objective="${4:-}"
    local campaign_tag
    local -a request_attempts=()

    if [[ "$PSEUDOCODE_ELICITATION_RECOVERY" == true ]]; then
        [[ -n "$selected_objective" ]] || {
            echo "recovery selection requires an objective" >&2; return 2;
        }
        campaign_tag="$(pseudocode_campaign_tag \
            "$phase_tag_base-$condition-$selected_objective" "$MODEL_KEY" v2)"
        PSEUDOCODE_OUTPUT_DIR="$PROJECT_DIR/vllm-results/$phase_tag_base/$condition/$MODEL_KEY/$selected_objective"
        PSEUDOCODE_RUN_ARGS=(
            --models "$MODEL_KEY"
            --objectives "$selected_objective"
            --replicates 10
            --campaign-tag "$campaign_tag"
            --output-dir "$PSEUDOCODE_OUTPUT_DIR"
            --vllm-endpoint "$MODEL_KEY=http://127.0.0.1:$PORT/v1"
            --model-revision "$MODEL_KEY=$MODEL_REVISION"
            --serving-profile "$SERVING_PROFILE"
            --elicitation-condition "$condition"
            --seed-namespace v2
            --elicitation-recovery
            --recovery-source-inventory "$(offline_elicitation_recovery_inventory_path "$condition")"
        )
        IFS=',' read -r -a request_attempts <<< "$attempts_csv"
        PSEUDOCODE_RUN_ARGS+=(--attempts "${request_attempts[@]}")
        return 0
    fi

    campaign_tag="$(pseudocode_campaign_tag \
        "$phase_tag_base-$condition" "$MODEL_KEY" v2)"
    PSEUDOCODE_OUTPUT_DIR="$PROJECT_DIR/vllm-results/$phase_tag_base/$condition/$MODEL_KEY"
    PSEUDOCODE_RUN_ARGS=(
        --models "$MODEL_KEY"
        --objectives "${PSEUDOCODE_OBJECTIVES_ARRAY[@]}"
        --replicates 10
        --campaign-tag "$campaign_tag"
        --output-dir "$PSEUDOCODE_OUTPUT_DIR"
        --vllm-endpoint "$MODEL_KEY=http://127.0.0.1:$PORT/v1"
        --model-revision "$MODEL_KEY=$MODEL_REVISION"
        --serving-profile "$SERVING_PROFILE"
        --elicitation-condition "$condition"
        --seed-namespace v2
    )
    if [[ -n "$attempts_csv" ]]; then
        IFS=',' read -r -a request_attempts <<< "$attempts_csv"
        PSEUDOCODE_RUN_ARGS+=(--attempts "${request_attempts[@]}")
    fi
    if [[ "$PSEUDOCODE_RESUME" == true && -f "$PSEUDOCODE_OUTPUT_DIR/manifest.json" ]]; then
        PSEUDOCODE_RUN_ARGS+=(--resume)
    fi
}

offline_elicitation_preflight() {
    local condition smoke_tag_base selection attempts objective
    PSEUDOCODE_MODULE=scripts.experiments.other.run_v2_offline_elicitation_controls
    if [[ "$PSEUDOCODE_ELICITATION_RECOVERY" == true ]]; then
        for selection in "${PSEUDOCODE_ELICITATION_SELECTIONS[@]}"; do
            IFS=: read -r condition objective attempts <<< "$selection"
            offline_elicitation_build_args "$condition" \
                "$PSEUDOCODE_CAMPAIGN_TAG_BASE" "$attempts" "$objective"
            "$RUNNER_PYTHON" -m "$PSEUDOCODE_MODULE" \
                "${PSEUDOCODE_RUN_ARGS[@]}" --preflight
        done
        printf 'offline_elicitation_recovery=true profile=%s local_thinking_budget=6144 total_completion_cap=16384 seed_namespace=v2 selections=%s\n' \
            "v2-offline-reasoning-6144-completion-16384-recovery-v1" \
            "$PSEUDOCODE_ELICITATION_SELECTIONS_CSV"
        return 0
    fi
    if [[ "$PSEUDOCODE_SMOKE_FIRST" == true ]]; then
        smoke_tag_base="${PSEUDOCODE_CAMPAIGN_TAG_BASE}-smoke"
        for condition in "${PSEUDOCODE_ELICITATION_CONDITIONS[@]}"; do
            offline_elicitation_build_args "$condition" "$smoke_tag_base" 1
            "$RUNNER_PYTHON" -m "$PSEUDOCODE_MODULE" \
                "${PSEUDOCODE_RUN_ARGS[@]}" --preflight
        done
    fi
    for condition in "${PSEUDOCODE_ELICITATION_CONDITIONS[@]}"; do
        offline_elicitation_build_args "$condition" \
            "$PSEUDOCODE_CAMPAIGN_TAG_BASE" "$PSEUDOCODE_ATTEMPTS_CSV"
        "$RUNNER_PYTHON" -m "$PSEUDOCODE_MODULE" \
            "${PSEUDOCODE_RUN_ARGS[@]}" --preflight
    done
    if [[ "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV" == online_cumulative_budget ]]; then
        printf 'offline_elicitation_conditions=%s local_thinking_budget=28672 total_completion_cap=32768 seed_namespace=v2\n' \
            "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV"
    else
        printf 'offline_elicitation_conditions=%s local_thinking_budget=6144 total_completion_cap=8192 seed_namespace=v2\n' \
            "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV"
    fi
}

offline_elicitation_run() {
    local condition condition_status smoke_tag_base selection attempts objective
    PSEUDOCODE_MODULE=scripts.experiments.other.run_v2_offline_elicitation_controls
    PSEUDOCODE_STATUS=0
    RUNNER_STARTED_EPOCH="$(date +%s)"

    if [[ "$PSEUDOCODE_ELICITATION_RECOVERY" == true ]]; then
        local selection_index=0
        local selection_count="${#PSEUDOCODE_ELICITATION_SELECTIONS[@]}"
        printf 'offline_elicitation_recovery_start model=%s selections=%s hardware=H100 total_completion_cap=16384 thinking_budget=6144\n' \
            "$MODEL_KEY" "$selection_count"
        for selection in "${PSEUDOCODE_ELICITATION_SELECTIONS[@]}"; do
            IFS=: read -r condition objective attempts <<< "$selection"
            offline_elicitation_build_args "$condition" \
                "$PSEUDOCODE_CAMPAIGN_TAG_BASE" "$attempts" "$objective"
            condition_status=0
            "$RUNNER_PYTHON" -m "$PSEUDOCODE_MODULE" \
                "${PSEUDOCODE_RUN_ARGS[@]}" || condition_status=$?
            if (( condition_status != 0 )); then
                PSEUDOCODE_STATUS=1
                echo "recovery slice incomplete; continuing without retry (condition=$condition objective=$objective attempts=$attempts exit=$condition_status)" >&2
            fi
            ((selection_index += 1))
            if (( selection_index < selection_count )) &&
               ! curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then
                echo "vLLM became unhealthy; stopping remaining recovery slices" >&2
                PSEUDOCODE_STATUS=1
                break
            fi
        done
        RUNNER_FINISHED_EPOCH="$(date +%s)"
        return "$PSEUDOCODE_STATUS"
    fi

    if [[ "$PSEUDOCODE_SMOKE_FIRST" == true ]]; then
        printf 'offline_elicitation_phase=smoke model=%s conditions=%s objectives=%s attempts=1 seed_namespace=v2 hardware=H100\n' \
            "$MODEL_KEY" "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV" "$PSEUDOCODE_OBJECTIVES_CSV"
        smoke_tag_base="${PSEUDOCODE_CAMPAIGN_TAG_BASE}-smoke"
        for condition in "${PSEUDOCODE_ELICITATION_CONDITIONS[@]}"; do
            offline_elicitation_build_args "$condition" "$smoke_tag_base" 1
            condition_status=0
            "$RUNNER_PYTHON" -m "$PSEUDOCODE_MODULE" \
                "${PSEUDOCODE_RUN_ARGS[@]}" || condition_status=$?
            if (( condition_status != 0 )); then
                PSEUDOCODE_STATUS=1
                echo "smoke condition has invalid or incomplete responses; inspect its failure ledger and continue only if serving is healthy (condition=$condition exit=$condition_status)" >&2
            fi
            if ! curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then
                echo "vLLM became unhealthy during smoke; production will not start" >&2
                RUNNER_FINISHED_EPOCH="$(date +%s)"
                return 1
            fi
        done
        printf 'offline_elicitation_phase=production_starting model=%s smoke_root=%s/vllm-results/%s-smoke\n' \
            "$MODEL_KEY" "$PROJECT_DIR" "$PSEUDOCODE_CAMPAIGN_TAG_BASE"
    fi

    for condition in "${PSEUDOCODE_ELICITATION_CONDITIONS[@]}"; do
        offline_elicitation_build_args "$condition" \
            "$PSEUDOCODE_CAMPAIGN_TAG_BASE" "$PSEUDOCODE_ATTEMPTS_CSV"
        condition_status=0
        "$RUNNER_PYTHON" -m "$PSEUDOCODE_MODULE" \
            "${PSEUDOCODE_RUN_ARGS[@]}" || condition_status=$?
        if (( condition_status != 0 )); then
            PSEUDOCODE_STATUS=1
            echo "pseudocode condition incomplete; continuing to later conditions without retry (condition=$condition exit=$condition_status)" >&2
        fi
        if ! curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null; then
            echo "vLLM became unhealthy; stopping remaining offline elicitation conditions" >&2
            PSEUDOCODE_STATUS=1
            break
        fi
    done

    RUNNER_FINISHED_EPOCH="$(date +%s)"
    return "$PSEUDOCODE_STATUS"
}
