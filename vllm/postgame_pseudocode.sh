#!/usr/bin/env bash
# Reuse the shared compiled H100 server for prompts derived from completed V2 games.
# This hook intentionally overrides only the shared pseudocode lifecycle hooks.

POSTGAME_SOURCE_CELLS_CSV="${AMOS_POSTGAME_SOURCE_CELLS:-}"

offline_elicitation_configure() {
    if [[ "$RUN_PSEUDOCODE" != true ||
          "$PSEUDOCODE_PROMPT_VERSION" != v2 || "$PROMPT_VERSION" != v2 ||
          "$CAMPAIGN_DESIGN" != open_weight_comparison_50_v1 ||
          "$SERVING_PROFILE" != open_weight_comparison_h100_compiled_v1 ||
          "$INSTRUCTION_VARIANT" != baseline || -n "$PROMPT_CONDITION" ||
          -n "$PSEUDOCODE_CONDITIONS_CSV" ||
          -n "$PSEUDOCODE_ATTEMPTS_CSV" || -n "$PSEUDOCODE_SELECTIONS_CSV" ||
          "$PSEUDOCODE_SEED_NAMESPACE" != v2 ]]; then
        echo "post-game protocols require the unchanged V2 comparison and serving profiles" >&2
        return 2
    fi
    [[ "$PSEUDOCODE_CAMPAIGN_TAG_BASE" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$ ]] || {
        echo "invalid post-game campaign tag base" >&2
        return 2
    }
    [[ -z "$PSEUDOCODE_ELICITATION_CONDITIONS_CSV" &&
       "$PSEUDOCODE_ELICITATION_RECOVERY" == false &&
       "$PSEUDOCODE_SMOKE_FIRST" == false ]] || {
        echo "post-game collection cannot be combined with offline elicitation controls" >&2
        return 2
    }
    PSEUDOCODE_ELICITATION_MODE=true
    PSEUDOCODE_RUN_CONDITIONS=()
}

_postgame_pseudocode_args() {
    POSTGAME_ARGS=(
        --model "$MODEL_KEY"
        --objectives "$PSEUDOCODE_OBJECTIVES_CSV"
        --campaign-tag "$PSEUDOCODE_CAMPAIGN_TAG_BASE"
        --output-dir "$PROJECT_DIR/results/v2-postgame-pseudocode-v1/$PSEUDOCODE_CAMPAIGN_TAG_BASE/$MODEL_KEY"
        --endpoint "http://127.0.0.1:$PORT/v1"
        --model-revision "$MODEL_REVISION"
    )
    if [[ -n "$POSTGAME_SOURCE_CELLS_CSV" ]]; then
        local cell
        IFS=',' read -r -a POSTGAME_SOURCE_CELLS <<< "$POSTGAME_SOURCE_CELLS_CSV"
        for cell in "${POSTGAME_SOURCE_CELLS[@]}"; do
            POSTGAME_ARGS+=(--cell "$cell")
        done
    fi
    [[ "$PSEUDOCODE_RESUME" != true ]] || POSTGAME_ARGS+=(--resume)
}

offline_elicitation_preflight() {
    _postgame_pseudocode_args
    cd "$PROJECT_DIR"
    "$RUNNER_PYTHON" -m scripts.experiments.other.run_v2_postgame_pseudocode \
        "${POSTGAME_ARGS[@]}" --preflight
}

offline_elicitation_run() {
    _postgame_pseudocode_args
    cd "$PROJECT_DIR"
    "$RUNNER_PYTHON" -m scripts.experiments.other.run_v2_postgame_pseudocode \
        "${POSTGAME_ARGS[@]}" --run
}
