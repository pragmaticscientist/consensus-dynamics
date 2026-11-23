#!/usr/bin/env bash

# Keep per-model pseudocode tags within the collector's 64-character limit.
# The campaign output root already separates campaign bases and model keys.
pseudocode_campaign_tag() {
    local campaign_tag_base="$1"
    local model_key="$2"
    local prompt_version="$3"
    local safe_model="${model_key//./-}"
    local full_tag="${campaign_tag_base}-${safe_model}"

    if (( ${#full_tag} <= 64 )); then
        printf '%s\n' "$full_tag"
        return 0
    fi

    local tag_hash
    tag_hash="$(printf '%s' "$full_tag" | sha256sum)"
    tag_hash="${tag_hash%% *}"
    tag_hash="${tag_hash:0:8}"
    printf '%s\n' "${prompt_version}pc-${tag_hash}-${safe_model:0:49}"
}
