"""Shared identifiers and references for opt-in vLLM activation capture.

This module deliberately has no vLLM or torch dependency.  The experiment
client and the worker subprocesses both import it, including in environments
where only the repository's core dependencies are installed.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LEGACY_CAPTURE_PROFILE = "pre_action_residual_stream_bf16_v1"
DEFAULT_CAPTURE_PROFILE = "prompt_end_and_pre_action_residual_stream_bf16_v1"
CAPTURE_PROFILES = frozenset({LEGACY_CAPTURE_PROFILE, DEFAULT_CAPTURE_PROFILE})

LEGACY_ACTIVATION_CAPTURE_FORMAT = "post_block_residual_pre_action_token_v2"
ACTIVATION_CAPTURE_FORMAT = "post_block_residual_prompt_end_and_pre_action_v3"
LEGACY_ACTIVATION_REQUEST_ID_PREFIX = "amos-act-v2"
ACTIVATION_REQUEST_ID_PREFIX = "amos-act-v3"
ACTIVATION_ENGINE_REQUEST_ID_PREFIX = f"chatcmpl-{ACTIVATION_REQUEST_ID_PREFIX}"
LEGACY_ACTIVATION_WORKER_PROTOCOL = "vllm-0.26.0-private-runner-hooks-v2"
ACTIVATION_WORKER_PROTOCOL = "vllm-0.26.0-private-runner-hooks-v3"
ACTIVATION_DECISION_POINT = (
    "post-transformer-block residual stream at the final prefix token used "
    "to predict the first generated token whose decoded span contains the "
    "first character of the schema-constrained action string value"
)
ACTIVATION_TOKEN_ALIGNMENT = (
    "incremental prefix-stable tokenizer decoding of the grammar-constrained "
    "JSON; target is the first generated token whose decoded character span "
    "contains the first action-value character"
)
PROMPT_END_DECISION_POINT = (
    "post-transformer-block residual stream at the final serialized input "
    "token used to predict completion token index 0"
)
PROMPT_END_TOKEN_ALIGNMENT = (
    "final token of the complete serialized chat input, including the chat "
    "template assistant/reasoning prefix; predicts completion token index 0"
)


def capture_format_for_profile(profile_id: str) -> str:
    if profile_id == LEGACY_CAPTURE_PROFILE:
        return LEGACY_ACTIVATION_CAPTURE_FORMAT
    if profile_id == DEFAULT_CAPTURE_PROFILE:
        return ACTIVATION_CAPTURE_FORMAT
    raise ValueError(f"unsupported activation capture profile: {profile_id!r}")


def request_id_prefix_for_profile(profile_id: str) -> str:
    if profile_id == LEGACY_CAPTURE_PROFILE:
        return LEGACY_ACTIVATION_REQUEST_ID_PREFIX
    if profile_id == DEFAULT_CAPTURE_PROFILE:
        return ACTIVATION_REQUEST_ID_PREFIX
    raise ValueError(f"unsupported activation capture profile: {profile_id!r}")


def worker_protocol_for_profile(profile_id: str) -> str:
    if profile_id == LEGACY_CAPTURE_PROFILE:
        return LEGACY_ACTIVATION_WORKER_PROTOCOL
    if profile_id == DEFAULT_CAPTURE_PROFILE:
        return ACTIVATION_WORKER_PROTOCOL
    raise ValueError(f"unsupported activation capture profile: {profile_id!r}")

_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]+$")
_CAPTURE_REQUEST_ID = re.compile(
    rf"^(?P<canonical>(?:chatcmpl-)?(?P<prefix>{re.escape(LEGACY_ACTIVATION_REQUEST_ID_PREFIX)}|{re.escape(ACTIVATION_REQUEST_ID_PREFIX)})-"
    r"a(?P<agent_index>[0-9]+)-r(?P<round_number>[0-9]+)-[0-9a-f]{24})"
    r"(?:-[0-9a-f]{8})?$"
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ActivationCaptureReference:
    """Expected worker outputs associated with one Chat Completions request."""

    format: str
    request_id: str
    tensor_path: Path
    metadata_path: Path
    prompt_end_tensor_path: Path | None = None
    capture_profile: str = DEFAULT_CAPTURE_PROFILE

    def as_dict(self) -> dict[str, str]:
        value = {
            "format": self.format,
            "request_id": self.request_id,
            "tensor_path": str(self.tensor_path),
            "metadata_path": str(self.metadata_path),
            "capture_profile": self.capture_profile,
        }
        if self.prompt_end_tensor_path is not None:
            value["prompt_end_tensor_path"] = str(self.prompt_end_tensor_path)
        return value


def build_activation_request_id(
    *,
    namespace: str,
    sampling_seed: int,
    agent_index: int,
    round_number: int,
    request_attempt: int = 1,
    capture_profile: str = DEFAULT_CAPTURE_PROFILE,
) -> str:
    """Return a stable, path-safe request ID for one agent decision."""
    if type(namespace) is not str or not namespace.strip():
        raise ValueError("activation capture namespace must be a non-empty string")
    if type(sampling_seed) is not int or sampling_seed < 0:
        raise ValueError("sampling_seed must be a non-negative integer")
    if type(agent_index) is not int or agent_index < 0:
        raise ValueError("agent_index must be a non-negative integer")
    if type(round_number) is not int or round_number <= 0:
        raise ValueError("round_number must be a positive integer")
    if type(request_attempt) is not int or request_attempt <= 0:
        raise ValueError("request_attempt must be a positive integer")
    capture_format = capture_format_for_profile(capture_profile)
    request_id_prefix = request_id_prefix_for_profile(capture_profile)
    identity = {
        "format": capture_format,
        "namespace": namespace,
        "sampling_seed": sampling_seed,
        "agent_index": agent_index,
        "round_number": round_number,
    }
    # Preserve every historical attempt-one ID byte-for-byte. Later attempts
    # need distinct immutable worker-spool paths even when they reuse the seed.
    if request_attempt != 1:
        identity["request_attempt"] = request_attempt
    material = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(material).hexdigest()[:24]
    return (
        f"{request_id_prefix}-"
        f"a{agent_index:02d}-r{round_number:03d}-{digest}"
    )


def request_seed_for_round(
    *,
    sampling_seed: int,
    agent_index: int,
    round_number: int,
) -> int:
    """Return the frozen vLLM sampling seed for a one-based decision round."""

    if type(sampling_seed) is not int or sampling_seed < 0:
        raise ValueError("sampling_seed must be a non-negative integer")
    if type(agent_index) is not int or agent_index < 0:
        raise ValueError("agent_index must be a non-negative integer")
    if type(round_number) is not int or round_number <= 0:
        raise ValueError("round_number must be a positive integer")
    material = json.dumps(
        [sampling_seed, agent_index, round_number - 1],
        separators=(",", ":"),
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") >> 1


def activation_request_coordinates(request_id: str) -> tuple[int, int]:
    """Return coordinates from a capture ID, including vLLM's internal form."""
    if type(request_id) is not str or (
        matched := _CAPTURE_REQUEST_ID.fullmatch(request_id)
    ) is None:
        raise ValueError("invalid activation capture request ID")
    return int(matched["agent_index"]), int(matched["round_number"])


def capture_profile_from_request_id(request_id: str) -> str:
    if type(request_id) is not str or (
        matched := _CAPTURE_REQUEST_ID.fullmatch(request_id)
    ) is None:
        raise ValueError("invalid activation capture request ID")
    if matched["prefix"] == LEGACY_ACTIVATION_REQUEST_ID_PREFIX:
        return LEGACY_CAPTURE_PROFILE
    return DEFAULT_CAPTURE_PROFILE


def activation_capture_reference(
    capture_directory: Path,
    engine_request_id: str,
    *,
    capture_profile: str | None = None,
) -> ActivationCaptureReference:
    """Resolve worker outputs from an external or internal engine request ID.

    vLLM V1 appends an eight-hex-character nonce to its internal request ID.
    That nonce must not become part of the sidecar identity: the HTTP response
    and experiment client use the corresponding external ``chatcmpl-`` ID.
    """
    if not capture_directory.is_absolute():
        raise ValueError("activation capture directory must be absolute")
    capture_directory = capture_directory.resolve()
    if not capture_directory.is_absolute():
        raise ValueError("activation capture directory must be absolute")
    if type(engine_request_id) is not str or (
        matched := _CAPTURE_REQUEST_ID.fullmatch(engine_request_id)
    ) is None or _SAFE_REQUEST_ID.fullmatch(engine_request_id) is None:
        raise ValueError("invalid activation engine request ID")
    inferred_profile = capture_profile_from_request_id(engine_request_id)
    if capture_profile is not None and capture_profile != inferred_profile:
        raise ValueError("activation capture profile does not match request ID")
    capture_profile = inferred_profile
    canonical_engine_request_id = matched["canonical"]
    return ActivationCaptureReference(
        format=capture_format_for_profile(capture_profile),
        request_id=canonical_engine_request_id,
        tensor_path=capture_directory / f"{canonical_engine_request_id}.safetensors",
        metadata_path=capture_directory / f"{canonical_engine_request_id}.json",
        prompt_end_tensor_path=(
            capture_directory
            / f"{canonical_engine_request_id}.prompt-end.safetensors"
            if capture_profile == DEFAULT_CAPTURE_PROFILE
            else None
        ),
        capture_profile=capture_profile,
    )


def validate_activation_capture(
    reference: ActivationCaptureReference,
    *,
    expected_action: str,
    expected_completion_token_ids: list[int] | None = None,
    expected_structured_output_text: str | None = None,
) -> dict[str, Any]:
    """Validate a worker sidecar without importing torch or safetensors."""
    if expected_action not in {"stay", "switch"}:
        raise ValueError("expected_action must be 'stay' or 'switch'")
    if not reference.tensor_path.is_file():
        raise ValueError(f"activation tensor is missing: {reference.tensor_path}")
    if not reference.metadata_path.is_file():
        raise ValueError(
            f"activation metadata is missing: {reference.metadata_path}"
        )
    try:
        metadata = json.loads(reference.metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"activation metadata is unreadable: {reference.metadata_path}"
        ) from exc
    if type(metadata) is not dict:
        raise ValueError("activation metadata must be a JSON object")
    expected_values = {
        "format": reference.format,
        "request_id": reference.request_id,
        "tensor_file": reference.tensor_path.name,
        "action": expected_action,
    }
    for field, expected in expected_values.items():
        if metadata.get(field) != expected:
            raise ValueError(
                f"activation metadata {field!r} does not match {expected!r}"
            )
    if metadata.get("capture_profile", LEGACY_CAPTURE_PROFILE) != (
        reference.capture_profile
    ):
        raise ValueError("activation metadata capture profile does not match")
    if metadata.get("tensor_key") != "residual_stream":
        raise ValueError("activation metadata has an unexpected tensor key")
    shape = metadata.get("shape")
    layer_indices = metadata.get("layer_indices")
    if (
        type(shape) is not list
        or len(shape) != 2
        or any(type(value) is not int or value <= 0 for value in shape)
    ):
        raise ValueError("activation metadata has an invalid tensor shape")
    if layer_indices != list(range(1, shape[0] + 1)):
        raise ValueError("activation metadata has invalid layer indices")
    if metadata.get("dtype") != "bfloat16":
        raise ValueError("activation metadata has an unexpected dtype")
    tensor_bytes = metadata.get("tensor_bytes")
    if type(tensor_bytes) is not int or tensor_bytes <= 0:
        raise ValueError("activation metadata has an invalid tensor size")
    if reference.tensor_path.stat().st_size != tensor_bytes:
        raise ValueError("activation tensor size does not match its metadata")
    tensor_sha256 = metadata.get("tensor_sha256")
    if type(tensor_sha256) is not str or _SHA256.fullmatch(tensor_sha256) is None:
        raise ValueError("activation metadata has an invalid tensor sha256")
    digest = hashlib.sha256()
    with reference.tensor_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != tensor_sha256:
        raise ValueError("activation tensor sha256 does not match its metadata")
    if reference.capture_profile == DEFAULT_CAPTURE_PROFILE:
        prompt_end_path = reference.prompt_end_tensor_path
        if prompt_end_path is None or not prompt_end_path.is_file():
            raise ValueError(f"prompt-end activation tensor is missing: {prompt_end_path}")
        prompt_expected = {
            "prompt_end_tensor_file": prompt_end_path.name,
            "prompt_end_tensor_key": "residual_stream",
            "prompt_end_shape": shape,
            "prompt_end_dtype": "bfloat16",
            "prompt_end_decision_point": PROMPT_END_DECISION_POINT,
            "prompt_end_token_alignment": PROMPT_END_TOKEN_ALIGNMENT,
            "prompt_end_predicts_completion_token_index": 0,
        }
        for field, expected in prompt_expected.items():
            if metadata.get(field) != expected:
                raise ValueError(
                    f"activation metadata {field!r} does not match {expected!r}"
                )
        prompt_end_bytes = metadata.get("prompt_end_tensor_bytes")
        if type(prompt_end_bytes) is not int or prompt_end_bytes <= 0:
            raise ValueError("activation metadata has an invalid prompt-end tensor size")
        if prompt_end_path.stat().st_size != prompt_end_bytes:
            raise ValueError(
                "prompt-end activation tensor size does not match its metadata"
            )
        prompt_end_sha256 = metadata.get("prompt_end_tensor_sha256")
        if (
            type(prompt_end_sha256) is not str
            or _SHA256.fullmatch(prompt_end_sha256) is None
        ):
            raise ValueError(
                "activation metadata has an invalid prompt-end tensor sha256"
            )
        prompt_digest = hashlib.sha256()
        with prompt_end_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                prompt_digest.update(chunk)
        if prompt_digest.hexdigest() != prompt_end_sha256:
            raise ValueError(
                "prompt-end activation tensor sha256 does not match its metadata"
            )
    elif reference.prompt_end_tensor_path is not None:
        raise ValueError("legacy activation reference has a prompt-end tensor")
    target_token_id = metadata.get("target_token_id")
    if type(target_token_id) is not int or target_token_id < 0:
        raise ValueError("activation metadata has an invalid target token id")
    target_completion_index = metadata.get("target_completion_token_index")
    structured_start = metadata.get(
        "structured_output_start_completion_token_index"
    )
    structured_count = metadata.get("structured_output_token_count")
    target_structured_index = metadata.get("target_structured_token_index")
    if (
        type(target_completion_index) is not int
        or target_completion_index < 0
        or type(structured_start) is not int
        or structured_start < 0
        or type(structured_count) is not int
        or structured_count <= 0
        or type(target_structured_index) is not int
        or not 0 <= target_structured_index < structured_count
        or target_completion_index
        != structured_start + target_structured_index
    ):
        raise ValueError("activation metadata has invalid token indices")
    structured_token_ids = metadata.get("structured_output_token_ids")
    if (
        type(structured_token_ids) is not list
        or len(structured_token_ids) != structured_count
        or any(type(token_id) is not int or token_id < 0 for token_id in structured_token_ids)
        or structured_token_ids[target_structured_index] != target_token_id
    ):
        raise ValueError("activation metadata has invalid structured-output tokens")
    structured_text = metadata.get("structured_output_text")
    if type(structured_text) is not str or not structured_text:
        raise ValueError("activation metadata has invalid structured-output text")
    try:
        structured_value = json.loads(structured_text)
    except json.JSONDecodeError as exc:
        raise ValueError("activation structured output is invalid JSON") from exc
    if structured_value != {"action": expected_action}:
        raise ValueError("activation structured output does not match the action")
    if (
        expected_structured_output_text is not None
        and (
            not expected_structured_output_text.startswith(structured_text)
            or expected_structured_output_text[len(structured_text) :].strip(
                " \t\r\n"
            )
        )
    ):
        raise ValueError("activation structured output does not match the response")
    target_token_text = metadata.get("target_token_text")
    if type(target_token_text) is not str or not target_token_text:
        raise ValueError("activation metadata has invalid target token text")
    target_character_span = metadata.get("target_token_character_span")
    action_character_span = metadata.get("action_value_character_span")
    if (
        type(target_character_span) is not list
        or len(target_character_span) != 2
        or any(type(value) is not int for value in target_character_span)
        or target_character_span[0] < 0
        or target_character_span[1] <= target_character_span[0]
        or target_character_span[1] > len(structured_text)
        or structured_text[target_character_span[0] : target_character_span[1]]
        != target_token_text
        or type(action_character_span) is not list
        or len(action_character_span) != 2
        or any(type(value) is not int for value in action_character_span)
        or action_character_span[0] <= 0
        or action_character_span[1] <= action_character_span[0]
        or action_character_span[1] >= len(structured_text)
        or not target_character_span[0]
        <= action_character_span[0]
        < target_character_span[1]
        or structured_text[action_character_span[0] - 1] != '"'
        or structured_text[action_character_span[1]] != '"'
    ):
        raise ValueError("activation metadata has invalid character alignment")
    try:
        decoded_action_fragment = json.loads(
            '"'
            + structured_text[
                action_character_span[0] : action_character_span[1]
            ]
            + '"'
        )
    except json.JSONDecodeError as exc:
        raise ValueError("activation action-value span is invalid JSON") from exc
    if decoded_action_fragment != expected_action:
        raise ValueError("activation action-value span does not match the action")
    action_completion_span = metadata.get(
        "action_value_overlapping_completion_token_span"
    )
    action_value_token_ids = metadata.get(
        "action_value_overlapping_token_ids"
    )
    if (
        type(action_completion_span) is not list
        or len(action_completion_span) != 2
        or any(type(value) is not int for value in action_completion_span)
        or action_completion_span[0] != target_completion_index
        or action_completion_span[1] <= action_completion_span[0]
        or action_completion_span[0] < structured_start
        or action_completion_span[1] > structured_start + structured_count
    ):
        raise ValueError("activation metadata has invalid action token span")
    relative_action_span = (
        action_completion_span[0] - structured_start,
        action_completion_span[1] - structured_start,
    )
    if (
        relative_action_span[0] != target_structured_index
        or type(action_value_token_ids) is not list
        or action_value_token_ids
        != structured_token_ids[relative_action_span[0] : relative_action_span[1]]
    ):
        raise ValueError("activation action tokens do not match structured output")
    for field in (
        "structured_output_token_ids_sha256",
        "structured_output_text_sha256",
    ):
        value = metadata.get(field)
        if type(value) is not str or _SHA256.fullmatch(value) is None:
            raise ValueError(f"activation metadata has an invalid {field}")
    expected_token_hash = hashlib.sha256(
        json.dumps(structured_token_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if metadata["structured_output_token_ids_sha256"] != expected_token_hash:
        raise ValueError("activation structured-output token hash does not match")
    expected_text_hash = hashlib.sha256(structured_text.encode("utf-8")).hexdigest()
    if metadata["structured_output_text_sha256"] != expected_text_hash:
        raise ValueError("activation structured-output text hash does not match")
    if expected_completion_token_ids is not None:
        if type(expected_completion_token_ids) is not list or any(
            type(token_id) is not int or token_id < 0
            for token_id in expected_completion_token_ids
        ):
            raise ValueError("expected completion token IDs are invalid")
        structured_end = structured_start + structured_count
        if (
            structured_end > len(expected_completion_token_ids)
            or expected_completion_token_ids[structured_start:structured_end]
            != structured_token_ids
            or target_completion_index >= len(expected_completion_token_ids)
            or expected_completion_token_ids[target_completion_index]
            != target_token_id
        ):
            raise ValueError(
                "activation token alignment does not match the completion"
            )
    if metadata.get("token_alignment") != ACTIVATION_TOKEN_ALIGNMENT:
        raise ValueError("activation metadata has an unexpected token alignment")
    agent_index, round_number = activation_request_coordinates(reference.request_id)
    if metadata.get("agent_index") != agent_index:
        raise ValueError("activation metadata has the wrong agent index")
    if metadata.get("round_number") != round_number:
        raise ValueError("activation metadata has the wrong round number")
    return metadata
