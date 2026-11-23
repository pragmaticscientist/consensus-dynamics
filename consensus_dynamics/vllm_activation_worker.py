"""Fail-closed vLLM 0.26 worker for action-decision activations.

This module is loaded by ``vllm serve --worker-cls`` only when activation
capture is explicitly enabled.  It hooks the output of every transformer
block in eager mode, reconstructs the residual stream using vLLM's
``EagleModelMixin`` convention (``hidden_states + residual``), and retains
only the rows whose logits will sample the next token. Under the dual profile,
the first such row is retained as the final serialized prompt state before
generation. Incremental tokenizer alignment also identifies the first generated
token whose decoded span contains the first character of the schema-constrained
action value. This remains correct when constrained decoding emits ``stay`` or
``switch`` as several tokens or as a token that also contains preceding JSON
punctuation.

The imports of torch and vLLM are optional so that core tests and client-only
processes can import the pure validation helpers without the serving stack.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
import threading
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .vllm_activation import (
    ACTIVATION_DECISION_POINT,
    ACTIVATION_TOKEN_ALIGNMENT,
    CAPTURE_PROFILES,
    DEFAULT_CAPTURE_PROFILE,
    PROMPT_END_DECISION_POINT,
    PROMPT_END_TOKEN_ALIGNMENT,
    activation_capture_reference,
    activation_request_coordinates,
    capture_format_for_profile,
    request_id_prefix_for_profile,
)
from .vllm_model_registry import VLLM_MODEL_SPECS
from .vllm_model_registry import VLLMModelSpec as ActivationModelSpec


SUPPORTED_VLLM_VERSION = "0.26.0"
CAPTURE_DIRECTORY_ENV = "AMOS_VLLM_ACTIVATION_CAPTURE_DIR"
MODEL_KEY_ENV = "AMOS_VLLM_ACTIVATION_MODEL_KEY"
CAPTURE_PROFILE_ENV = "AMOS_VLLM_ACTIVATION_CAPTURE_PROFILE"


SUPPORTED_MODELS = dict(VLLM_MODEL_SPECS)


def validate_runtime_contract(
    *,
    vllm_version: str,
    model_key: str,
    architecture: str,
    num_hidden_layers: int,
    hidden_size: int,
    dtype: str,
    enforce_eager: bool,
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    data_parallel_size: int,
    decode_context_parallel_size: int,
    prefill_context_parallel_size: int,
    use_v2_model_runner: bool,
    speculative_enabled: bool,
    async_scheduling: bool | None,
    use_ubatching: bool,
) -> ActivationModelSpec:
    """Validate every implementation assumption before loading model weights."""
    if vllm_version != SUPPORTED_VLLM_VERSION:
        raise RuntimeError(
            f"activation capture requires vLLM {SUPPORTED_VLLM_VERSION}, "
            f"not {vllm_version}"
        )
    try:
        spec = SUPPORTED_MODELS[model_key]
    except KeyError as exc:
        raise RuntimeError(f"unsupported activation model key: {model_key!r}") from exc
    exact_values = {
        "architecture": (architecture, spec.architecture),
        "num_hidden_layers": (num_hidden_layers, spec.num_hidden_layers),
        "hidden_size": (hidden_size, spec.hidden_size),
        "tensor_parallel_size": (
            tensor_parallel_size,
            spec.tensor_parallel_size,
        ),
        "use_v2_model_runner": (
            use_v2_model_runner,
            spec.use_v2_model_runner,
        ),
    }
    for name, (actual, expected) in exact_values.items():
        if actual != expected:
            raise RuntimeError(
                f"activation capture {name} is {actual!r}; expected {expected!r}"
            )
    if dtype.removeprefix("torch.") != "bfloat16":
        raise RuntimeError("activation capture requires bfloat16 model execution")
    if enforce_eager is not True:
        raise RuntimeError("activation capture requires --enforce-eager")
    if pipeline_parallel_size != 1:
        raise RuntimeError("activation capture does not support pipeline parallelism")
    if data_parallel_size != 1:
        raise RuntimeError("activation capture does not support data parallelism")
    if decode_context_parallel_size != 1 or prefill_context_parallel_size != 1:
        raise RuntimeError("activation capture does not support context parallelism")
    if speculative_enabled:
        raise RuntimeError("activation capture does not support speculative decoding")
    if async_scheduling is not False:
        raise RuntimeError(
            "activation capture requires explicitly disabled async scheduling"
        )
    if use_ubatching:
        raise RuntimeError("activation capture does not support ubatching")
    return spec


def residual_stream_from_layer_output(output: Any) -> Any:
    """Reconstruct the post-block stream using vLLM's Eagle convention."""
    if type(output) is not tuple or len(output) != 2:
        raise RuntimeError("supported transformer layers must return a 2-tuple")
    hidden_states, residual = output
    return hidden_states if residual is None else hidden_states + residual


def constrained_grammar_request_ids(grammar_output: Any | None) -> frozenset[str]:
    """Identify rows on which the structured-output mask is actually active."""
    if grammar_output is None:
        return frozenset()
    request_ids = grammar_output.structured_output_request_ids
    bitmask = grammar_output.grammar_bitmask
    if type(request_ids) is not list or any(type(value) is not str for value in request_ids):
        raise RuntimeError("invalid structured-output request IDs")
    if not isinstance(bitmask, np.ndarray) or bitmask.dtype != np.int32:
        raise RuntimeError("invalid structured-output grammar bitmask")
    if bitmask.ndim != 2 or bitmask.shape[0] != len(request_ids):
        raise RuntimeError(
            "activation capture requires one grammar-mask row per request"
        )
    return frozenset(
        request_id
        for request_id, row in zip(request_ids, bitmask)
        if not np.all(row == np.int32(-1))
    )


def _decode_token_ids(tokenizer: Any, token_ids: list[int]) -> str:
    decoded = tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if type(decoded) is not str:
        raise RuntimeError("tokenizer returned non-text decoded output")
    return decoded


def validate_structured_output_tokenizer(tokenizer: Any) -> None:
    """Verify exact round trips without assuming one-token action values.

    A grammar mask can legally select a non-canonical segmentation such as
    ``st`` + ``ay`` even when ordinary tokenization encodes ``stay`` as one
    token.  The collector consequently relies only on incremental decoding.
    """

    for action in ("stay", "switch"):
        compact_json = json.dumps(
            {"action": action},
            separators=(",", ":"),
        )
        token_ids = tokenizer.encode(
            compact_json,
            add_special_tokens=False,
        )
        if type(token_ids) is not list or not token_ids or any(
            type(value) is not int or value < 0 for value in token_ids
        ):
            raise RuntimeError("tokenizer returned invalid compact-JSON tokens")
        if _decode_token_ids(tokenizer, token_ids) != compact_json:
            raise RuntimeError("tokenizer does not exactly round-trip compact JSON")


def _capture_directory_from_environment() -> Path:
    raw = os.environ.get(CAPTURE_DIRECTORY_ENV)
    if raw is None or not raw:
        raise RuntimeError(f"{CAPTURE_DIRECTORY_ENV} is required")
    path = Path(raw)
    if not path.is_absolute():
        raise RuntimeError(f"{CAPTURE_DIRECTORY_ENV} must be absolute")
    path = path.resolve()
    if path == Path("/") or not path.is_dir():
        raise RuntimeError(f"invalid activation capture directory: {path}")
    if not os.access(path, os.W_OK | os.X_OK):
        raise RuntimeError(f"activation capture directory is not writable: {path}")
    return path


def _resolve_attribute(root: Any, dotted_path: str) -> Any:
    value = root
    for component in dotted_path.split("."):
        if not hasattr(value, component):
            raise RuntimeError(
                f"model lacks activation layer path {dotted_path!r}"
            )
        value = getattr(value, component)
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _install_without_replacement(temporary: Path, destination: Path) -> None:
    """Atomically publish a file while refusing to overwrite prior evidence."""
    try:
        os.link(temporary, destination)
    except FileExistsError as exc:
        raise RuntimeError(f"activation capture already exists: {destination}") from exc
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_directory(destination.parent)


@dataclass(frozen=True)
class _PreparedCapture:
    request_ids: tuple[str, ...]
    layer_states: tuple[Any, ...]


class _CaptureController:
    def __init__(
        self,
        *,
        num_layers: int,
        hidden_size: int,
        request_id_prefix: str,
    ) -> None:
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.request_id_prefix = f"chatcmpl-{request_id_prefix}"
        self._request_ids: tuple[str, ...] = ()
        self._hidden_indices: Any | None = None
        self._layer_states: list[Any | None] = []
        self._begun = False

    def begin(self, request_ids: list[str], logits_indices: Any) -> None:
        if self._begun:
            raise RuntimeError("activation capture step began before prior freeze")
        if len(set(request_ids)) != len(request_ids):
            raise RuntimeError("activation capture received duplicate request IDs")
        if len(logits_indices) != len(request_ids):
            raise RuntimeError(
                "activation capture requires exactly one logits row per request"
            )
        selected_rows = [
            index
            for index, request_id in enumerate(request_ids)
            if request_id.startswith(self.request_id_prefix)
        ]
        self._request_ids = tuple(request_ids[index] for index in selected_rows)
        self._layer_states = [None] * self.num_layers if selected_rows else []
        self._begun = True
        if selected_rows:
            import torch

            batch_rows = torch.tensor(
                selected_rows,
                dtype=torch.long,
                device=logits_indices.device,
            )
            self._hidden_indices = logits_indices.index_select(0, batch_rows).long()
        else:
            self._hidden_indices = None

    def capture_layer(self, layer_index: int, output: Any) -> None:
        if not self._request_ids:
            return
        if self._layer_states[layer_index] is not None:
            raise RuntimeError(f"activation layer {layer_index + 1} ran twice")
        import torch

        residual_stream = residual_stream_from_layer_output(output)
        if (
            not isinstance(residual_stream, torch.Tensor)
            or residual_stream.ndim != 2
            or residual_stream.shape[1] != self.hidden_size
            or residual_stream.dtype != torch.bfloat16
        ):
            raise RuntimeError(
                f"activation layer {layer_index + 1} returned an unexpected tensor"
            )
        assert self._hidden_indices is not None
        self._layer_states[layer_index] = residual_stream.index_select(
            0,
            self._hidden_indices,
        ).detach().clone()

    def freeze(self) -> _PreparedCapture | None:
        if not self._begun:
            raise RuntimeError("activation capture step froze before prepare")
        if not self._request_ids:
            self._hidden_indices = None
            self._layer_states = []
            self._begun = False
            return None
        missing = [
            index + 1
            for index, value in enumerate(self._layer_states)
            if value is None
        ]
        if missing:
            raise RuntimeError(f"activation hooks did not run for layers: {missing}")
        prepared = _PreparedCapture(
            request_ids=self._request_ids,
            layer_states=tuple(self._layer_states),
        )
        self._request_ids = ()
        self._hidden_indices = None
        self._layer_states = []
        self._begun = False
        return prepared


class _CaptureWriter:
    def __init__(
        self,
        *,
        directory: Path,
        spec: ActivationModelSpec,
        checkpoint: str,
        vllm_version: str,
        capture_profile: str,
    ) -> None:
        self.directory = directory
        self.spec = spec
        self.checkpoint = checkpoint
        self.vllm_version = vllm_version
        self.capture_profile = capture_profile
        self._completed: set[str] = set()
        self._lock = threading.Lock()

    def persist(
        self,
        *,
        request_id: str,
        action: str,
        target_token_id: int,
        target_token_text: str,
        target_completion_token_index: int,
        structured_output_start_completion_token_index: int,
        structured_output_token_count: int,
        target_structured_token_index: int,
        target_token_character_span: tuple[int, int],
        action_value_character_span: tuple[int, int],
        action_value_overlapping_completion_token_span: tuple[int, int],
        action_value_overlapping_token_ids: list[int],
        structured_output_token_ids: list[int],
        structured_output_text: str,
        structured_output_token_ids_sha256: str,
        structured_output_text_sha256: str,
        tensor: Any,
        prompt_end_tensor: Any | None,
    ) -> None:
        import torch
        from safetensors.torch import save_file

        reference = activation_capture_reference(
            self.directory,
            request_id,
            capture_profile=self.capture_profile,
        )
        with self._lock:
            if request_id in self._completed:
                raise RuntimeError(f"duplicate action capture for {request_id}")
            paths = [reference.tensor_path, reference.metadata_path]
            if reference.prompt_end_tensor_path is not None:
                paths.append(reference.prompt_end_tensor_path)
            if any(path.exists() for path in paths):
                raise RuntimeError(f"activation capture already exists for {request_id}")
            expected_shape = (self.spec.num_hidden_layers, self.spec.hidden_size)
            tensors = {"pre-action": (tensor, reference.tensor_path)}
            if self.capture_profile == DEFAULT_CAPTURE_PROFILE:
                if reference.prompt_end_tensor_path is None:
                    raise RuntimeError("dual capture lacks a prompt-end tensor path")
                tensors["prompt-end"] = (
                    prompt_end_tensor,
                    reference.prompt_end_tensor_path,
                )
            elif prompt_end_tensor is not None:
                raise RuntimeError("legacy capture received a prompt-end tensor")
            for label, (value, _) in tensors.items():
                if (
                    not isinstance(value, torch.Tensor)
                    or value.device.type != "cpu"
                    or value.dtype != torch.bfloat16
                    or tuple(value.shape) != expected_shape
                    or not value.is_contiguous()
                    or not bool(torch.isfinite(value).all())
                ):
                    raise RuntimeError(
                        f"refusing to persist an invalid {label} activation tensor"
                    )

            descriptors: dict[str, tuple[int, str]] = {}
            for label, (value, destination) in tensors.items():
                tensor_fd, tensor_name = tempfile.mkstemp(
                    dir=self.directory,
                    prefix=f".{request_id}.",
                    suffix=".safetensors.tmp",
                )
                os.close(tensor_fd)
                tensor_temporary = Path(tensor_name)
                try:
                    save_file({"residual_stream": value}, tensor_temporary)
                    with tensor_temporary.open("rb") as output:
                        os.fsync(output.fileno())
                    descriptors[label] = (
                        tensor_temporary.stat().st_size,
                        _sha256(tensor_temporary),
                    )
                    _install_without_replacement(tensor_temporary, destination)
                finally:
                    tensor_temporary.unlink(missing_ok=True)

            tensor_bytes, tensor_sha256 = descriptors["pre-action"]

            agent_index, round_number = activation_request_coordinates(
                reference.request_id
            )
            metadata = {
                "format": capture_format_for_profile(self.capture_profile),
                "capture_profile": self.capture_profile,
                "request_id": reference.request_id,
                "agent_index": agent_index,
                "round_number": round_number,
                "model_key": self.spec.model_key,
                "served_model": self.spec.served_model,
                "checkpoint": self.checkpoint,
                "model_architecture": self.spec.architecture,
                "vllm_version": self.vllm_version,
                "tensor_parallel_size": self.spec.tensor_parallel_size,
                "worker_rank": 0,
                "decision_point": ACTIVATION_DECISION_POINT,
                "token_alignment": ACTIVATION_TOKEN_ALIGNMENT,
                "action": action,
                "target_token_id": target_token_id,
                "target_token_text": target_token_text,
                "target_completion_token_index": (
                    target_completion_token_index
                ),
                "structured_output_start_completion_token_index": (
                    structured_output_start_completion_token_index
                ),
                "structured_output_token_count": structured_output_token_count,
                "target_structured_token_index": target_structured_token_index,
                "target_token_character_span": list(
                    target_token_character_span
                ),
                "action_value_character_span": list(
                    action_value_character_span
                ),
                "action_value_overlapping_completion_token_span": list(
                    action_value_overlapping_completion_token_span
                ),
                "action_value_overlapping_token_ids": (
                    action_value_overlapping_token_ids
                ),
                "structured_output_token_ids": structured_output_token_ids,
                "structured_output_text": structured_output_text,
                "structured_output_token_ids_sha256": (
                    structured_output_token_ids_sha256
                ),
                "structured_output_text_sha256": structured_output_text_sha256,
                "tensor_key": "residual_stream",
                "layer_indices": list(
                    range(1, self.spec.num_hidden_layers + 1)
                ),
                "shape": [self.spec.num_hidden_layers, self.spec.hidden_size],
                "dtype": "bfloat16",
                "tensor_file": reference.tensor_path.name,
                "tensor_bytes": tensor_bytes,
                "tensor_sha256": tensor_sha256,
            }
            if self.capture_profile == DEFAULT_CAPTURE_PROFILE:
                assert reference.prompt_end_tensor_path is not None
                prompt_end_bytes, prompt_end_sha256 = descriptors["prompt-end"]
                metadata.update(
                    {
                        "prompt_end_decision_point": PROMPT_END_DECISION_POINT,
                        "prompt_end_token_alignment": PROMPT_END_TOKEN_ALIGNMENT,
                        "prompt_end_predicts_completion_token_index": 0,
                        "prompt_end_tensor_key": "residual_stream",
                        "prompt_end_shape": [
                            self.spec.num_hidden_layers,
                            self.spec.hidden_size,
                        ],
                        "prompt_end_dtype": "bfloat16",
                        "prompt_end_tensor_file": (
                            reference.prompt_end_tensor_path.name
                        ),
                        "prompt_end_tensor_bytes": prompt_end_bytes,
                        "prompt_end_tensor_sha256": prompt_end_sha256,
                    }
                )
            metadata_fd, metadata_name = tempfile.mkstemp(
                dir=self.directory,
                prefix=f".{request_id}.",
                suffix=".json.tmp",
            )
            metadata_temporary = Path(metadata_name)
            try:
                with os.fdopen(metadata_fd, "w", encoding="utf-8") as output:
                    json.dump(
                        metadata,
                        output,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    output.write("\n")
                    output.flush()
                    os.fsync(output.fileno())
                _install_without_replacement(
                    metadata_temporary,
                    reference.metadata_path,
                )
            finally:
                metadata_temporary.unlink(missing_ok=True)
            self._completed.add(request_id)


_JSON_WHITESPACE = frozenset(" \t\r\n")


def _skip_json_whitespace(text: str, offset: int) -> int:
    while offset < len(text) and text[offset] in _JSON_WHITESPACE:
        offset += 1
    return offset


def _json_string_end(text: str, offset: int) -> int | None:
    """Return the end-exclusive offset of one complete JSON string."""

    if offset >= len(text):
        return None
    if text[offset] != '"':
        raise RuntimeError("structured output contains invalid JSON syntax")
    offset += 1
    while offset < len(text):
        character = text[offset]
        if character == '"':
            return offset + 1
        if ord(character) < 0x20:
            raise RuntimeError("structured output contains an invalid JSON string")
        if character != "\\":
            offset += 1
            continue
        offset += 1
        if offset >= len(text):
            return None
        escape = text[offset]
        if escape == "u":
            if offset + 4 >= len(text):
                return None
            digits = text[offset + 1 : offset + 5]
            if any(character not in "0123456789abcdefABCDEF" for character in digits):
                raise RuntimeError("structured output contains an invalid JSON escape")
            offset += 5
        elif escape in {'"', "\\", "/", "b", "f", "n", "r", "t"}:
            offset += 1
        else:
            raise RuntimeError("structured output contains an invalid JSON escape")
    return None


def _action_value_start(text: str) -> int | None:
    """Return the first raw character inside the action string, if reached."""

    offset = _skip_json_whitespace(text, 0)
    if offset >= len(text):
        return None
    if text[offset] != "{":
        raise RuntimeError("structured output must be one JSON object")
    offset = _skip_json_whitespace(text, offset + 1)
    key_start = offset
    key_end = _json_string_end(text, key_start)
    if key_end is None:
        return None
    try:
        key = json.loads(text[key_start:key_end])
    except json.JSONDecodeError as exc:
        raise RuntimeError("structured output contains an invalid JSON key") from exc
    if key != "action":
        raise RuntimeError("structured output has an unexpected JSON key")
    offset = _skip_json_whitespace(text, key_end)
    if offset >= len(text):
        return None
    if text[offset] != ":":
        raise RuntimeError("structured output is missing the action colon")
    offset = _skip_json_whitespace(text, offset + 1)
    if offset >= len(text):
        return None
    if text[offset] != '"':
        raise RuntimeError("structured action value must be a JSON string")
    return offset + 1


def _complete_action_json(text: str) -> tuple[str, int, int] | None:
    """Return ``(action, raw_value_start, raw_value_end)`` once complete."""

    value_start = _action_value_start(text)
    if value_start is None:
        return None
    string_start = value_start - 1
    value_string_end = _json_string_end(text, string_start)
    if value_string_end is None:
        return None
    try:
        action = json.loads(text[string_start:value_string_end])
    except json.JSONDecodeError as exc:
        raise RuntimeError("structured output contains an invalid action string") from exc
    if action not in {"stay", "switch"}:
        raise RuntimeError("structured output contains an invalid action value")
    offset = _skip_json_whitespace(text, value_string_end)
    if offset >= len(text):
        return None
    if text[offset] != "}":
        raise RuntimeError("structured output action object is malformed")
    offset = _skip_json_whitespace(text, offset + 1)
    if offset != len(text):
        raise RuntimeError("structured output has trailing non-whitespace text")
    return action, value_start, value_string_end - 1


def _token_ids_sha256(token_ids: list[int]) -> str:
    return hashlib.sha256(
        json.dumps(token_ids, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _request_tensor(
    layer_states: tuple[Any, ...],
    request_row: int,
) -> Any:
    """Copy one request's all-layer state to CPU before the next GPU step."""

    import torch

    return torch.stack(
        [state[request_row] for state in layer_states],
        dim=0,
    ).detach().to(device="cpu", dtype=torch.bfloat16).contiguous()


@dataclass
class _TrackedRequest:
    completion_tokens_seen: int = 0
    prompt_end_tensor: Any | None = None
    structured_output_start_completion_token_index: int | None = None
    structured_token_ids: list[int] = field(default_factory=list)
    structured_text: str = ""
    target_tensor: Any | None = None
    target_token_id: int | None = None
    target_token_text: str | None = None
    target_completion_token_index: int | None = None
    target_structured_token_index: int | None = None
    target_token_character_span: tuple[int, int] | None = None
    action_value_character_offset: int | None = None


class _DecisionTracker:
    """Track token positions across model steps and resolve one target state."""

    def __init__(self, *, tokenizer: Any, writer: _CaptureWriter) -> None:
        self.tokenizer = tokenizer
        self.writer = writer
        self._requests: dict[str, _TrackedRequest] = {}
        self._completed: set[str] = set()

    def finish_requests(self, request_ids: set[str]) -> None:
        """Release state once vLLM reports a request finished.

        An unresolved request intentionally produces no sidecar; the HTTP
        client then rejects the response because required capture files are
        absent.
        """

        for request_id in request_ids:
            self._requests.pop(request_id, None)
            self._completed.discard(request_id)

    def observe(
        self,
        *,
        request_id: str,
        token_id: int,
        constrained: bool,
        snapshot_factory: Callable[[], Any],
    ) -> None:
        if request_id in self._completed:
            return
        state = self._requests.setdefault(request_id, _TrackedRequest())
        completion_token_index = state.completion_tokens_seen
        state.completion_tokens_seen += 1
        if (
            self.writer.capture_profile == DEFAULT_CAPTURE_PROFILE
            and completion_token_index == 0
        ):
            if state.prompt_end_tensor is not None:
                raise RuntimeError("prompt-end activation was captured twice")
            state.prompt_end_tensor = snapshot_factory()
        if not constrained:
            if state.structured_token_ids:
                raise RuntimeError(
                    "structured-output grammar ended before action capture"
                )
            return

        if state.structured_output_start_completion_token_index is None:
            state.structured_output_start_completion_token_index = (
                completion_token_index
            )
        state.structured_token_ids.append(token_id)
        previous_text = state.structured_text
        decoded = _decode_token_ids(
            self.tokenizer,
            state.structured_token_ids,
        )
        if not decoded.startswith(previous_text):
            raise RuntimeError(
                "structured-output tokenizer decoding is not prefix-stable"
            )
        state.structured_text = decoded

        action_offset = _action_value_start(decoded)
        if action_offset is not None and len(decoded) > action_offset:
            if state.target_tensor is None:
                span = (len(previous_text), len(decoded))
                if not span[0] <= action_offset < span[1]:
                    raise RuntimeError(
                        "activation tracker missed the first action-value token"
                    )
                state.target_tensor = snapshot_factory()
                state.target_token_id = token_id
                state.target_token_text = decoded[span[0] : span[1]]
                state.target_completion_token_index = completion_token_index
                state.target_structured_token_index = (
                    len(state.structured_token_ids) - 1
                )
                state.target_token_character_span = span
                state.action_value_character_offset = action_offset

        complete = _complete_action_json(decoded)
        if complete is None:
            return
        action, action_start, action_end = complete
        required = (
            state.structured_output_start_completion_token_index,
            state.target_tensor,
            state.target_token_id,
            state.target_token_text,
            state.target_completion_token_index,
            state.target_structured_token_index,
            state.target_token_character_span,
            state.action_value_character_offset,
        )
        if self.writer.capture_profile == DEFAULT_CAPTURE_PROFILE:
            required = (*required, state.prompt_end_tensor)
        if any(value is None for value in required):
            raise RuntimeError("complete action JSON has no aligned target token")
        assert state.structured_output_start_completion_token_index is not None
        assert state.target_token_id is not None
        assert state.target_token_text is not None
        assert state.target_completion_token_index is not None
        assert state.target_structured_token_index is not None
        assert state.target_token_character_span is not None
        assert state.action_value_character_offset is not None
        if state.action_value_character_offset != action_start:
            raise RuntimeError("action-value offset changed during decoding")

        prefix_lengths: list[int] = []
        previous_prefix = ""
        for token_count in range(1, len(state.structured_token_ids) + 1):
            prefix_text = _decode_token_ids(
                self.tokenizer,
                state.structured_token_ids[:token_count],
            )
            if not decoded.startswith(prefix_text) or not prefix_text.startswith(
                previous_prefix
            ):
                raise RuntimeError(
                    "structured-output tokenizer alignment is not prefix-stable"
                )
            prefix_lengths.append(len(prefix_text))
            previous_prefix = prefix_text
        overlapping_start = next(
            index
            for index, prefix_length in enumerate(prefix_lengths)
            if prefix_length > action_start
        )
        overlapping_end = next(
            index + 1
            for index, prefix_length in enumerate(prefix_lengths)
            if prefix_length >= action_end
        )
        if state.target_structured_token_index != overlapping_start:
            raise RuntimeError("saved target does not match final token alignment")
        prior_length = (
            0 if overlapping_start == 0 else prefix_lengths[overlapping_start - 1]
        )
        if state.target_token_character_span != (
            prior_length,
            prefix_lengths[overlapping_start],
        ):
            raise RuntimeError("saved target character span changed during decoding")
        structured_start = state.structured_output_start_completion_token_index
        action_completion_span = (
            structured_start + overlapping_start,
            structured_start + overlapping_end,
        )
        self.writer.persist(
            request_id=request_id,
            action=action,
            target_token_id=state.target_token_id,
            target_token_text=state.target_token_text,
            target_completion_token_index=(
                state.target_completion_token_index
            ),
            structured_output_start_completion_token_index=(
                state.structured_output_start_completion_token_index
            ),
            structured_output_token_count=len(state.structured_token_ids),
            target_structured_token_index=(
                state.target_structured_token_index
            ),
            target_token_character_span=(
                state.target_token_character_span
            ),
            action_value_character_span=(
                action_start,
                action_end,
            ),
            action_value_overlapping_completion_token_span=(
                action_completion_span
            ),
            action_value_overlapping_token_ids=state.structured_token_ids[
                overlapping_start:overlapping_end
            ],
            structured_output_token_ids=list(state.structured_token_ids),
            structured_output_text=decoded,
            structured_output_token_ids_sha256=_token_ids_sha256(
                state.structured_token_ids
            ),
            structured_output_text_sha256=hashlib.sha256(
                decoded.encode("utf-8")
            ).hexdigest(),
            tensor=state.target_tensor,
            prompt_end_tensor=state.prompt_end_tensor,
        )
        self._requests.pop(request_id, None)
        self._completed.add(request_id)


class _CaptureOutputProcessor:
    def __init__(
        self,
        *,
        prepared: _PreparedCapture,
        constrained_request_ids: frozenset[str],
        tracker: _DecisionTracker,
    ) -> None:
        self.prepared = prepared
        self.constrained_request_ids = constrained_request_ids
        self.tracker = tracker
        self._used = False

    def __call__(self, output: Any) -> Any:
        if self._used:
            raise RuntimeError("activation output processor was used twice")
        self._used = True
        if len(output.req_ids) != len(output.sampled_token_ids):
            raise RuntimeError("vLLM output request and token counts differ")
        if len(set(output.req_ids)) != len(output.req_ids):
            raise RuntimeError("vLLM output contains duplicate request IDs")
        output_tokens = dict(zip(output.req_ids, output.sampled_token_ids))
        for request_row, request_id in enumerate(self.prepared.request_ids):
            if request_id not in output_tokens:
                raise RuntimeError(f"vLLM output omitted capture request {request_id}")
            sampled = output_tokens[request_id]
            if type(sampled) is not list or len(sampled) > 1:
                raise RuntimeError(
                    "activation capture requires at most one sampled token per request"
                )
            if not sampled:
                continue

            def snapshot_factory(
                *,
                row: int = request_row,
                states: tuple[Any, ...] = self.prepared.layer_states,
            ) -> Any:
                return _request_tensor(states, row)

            self.tracker.observe(
                request_id=request_id,
                token_id=sampled[0],
                constrained=request_id in self.constrained_request_ids,
                snapshot_factory=snapshot_factory,
            )
        return output


try:
    from vllm.v1.outputs import AsyncModelRunnerOutput as _AsyncModelRunnerOutput
    from vllm.v1.worker.gpu_worker import Worker as _GPUWorker
except ModuleNotFoundError as _optional_import_error:
    _VLLM_IMPORT_ERROR: ModuleNotFoundError | None = _optional_import_error
    _AsyncModelRunnerOutput = object  # type: ignore[assignment,misc]
    _GPUWorker = object  # type: ignore[assignment,misc]
else:
    _VLLM_IMPORT_ERROR = None


class _ActivationAsyncOutput(_AsyncModelRunnerOutput):  # type: ignore[misc]
    def __init__(self, wrapped: Any, processor: Callable[[Any], Any]) -> None:
        self.wrapped = wrapped
        self.processor = processor

    def get_output(self) -> Any:
        return self.processor(self.wrapped.get_output())


class ActivationCaptureWorker(_GPUWorker):  # type: ignore[misc]
    """vLLM worker that writes versioned all-layer request activations."""

    def __init__(
        self,
        vllm_config: Any,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ) -> None:
        if _VLLM_IMPORT_ERROR is not None:
            raise RuntimeError(
                "ActivationCaptureWorker requires the pinned vLLM environment"
            ) from _VLLM_IMPORT_ERROR
        model_key = os.environ.get(MODEL_KEY_ENV)
        if model_key is None:
            raise RuntimeError(f"{MODEL_KEY_ENV} is required")
        capture_profile = os.environ.get(CAPTURE_PROFILE_ENV)
        if capture_profile not in CAPTURE_PROFILES:
            raise RuntimeError(
                f"{CAPTURE_PROFILE_ENV} must name a supported capture profile"
            )
        capture_directory = _capture_directory_from_environment()
        model_config = vllm_config.model_config
        hf_config = model_config.hf_config
        architectures = getattr(hf_config, "architectures", None)
        if (
            type(architectures) is not list
            or len(architectures) != 1
            or type(architectures[0]) is not str
        ):
            raise RuntimeError("model must declare exactly one architecture")
        text_config = model_config.hf_text_config
        parallel_config = vllm_config.parallel_config
        vllm_version = importlib.metadata.version("vllm")
        spec = validate_runtime_contract(
            vllm_version=vllm_version,
            model_key=model_key,
            architecture=architectures[0],
            num_hidden_layers=text_config.num_hidden_layers,
            hidden_size=text_config.hidden_size,
            dtype=str(model_config.dtype),
            enforce_eager=model_config.enforce_eager,
            tensor_parallel_size=parallel_config.tensor_parallel_size,
            pipeline_parallel_size=parallel_config.pipeline_parallel_size,
            data_parallel_size=parallel_config.data_parallel_size,
            decode_context_parallel_size=(
                parallel_config.decode_context_parallel_size
            ),
            prefill_context_parallel_size=(
                parallel_config.prefill_context_parallel_size
            ),
            use_v2_model_runner=vllm_config.use_v2_model_runner,
            speculative_enabled=vllm_config.speculative_config is not None,
            async_scheduling=vllm_config.scheduler_config.async_scheduling,
            use_ubatching=parallel_config.use_ubatching,
        )
        self._activation_spec = spec
        self._activation_directory = capture_directory
        self._activation_vllm_version = vllm_version
        self._activation_capture_profile = capture_profile
        self._activation_controller: _CaptureController | None = None
        self._activation_writer: _CaptureWriter | None = None
        self._activation_tracker: _DecisionTracker | None = None
        self._activation_hook_handles: list[Any] = []
        super().__init__(
            vllm_config=vllm_config,
            local_rank=local_rank,
            rank=rank,
            distributed_init_method=distributed_init_method,
            is_driver_worker=is_driver_worker,
        )

    def _validate_tokenizer(self) -> Any:
        from transformers import AutoTokenizer

        tokenizer_source = self.model_config.tokenizer or self.model_config.model
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source,
            local_files_only=True,
            trust_remote_code=self.model_config.trust_remote_code,
        )
        validate_structured_output_tokenizer(tokenizer)
        return tokenizer

    def _install_prepare_wrapper(self) -> None:
        assert self._activation_controller is not None
        assert self._activation_tracker is not None
        runner = self.model_runner
        if self.use_v2_model_runner:
            original = runner.prepare_inputs

            def wrapped_prepare_inputs(
                bound_runner: Any,
                scheduler_output: Any,
                batch_desc: Any,
            ) -> Any:
                self._activation_tracker.finish_requests(
                    set(scheduler_output.finished_req_ids)
                )
                input_batch = original(scheduler_output, batch_desc)
                self._activation_controller.begin(
                    list(input_batch.req_ids),
                    input_batch.logits_indices,
                )
                return input_batch

            runner.prepare_inputs = types.MethodType(  # type: ignore[method-assign]
                wrapped_prepare_inputs,
                runner,
            )
        else:
            original = runner._prepare_inputs

            def wrapped_prepare_inputs(
                bound_runner: Any,
                scheduler_output: Any,
                num_scheduled_tokens: Any,
            ) -> Any:
                self._activation_tracker.finish_requests(
                    set(scheduler_output.finished_req_ids)
                )
                prepared = original(scheduler_output, num_scheduled_tokens)
                request_ids = list(
                    bound_runner.input_batch.req_ids[
                        : bound_runner.input_batch.num_reqs
                    ]
                )
                self._activation_controller.begin(request_ids, prepared[0])
                return prepared

            runner._prepare_inputs = types.MethodType(  # type: ignore[method-assign]
                wrapped_prepare_inputs,
                runner,
            )

    def _install_layer_hooks(self) -> None:
        assert self._activation_controller is not None
        model = self.model_runner.model
        if type(model).__name__ != self._activation_spec.architecture:
            raise RuntimeError(
                f"loaded model class is {type(model).__name__!r}; expected "
                f"{self._activation_spec.architecture!r}"
            )
        layers = _resolve_attribute(model, self._activation_spec.layer_path)
        if len(layers) != self._activation_spec.num_hidden_layers:
            raise RuntimeError("loaded model has an unexpected transformer depth")
        for layer_index, layer in enumerate(layers):
            expected_layer_classes = self._activation_spec.layer_class_name
            if isinstance(expected_layer_classes, str):
                expected_layer_classes = (expected_layer_classes,)
            if type(layer).__name__ not in expected_layer_classes:
                raise RuntimeError(
                    f"layer {layer_index + 1} is {type(layer).__name__!r}; expected "
                    f"one of {expected_layer_classes!r}"
                )

            def hook(
                module: Any,
                inputs: Any,
                output: Any,
                *,
                index: int = layer_index,
            ) -> None:
                self._activation_controller.capture_layer(index, output)

            self._activation_hook_handles.append(layer.register_forward_hook(hook))

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        tokenizer = None
        if self.rank == 0:
            tokenizer = self._validate_tokenizer()
        super().load_model(load_dummy_weights=load_dummy_weights)
        if self.rank != 0:
            return
        assert tokenizer is not None
        self._activation_controller = _CaptureController(
            num_layers=self._activation_spec.num_hidden_layers,
            hidden_size=self._activation_spec.hidden_size,
            request_id_prefix=request_id_prefix_for_profile(
                self._activation_capture_profile
            ),
        )
        self._activation_writer = _CaptureWriter(
            directory=self._activation_directory,
            spec=self._activation_spec,
            checkpoint=str(self.model_config.model),
            vllm_version=self._activation_vllm_version,
            capture_profile=self._activation_capture_profile,
        )
        self._activation_tracker = _DecisionTracker(
            tokenizer=tokenizer,
            writer=self._activation_writer,
        )
        self._install_prepare_wrapper()
        self._install_layer_hooks()

    def sample_tokens(self, grammar_output: Any) -> Any:
        if self.rank != 0:
            return super().sample_tokens(grammar_output)
        assert self._activation_controller is not None
        assert self._activation_tracker is not None
        prepared = self._activation_controller.freeze()
        sampled = super().sample_tokens(grammar_output)
        if prepared is None:
            return sampled
        processor = _CaptureOutputProcessor(
            prepared=prepared,
            constrained_request_ids=constrained_grammar_request_ids(
                grammar_output
            ),
            tracker=self._activation_tracker,
        )
        if isinstance(sampled, _AsyncModelRunnerOutput):
            return _ActivationAsyncOutput(sampled, processor)
        return processor(sampled)

    def shutdown(self) -> None:
        for handle in self._activation_hook_handles:
            handle.remove()
        self._activation_hook_handles.clear()
        super().shutdown()
