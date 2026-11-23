"""Atomic sidecar storage and validation for per-request model activations.

Activation tensors are intentionally kept out of the main experiment JSON: that
file is rewritten after every completed call, while activation tensors are both
large and immutable. A legacy bundle contains one BF16 safetensors file per
model call; the dual profile contains named prompt-end and pre-action files.
Both use an atomically checkpointed JSON manifest, while the corresponding
experiment call stores a small ``activation_capture`` reference.

This module does not collect activations from a model.  It defines the storage
contract used by a collector and validates the resulting bundle fail-closed.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import os
import re
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from .storage import temporary_sibling
from .vllm_activation import (
    ACTIVATION_CAPTURE_FORMAT,
    ACTIVATION_DECISION_POINT,
    ACTIVATION_TOKEN_ALIGNMENT,
    DEFAULT_CAPTURE_PROFILE,
    LEGACY_ACTIVATION_CAPTURE_FORMAT,
    LEGACY_CAPTURE_PROFILE,
    PROMPT_END_DECISION_POINT,
    PROMPT_END_TOKEN_ALIGNMENT,
    activation_capture_reference,
    build_activation_request_id,
    request_seed_for_round,
    worker_protocol_for_profile,
)
from .vllm_retry import REQUEST_RETRY_PROFILE_NONE


LEGACY_ACTIVATION_MANIFEST_SCHEMA = "consensus_dynamics_activation_manifest_v1"
ACTIVATION_MANIFEST_SCHEMA = "consensus_dynamics_activation_manifest_v2"
RETRY_ACTIVATION_MANIFEST_SCHEMA = "consensus_dynamics_activation_manifest_v3"
LEGACY_ACTIVATION_REFERENCE_SCHEMA = "consensus_dynamics_activation_reference_v1"
ACTIVATION_REFERENCE_SCHEMA = "consensus_dynamics_activation_reference_v2"
DEFAULT_TENSOR_KEY = "residual_stream"
BF16_DTYPE = "BF16"
LAYER_SEMANTICS = (
    "post_transformer_block_residual_pre_next_layer_and_pre_final_norm"
)
TOKEN_POSITION_SEMANTICS = (
    "last_prefix_token_hidden_state_used_to_predict_first_generated_token_"
    "whose_decoded_span_contains_first_action_value_character"
)
PROMPT_END_POSITION_SEMANTICS = (
    "final_serialized_input_token_hidden_state_used_to_predict_completion_token_0"
)
MANIFEST_STATUSES = frozenset({"in_progress", "complete", "failed"})

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_CAPTURE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")


class ActivationArtifactError(RuntimeError):
    """Base error for activation artifact storage."""


class ActivationValidationError(ActivationArtifactError):
    """An activation bundle does not satisfy its recorded contract."""


def activation_directory(run_path: Path) -> Path:
    """Return the conventional activation directory for one JSON run."""

    return run_path.with_suffix(".activations")


def activation_manifest_path(run_path: Path) -> Path:
    return activation_directory(run_path) / "manifest.json"


def activation_tensor_path(
    run_path: Path,
    *,
    round_index: int,
    agent_index: int,
    capture_id: str,
) -> Path:
    _validate_call_key(round_index, agent_index)
    _require_capture_id(capture_id)
    return activation_directory(run_path) / (
        f"r{round_index:02d}-a{agent_index:02d}-{capture_id}.safetensors"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_copy(value: Any, *, label: str) -> Any:
    try:
        encoded = json.dumps(value, allow_nan=False, separators=(",", ":"))
        return json.loads(encoded)
    except (TypeError, ValueError) as exc:
        raise ActivationArtifactError(f"{label} is not JSON-safe: {exc}") from exc


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_without_replacement(temporary: Path, destination: Path) -> None:
    """Atomically publish a same-directory file without clobbering evidence."""

    try:
        os.link(temporary, destination)
    except FileExistsError as exc:
        raise ActivationArtifactError(
            f"refusing to overwrite artifact: {destination}"
        ) from exc
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    _fsync_directory(destination.parent)


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write JSON using a flushed temporary file and same-directory rename."""

    copied = _json_copy(dict(value), label="JSON artifact")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(copied, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def atomic_create_json(path: Path, value: Mapping[str, Any]) -> None:
    """Create JSON atomically, failing if ``path`` already exists."""

    copied = _json_copy(dict(value), label="JSON artifact")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_sibling(path)
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(copied, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _publish_without_replacement(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def write_bf16_safetensor(
    path: Path,
    tensor: Any,
    *,
    tensor_key: str = DEFAULT_TENSOR_KEY,
    metadata: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Atomically persist one two-dimensional BF16 activation tensor.

    The function imports PyTorch and safetensors lazily so ordinary experiment
    runs do not acquire either import cost.  Existing destination files are
    never overwritten.
    """

    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as exc:  # pragma: no cover - exercised by deployment env
        raise ActivationArtifactError(
            "BF16 activation storage requires torch and safetensors"
        ) from exc
    if not isinstance(tensor_key, str) or not tensor_key:
        raise ActivationArtifactError("tensor_key must be a non-empty string")
    if not isinstance(tensor, torch.Tensor):
        raise ActivationArtifactError("activation must be a torch.Tensor")
    if tensor.dtype != torch.bfloat16:
        raise ActivationArtifactError(
            f"activation dtype is {tensor.dtype}, expected torch.bfloat16"
        )
    if tensor.ndim != 2 or any(dimension <= 0 for dimension in tensor.shape):
        raise ActivationArtifactError(
            "activation must have shape [num_layers, hidden_size]"
        )
    caller_metadata = {} if metadata is None else dict(metadata)
    reserved_metadata = {"schema", "tensor_semantics"}
    if reserved_metadata.intersection(caller_metadata):
        raise ActivationArtifactError(
            "safetensors metadata may not override reserved fields"
        )
    safe_metadata = {
        **caller_metadata,
        "schema": ACTIVATION_MANIFEST_SCHEMA,
        "tensor_semantics": LAYER_SEMANTICS,
    }
    if any(
        type(key) is not str or type(value) is not str
        for key, value in safe_metadata.items()
    ):
        raise ActivationArtifactError("safetensors metadata must map strings to strings")

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ActivationArtifactError(f"refusing to overwrite activation: {path}")
    temporary = temporary_sibling(path)
    cpu_tensor = tensor.detach().to(device="cpu").contiguous()
    if not bool(torch.isfinite(cpu_tensor).all()):
        raise ActivationArtifactError("activation contains non-finite values")
    try:
        save_file({tensor_key: cpu_tensor}, str(temporary), metadata=safe_metadata)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        _publish_without_replacement(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass

    return {
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "tensor_key": tensor_key,
        "dtype": BF16_DTYPE,
        "shape": list(cpu_tensor.shape),
    }


def build_capture_id(
    *,
    run_namespace: str,
    round_index: int,
    agent_index: int,
    request_seed: int,
) -> str:
    """Build a deterministic, collision-resistant ID before model inference."""

    if not run_namespace:
        raise ValueError("run_namespace must be non-empty")
    _validate_call_key(round_index, agent_index)
    if type(request_seed) is not int or request_seed < 0:
        raise ValueError("request_seed must be a non-negative integer")
    material = json.dumps(
        [run_namespace, round_index, agent_index, request_seed],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def make_activation_reference(
    *,
    run_path: Path,
    manifest_path: Path,
    tensor_path: Path,
    capture_id: str,
    tensor_descriptor: Mapping[str, Any],
    capture_profile: str = LEGACY_CAPTURE_PROFILE,
    prompt_end_tensor_path: Path | None = None,
    prompt_end_tensor_descriptor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the compact reference stored on an experiment call."""

    _require_capture_id(capture_id)
    descriptor = _validate_tensor_descriptor(
        dict(tensor_descriptor), label="tensor descriptor"
    )
    if capture_profile == LEGACY_CAPTURE_PROFILE:
        if prompt_end_tensor_path is not None or prompt_end_tensor_descriptor is not None:
            raise ActivationArtifactError(
                "legacy activation reference cannot include prompt-end data"
            )
        return {
            "schema": LEGACY_ACTIVATION_REFERENCE_SCHEMA,
            "capture_id": capture_id,
            "manifest_path": _relative_posix(manifest_path, run_path.parent),
            "file": {
                "path": _relative_posix(tensor_path, run_path.parent),
                **descriptor,
            },
        }
    if capture_profile != DEFAULT_CAPTURE_PROFILE:
        raise ActivationArtifactError("unsupported activation capture profile")
    if prompt_end_tensor_path is None or prompt_end_tensor_descriptor is None:
        raise ActivationArtifactError(
            "dual activation reference requires prompt-end data"
        )
    prompt_descriptor = _validate_tensor_descriptor(
        dict(prompt_end_tensor_descriptor), label="prompt-end tensor descriptor"
    )
    return {
        "schema": ACTIVATION_REFERENCE_SCHEMA,
        "capture_id": capture_id,
        "manifest_path": _relative_posix(manifest_path, run_path.parent),
        "files": {
            "pre_action": {
                "path": _relative_posix(tensor_path, run_path.parent),
                **descriptor,
            },
            "prompt_end": {
                "path": _relative_posix(
                    prompt_end_tensor_path,
                    run_path.parent,
                ),
                **prompt_descriptor,
            },
        },
    }


def build_capture_profile(
    *,
    num_layers: int,
    hidden_size: int,
    layer_names: list[str],
    profile_id: str = DEFAULT_CAPTURE_PROFILE,
    tensor_key: str = DEFAULT_TENSOR_KEY,
) -> dict[str, Any]:
    """Construct the frozen tensor-semantics portion of a manifest."""

    profile = {
        "profile_id": profile_id,
        "tensor_key": tensor_key,
        "dtype": BF16_DTYPE,
        "shape": [num_layers, hidden_size],
        "layer_semantics": LAYER_SEMANTICS,
        "token_position_semantics": TOKEN_POSITION_SEMANTICS,
        "includes_embedding": False,
        "includes_final_norm": False,
        "layer_ordinals": list(range(1, num_layers + 1)),
        "row_indexing": (
            "tensor row 0 is transformer block 1; module paths use Python's "
            "zero-based layer indices"
        ),
        "layer_names": list(layer_names),
    }
    if profile_id == DEFAULT_CAPTURE_PROFILE:
        profile["capture_points"] = {
            "pre_action": {
                "token_position_semantics": TOKEN_POSITION_SEMANTICS,
            },
            "prompt_end": {
                "token_position_semantics": PROMPT_END_POSITION_SEMANTICS,
                "predicts_completion_token_index": 0,
            },
        }
    elif profile_id != LEGACY_CAPTURE_PROFILE:
        raise ActivationArtifactError("unsupported activation capture profile")
    _validate_capture_profile(profile)
    return profile


def new_activation_manifest(
    *,
    run_path: Path,
    manifest_path: Path,
    run: Mapping[str, Any],
    capture_profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Create an in-progress manifest bound to an experiment run identity."""

    profile = _json_copy(dict(capture_profile), label="capture profile")
    _validate_capture_profile(profile)
    identity = _run_identity(run, run_path=run_path, manifest_path=manifest_path)
    execution = run.get("config", {}).get("execution_metadata", {})
    retry_metadata = (
        execution.get("request_retry") if type(execution) is dict else None
    )
    retry_enabled = (
        type(retry_metadata) is dict
        and retry_metadata.get("profile") != REQUEST_RETRY_PROFILE_NONE
    )
    manifest = {
        "schema": (
            RETRY_ACTIVATION_MANIFEST_SCHEMA
            if retry_enabled
            else (
                LEGACY_ACTIVATION_MANIFEST_SCHEMA
                if profile["profile_id"] == LEGACY_CAPTURE_PROFILE
                else ACTIVATION_MANIFEST_SCHEMA
            )
        ),
        "status": "in_progress",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "capture_profile": profile,
        "run": identity,
        "records": [],
        "unlinked_captures": [],
    }
    if retry_enabled:
        manifest["rejected_request_attempts"] = []
    return manifest


class ActivationManifestWriter:
    """Thread-safe atomic checkpointer for a single run's activation index."""

    def __init__(self, path: Path, manifest: Mapping[str, Any]) -> None:
        self.path = path
        self._manifest = _json_copy(dict(manifest), label="activation manifest")
        self._lock = threading.Lock()
        atomic_create_json(self.path, self._manifest)

    @classmethod
    def create(
        cls,
        *,
        run_path: Path,
        run: Mapping[str, Any],
        capture_profile: Mapping[str, Any],
        manifest_path: Path | None = None,
    ) -> "ActivationManifestWriter":
        selected_path = manifest_path or activation_manifest_path(run_path)
        return cls(
            selected_path,
            new_activation_manifest(
                run_path=run_path,
                manifest_path=selected_path,
                run=run,
                capture_profile=capture_profile,
            ),
        )

    def add_record(self, record: Mapping[str, Any]) -> None:
        copied = _json_copy(dict(record), label="activation record")
        _validate_record(copied, label="activation record")
        with self._lock:
            if self._manifest["status"] != "in_progress":
                raise ActivationArtifactError("cannot add to a finalized manifest")
            records = self._manifest["records"]
            if any(
                item["capture_id"] == copied["capture_id"]
                or (item["round"], item["agent"])
                == (copied["round"], copied["agent"])
                for item in records
            ):
                raise ActivationArtifactError("duplicate activation record")
            records.append(copied)
            records.sort(key=lambda item: (item["round"], item["agent"]))
            atomic_write_json(self.path, self._manifest)

    def add_unlinked_capture(self, record: Mapping[str, Any]) -> None:
        copied = _json_copy(dict(record), label="unlinked activation record")
        with self._lock:
            if self._manifest["status"] != "in_progress":
                raise ActivationArtifactError("cannot add to a finalized manifest")
            self._manifest["unlinked_captures"].append(copied)
            atomic_write_json(self.path, self._manifest)

    def add_rejected_request_attempt(self, record: Mapping[str, Any]) -> None:
        copied = _json_copy(dict(record), label="rejected request attempt")
        with self._lock:
            if self._manifest["status"] != "in_progress":
                raise ActivationArtifactError("cannot add to a finalized manifest")
            rejected = self._manifest.get("rejected_request_attempts")
            if type(rejected) is not list:
                raise ActivationArtifactError(
                    "manifest does not support rejected request attempts"
                )
            key = (copied.get("round"), copied.get("agent"), copied.get("attempt"))
            if any(
                (item.get("round"), item.get("agent"), item.get("attempt")) == key
                for item in rejected
            ):
                raise ActivationArtifactError("duplicate rejected request attempt")
            rejected.append(copied)
            rejected.sort(
                key=lambda item: (
                    item.get("round", -1),
                    item.get("agent", -1),
                    item.get("attempt", -1),
                )
            )
            atomic_write_json(self.path, self._manifest)

    def finalize(self, *, run_path: Path, status: str) -> dict[str, Any]:
        if status not in {"complete", "failed"}:
            raise ValueError("final status must be 'complete' or 'failed'")
        with self._lock:
            if self._manifest["status"] != "in_progress":
                raise ActivationArtifactError("manifest was already finalized")
            finished_at = dt.datetime.now(dt.timezone.utc).isoformat()
            run_sha256 = sha256_file(run_path)
            if status == "failed":
                self._manifest["status"] = "failed"
                self._manifest["finished_at"] = finished_at
                self._manifest["run"]["sha256"] = run_sha256
                atomic_write_json(self.path, self._manifest)
                return copy.deepcopy(self._manifest)

            candidate = copy.deepcopy(self._manifest)
            candidate["status"] = "complete"
            candidate["finished_at"] = finished_at
            candidate["run"]["sha256"] = run_sha256
            candidate_path = temporary_sibling(
                self.path,
                suffix=".validating.json",
            )
            try:
                atomic_write_json(candidate_path, candidate)
                validate_activation_bundle(
                    run_path,
                    manifest_path=candidate_path,
                    referenced_manifest_path=self.path,
                )
                os.replace(candidate_path, self.path)
                _fsync_directory(self.path.parent)
                self._manifest = candidate
            except Exception as exc:
                self._manifest["status"] = "failed"
                self._manifest["finished_at"] = finished_at
                self._manifest["run"]["sha256"] = run_sha256
                self._manifest["validation_error"] = str(exc)
                atomic_write_json(self.path, self._manifest)
                raise
            finally:
                try:
                    candidate_path.unlink()
                except FileNotFoundError:
                    pass
            return copy.deepcopy(self._manifest)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._manifest)


def validate_activation_bundle(
    run_path: Path,
    *,
    manifest_path: Path | None = None,
    referenced_manifest_path: Path | None = None,
    require_finite: bool = True,
) -> dict[str, Any]:
    """Validate a completed run and every activation tensor linked to it."""

    selected_manifest = manifest_path or activation_manifest_path(run_path)
    bound_manifest = referenced_manifest_path or selected_manifest
    _check(not selected_manifest.is_symlink(), "activation manifest is a symlink")
    _check(not bound_manifest.is_symlink(), "referenced activation manifest is a symlink")
    run = _load_json_object(run_path, "run artifact")
    manifest = _load_json_object(selected_manifest, "activation manifest")

    # Activation completeness must never make an otherwise invalid game count
    # as a completed observation.  Import lazily to avoid a module-level cycle
    # through ``validation -> experiment``.
    from .validation import ValidationError, validate_artifact

    try:
        validate_artifact(run, label=str(run_path))
    except ValidationError as exc:
        raise ActivationValidationError(f"run artifact is invalid: {exc}") from exc

    _check(manifest.get("status") == "complete", "manifest is not complete")
    _check("pending_round" not in run, "run contains an incomplete pending round")
    _check("failure" not in run, "run contains a recorded failure")
    _check(type(run.get("summary")) is dict, "run summary is missing")
    _check(type(run.get("finished_at")) is str, "run finish time is missing")
    _validate_capture_profile(manifest.get("capture_profile"))
    profile = manifest["capture_profile"]
    execution = run.get("config", {}).get("execution_metadata")
    _check(type(execution) is dict, "run execution metadata is missing")
    retry_metadata = execution.get("request_retry")
    retry_enabled = (
        type(retry_metadata) is dict
        and retry_metadata.get("profile") != REQUEST_RETRY_PROFILE_NONE
    )
    expected_manifest_schema = (
        RETRY_ACTIVATION_MANIFEST_SCHEMA
        if retry_enabled
        else (
            LEGACY_ACTIVATION_MANIFEST_SCHEMA
            if profile["profile_id"] == LEGACY_CAPTURE_PROFILE
            else ACTIVATION_MANIFEST_SCHEMA
        )
    )
    _check(
        manifest.get("schema") == expected_manifest_schema,
        "unexpected activation manifest schema",
    )
    capture_contract = execution.get("activation_capture")
    _check(
        type(capture_contract) is dict,
        "run activation capture contract is missing",
    )
    _check(
        capture_contract.get("required") is True,
        "run did not require activation capture",
    )
    _check(
        capture_contract.get("worker_protocol")
        == worker_protocol_for_profile(profile["profile_id"]),
        "run activation worker protocol mismatch",
    )
    _check(
        capture_contract.get("decision_point") == ACTIVATION_DECISION_POINT,
        "run activation decision point mismatch",
    )
    _check(
        capture_contract.get("token_alignment") == ACTIVATION_TOKEN_ALIGNMENT,
        "run activation token alignment mismatch",
    )
    if profile["profile_id"] == DEFAULT_CAPTURE_PROFILE:
        _check(
            capture_contract.get("format") == ACTIVATION_CAPTURE_FORMAT,
            "run activation capture format mismatch",
        )
        _check(
            capture_contract.get("prompt_end_decision_point")
            == PROMPT_END_DECISION_POINT,
            "run activation prompt-end decision point mismatch",
        )
        _check(
            capture_contract.get("prompt_end_token_alignment")
            == PROMPT_END_TOKEN_ALIGNMENT,
            "run activation prompt-end token alignment mismatch",
        )
    _check(
        profile["profile_id"] == capture_contract.get("profile"),
        "capture profile id does not match run contract",
    )
    _check(
        profile["dtype"] == capture_contract.get("tensor_dtype"),
        "capture dtype does not match run contract",
    )
    _check(
        profile["shape"] == capture_contract.get("tensor_shape"),
        "capture shape does not match run contract",
    )
    _validate_run_binding(
        manifest.get("run"),
        run=run,
        run_path=run_path,
        manifest_path=bound_manifest,
    )
    _check(
        manifest["run"].get("sha256") == sha256_file(run_path),
        "run artifact SHA-256 mismatch",
    )
    unlinked = manifest.get("unlinked_captures")
    _check(type(unlinked) is list, "unlinked capture list is invalid")
    _check(not unlinked, "complete manifest contains unlinked captures")
    rejected_manifest_attempts = manifest.get("rejected_request_attempts")
    if retry_enabled:
        _check(
            type(rejected_manifest_attempts) is list,
            "rejected request-attempt list is invalid",
        )
    else:
        _check(
            rejected_manifest_attempts is None,
            "historical manifest contains rejected request attempts",
        )

    expected_calls: dict[tuple[int, int], dict[str, Any]] = {}
    for round_result in run.get("rounds", []):
        if type(round_result) is not dict:
            continue
        round_index = round_result.get("round")
        for call in round_result.get("calls", []):
            if type(call) is not dict:
                continue
            decision_type = call.get("decision_type", "llm")
            reference = call.get("activation_capture")
            if decision_type != "llm":
                _check(
                    reference is None,
                    f"round {round_index}, agent {call.get('agent')}: "
                    "policy action has an activation capture",
                )
                continue
            _check(
                type(round_index) is int and round_index > 0,
                "LLM call has an invalid round",
            )
            agent_index = call.get("agent")
            _check(
                type(agent_index) is int and agent_index >= 0,
                f"round {round_index}: LLM call has an invalid agent",
            )
            key = (round_index, agent_index)
            _check(key not in expected_calls, f"duplicate LLM call at {key}")
            _check(
                type(reference) is dict,
                f"round {round_index}, agent {agent_index}: activation reference missing",
            )
            expected_calls[key] = call

    if retry_enabled:
        expected_rejected: dict[tuple[int, int, int], dict[str, Any]] = {}
        for (round_index, agent_index), call in expected_calls.items():
            attempts = call.get("request_attempts")
            _check(
                type(attempts) is list and bool(attempts),
                f"round {round_index}, agent {agent_index}: retry ledger missing",
            )
            for attempt in attempts:
                if type(attempt) is not dict or attempt.get("status") != "rejected":
                    continue
                attempt_number = attempt.get("attempt")
                key = (round_index, agent_index, attempt_number)
                _check(
                    type(attempt_number) is int and key not in expected_rejected,
                    f"round {round_index}, agent {agent_index}: invalid rejected attempt",
                )
                expected_rejected[key] = attempt
        rejected_by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
        for record in rejected_manifest_attempts:
            _check(type(record) is dict, "rejected request attempt is invalid")
            key = (record.get("round"), record.get("agent"), record.get("attempt"))
            _check(key not in rejected_by_key, "duplicate rejected request attempt")
            rejected_by_key[key] = record
        _check(
            set(rejected_by_key) == set(expected_rejected),
            "rejected request-attempt coverage does not match run",
        )
        for key, attempt in expected_rejected.items():
            record = rejected_by_key[key]
            for field in (
                "request_id",
                "request_seed",
                "error_classification",
            ):
                _check(
                    record.get(field) == attempt.get(field),
                    f"rejected request attempt {key}: {field} mismatch",
                )
            capture = record.get("capture")
            if capture is None:
                continue
            expected_reference = activation_capture_reference(
                selected_manifest.parent,
                f"chatcmpl-{attempt['request_id']}",
                capture_profile=profile["profile_id"],
            )
            files = capture.get("files") if type(capture) is dict else None
            _check(
                type(capture) is dict
                and capture.get("request_id") == expected_reference.request_id
                and type(files) is dict
                and bool(files),
                f"rejected request attempt {key}: capture record is invalid",
            )
            expected_files = {
                "pre_action_tensor": expected_reference.tensor_path,
                "metadata": expected_reference.metadata_path,
            }
            if expected_reference.prompt_end_tensor_path is not None:
                expected_files["prompt_end_tensor"] = (
                    expected_reference.prompt_end_tensor_path
                )
            _check(
                set(files).issubset(expected_files),
                f"rejected request attempt {key}: capture file kind is invalid",
            )
            for file_kind, descriptor in files.items():
                expected_path = expected_files[file_kind]
                _check(
                    type(descriptor) is dict
                    and descriptor.get("path") == expected_path.name
                    and expected_path.is_file()
                    and descriptor.get("size_bytes") == expected_path.stat().st_size
                    and descriptor.get("sha256") == sha256_file(expected_path),
                    f"rejected request attempt {key}: capture file mismatch",
                )

    summary_calls = run["summary"].get("total_calls")
    _check(
        type(summary_calls) is int and summary_calls == len(expected_calls),
        "run total_calls does not match LLM call coverage",
    )
    records = manifest.get("records")
    _check(type(records) is list, "manifest records are invalid")
    _check(
        len(records) == len(expected_calls),
        "manifest record count does not match LLM calls",
    )
    record_by_call: dict[tuple[int, int], dict[str, Any]] = {}
    capture_ids: set[str] = set()
    for index, record in enumerate(records):
        _validate_record(record, label=f"record {index}")
        key = (record["round"], record["agent"])
        _check(key not in record_by_call, f"duplicate manifest call {key}")
        _check(
            record["capture_id"] not in capture_ids,
            f"duplicate capture id {record['capture_id']}",
        )
        record_by_call[key] = record
        capture_ids.add(record["capture_id"])

    _check(
        set(record_by_call) == set(expected_calls),
        "manifest call coverage does not match run",
    )
    validated_bytes = 0
    for key, call in expected_calls.items():
        record = record_by_call[key]
        prefix = f"round {key[0]}, agent {key[1]}"
        reference = call["activation_capture"]
        _validate_reference(reference, label=prefix)
        _check(record["action"] == call.get("action"), f"{prefix}: action mismatch")
        _check(
            record["response_id"] == call.get("response_id"),
            f"{prefix}: response id mismatch",
        )
        accepted_attempt = (
            call.get("request_attempts", [])[-1] if retry_enabled else None
        )
        accepted_attempt_number = (
            accepted_attempt.get("attempt") if type(accepted_attempt) is dict else 1
        )
        expected_response_id = "chatcmpl-" + build_activation_request_id(
            namespace=run_path.stem,
            sampling_seed=run["seed"],
            agent_index=key[1],
            round_number=key[0],
            request_attempt=accepted_attempt_number,
            capture_profile=profile["profile_id"],
        )
        _check(
            record["response_id"] == expected_response_id,
            f"{prefix}: response id is not deterministic for this run",
        )
        _check(
            record["capture_id"] == expected_response_id,
            f"{prefix}: capture id is not deterministic for this run",
        )
        expected_request_seed = (
            accepted_attempt.get("request_seed")
            if type(accepted_attempt) is dict
            else request_seed_for_round(
                sampling_seed=run["seed"],
                agent_index=key[1],
                round_number=key[0],
            )
        )
        _check(record["request_seed"] == expected_request_seed, f"{prefix}: request seed mismatch")
        usage = call.get("usage")
        output_tokens = usage.get("output_tokens") if type(usage) is dict else None
        _check(
            type(output_tokens) is int
            and record["target"]["completion_token_index"] < output_tokens
            and record["target"][
                "action_value_overlapping_completion_token_span"
            ][1]
            <= output_tokens,
            f"{prefix}: action token index is outside the completion",
        )
        _check(
            record["capture_id"] == reference["capture_id"],
            f"{prefix}: capture id mismatch",
        )
        worker_metadata = record["worker_metadata"]
        expected_worker_provenance = {
            "model_key": execution.get("model_key"),
            "served_model": run.get("config", {}).get("model"),
            "checkpoint": execution.get("model_path"),
            "model_architecture": capture_contract.get("model_architecture"),
            "vllm_version": execution.get("vllm_version"),
            "tensor_parallel_size": execution.get("vllm_tensor_parallel_size"),
            "decision_point": capture_contract.get("decision_point"),
            "token_alignment": capture_contract.get("token_alignment"),
        }
        if profile["profile_id"] == DEFAULT_CAPTURE_PROFILE:
            expected_worker_provenance.update(
                {
                    "prompt_end_decision_point": capture_contract.get(
                        "prompt_end_decision_point"
                    ),
                    "prompt_end_token_alignment": capture_contract.get(
                        "prompt_end_token_alignment"
                    ),
                }
            )
        for field, expected_value in expected_worker_provenance.items():
            _check(
                worker_metadata.get(field) == expected_value,
                f"{prefix}: worker {field} does not match run provenance",
            )
        manifest_reference_path = _resolve_safe_relative(
            reference["manifest_path"], run_path.parent, label=f"{prefix} manifest"
        )
        _check(
            manifest_reference_path == bound_manifest.resolve(),
            f"{prefix}: manifest path mismatch",
        )
        record_files = _capture_files(record)
        reference_files = _capture_files(reference)
        expected_points = (
            {"pre_action", "prompt_end"}
            if profile["profile_id"] == DEFAULT_CAPTURE_PROFILE
            else {"pre_action"}
        )
        _check(
            set(record_files) == expected_points,
            f"{prefix}: manifest capture points mismatch",
        )
        _check(
            set(reference_files) == expected_points,
            f"{prefix}: reference capture points mismatch",
        )
        for capture_point in sorted(expected_points):
            record_file = record_files[capture_point]
            reference_file = reference_files[capture_point]
            tensor_path_from_record = _resolve_safe_relative(
                record_file["path"],
                selected_manifest.parent,
                label=f"{prefix} {capture_point} tensor",
                reject_symlinks=True,
            )
            tensor_path_from_reference = _resolve_safe_relative(
                reference_file["path"],
                run_path.parent,
                label=f"{prefix} {capture_point} tensor reference",
                reject_symlinks=True,
            )
            _check(
                tensor_path_from_record == tensor_path_from_reference,
                f"{prefix}: {capture_point} tensor path mismatch",
            )
            _check(
                tensor_path_from_record.is_file(),
                f"{prefix}: {capture_point} tensor file is missing",
            )
            for field in ("sha256", "size_bytes", "tensor_key", "dtype", "shape"):
                _check(
                    record_file[field] == reference_file[field],
                    f"{prefix}: {capture_point} file descriptor {field} mismatch",
                )
            _check(
                record_file["tensor_key"] == profile["tensor_key"],
                f"{prefix}: {capture_point} tensor key does not match profile",
            )
            _check(
                record_file["dtype"] == profile["dtype"],
                f"{prefix}: {capture_point} dtype does not match profile",
            )
            _check(
                record_file["shape"] == profile["shape"],
                f"{prefix}: {capture_point} shape does not match profile",
            )
            _check(
                tensor_path_from_record.stat().st_size == record_file["size_bytes"],
                f"{prefix}: {capture_point} tensor size mismatch",
            )
            _check(
                sha256_file(tensor_path_from_record) == record_file["sha256"],
                f"{prefix}: {capture_point} tensor SHA-256 mismatch",
            )
            _validate_safetensor(
                tensor_path_from_record,
                tensor_key=profile["tensor_key"],
                expected_shape=profile["shape"],
                require_finite=require_finite,
                label=f"{prefix} {capture_point}",
            )
            validated_bytes += record_file["size_bytes"]

    return {
        "calls": len(expected_calls),
        "captures": len(records),
        "bytes": validated_bytes,
        "manifest": manifest,
    }


def _run_identity(
    run: Mapping[str, Any], *, run_path: Path, manifest_path: Path
) -> dict[str, Any]:
    config = run.get("config")
    if type(config) is not dict:
        raise ActivationArtifactError("run config is missing")
    execution = config.get("execution_metadata")
    if type(execution) is not dict:
        execution = {}
    identity = {
        "path": _relative_posix(run_path, manifest_path.parent),
        "sha256": None,
        "protocol": run.get("protocol"),
        "prompt_version": config.get("prompt_version", "v1"),
        "campaign_id": execution.get("campaign_id"),
        "model": config.get("model"),
        "model_key": execution.get("model_key"),
        "model_revision": execution.get("model_revision"),
        "seed": run.get("seed"),
        "source_index": run.get("source_index"),
    }
    for field in (
        "protocol",
        "prompt_version",
        "campaign_id",
        "model",
        "model_key",
        "model_revision",
    ):
        if type(identity[field]) is not str or not identity[field]:
            raise ActivationArtifactError(f"run identity {field} is missing")
    for field in ("seed", "source_index"):
        if type(identity[field]) is not int:
            raise ActivationArtifactError(f"run identity {field} is missing")
    return identity


def _validate_run_binding(
    identity: Any,
    *,
    run: Mapping[str, Any],
    run_path: Path,
    manifest_path: Path,
) -> None:
    _check(type(identity) is dict, "manifest run identity is invalid")
    expected = _run_identity(run, run_path=run_path, manifest_path=manifest_path)
    for field, value in expected.items():
        if field == "sha256":
            continue
        _check(identity.get(field) == value, f"run identity {field} mismatch")
    resolved = _resolve_safe_relative(
        identity.get("path"),
        manifest_path.parent,
        label="run artifact",
        allow_parent=True,
    )
    _check(resolved == run_path.resolve(), "manifest points to a different run")
    _check(_is_sha256(identity.get("sha256")), "run SHA-256 is invalid")


def _validate_capture_profile(profile: Any) -> None:
    if type(profile) is not dict:
        raise ActivationValidationError("capture profile is invalid")
    _check(
        profile.get("profile_id") in {LEGACY_CAPTURE_PROFILE, DEFAULT_CAPTURE_PROFILE},
        "capture profile id is invalid",
    )
    _check(
        type(profile.get("tensor_key")) is str and bool(profile["tensor_key"]),
        "capture tensor key is invalid",
    )
    _check(profile.get("dtype") == BF16_DTYPE, "capture dtype must be BF16")
    shape = profile.get("shape")
    _check(
        type(shape) is list
        and len(shape) == 2
        and all(type(value) is int and value > 0 for value in shape),
        "capture shape must be [num_layers, hidden_size]",
    )
    _check(
        profile.get("layer_semantics") == LAYER_SEMANTICS,
        "capture layer semantics mismatch",
    )
    _check(
        profile.get("token_position_semantics") == TOKEN_POSITION_SEMANTICS,
        "capture token-position semantics mismatch",
    )
    if profile["profile_id"] == DEFAULT_CAPTURE_PROFILE:
        _check(
            profile.get("capture_points")
            == {
                "pre_action": {
                    "token_position_semantics": TOKEN_POSITION_SEMANTICS,
                },
                "prompt_end": {
                    "token_position_semantics": PROMPT_END_POSITION_SEMANTICS,
                    "predicts_completion_token_index": 0,
                },
            },
            "dual capture points are invalid",
        )
    else:
        _check(
            "capture_points" not in profile,
            "legacy capture profile has dual capture points",
        )
    _check(profile.get("includes_embedding") is False, "embeddings must be excluded")
    _check(
        profile.get("includes_final_norm") is False,
        "final normalization must be excluded",
    )
    layer_names = profile.get("layer_names")
    _check(
        type(layer_names) is list
        and len(layer_names) == shape[0]
        and len(set(layer_names)) == len(layer_names)
        and all(type(name) is str and name for name in layer_names),
        "layer names do not match capture rows",
    )
    _check(
        profile.get("layer_ordinals") == list(range(1, shape[0] + 1)),
        "layer ordinals do not match capture rows",
    )
    _check(
        profile.get("row_indexing")
        == (
            "tensor row 0 is transformer block 1; module paths use Python's "
            "zero-based layer indices"
        ),
        "capture row indexing is invalid",
    )


def _validate_record(record: Any, *, label: str) -> None:
    if type(record) is not dict:
        raise ActivationValidationError(f"{label} is not an object")
    _require_capture_id(record.get("capture_id"), error_label=label)
    _validate_call_key(record.get("round"), record.get("agent"), label=label)
    _check(record.get("action") in {"stay", "switch"}, f"{label}: invalid action")
    _check(
        type(record.get("response_id")) is str and bool(record["response_id"]),
        f"{label}: invalid response id",
    )
    request_seed = record.get("request_seed")
    _check(
        type(request_seed) is int and request_seed >= 0,
        f"{label}: invalid request seed",
    )
    target = record.get("target")
    _check(type(target) is dict, f"{label}: target metadata is invalid")
    _check(
        type(target.get("completion_token_index")) is int
        and target["completion_token_index"] >= 0,
        f"{label}: target completion-token index is invalid",
    )
    _check(
        type(target.get("token_id")) is int and target["token_id"] >= 0,
        f"{label}: target token id is invalid",
    )
    _check(
        type(target.get("decoded_fragment")) is str
        and bool(target["decoded_fragment"]),
        f"{label}: target decoded fragment is invalid",
    )
    _check(
        type(target.get("structured_token_index")) is int
        and target["structured_token_index"] >= 0,
        f"{label}: target structured-token index is invalid",
    )
    for field in (
        "token_character_span",
        "action_value_character_span",
        "action_value_overlapping_completion_token_span",
    ):
        span = target.get(field)
        _check(
            type(span) is list
            and len(span) == 2
            and all(type(value) is int for value in span)
            and span[0] >= 0
            and span[1] > span[0],
            f"{label}: target {field} is invalid",
        )
    _check(
        target["action_value_overlapping_completion_token_span"][0]
        == target["completion_token_index"],
        f"{label}: action-value token span does not start at target",
    )
    _check(
        type(target.get("action_value_overlapping_token_ids")) is list
        and bool(target["action_value_overlapping_token_ids"])
        and all(
            type(token_id) is int and token_id >= 0
            for token_id in target["action_value_overlapping_token_ids"]
        )
        and target["action_value_overlapping_token_ids"][0]
        == target["token_id"],
        f"{label}: action-value token IDs are invalid",
    )
    _check(
        target.get("action_value") == record.get("action"),
        f"{label}: target action does not match record",
    )
    files = _capture_files(record)
    is_dual = set(files) == {"pre_action", "prompt_end"}
    _check(
        set(files) in ({"pre_action"}, {"pre_action", "prompt_end"}),
        f"{label}: capture points are invalid",
    )
    for capture_point, descriptor in files.items():
        _validate_tensor_descriptor(
            descriptor,
            label=f"{label} {capture_point} file",
        )
        _check(
            type(descriptor.get("path")) is str,
            f"{label}: {capture_point} tensor path is missing",
        )
    pre_action_file = files["pre_action"]
    prompt_target = record.get("prompt_end_target")
    if is_dual:
        _check(type(prompt_target) is dict, f"{label}: prompt-end target is invalid")
        _check(
            type(prompt_target.get("prompt_token_count")) is int
            and prompt_target["prompt_token_count"] > 0
            and prompt_target.get("prompt_token_index")
            == prompt_target["prompt_token_count"] - 1,
            f"{label}: prompt-end token index is invalid",
        )
        _check(
            type(prompt_target.get("token_id")) is int
            and prompt_target["token_id"] >= 0,
            f"{label}: prompt-end token id is invalid",
        )
        _check(
            prompt_target.get("predicts_completion_token_index") == 0,
            f"{label}: prompt-end completion alignment is invalid",
        )
    else:
        _check(prompt_target is None, f"{label}: legacy record has prompt-end target")
    for field in (
        "prompt_token_ids_sha256",
        "completion_token_ids_sha256",
    ):
        _check(_is_sha256(record.get(field)), f"{label}: invalid {field}")
    worker_metadata = record.get("worker_metadata")
    _check(type(worker_metadata) is dict, f"{label}: worker metadata is invalid")
    expected_worker_values = {
        "format": (
            ACTIVATION_CAPTURE_FORMAT
            if is_dual
            else LEGACY_ACTIVATION_CAPTURE_FORMAT
        ),
        "request_id": record["response_id"],
        "agent_index": record["agent"],
        "round_number": record["round"],
        "action": record["action"],
        "target_token_id": target["token_id"],
        "target_token_text": target["decoded_fragment"],
        "target_completion_token_index": target["completion_token_index"],
        "target_structured_token_index": target["structured_token_index"],
        "target_token_character_span": target["token_character_span"],
        "action_value_character_span": target[
            "action_value_character_span"
        ],
        "action_value_overlapping_completion_token_span": target[
            "action_value_overlapping_completion_token_span"
        ],
        "action_value_overlapping_token_ids": target[
            "action_value_overlapping_token_ids"
        ],
        "token_alignment": ACTIVATION_TOKEN_ALIGNMENT,
        "tensor_key": pre_action_file["tensor_key"],
        "shape": pre_action_file["shape"],
        "dtype": "bfloat16",
        "tensor_file": PurePosixPath(pre_action_file["path"]).name,
        "tensor_bytes": pre_action_file["size_bytes"],
        "tensor_sha256": pre_action_file["sha256"],
        "worker_rank": 0,
    }
    if is_dual:
        prompt_file = files["prompt_end"]
        expected_worker_values.update(
            {
                "capture_profile": DEFAULT_CAPTURE_PROFILE,
                "prompt_end_decision_point": PROMPT_END_DECISION_POINT,
                "prompt_end_token_alignment": PROMPT_END_TOKEN_ALIGNMENT,
                "prompt_end_predicts_completion_token_index": 0,
                "prompt_end_tensor_key": prompt_file["tensor_key"],
                "prompt_end_shape": prompt_file["shape"],
                "prompt_end_dtype": "bfloat16",
                "prompt_end_tensor_file": PurePosixPath(
                    prompt_file["path"]
                ).name,
                "prompt_end_tensor_bytes": prompt_file["size_bytes"],
                "prompt_end_tensor_sha256": prompt_file["sha256"],
            }
        )
    for field, expected_value in expected_worker_values.items():
        _check(
            worker_metadata.get(field) == expected_value,
            f"{label}: worker metadata {field} mismatch",
        )
    structured_token_ids = worker_metadata.get("structured_output_token_ids")
    structured_count = worker_metadata.get("structured_output_token_count")
    structured_start = worker_metadata.get(
        "structured_output_start_completion_token_index"
    )
    structured_text = worker_metadata.get("structured_output_text")
    _check(
        type(structured_token_ids) is list
        and type(structured_count) is int
        and structured_count == len(structured_token_ids)
        and structured_count > 0
        and all(
            type(token_id) is int and token_id >= 0
            for token_id in structured_token_ids
        ),
        f"{label}: worker structured-output tokens are invalid",
    )
    _check(
        type(structured_start) is int
        and structured_start >= 0
        and target["structured_token_index"] < structured_count
        and target["completion_token_index"]
        == structured_start + target["structured_token_index"],
        f"{label}: worker structured-output start is invalid",
    )
    _check(
        structured_token_ids[target["structured_token_index"]]
        == target["token_id"],
        f"{label}: worker target token does not match structured output",
    )
    action_completion_span = target[
        "action_value_overlapping_completion_token_span"
    ]
    relative_action_span = (
        action_completion_span[0] - structured_start,
        action_completion_span[1] - structured_start,
    )
    _check(
        relative_action_span[0] == target["structured_token_index"]
        and 0 <= relative_action_span[0] < relative_action_span[1]
        <= structured_count
        and structured_token_ids[
            relative_action_span[0] : relative_action_span[1]
        ]
        == target["action_value_overlapping_token_ids"],
        f"{label}: worker action tokens do not match structured output",
    )
    _check(
        type(structured_text) is str and bool(structured_text),
        f"{label}: worker structured-output text is invalid",
    )
    try:
        structured_value = json.loads(structured_text)
    except json.JSONDecodeError as exc:
        raise ActivationValidationError(
            f"{label}: worker structured output is invalid JSON"
        ) from exc
    _check(
        structured_value == {"action": record["action"]},
        f"{label}: worker structured output does not match action",
    )
    token_character_span = target["token_character_span"]
    action_character_span = target["action_value_character_span"]
    _check(
        token_character_span[1] <= len(structured_text)
        and structured_text[
            token_character_span[0] : token_character_span[1]
        ]
        == target["decoded_fragment"]
        and token_character_span[0]
        <= action_character_span[0]
        < token_character_span[1]
        and action_character_span[1] < len(structured_text),
        f"{label}: worker character alignment is invalid",
    )
    _check(
        action_character_span[0] > 0
        and structured_text[action_character_span[0] - 1] == '"'
        and structured_text[action_character_span[1]] == '"',
        f"{label}: worker action string boundaries are invalid",
    )
    try:
        decoded_action_fragment = json.loads(
            '"'
            + structured_text[
                action_character_span[0] : action_character_span[1]
            ]
            + '"'
        )
    except json.JSONDecodeError as exc:
        raise ActivationValidationError(
            f"{label}: worker action-value span is invalid JSON"
        ) from exc
    _check(
        decoded_action_fragment == record["action"],
        f"{label}: worker action-value span does not match action",
    )
    _check(
        worker_metadata.get("structured_output_token_ids_sha256")
        == hashlib.sha256(
            json.dumps(
                structured_token_ids,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        f"{label}: worker structured-output token hash mismatch",
    )
    _check(
        worker_metadata.get("structured_output_text_sha256")
        == hashlib.sha256(structured_text.encode("utf-8")).hexdigest(),
        f"{label}: worker structured-output text hash mismatch",
    )
    _check(
        worker_metadata.get("layer_indices")
        == list(range(1, pre_action_file["shape"][0] + 1)),
        f"{label}: worker layer indices mismatch",
    )
    for field in (
        "model_key",
        "served_model",
        "checkpoint",
        "model_architecture",
        "vllm_version",
        "decision_point",
    ):
        _check(
            type(worker_metadata.get(field)) is str
            and bool(worker_metadata[field]),
            f"{label}: worker metadata {field} is invalid",
        )
    _check(
        type(worker_metadata.get("tensor_parallel_size")) is int
        and worker_metadata["tensor_parallel_size"] > 0,
        f"{label}: worker tensor parallel size is invalid",
    )


def _validate_reference(reference: Any, *, label: str) -> None:
    _check(type(reference) is dict, f"{label}: activation reference is invalid")
    files = _capture_files(reference)
    expected_schema = (
        ACTIVATION_REFERENCE_SCHEMA
        if set(files) == {"pre_action", "prompt_end"}
        else LEGACY_ACTIVATION_REFERENCE_SCHEMA
    )
    _check(
        reference.get("schema") == expected_schema,
        f"{label}: activation reference schema mismatch",
    )
    _require_capture_id(reference.get("capture_id"), error_label=label)
    _check(
        type(reference.get("manifest_path")) is str,
        f"{label}: manifest path is missing",
    )
    for capture_point, descriptor in files.items():
        _validate_tensor_descriptor(
            descriptor,
            label=f"{label} {capture_point} file",
        )
        _check(
            type(descriptor.get("path")) is str,
            f"{label}: {capture_point} tensor path is missing",
        )


def _capture_files(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return named tensor descriptors from either artifact schema version."""

    has_legacy = "file" in value
    has_dual = "files" in value
    _check(has_legacy != has_dual, "activation artifact must define one file layout")
    if has_legacy:
        return {"pre_action": value.get("file")}
    files = value.get("files")
    _check(type(files) is dict, "activation capture files are invalid")
    _check(
        set(files) == {"pre_action", "prompt_end"},
        "activation capture points are invalid",
    )
    return dict(files)


def _validate_tensor_descriptor(value: Any, *, label: str) -> dict[str, Any]:
    if type(value) is not dict:
        raise ActivationValidationError(f"{label} is invalid")
    _check(_is_sha256(value.get("sha256")), f"{label}: invalid SHA-256")
    _check(
        type(value.get("size_bytes")) is int and value["size_bytes"] > 0,
        f"{label}: invalid size",
    )
    _check(
        type(value.get("tensor_key")) is str and bool(value["tensor_key"]),
        f"{label}: invalid tensor key",
    )
    _check(value.get("dtype") == BF16_DTYPE, f"{label}: dtype is not BF16")
    shape = value.get("shape")
    _check(
        type(shape) is list
        and len(shape) == 2
        and all(type(dimension) is int and dimension > 0 for dimension in shape),
        f"{label}: invalid tensor shape",
    )
    return {
        field: copy.deepcopy(value[field])
        for field in ("sha256", "size_bytes", "tensor_key", "dtype", "shape")
    }


def _validate_safetensor(
    path: Path,
    *,
    tensor_key: str,
    expected_shape: list[int],
    require_finite: bool,
    label: str,
) -> None:
    try:
        import torch
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - exercised by deployment env
        raise ActivationValidationError(
            "activation validation requires torch and safetensors"
        ) from exc
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            _check(keys == [tensor_key], f"{label}: unexpected tensor keys {keys}")
            tensor = handle.get_tensor(tensor_key)
    except ActivationValidationError:
        raise
    except Exception as exc:
        raise ActivationValidationError(
            f"{label}: could not read safetensors file: {exc}"
        ) from exc
    _check(tensor.dtype == torch.bfloat16, f"{label}: stored tensor is not BF16")
    _check(list(tensor.shape) == expected_shape, f"{label}: stored shape mismatch")
    if require_finite:
        _check(bool(torch.isfinite(tensor).all()), f"{label}: tensor has non-finite values")


def _relative_posix(path: Path, base: Path) -> str:
    try:
        relative = os.path.relpath(path.resolve(), base.resolve())
    except OSError as exc:
        raise ActivationArtifactError(f"could not resolve artifact path: {exc}") from exc
    return Path(relative).as_posix()


def _resolve_safe_relative(
    value: Any,
    base: Path,
    *,
    label: str,
    allow_parent: bool = False,
    reject_symlinks: bool = False,
) -> Path:
    _check(type(value) is str and bool(value), f"{label}: path is invalid")
    pure = PurePosixPath(value)
    _check(not pure.is_absolute(), f"{label}: path must be relative")
    if not allow_parent:
        _check(".." not in pure.parts, f"{label}: parent traversal is forbidden")
    unresolved = base / Path(*pure.parts)
    if reject_symlinks:
        current = base
        for part in pure.parts:
            current = current / part
            _check(not current.is_symlink(), f"{label}: symlinks are forbidden")
    candidate = unresolved.resolve()
    if not allow_parent:
        _check(
            candidate.is_relative_to(base.resolve()),
            f"{label}: path escapes its artifact directory",
        )
    return candidate


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActivationValidationError(f"could not read {label} {path}: {exc}") from exc
    _check(type(value) is dict, f"{label} root is not an object")
    return value


def _is_sha256(value: Any) -> bool:
    return type(value) is str and _SHA256_RE.fullmatch(value) is not None


def _require_capture_id(value: Any, *, error_label: str = "capture") -> None:
    if type(value) is not str or _CAPTURE_ID_RE.fullmatch(value) is None:
        raise ActivationValidationError(f"{error_label}: invalid capture id")


def _validate_call_key(
    round_index: Any, agent_index: Any, *, label: str = "capture"
) -> None:
    if type(round_index) is not int or round_index <= 0:
        raise ActivationValidationError(f"{label}: round must be a positive integer")
    if type(agent_index) is not int or agent_index < 0:
        raise ActivationValidationError(
            f"{label}: agent must be a non-negative integer"
        )


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ActivationValidationError(message)
