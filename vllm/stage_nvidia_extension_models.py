#!/usr/bin/env python3
"""Stage and audit the three pinned NVIDIA checkpoints on a networked frontend."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from consensus_dynamics.open_weight_campaign import NVIDIA_EXTENSION_MODEL_KEYS
from consensus_dynamics.open_weight_sampling import resolve_sampling
from consensus_dynamics.vllm import REASONING_HISTORY_TEMPLATE_PATCHES
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS


DEFAULT_MODEL_ROOT = Path("/workspace") / os.environ.get("USER", "") / "models"
CAMPAIGN_ID = "nvidia-extension-checkpoints-v1"
MAX_DOWNLOAD_WORKERS = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(directory: Path) -> list[dict[str, Any]]:
    index_path = directory / "model.safetensors.index.json"
    monolith = directory / "model.safetensors"
    if index_path.is_file() and monolith.is_file():
        raise RuntimeError("snapshot has both indexed and monolithic weights")
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError("safetensors index has an empty weight map")
        names = sorted(set(weight_map.values()))
    elif monolith.is_file():
        names = [monolith.name]
    else:
        raise RuntimeError("snapshot is missing its safetensors index and weights")
    entries = []
    for name in names:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"unsafe safetensors shard path: {name!r}")
        file_path = directory / relative
        if not file_path.is_file() or file_path.stat().st_size <= 0:
            raise RuntimeError(f"safetensors shard is missing or empty: {file_path}")
        entries.append({"path": relative.as_posix(), "bytes": file_path.stat().st_size})
    actual = sorted(
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*.safetensors")
        if path.is_file()
    )
    if actual != [entry["path"] for entry in entries]:
        raise RuntimeError("safetensors files do not exactly match the weight index")
    return entries


def _template_digest(directory: Path, model_key: str) -> str:
    spec = VLLM_MODEL_SPECS[model_key]
    source = directory / str(spec.reasoning_template_source)
    if spec.reasoning_template_source_kind == "tokenizer_config":
        template = json.loads(source.read_text(encoding="utf-8")).get("chat_template")
        if not isinstance(template, str) or not template:
            raise RuntimeError(f"{source} has no chat_template string")
        return hashlib.sha256(template.encode("utf-8")).hexdigest()
    return sha256_file(source)


def completion_marker(model_key: str, directory: Path) -> dict[str, Any]:
    spec = VLLM_MODEL_SPECS[model_key]
    config_path = directory / "config.json"
    if not config_path.is_file():
        raise RuntimeError("snapshot is missing config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("architectures", [None])[0] != spec.architecture:
        raise RuntimeError("checkpoint architecture does not match the registry")
    if config.get("num_hidden_layers") != spec.num_hidden_layers:
        raise RuntimeError("checkpoint layer count does not match the registry")
    if config.get("hidden_size") != spec.hidden_size:
        raise RuntimeError("checkpoint hidden size does not match the registry")
    source_paths = {"README.md", "config.json", "generation_config.json"}
    assert spec.reasoning_template_source is not None
    source_paths.add(spec.reasoning_template_source)
    if spec.quantization_method == "modelopt":
        source_paths.add("hf_quant_config.json")
    missing = sorted(name for name in source_paths if not (directory / name).is_file())
    if missing:
        raise RuntimeError(f"snapshot is missing provenance files: {missing}")
    sampling_source = resolve_sampling(model_key, "model_recommended").recommendation_source
    if sampling_source is None or sha256_file(directory / "README.md") != sampling_source.sha256:
        raise RuntimeError("checkpoint README differs from the frozen sampling source")
    template_hash = _template_digest(directory, model_key)
    expected_template_hash = REASONING_HISTORY_TEMPLATE_PATCHES[model_key]["sha256"]
    if template_hash != expected_template_hash:
        raise RuntimeError("checkpoint chat template differs from its pinned source hash")
    quantization_metadata = None
    if spec.quantization_method == "modelopt":
        quantization_metadata = json.loads(
            (directory / "hf_quant_config.json").read_text(encoding="utf-8")
        )
        encoded = json.dumps(quantization_metadata, sort_keys=True).lower()
        if "modelopt" not in encoded or "fp8" not in encoded:
            raise RuntimeError("FP8 checkpoint lacks ModelOpt FP8 metadata")
    elif str(config.get("torch_dtype", "")).lower() not in {"bfloat16", "bf16"}:
        raise RuntimeError("checkpoint is not the registered BF16 weight format")
    inventory = _inventory(directory)
    return {
        "campaign": CAMPAIGN_ID,
        "model_key": model_key,
        "model": spec.served_model,
        "revision": spec.checkpoint_revision,
        "architecture": spec.architecture,
        "config_sha256": sha256_file(config_path),
        "source_hashes": {name: sha256_file(directory / name) for name in sorted(source_paths)},
        "reasoning_template_sha256": template_hash,
        "weight_format": spec.weight_format,
        "quantization_method": spec.quantization_method,
        "quantization_metadata": quantization_metadata,
        "quantization_metadata_sha256": (
            hashlib.sha256(
                json.dumps(quantization_metadata, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if quantization_metadata is not None else None
        ),
        "safetensors_inventory": inventory,
        "safetensors_index_sha256": (
            sha256_file(directory / "model.safetensors.index.json")
            if (directory / "model.safetensors.index.json").is_file() else None
        ),
        "safetensors_total_bytes": sum(entry["bytes"] for entry in inventory),
    }


def validate_nvidia_snapshot(directory: Path, model_key: str) -> dict[str, Any]:
    """Verify a staged marker against the pinned checkpoint and local inventory."""
    if model_key not in NVIDIA_EXTENSION_MODEL_KEYS:
        raise ValueError(f"not an NVIDIA extension model: {model_key}")
    marker_path = directory / ".download-complete"
    if not marker_path.is_file():
        raise RuntimeError(f"completion marker is missing: {marker_path}")
    recorded = json.loads(marker_path.read_text(encoding="utf-8"))
    expected = completion_marker(model_key, directory)
    for field in (
        "model_key", "model", "revision", "architecture", "config_sha256",
        "source_hashes", "reasoning_template_sha256", "weight_format",
        "quantization_method", "quantization_metadata_sha256",
        "safetensors_inventory", "safetensors_index_sha256", "safetensors_total_bytes",
    ):
        if recorded.get(field) != expected.get(field):
            raise RuntimeError(f"completion marker {field} does not match this snapshot")
    return recorded


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False,
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--models", nargs="*", choices=NVIDIA_EXTENSION_MODEL_KEYS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="default; performs no network or writes")
    mode.add_argument("--download", action="store_true", help="download the pinned snapshots")
    args = parser.parse_args(argv)
    selected = tuple(args.models or NVIDIA_EXTENSION_MODEL_KEYS)
    for key in selected:
        spec = VLLM_MODEL_SPECS[key]
        print(f"{key}|{spec.served_model}|{spec.checkpoint_revision}|{args.model_root / spec.model_dir}")
    if not args.download:
        print("dry_run=True; no downloads and no files written")
        return 0
    os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "4")
    from huggingface_hub import snapshot_download

    records: dict[str, Any] = {}
    for key in selected:
        spec = VLLM_MODEL_SPECS[key]
        if not spec.checkpoint_revision:
            raise RuntimeError(f"{key} has no immutable checkpoint revision")
        directory = args.model_root / spec.model_dir
        snapshot_download(
            repo_id=spec.served_model,
            revision=spec.checkpoint_revision,
            local_dir=str(directory),
            max_workers=MAX_DOWNLOAD_WORKERS,
        )
        record = completion_marker(key, directory)
        _atomic_json(directory / ".download-complete", record)
        validate_nvidia_snapshot(directory, key)
        records[key] = record
        print(f"staged|{key}|{directory}|shards={len(record['safetensors_inventory'])}")
    _atomic_json(args.model_root / f"{CAMPAIGN_ID}.json", {"campaign": CAMPAIGN_ID, "models": records})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
