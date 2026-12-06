#!/usr/bin/env python3
"""Stage immutable small-model pseudocode checkpoints on a networked frontend."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download


LOCK_NAME = "small-pseudocode-model-lock-20260920-r1.json"
MODELS: dict[str, dict[str, Any]] = {
    "gemma2-9b": {
        "model": "google/gemma-2-9b-it",
        "directory": "gemma-2-9b-it",
        "source_files": ("README.md", "generation_config.json", "config.json"),
    },
    "llama3.1-8b": {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "directory": "Llama-3.1-8B-Instruct",
        "source_files": ("README.md", "generation_config.json", "config.json"),
    },
    "qwen2.5-7b": {
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "directory": "Qwen2.5-7B-Instruct",
        "source_files": ("README.md", "generation_config.json", "config.json"),
    },
    "qwen3-8b": {
        "model": "Qwen/Qwen3-8B",
        "directory": "Qwen3-8B",
        "source_files": ("README.md", "generation_config.json", "config.json", "tokenizer_config.json"),
    },
    "qwen3-vl-8b": {
        "model": "Qwen/Qwen3-VL-8B-Instruct",
        "directory": "Qwen3-VL-8B-Instruct",
        "source_files": ("README.md", "generation_config.json", "config.json"),
    },
    "gemma4-e4b": {
        "model": "google/gemma-4-E4B-it",
        "directory": "gemma-4-E4B-it",
        "source_files": ("README.md", "generation_config.json", "config.json", "chat_template.jinja"),
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False,
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def weight_record(directory: Path) -> tuple[str, str, int, int]:
    index = directory / "model.safetensors.index.json"
    monolith = directory / "model.safetensors"
    if index.is_file() and monolith.is_file():
        raise RuntimeError("ambiguous indexed and monolithic safetensors layouts")
    if index.is_file():
        payload = json.loads(index.read_text(encoding="utf-8"))
        mapping = payload.get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise RuntimeError("empty safetensors weight map")
        names = sorted(set(mapping.values()))
        paths = [directory / name for name in names]
        if not all(path.is_file() and path.stat().st_size > 0 for path in paths):
            raise RuntimeError("one or more indexed weight shards are missing")
        return "safetensors_index", sha256(index), len(paths), sum(path.stat().st_size for path in paths)
    if monolith.is_file() and monolith.stat().st_size > 0:
        return "single_safetensors", sha256(monolith), 1, monolith.stat().st_size
    raise RuntimeError("no complete safetensors layout found")


def marker_for(key: str, spec: dict[str, Any], directory: Path, revision: str) -> dict[str, Any]:
    config = directory / "config.json"
    if not config.is_file():
        raise RuntimeError("config.json is missing")
    missing = [name for name in spec["source_files"] if not (directory / name).is_file()]
    if missing:
        raise RuntimeError(f"required provenance files are missing: {missing}")
    layout, manifest_hash, shards, weight_bytes = weight_record(directory)
    return {
        "campaign": "v2-small-pseudocode-20260920-r1",
        "model_key": key,
        "model": spec["model"],
        "revision": revision,
        "config_sha256": sha256(config),
        "weight_layout": layout,
        "weight_manifest_sha256": manifest_hash,
        "weight_shards": shards,
        "weight_bytes": weight_bytes,
        "source_hashes": {name: sha256(directory / name) for name in spec["source_files"]},
    }


def select(keys: list[str]) -> tuple[str, ...]:
    selected = tuple(keys) if keys else tuple(MODELS)
    unknown = sorted(set(selected) - set(MODELS))
    if unknown:
        raise ValueError(f"unknown model keys: {unknown}")
    if len(set(selected)) != len(selected):
        raise ValueError("model keys must be unique")
    return selected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="*", default=[])
    parser.add_argument("--model-root", type=Path, default=os.environ.get("AMOS_MODEL_ROOT") or None,
                        help="checkpoint directory (defaults to AMOS_MODEL_ROOT)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run and args.model_root is None:
        parser.error("set AMOS_MODEL_ROOT or pass --model-root to stage checkpoints")
    selected = select(args.models)
    api = HfApi()
    resolved: dict[str, str] = {}
    for key in selected:
        revision = api.model_info(MODELS[key]["model"]).sha
        if not isinstance(revision, str) or len(revision) != 40:
            raise RuntimeError(f"{key}: Hugging Face returned no full immutable revision")
        resolved[key] = revision
        print(f"{key}|{MODELS[key]['model']}|{revision}")
    if args.dry_run:
        return 0

    records: dict[str, Any] = {}
    for key in selected:
        spec = MODELS[key]
        destination = args.model_root / spec["directory"]
        marker = destination / ".download-complete"
        if marker.is_file():
            record = json.loads(marker.read_text(encoding="utf-8"))
            if record.get("model") != spec["model"] or record.get("revision") != resolved[key]:
                raise RuntimeError(f"{key}: existing completed snapshot does not match current pinned revision")
        else:
            destination.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id=spec["model"], revision=resolved[key], local_dir=str(destination))
        record = marker_for(key, spec, destination, resolved[key])
        atomic_json(marker, record)
        records[key] = record
        print(f"staged|{key}|{destination}|{record['weight_layout']}|{record['weight_bytes']}")
    atomic_json(args.model_root / LOCK_NAME, {"campaign": "v2-small-pseudocode-20260920-r1", "models": records})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
