#!/usr/bin/env python3
"""Validate a completed local Hugging Face safetensors snapshot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


class SnapshotError(RuntimeError):
    pass


def validate_snapshot(path: Path, *, require_marker: bool = True) -> tuple[int, int]:
    if not path.is_dir():
        raise SnapshotError(f"model directory does not exist: {path}")
    if require_marker and not (path / ".download-complete").is_file():
        raise SnapshotError(f"completion marker is missing: {path}")
    config_path = path / "config.json"
    if not config_path.is_file() or config_path.stat().st_size == 0:
        raise SnapshotError(f"required file is missing or empty: {config_path}")
    index_path = path / "model.safetensors.index.json"
    single_file_path = path / "model.safetensors"
    if not index_path.is_file():
        if not single_file_path.is_file() or single_file_path.stat().st_size == 0:
            raise SnapshotError(
                "required safetensors index or single-file weight is missing or empty: "
                f"{index_path} or {single_file_path}"
            )
        return 1, single_file_path.stat().st_size
    if index_path.stat().st_size == 0:
        raise SnapshotError(f"required file is missing or empty: {index_path}")
    incomplete = next(path.rglob("*.incomplete"), None)
    if incomplete is not None:
        raise SnapshotError(f"incomplete download remains: {incomplete}")
    try:
        index = json.loads(
            index_path.read_text(encoding="utf-8")
        )
        weight_map = index["weight_map"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise SnapshotError(f"invalid safetensors index under {path}: {exc}") from exc
    if type(weight_map) is not dict or not weight_map:
        raise SnapshotError(f"empty safetensors weight map under {path}")
    shard_names = sorted(set(weight_map.values()))
    if any(type(name) is not str or not name for name in shard_names):
        raise SnapshotError(f"invalid shard name under {path}")
    total_bytes = 0
    for name in shard_names:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise SnapshotError(f"unsafe shard path in index: {name!r}")
        shard = path / relative
        if not shard.is_file() or shard.stat().st_size == 0:
            raise SnapshotError(f"indexed shard is missing or empty: {shard}")
        total_bytes += shard.stat().st_size
    return len(shard_names), total_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_paths", nargs="+", type=Path)
    parser.add_argument(
        "--allow-missing-marker",
        action="store_true",
        help="verify files before writing a completion marker",
    )
    parser.add_argument("--model-key", choices=("nemotron-nano-9b-v2", "nemotron-super-49b-v1-5-fp8", "nemotron-cascade-2-30b-a3b"))
    args = parser.parse_args()
    try:
        for path in args.model_paths:
            shards, total_bytes = validate_snapshot(
                path, require_marker=not args.allow_missing_marker
            )
            print(f"PASS {path} shards={shards} weight_bytes={total_bytes}")
            if args.model_key is not None:
                if len(args.model_paths) != 1:
                    raise SnapshotError("--model-key validates exactly one snapshot")
                from stage_nvidia_extension_models import validate_nvidia_snapshot

                record = validate_nvidia_snapshot(path, args.model_key)
                print(f"PASS {args.model_key} revision={record['revision']} inventory={len(record['safetensors_inventory'])}")
    except SnapshotError as exc:
        print(f"FAIL {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
