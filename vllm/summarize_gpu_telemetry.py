#!/usr/bin/env python3
"""Summarize allocated-GPU telemetry and vLLM scheduler metrics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any


VLLM_METRIC = re.compile(
    r"Avg prompt throughput: (?P<prompt>[0-9.]+) tokens/s, "
    r"Avg generation throughput: (?P<generation>[0-9.]+) tokens/s, "
    r"Running: (?P<running>[0-9]+) reqs, "
    r"(?:Waiting|Pending): (?P<waiting>[0-9]+) reqs,.*?"
    r"GPU KV cache usage: (?P<kv>[0-9.]+)%"
)
PREEMPTION_EVENT = re.compile(
    r"(?:\bis preempted\b|\bpreempting\b|preempted_req_ids=\[[^\]]+\])",
    re.IGNORECASE,
)


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(quantile * len(ordered)) - 1)
    return ordered[index]


def numeric(row: dict[str, str], field: str) -> float | None:
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        return None


def summarize_telemetry(path: Path) -> dict[str, Any]:
    by_gpu: dict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            uuid = row.get("uuid", "").strip()
            if uuid:
                by_gpu[uuid].append(row)
    gpus: list[dict[str, Any]] = []
    for uuid, rows in sorted(by_gpu.items()):
        gpu_utilization = [
            value
            for row in rows
            if (value := numeric(row, "utilization_gpu_percent")) is not None
        ]
        memory_used = [
            value
            for row in rows
            if (value := numeric(row, "memory_used_mib")) is not None
        ]
        memory_total = [
            value
            for row in rows
            if (value := numeric(row, "memory_total_mib")) is not None
        ]
        power = [
            value
            for row in rows
            if (value := numeric(row, "power_draw_watts")) is not None
        ]
        temperature = [
            value
            for row in rows
            if (value := numeric(row, "temperature_gpu_c")) is not None
        ]
        peak_memory = max(memory_used, default=None)
        total_memory = max(memory_total, default=None)
        gpus.append(
            {
                "uuid": uuid,
                "name": rows[0].get("name", "").strip(),
                "samples": len(rows),
                "gpu_utilization_percent": {
                    "mean": fmean(gpu_utilization) if gpu_utilization else None,
                    "median": median(gpu_utilization) if gpu_utilization else None,
                    "p95": percentile(gpu_utilization, 0.95),
                    "max": max(gpu_utilization, default=None),
                },
                "memory": {
                    "peak_used_mib": peak_memory,
                    "total_mib": total_memory,
                    "peak_used_percent": (
                        100.0 * peak_memory / total_memory
                        if peak_memory is not None and total_memory
                        else None
                    ),
                },
                "power_draw_watts": {
                    "mean": fmean(power) if power else None,
                    "max": max(power, default=None),
                },
                "peak_temperature_c": max(temperature, default=None),
            }
        )
    return {"samples": sum(len(rows) for rows in by_gpu.values()), "gpus": gpus}


def summarize_vllm_log(path: Path) -> dict[str, Any]:
    metrics: list[dict[str, float | int]] = []
    preemption_lines = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if PREEMPTION_EVENT.search(line) is not None:
                preemption_lines += 1
            match = VLLM_METRIC.search(line)
            if match is not None:
                metrics.append(
                    {
                        "prompt_tokens_per_second": float(match.group("prompt")),
                        "generation_tokens_per_second": float(
                            match.group("generation")
                        ),
                        "running_requests": int(match.group("running")),
                        "waiting_requests": int(match.group("waiting")),
                        "kv_cache_usage_percent": float(match.group("kv")),
                    }
                )
    mean_prompt = (
        fmean(item["prompt_tokens_per_second"] for item in metrics)
        if metrics
        else None
    )
    mean_generation = (
        fmean(item["generation_tokens_per_second"] for item in metrics)
        if metrics
        else None
    )
    return {
        "metric_samples": len(metrics),
        "mean_prompt_tokens_per_second": mean_prompt,
        "mean_generation_tokens_per_second": mean_generation,
        "mean_processed_tokens_per_second": (
            mean_prompt + mean_generation
            if mean_prompt is not None and mean_generation is not None
            else None
        ),
        "max_running_requests": max(
            (item["running_requests"] for item in metrics), default=None
        ),
        "max_waiting_requests": max(
            (item["waiting_requests"] for item in metrics), default=None
        ),
        "peak_kv_cache_usage_percent": max(
            (item["kv_cache_usage_percent"] for item in metrics), default=None
        ),
        "preemption_log_lines": preemption_lines,
    }


def summarize_artifact_throughput(
    manifest_path: Path | None,
    runner_elapsed_seconds: float | None,
) -> dict[str, Any] | None:
    if manifest_path is None or not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outcomes = manifest.get("outcomes")
    if type(outcomes) is not list:
        raise ValueError("job manifest outcomes are not a list")
    summaries = [
        outcome.get("summary")
        for outcome in outcomes
        if type(outcome) is dict
        and outcome.get("status") in {"complete", "already_complete"}
    ]
    if any(type(summary) is not dict for summary in summaries):
        raise ValueError("completed job outcome lacks a summary")
    total_input = sum(summary["total_input_tokens"] for summary in summaries)
    total_cached = sum(summary["total_cached_input_tokens"] for summary in summaries)
    total_output = sum(summary["total_output_tokens"] for summary in summaries)
    total_processed = total_input + total_output
    total_compute = total_input - total_cached + total_output
    elapsed = runner_elapsed_seconds if runner_elapsed_seconds and runner_elapsed_seconds > 0 else None
    return {
        "validated_games": len(summaries),
        "total_input_tokens": total_input,
        "total_cached_input_tokens": total_cached,
        "total_output_tokens": total_output,
        "total_processed_tokens": total_processed,
        "total_uncached_compute_tokens": total_compute,
        "processed_tokens_per_second": total_processed / elapsed if elapsed else None,
        "uncached_compute_tokens_per_second": total_compute / elapsed if elapsed else None,
    }


def build_summary(
    telemetry_path: Path,
    server_log_path: Path,
    *,
    runner_elapsed_seconds: float | None,
    execution: dict[str, Any] | None = None,
    job_manifest_path: Path | None = None,
) -> dict[str, Any]:
    return {
        "format": "amos_gpu_efficiency_summary_v1",
        "execution": execution,
        "runner_elapsed_seconds": runner_elapsed_seconds,
        "artifact_throughput": summarize_artifact_throughput(
            job_manifest_path, runner_elapsed_seconds
        ),
        "telemetry": summarize_telemetry(telemetry_path),
        "vllm": summarize_vllm_log(server_log_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--runner-elapsed-seconds", type=float)
    parser.add_argument("--job-manifest", type=Path)
    parser.add_argument("--model-key")
    parser.add_argument("--campaign-id")
    parser.add_argument("--job-id")
    parser.add_argument("--max-parallel-games", type=int)
    parser.add_argument("--vllm-max-num-seqs", type=int)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    execution_values = (
        args.model_key,
        args.campaign_id,
        args.job_id,
        args.max_parallel_games,
        args.vllm_max_num_seqs,
    )
    if any(value is not None for value in execution_values) and any(
        value is None for value in execution_values
    ):
        raise SystemExit("execution provenance arguments must be supplied together")
    execution = None
    if all(value is not None for value in execution_values):
        execution = {
            "model_key": args.model_key,
            "campaign_id": args.campaign_id,
            "job_id": args.job_id,
            "parallelism": {
                "max_parallel_games": args.max_parallel_games,
                "vllm_max_num_seqs": args.vllm_max_num_seqs,
            },
        }
    summary = build_summary(
        args.telemetry,
        args.server_log,
        runner_elapsed_seconds=args.runner_elapsed_seconds,
        job_manifest_path=args.job_manifest,
        execution=execution,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, args.output)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
