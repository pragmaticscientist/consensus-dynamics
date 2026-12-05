"""Runtime evidence for the isolated V10 Figure 2A batch-invariant campaign."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from scripts.experiments.pipelines.run_pnas_individual_v10_local import atomic_json

BATCH_INVARIANT_TAG = "pnas-v10-fig2a-batch-invariant-r1"
MULTI_SHADOW_TAG = "pnas-v10-multi-focal-shadow-20261130"
BATCH_INVARIANT_TAGS = (BATCH_INVARIANT_TAG, MULTI_SHADOW_TAG)
PROOF_SCHEMA = "pnas_v10_gemma_batch_invariant_runtime_v1"


def server_signature(log: str, environment: bytes) -> dict:
    if b"VLLM_BATCH_INVARIANT=1" not in environment.split(b"\x00"):
        raise ValueError("the live server did not receive VLLM_BATCH_INVARIANT=1")
    engine = re.findall(r"Initializing a V(\d+) LLM engine \(v([\d.]+)\)", log)
    backends = sorted(set(re.findall(r"Using ([A-Z][A-Z_0-9]+) attention backend", log)))
    scheduling = re.findall(r"Asynchronous scheduling is (enabled|disabled)", log)
    if (engine != [("1", "0.26.0")] or not backends or not scheduling
            or "dtype=torch.bfloat16" not in log or "enable_prefix_caching=True" not in log
            or "tensor_parallel_size=1" not in log or "'max_num_seqs': 10" not in log):
        raise ValueError("the live server log does not establish the registered Gemma serving profile")
    return {
        "batch_invariant": True, "engine": "V1", "vllm_version": "0.26.0",
        "dtype": "bfloat16", "prefix_caching": True, "tensor_parallel_size": 1, "max_num_seqs": 10,
        "attention_backends": backends, "asynchronous_scheduling": scheduling[-1],
    }


def read_runtime(path: Path, job_id: str) -> dict:
    saved = json.loads(path.read_text(encoding="utf-8"))
    if (saved.get("schema") != PROOF_SCHEMA or saved.get("job_id") != job_id
            or saved["signature"].get("batch_invariant") is not True):
        raise ValueError("batch-invariant runtime proof has the wrong job or serving identity")
    return saved["signature"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    env = Path(f"/proc/{args.server_pid}/environ").read_bytes()
    signature = server_signature(args.server_log.read_text(encoding="utf-8"), env)
    atomic_json(args.output, {
        "schema": PROOF_SCHEMA, "job_id": args.job_id, "signature": signature,
        "server_log": str(args.server_log),
    }, exclusive=True)
    print(f"Verified batch-invariant Gemma runtime for Slurm job {args.job_id}", flush=True)


if __name__ == "__main__":
    main()
