"""Dedicated server lifecycle for the 20-active-game scripted-explorer campaign."""
from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from . import gemma_scripted_explorer as design
from .gemma_departure_probe_serving import server_command, verify_runtime
from .paths import REPOSITORY_ROOT
from .pseudocode_transport import check_vllm_server_health
from .vllm import prepare_reasoning_history_chat_template
from .vllm_model_registry import VLLM_MODEL_SPECS


def serve(args, callback):
    """Reuse the frozen Gemma server command; only game concurrency changes."""
    verify_runtime(args.model_path)
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    runtime = Path(os.environ.get("SLURM_TMPDIR", "/tmp"))/f"amos-scripted-explorer-{args.job_id}"
    runtime.mkdir(parents=True, exist_ok=True)
    template = runtime/"reasoning-history.jinja"
    actual = prepare_reasoning_history_chat_template(
        args.model_path/spec.reasoning_template_source, template, model_key=design.MODEL_KEY,
        source_kind=spec.reasoning_template_source_kind)
    if actual != spec.reasoning_template_output_sha256:
        raise ValueError("native-reasoning chat template fingerprint changed")
    if not args.port:
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            args.port = reservation.getsockname()[1]
    args.base_url = f"http://127.0.0.1:{args.port}/v1"
    command = server_command(args.model_path, args.inference_env, port=args.port, template=template)
    if command[command.index("--max-num-seqs")+1] != str(design.serving_config().max_num_seqs):
        raise ValueError("shared server command differs from registered scheduler cap")
    log_dir = REPOSITORY_ROOT/"vllm-logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir/f"scripted-explorer-server-{args.job_id}.log"
    env = dict(os.environ)
    env.update(PATH=f"{args.inference_env}/bin:{env.get('PATH', '')}",
        PYTHONPATH=f"{REPOSITORY_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}",
        CUDA_HOME="/softs/cuda-13.0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", VLLM_USE_FLASHINFER_SAMPLER="0",
        VLLM_USE_V2_MODEL_RUNNER="1" if spec.use_v2_model_runner else "0",
        VLLM_CACHE_ROOT=str(args.model_path.parent/".vllm-cache"),
        TRITON_CACHE_DIR=str(runtime/"triton"), TORCHINDUCTOR_CACHE_DIR=str(runtime/"inductor"))
    print(json.dumps({"server_command": command, "server_log": str(log_path),
                      "node": socket.gethostname(),
                      "serving": design.serving_metadata()}), flush=True)
    process = None
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    handlers = {s: signal.signal(s, interrupted) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
    try:
        with log_path.open("a") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            startup_deadline = time.monotonic()+3600
            while time.monotonic() < startup_deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Gemma server exited during startup: {log_path}")
                healthy, _ = check_vllm_server_health(args.base_url, attempts=1)
                if healthy:
                    return callback()
                if args.job_deadline_unix-time.time() <= args.deadline_reserve_seconds:
                    raise RuntimeError("allocation reserve reached during server startup")
                time.sleep(5)
            raise RuntimeError(f"server startup exceeded one hour: {log_path}")
    except KeyboardInterrupt:
        return 130
    finally:
        if process is not None and process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
