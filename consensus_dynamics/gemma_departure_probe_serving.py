"""Dedicated probe-only vLLM lifecycle; existing campaign launchers stay frozen."""
from __future__ import annotations

from contextlib import suppress
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from . import gemma_departure_probe as design
from .gemma_masked_explorer import verify_runtime_action_grammar
from .paths import REPOSITORY_ROOT
from .pseudocode_transport import check_vllm_server_health
from .vllm import prepare_reasoning_history_chat_template
from .vllm_model_registry import VLLM_MODEL_SPECS


def server_command(model_path: Path, inference_env: Path, *, port: int, template: Path) -> list[str]:
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    profile = design.serving_config()
    return [str(inference_env/'bin/vllm'), 'serve', str(model_path),
            '--host', '127.0.0.1', '--port', str(port), '--served-model-name', spec.served_model,
            '--dtype', profile.dtype, '--tensor-parallel-size', str(spec.tensor_parallel_size),
            '--max-model-len', str(design.serving_metadata()['max_model_len']),
            '--max-num-seqs', str(profile.max_num_seqs),
            '--gpu-memory-utilization', str(spec.gpu_memory_utilization),
            '--enable-prompt-tokens-details', '--language-model-only', '--reasoning-parser', 'gemma4',
            '--enable-prefix-caching', '--structured-outputs-config',
            json.dumps({'backend': 'xgrammar', 'disable_any_whitespace': True}),
            '--compilation-config', json.dumps({'pass_config': {'fuse_allreduce_rms': False}}),
            '--chat-template', str(template)]


def verify_runtime(model_path: Path) -> None:
    if not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('live probes must execute inside Slurm')
    if importlib.metadata.version('vllm') != '0.26.0':
        raise ValueError('pinned vLLM 0.26.0 required')
    verify_runtime_action_grammar()
    subprocess.run([sys.executable, str(REPOSITORY_ROOT/'vllm/validate_model_snapshot.py'),
                    str(model_path)], check=True)
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not gpu or len(gpu.split(',')) != 1:
        raise ValueError('probe job requires exactly one assigned GPU')
    name = subprocess.check_output(['nvidia-smi', '-i', gpu, '--query-gpu=name',
                                    '--format=csv,noheader'], text=True).strip()
    if 'H100' not in name:
        raise ValueError(f'H100 profile requires an assigned H100, received {name!r}')


def serve(args, callback):
    """Preflight is completed by the caller before this function loads weights."""
    verify_runtime(args.model_path)
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    runtime = Path(os.environ.get('SLURM_TMPDIR', '/tmp')) / f'amos-departure-{args.job_id}'
    runtime.mkdir(parents=True, exist_ok=True)
    template = runtime/'reasoning-history.jinja'
    actual_hash = prepare_reasoning_history_chat_template(
        args.model_path/spec.reasoning_template_source, template, model_key=design.MODEL_KEY,
        source_kind=spec.reasoning_template_source_kind)
    if actual_hash != spec.reasoning_template_output_sha256:
        raise ValueError('reasoning template fingerprint changed')
    args.base_url = f'http://127.0.0.1:{args.port}/v1'
    command = server_command(args.model_path, args.inference_env, port=args.port, template=template)
    log_dir = REPOSITORY_ROOT/'vllm-logs'
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir/f'departure-server-{args.job_id}.log'
    env = dict(os.environ)
    env.update(PATH=f'{args.inference_env}/bin:{env.get("PATH", "")}',
               PYTHONPATH=f'{REPOSITORY_ROOT}{os.pathsep}{env.get("PYTHONPATH", "")}',
               CUDA_HOME='/softs/cuda-13.0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', VLLM_USE_FLASHINFER_SAMPLER='0',
               VLLM_USE_V2_MODEL_RUNNER='1' if spec.use_v2_model_runner else '0',
               VLLM_CACHE_ROOT=str(args.model_path.parent/'.vllm-cache'),
               TRITON_CACHE_DIR=str(runtime/'triton'), TORCHINDUCTOR_CACHE_DIR=str(runtime/'inductor'))
    print(json.dumps({'server_command': command, 'server_log': str(log_path),
                      'vllm_model_runner': 'v2' if spec.use_v2_model_runner else 'v1',
                      'VLLM_USE_V2_MODEL_RUNNER': env['VLLM_USE_V2_MODEL_RUNNER']}), flush=True)
    interrupted = False
    def stop(signum, frame):
        nonlocal interrupted
        interrupted = True
        raise KeyboardInterrupt
    previous = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
    process = None
    try:
        with log_path.open('a') as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + 3600
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'vLLM exited during startup; see {log_path}')
                healthy, _ = check_vllm_server_health(args.base_url, attempts=1)
                if healthy:
                    return callback()
                if args.job_deadline_unix and args.job_deadline_unix-time.time() <= args.deadline_reserve_seconds:
                    raise RuntimeError('allocation deadline reached during model startup')
                time.sleep(5)
            raise RuntimeError(f'vLLM startup exceeded one hour; see {log_path}')
    except KeyboardInterrupt:
        if interrupted:
            return 130
        raise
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
        for s, handler in previous.items():
            signal.signal(s, handler)
