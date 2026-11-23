"""Run one audit-authorized V8 population cell with the frozen local runner."""
import json
import os
from pathlib import Path

from consensus_dynamics import pnas_individual_v8 as design
from consensus_dynamics.pnas_v8_controls import read_task_ids_file
from . import run_pnas_individual_v8_local as local
from .pnas_v8_policy import require_recovery_selection


def build_plan(options):
    if (options.family not in design.POPULATION_FAMILIES.values() or options.model != "gemma4-31b"
            or options.task_ids_file is None or options.task_cells is not None):
        raise ValueError("population recovery requires a registered Gemma population and exact task ID")
    selection = read_task_ids_file(options.task_ids_file)
    options.task_ids_file = None
    try:
        definition, tasks, root, revision = local.build_plan(options)
    finally:
        options.task_ids_file = Path(selection["path"])
    chosen = tuple(task for task in tasks if task.task_id in selection["task_ids"])
    if len(chosen) != 1 or selection["task_ids"] != [chosen[0].task_id]:
        raise ValueError("population recovery must select exactly one registered task")
    definition["task_id_selection"] = selection
    definition["recovery_runner_sha256"] = local.sha256_file(Path(__file__))
    definition.pop("definition_sha256")
    definition["definition_sha256"] = local.sha256_json(definition)
    return definition, chosen, root, revision


def main(argv=None):
    options = local._parser().parse_args(argv)
    options.base_url = local._validate_loopback_base_url(options.base_url)
    options.model_path = options.model_path or local._default_model_path(options.model)
    if not 1800 <= options.deadline_reserve_seconds < float("inf"):
        raise ValueError("invalid population retry drain reserve")
    definition, tasks, root, revision = build_plan(options)
    ids = [task.task_id for task in tasks]
    print(json.dumps({
        "protocol": definition["protocol"], "full_task_count": definition["task_count"],
        "selected_task_count": len(ids), "task_ids": ids, "seed": tasks[0].seed,
        "definition_sha256": definition["definition_sha256"], "write_free": options.preflight,
        "output_root": str(root),
    }), flush=True)
    if options.preflight:
        return 0
    if not os.environ.get("SLURM_JOB_ID") or options.job_id != os.environ["SLURM_JOB_ID"]:
        raise ValueError("population retry requires its Slurm allocation")
    profile = local.serving_config_for_family(options.family, options.model)
    settings = {
        "AMOS_PNAS_V8_DRIVER": "local", "AMOS_SERVING_PROFILE": profile.profile_id,
        "MAX_PARALLEL_GAMES": str(profile.parallel_games),
        "MAX_NUM_SEQS": str(profile.max_num_seqs), "AMOS_VLLM_EXECUTION_MODE": "compiled",
    }
    if any(os.environ.get(key) != value for key, value in settings.items()):
        raise ValueError("population retry serving differs from registered profile")
    require_recovery_selection(
        os.environ.get("AMOS_PNAS_V8_RECOVERY_RECEIPT"),
        ledger_path=os.environ.get("AMOS_PNAS_V8_WAVE_LEDGER"), campaign_root=root,
        selected_ids=ids, logical_campaign=f"{options.family}/{options.model}/baseline",
    )
    available, detail = local.shared_runner().check_vllm_server_health(options.base_url)
    if not available:
        raise RuntimeError(f"shared vLLM server is unavailable: {detail}")
    local._validate_live_server(options.base_url, options.model)
    return local._run(options, definition, tasks, root, revision)


if __name__ == "__main__":
    raise SystemExit(main())
