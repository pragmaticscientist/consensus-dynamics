"""Prepare the authorized V8 wave with explicit input, timing, policy, and smoke gates."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import getpass
import json
import os
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
from consensus_dynamics import pnas_individual_v8 as design
from consensus_dynamics.paths import REPOSITORY_ROOT
from . import submit_pnas_individual_v8 as planner
from .pnas_v8_policy import RESPONSE_PLAN, BUCKET_CAPS, TOTAL_CAP_USD, write_exclusive


def namespace(args,family,model,runtime=None):
    return SimpleNamespace(stage='initial' if family in ('baseline','scripted-parents') else 'main',
        family=family,models=[model],condition=args.condition,shard_index=args.shard_index,
        campaign_tag=args.campaign_tag,initial_baseline_tag=args.campaign_tag,
        project_dir=args.project_dir,artifact_root=args.artifact_root,
        inference_env=args.inference_env,model_root=args.model_root,runner_python=args.runner_python,
        baseline_ledger_root=args.baseline_ledger_root,parent_manifest=args.parent_manifest,
        fork_eligibility='focal-incorrect' if family=='arrivals' else 'all',
        collection_window='figure2' if family in ('arrivals','withdrawals') else 'full',
        task_cells=None,task_ids_file=None,probe_version='v2',max_cost_usd=80 if family=='gemma-luna-mixtures' else 10,
        max_cost_per_game_usd=.25,api_timeout_seconds=args.api_timeout_seconds,
        runtime_evidence=runtime or args.runtime_evidence,
        estimated_runtime_minutes=None,runtime_reference=None,walltime_margin_minutes=args.walltime_margin_minutes,
        walltime_minutes=args.walltime_minutes,
        wave_ledger=args.wave_ledger,smoke=False)


def prepare(args):
    design.check_prompt_contract()
    keys=('baseline',) if args.stage=='smoke-baselines' else planner.STAGES['initial'] if args.stage=='initial' else (args.family,) if args.family else planner.PAPER_FAMILY_ORDER
    evidence={('baseline','gemma4-31b'):args.baseline_gemma_runtime,
              ('baseline','gpt-6-luna'):args.baseline_luna_runtime,
              ('scripted-parents','gemma4-31b'):args.scripted_parent_runtime}
    jobs=[];no_jobs=[]
    for family in keys:
        for model in design.family(family).models:
            options=namespace(args,family,model,evidence.get((family,model)))
            if args.stage=="smoke-baselines":
                options.smoke=True;options.task_cells="1:1";options.stage="baseline"
            for job in planner.build_plan(options):
                status='blocked' if job.requires else 'ready_for_native_cpu_preflight'
                preflight=None
                if args.preflight and not job.requires:
                    try:
                        preflight=planner.preflight_job(job,options);status='native_preflight_passed'
                    except Exception as exc:
                        status='native_preflight_failed';job.requires.append(f'{type(exc).__name__}: {exc}')
                jobs.append({**asdict(job),'readiness':status,'preflight_stdout':preflight,
                    'submission_command':shlex.join(job.argv),'submission_executed':False})
            no_jobs.extend(options.no_jobs)
    return dict(schema_version='pnas_individual_v8_preparation_v1',prompt_version='v8',
        campaign_family=design.CAMPAIGN_FAMILY,campaign_tag=args.campaign_tag,stage=args.stage,
        fixed_schedule=design.schedule(),fixed_scheduled_games=design.schedule()['fixed_schedule_games'],held_ablation_games=design.schedule()['held_schedule_games'],
        initial_games=280,execution_order=planner.PAPER_FAMILY_ORDER,api_caps_usd=BUCKET_CAPS,total_api_cap_usd=TOTAL_CAP_USD,
        response_plan=RESPONSE_PLAN,jobs=jobs,no_jobs=no_jobs,selected_stage_games=sum(job['games'] or 0 for job in jobs),submission_executed=False,
        staged_policy='Figures 1 and 2 may run in parallel after their own native input, timing and smoke gates; then Figures 3, 4, 5 and approved supplements',
        terminal_policy='native validation precedes CPU fits and plots; incomplete cohorts close watchers with exact coverage')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('smoke-baselines','initial','wave'),default='initial')
    p.add_argument('--family',choices=tuple(design.FAMILY_BY_KEY))
    p.add_argument('--condition')
    p.add_argument('--shard-index',type=int)
    p.add_argument('--campaign-tag',default='pnas-v8-r1')
    p.add_argument('--project-dir',type=Path,default=REPOSITORY_ROOT)
    p.add_argument('--artifact-root',type=Path)
    p.add_argument('--runner-python',type=Path,default=Path(sys.executable))
    p.add_argument('--inference-env',type=Path,default=Path(os.environ.get('AMOS_INFERENCE_ENV', REPOSITORY_ROOT/'.venv-vllm')))
    p.add_argument('--model-root',type=Path,default=Path(os.environ.get('AMOS_MODEL_ROOT', REPOSITORY_ROOT/'checkpoints')))
    p.add_argument('--baseline-ledger-root',type=Path)
    p.add_argument('--parent-manifest',type=Path)
    p.add_argument('--runtime-evidence',type=Path)
    p.add_argument('--baseline-gemma-runtime',type=Path)
    p.add_argument('--baseline-luna-runtime',type=Path)
    p.add_argument('--scripted-parent-runtime',type=Path)
    p.add_argument('--walltime-minutes',type=int)
    p.add_argument('--walltime-margin-minutes',type=int,default=40)
    p.add_argument('--api-timeout-seconds',type=int,default=1800,
        help='CPU Luna baseline/clue socket timeout, at most 1800 seconds')
    p.add_argument('--wave-ledger',type=Path)
    p.add_argument('--preflight',action='store_true')
    p.add_argument('--write',action='store_true')
    p.add_argument('--output-root',type=Path)
    args=p.parse_args(argv)
    args.project_dir=args.project_dir.resolve()
    args.artifact_root=(args.artifact_root or planner.primary_checkout(args.project_dir)).resolve()
    args.wave_ledger=args.wave_ledger or args.artifact_root/'vllm-logs/pnas-v8-implementation/wave-ledger.json'
    if args.preflight and not os.environ.get('SLURM_JOB_ID'):p.error('native preflights require CPU Slurm')
    if args.write and (args.output_root is None or args.output_root.exists()):p.error('--write requires a fresh output root')
    if args.stage=='smoke-baselines' and 'smoke' not in args.campaign_tag.split('-'):p.error('baseline smokes require a separate smoke-bearing tag')
    if args.family and args.stage!='wave':p.error('--family requires --stage wave')
    result=prepare(args)
    if args.write:
        args.output_root.mkdir(parents=True,exist_ok=False)
        write_exclusive(args.output_root/'preparation.json',result)
        write_exclusive(args.output_root/'response-plan.json',RESPONSE_PLAN)
    print(json.dumps(result,indent=2))
    return 0 if all(job['readiness']!='native_preflight_failed' for job in result['jobs']) else 1
if __name__=='__main__':raise SystemExit(main())
