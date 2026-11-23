"""Extract hash-bound V7 timing evidence on a CPU Slurm node; never run inference."""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract(args):
    if not __import__('os').environ.get('SLURM_JOB_ID'):
        raise ValueError('timing extraction requires a CPU Slurm allocation')
    manifest = json.loads(args.manifest.read_text())
    if manifest.get('prompt_version') != 'v7' or manifest.get('status') != 'complete':
        raise ValueError('reference must be a complete native V7 input manifest')
    from consensus_dynamics import pnas_v7_controls as controls
    kind = manifest['kind']
    if args.model == 'gpt-6-luna':
        from consensus_dynamics.validation import validate_artifact
        from consensus_dynamics import pnas_individual_v7 as v7
        records={}
        for row in manifest['inputs']:
            path=Path(row['path'])
            if digest(path)!=row['sha256'] or row['model']!=args.model:
                raise ValueError('Luna timing input hash/model differs from its pinned native cohort')
            game=json.loads(path.read_text());validate_artifact(game,label=str(path))
            config=game['config']
            if (config.get('model')!=args.model or config.get('prompt_version')!='v7'
                    or config.get('num_rounds')!=15 or config.get('initial_correct_support')!=row['support']
                    or game.get('seed')!=row['seed'] or row['seed']!=v7.SEEDS[row['replicate']-1]
                    or game.get('protocol')!=v7.protocol_id(family=manifest['protocol_design'])):
                raise ValueError('Luna timing scientific identity differs from its exact V7 cell')
            if row['task_id'] in records:raise ValueError('duplicate Luna timing cell')
            records[row['task_id']]={**row,'game':game}
        observed={(row['support'],row['replicate']) for row in records.values()}
        expected={(support,rep) for support in v7.supports_for_design(manifest['protocol_design']) for rep in range(1,11)}
        if observed!=expected:raise ValueError('Luna timing cohort is not the complete registered schedule')
    else:
        _, records = controls.read_parent_manifest(args.manifest, expected_kind=kind,
            expected_design=manifest['protocol_design'], expected_models=(args.model,))
    durations, groups = [], {}
    custom_job = None
    if kind == 'scripted-parents':
        if not args.reference_job_id:
            raise ValueError('custom parents require --reference-job-id for their complete native job manifest')
        custom_path=args.manifest.parent/'jobs'/f'{args.reference_job_id}.json'
        custom_job=json.loads(custom_path.read_text())
        if custom_job.get('status')!='complete' or custom_job.get('failed_tasks') or custom_job.get('unattempted_tasks'):
            raise ValueError('parent timing allocation is incomplete')
    for record in records.values():
        game = record['game']
        if custom_job is not None:
            continue
        start, end = (datetime.fromisoformat(game[key]) for key in ('started_at','finished_at'))
        duration = (end-start).total_seconds()
        if duration <= 0:
            raise ValueError('reference has a non-positive native game duration')
        durations.append(duration)
        match = re.search(r'(?:job-|/jobs/)([0-9]+)', record['path'])
        job_id=match.group(1) if match else args.reference_job_id
        if not job_id:
            raise ValueError('cannot bind reference game to generating allocation; provide --reference-job-id for API')
        groups.setdefault(job_id, []).append((start,end))
    if custom_job is not None:
        start,end=(datetime.fromisoformat(custom_job[key]) for key in ('started_at','finished_at'))
        groups[args.reference_job_id]=[(start,end)]
        durations=[(end-start).total_seconds()]
    overheads, allocations = [], []
    for job_id, times in groups.items():
        raw = subprocess.check_output(['sacct','-j',job_id,'-X','-nP',
            '--format=JobID,State,Start,End,ElapsedRaw'],text=True)
        rows=[r.split('|') for r in raw.splitlines() if r.split('|')[0]==job_id]
        if len(rows)!=1:
            raise ValueError('ambiguous generating allocation in sacct')
        row=rows[0]
        start=datetime.fromisoformat(row[2]).replace(tzinfo=ZoneInfo('Europe/Paris'))
        startup=max(0,(min(t[0] for t in times)-start).total_seconds())
        overheads.append(startup)
        allocations.append(dict(job_id=job_id,state=row[1],elapsed_seconds=int(row[4]),
            measured_startup_seconds=startup,native_valid_games=len(times)))
    # List-schedule the validated game durations on the unchanged worker count.
    loads=[0.0]*args.parallel_games
    for duration in durations:
        index=min(range(len(loads)),key=lambda i:(loads[i],i));loads[index]+=duration
    work=max(loads) if custom_job is None else durations[0]
    startup=max(overheads)
    return dict(schema_version='pnas_v8_runtime_reference_v1',family=args.family,
        model=args.model,condition=args.condition,shard_index=args.shard_index,
        source_prompt_version='v7',reference_decision_rounds=14,
        reference_games=len(records),reference_parallel_games=args.parallel_games,
        reference_work_seconds=work,reference_longest_game_seconds=max(durations) if custom_job is None else None,retained_startup_seconds=startup,
        retained_finalization_seconds=args.finalization_seconds,
        retained_drain_seconds=args.drain_seconds,
        allocations=allocations,input_manifest=dict(path=str(args.manifest.resolve()),sha256=digest(args.manifest)),
        custom_job_manifest=(dict(path=str(custom_path.resolve()),sha256=digest(custom_path)) if custom_job is not None else None),
        source_sha256={str(Path(__file__).resolve()):digest(__file__)},
        method='native-valid generating allocation games; unchanged-worker list schedule; retain startup once; V8 scales work by 15/14')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--family',required=True)
    p.add_argument('--reference-job-id')
    p.add_argument('--model',default='gemma4-31b')
    p.add_argument('--condition')
    p.add_argument('--shard-index',type=int,default=0)
    p.add_argument('--parallel-games',type=int,default=2)
    p.add_argument('--finalization-seconds',type=float,default=92.535159)
    p.add_argument('--drain-seconds',type=float,help='retain only an implemented admission drain; default 1800 for API/local families, zero for shared-grid baselines and custom controls')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv)
    if args.parallel_games<1 or args.finalization_seconds<0 or args.drain_seconds is not None and args.drain_seconds<0:
        p.error('positive worker count and nonnegative fixed allowances required')
    if args.drain_seconds is None:
        args.drain_seconds=1800 if args.model=='gpt-6-luna' or args.family not in ('baseline','baseline-remaining','scripted-parents','fixed-shadow','arrivals','withdrawals','belief-probes') else 0
    result=extract(args)
    with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result,indent=2))
    return 0
if __name__=='__main__':raise SystemExit(main())
