"""CPU-only exact native Figure5 preparation; never starts inference or submits."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from consensus_dynamics import pnas_individual_v8 as v8
from scripts.experiments.pipelines import run_pnas_individual_v8_local as local
from scripts.experiments.pipelines import run_pnas_individual_v8_hybrid as hybrid
from scripts.experiments.pipelines import submit_pnas_individual_v8 as planner
from scripts.experiments.pipelines.pnas_v8_controller import verify_audit, read_record
from scripts.experiments.pipelines.pnas_v8_policy import write_exclusive, sha256, RESPONSE_PLAN


def ref(path):
    path=Path(path)
    return dict(path=str(path.resolve()),sha256=sha256(path))


def serial_latency(root):
    """Native complete logical shadow unions, retaining failed work as an upper bound."""
    from scripts.analysis import analyze_pnas_individual_v7 as old_reader
    old_path=root/'vllm-logs/pnas-v8-implementation/figure3-release-20261106/historical-native-timing-audit.json'
    old=json.loads(old_path.read_text())
    reconciled=old['corrected_shadow_reconciliation']
    if ref(reconciled['path']) != reconciled:
        raise ValueError('historical native shadow inventory changed')
    coverage=json.loads(Path(reconciled['path']).read_text())
    paths=[]
    for row in coverage['coverage']:
        path=Path(row['artifact'])
        if sha256(path)!=row['sha256']:raise ValueError('historical shadow artifact changed')
        paths.append(path)
    rows,invalid=old_reader.collect(paths,'fixed-shadow',('gemma4-31b',))
    if invalid or len(rows)!=360:raise ValueError('serial V7 calibration needs all360 native shadows')
    entries=[e for e in old['entries'] if e['family']=='fixed-shadow']
    old_work=sum(e['reference_work_seconds'] for e in entries)
    for entry in entries:
        for allocation in entry['allocations']:
            for key in ('manifest','definition'):
                if ref(allocation[key]['path'])!=allocation[key]:raise ValueError('historical serial timing input changed')
    audit_path=root/'vllm-logs/pnas-v8-implementation/figure3-release-20261106/fixed-shadow-original-recovery-union-native-20261108.json'
    audit=verify_audit(audit_path)
    if len(audit['valid_task_ids'])!=360 or any(audit[k] for k in ('failed_task_ids','missing_task_ids','unexpected_artifacts')):
        raise ValueError('serial V8 calibration needs all360 native shadows')
    allocations=[]
    for source in audit['source_records']:
        record=read_record(Path(source));path=Path(record['manifest']);job=json.loads(path.read_text())
        raw=subprocess.check_output(['sacct','-X','-j',record['job_id'],'-nP','--format=JobID,State,ElapsedRaw,Start,End,AllocTRES%160'],text=True).strip()
        parts=raw.split('|')
        if parts[0]!=record['job_id'] or parts[1] not in ('COMPLETED','TIMEOUT','FAILED') or 'gres/gpu:h100=1' not in parts[5]:
            raise ValueError('same-profile serial timing allocation differs')
        definition=json.loads(Path(job['definition_path']).read_text())
        profile=definition['serving']
        # Custom-control definitions store either the direct registered profile
        # or its complete serving metadata; both are checked natively above.
        if profile.get('parallel_games')!=1 or profile.get('max_num_seqs')!=10:
            raise ValueError('serial calibration must retain one game and scheduler cap10')
        start=datetime.fromisoformat(job['started_at']).timestamp()
        terminal=datetime.fromisoformat(parts[4]).replace(tzinfo=ZoneInfo('Europe/Paris')).timestamp()
        end=datetime.fromisoformat(job['finished_at']).timestamp() if job.get('finished_at') else terminal
        outcomes=job['outcomes'];valid=sum(r['status']=='complete' for r in outcomes)
        allocations.append(dict(job_id=record['job_id'],state=parts[1],native_valid_games=valid,
            interval_seconds=end-start,manifest=ref(path),allocation=raw,
            interval_basis='native controller interval' if job.get('finished_at') else 'controller start to terminal allocation end; conservative bound includes drain and failed work'))
    new_work=sum(a['interval_seconds'] for a in allocations)
    return dict(native_validation=True,reference_v7=ref(old_path),reference_v8=ref(audit_path),
        v7_native_valid_games=360,v8_native_valid_games=360,v7_work_seconds=old_work,v8_work_upper_bound_seconds=new_work,
        work_multiplier_above_horizon=max(1,new_work/(old_work*15/14)),allocations=allocations,
        method='Same Gemma checkpoint/H100TP1/serial-one-game profile and full nine-agent decisions. Compare whole logical native controller intervals; preserve original failures and recovery overhead as conservative calibration work. No per-game timestamps exist; no failed artifact is counted complete.')


def task_key(family,task):
    return ((task.n_luna,task.support,task.replicate) if family=='gemma-luna-mixtures'
            else (task.random_agent_count,task.majority_follower_count,task.support,task.replicate))


def old_key(family,row):
    return ((row['n_luna'],row['support'],row['replicate']) if family=='gemma-luna-mixtures'
            else (row['k_r'],row['k_m'],row['support'],row['replicate']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifact-root',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--timing-audit',type=Path,required=True)
    p.add_argument('--runner-python',type=Path,required=True)
    a=p.parse_args()
    if os.environ.get('SLURM_JOB_PARTITION')!='cpucourt':raise ValueError('preparation requires CPU Slurm')
    source=Path(__file__).resolve().parents[3];root=a.artifact_root.resolve();base=a.output_root.resolve()
    if subprocess.check_output(['git','status','--porcelain'],cwd=source,text=True):raise ValueError('clean committed source required')
    base.mkdir(parents=True,exist_ok=False)
    timing=json.loads(a.timing_audit.read_text())
    if timing['schema_version']!='pnas_v8_figure5_timing_audit_v1' or not timing['native_validation']:raise ValueError('native timing inventory required')
    for entry in timing['entries']:
        for key in ('manifest','definition'):
            if key in entry and ref(entry[key]['path'])!=entry[key]:raise ValueError('timing manifest changed')
        for row in entry['valid']:
            if ref(row['path'])!=dict(path=row['path'],sha256=row['sha256']):raise ValueError('native timing artifact changed')
    serial=serial_latency(root)
    write_exclusive(base/'serial-latency-calibration.json',serial)
    slowdown=max(timing['baseline_latency_calibration']['work_multiplier_above_horizon'],serial['work_multiplier_above_horizon'])
    write_exclusive(base/'response-plan.json',RESPONSE_PLAN)
    entries=timing['entries'];jobs=[];unions={}
    # Whole registered initial schedules only. Additional partitions never use
    # selected recovery APIs or consume a recovery batch.
    for family,condition,shards in [('scripted-mixtures',None,4),('disclosed-mixtures','random',2),
                                   ('disclosed-mixtures','majority',2),('gemma-luna-mixtures',None,1),
                                   ('risk-random-mixtures','v8_caution',1)]:
        reference_condition='v7_caution' if condition=='v8_caution' else condition
        references=[e for e in entries if e['family']==family and e['condition']==reference_condition]
        valid={old_key(family,row):row for e in references for row in e['valid']}
        if len(valid)!=sum(e['native_valid_games'] for e in references):raise ValueError('duplicate valid historical timing')
        tag='pnas-v8-fig5-'+{'scripted-mixtures':'scripted','disclosed-mixtures':'disclosed-'+condition if condition else 'disclosed',
            'gemma-luna-mixtures':'hybrid','risk-random-mixtures':'risk-random'}[family]+'-r1-20261108'
        for shard in range(shards):
            label=f'{family}-{condition or "baseline"}-s{shard}'
            command=[str(a.runner_python),'-m','scripts.experiments.pipelines.submit_pnas_individual_v8',
                '--stage','main','--family',family,'--models','gemma4-31b','--campaign-tag',tag,
                '--project-dir',str(source),'--artifact-root',str(root),'--runner-python',str(a.runner_python),
                '--wave-ledger',str(root/'vllm-logs/pnas-v8-implementation/wave-ledger.json'),
                '--response-plan',str(base/'response-plan.json')]
            if condition:command+=['--condition',condition]
            if shards>1:
                command+=['--shard-index',str(shard),'--composition-shard-count',str(shards)]
            if family=='gemma-luna-mixtures':command+=['--max-cost-usd','80','--max-cost-per-game-usd','0.25']
            initial=subprocess.run(command+['--dry-run'],cwd=source,capture_output=True,text=True,check=True)
            job,=json.loads(initial.stdout)['jobs']
            native=subprocess.run(job['preflight_argv'],cwd=source,capture_output=True,text=True,check=True)
            write_exclusive(base/(label+'-native-preflight.json'),dict(argv=job['preflight_argv'],stdout=native.stdout,stderr=native.stderr,returncode=0))
            definition_hash=planner.preflight_definition_sha256(native.stdout,hybrid=family=='gemma-luna-mixtures')
            if definition_hash is None:raise ValueError('native exact definition hash missing')
            if family=='gemma-luna-mixtures':tasks=hybrid.build_tasks(shard,shards)
            else:
                full=local._all_tasks(family,'gemma4-31b',condition,tag)
                tasks=local._selected_tasks(family,full,shard,shards)
                n=json.loads(native.stdout)
                if n['shard']['task_ids']!=[t.task_id for t in tasks]:raise ValueError('public/native selected tasks differ')
            if job['games']!=len(tasks):raise ValueError('planner task count differs')
            key=(family,condition);previous=unions.setdefault(key,set());ids={t.task_id for t in tasks}
            if previous&ids:raise ValueError('initial operational shards overlap')
            previous.update(ids)
            selected=[];bounds=[]
            for task in tasks:
                k=task_key(family,task)
                if k in valid:row=valid[k]
                else:
                    peers=[row for old,row in valid.items() if old[:-1]==k[:-1]]
                    method='maximum complete native-valid same-composition/support replicate; estimate only'
                    if not peers:
                        peers=list(valid.values())
                        method='maximum complete native-valid game in this same-design campaign; no complete exact composition/support timing exists; conservative estimate only'
                    if not peers:raise ValueError('no complete same-design timing for missing cell')
                    row=max(peers,key=lambda r:r['elapsed_seconds'])
                    bounds.append(dict(task_id=task.task_id,missing_key=list(k),bound_seconds=row['elapsed_seconds'],peer=ref(row['path']),method=method))
                selected.append(dict(task_id=task.task_id,reference=ref(row['path']),elapsed_seconds=row['elapsed_seconds']))
            native_work=sum(row['elapsed_seconds'] for row in selected)
            # Keep the same-profile measured slowdown for the combined hybrid
            # interval conservatively; native API requests remain unchanged.
            work=native_work*15/14*slowdown
            startup=max(max(e['retained_startup_seconds'] for e in references),timing['baseline_latency_calibration']['measured_startup_seconds'])
            final=max(max(e['retained_finalization_seconds'] for e in references),timing['baseline_latency_calibration']['measured_finalization_seconds'])
            drain=hybrid.DEFAULT_DRAIN_SECONDS if family=='gemma-luna-mixtures' else 1800
            raw=work+startup+final+drain
            expected_minutes=math.ceil(raw/60)
            walltime_seconds=(expected_minutes+40)*60
            if walltime_seconds>36*3600:raise ValueError(f'{label}: measured initial partition exceeds36h; further exact subdivision required')
            runtime=dict(schema_version='pnas_v8_runtime_estimate_v1',family=family,model='gemma4-31b',condition=condition,
                shard_index=shard,selected_games=len(tasks),parallel_games=1,num_rounds=16,supports=list(v8.family(family).supports),
                seed_values=list(v8.seeds_for_family(family)),native_definition_sha256=definition_hash,
                expected_seconds=expected_minutes*60,unrounded_expected_seconds=raw,walltime_seconds=walltime_seconds,
                total_margin_including_rounding_seconds=walltime_seconds-raw,source_prompt_version='v7',reference_decision_rounds=14,
                decision_workload_multiplier=15/14,reference_native_valid_games=len(valid),reference_failed_games=sum(e['invalid_games'] for e in references),
                reference_work_seconds=native_work,work_seconds=work,measured_v8_latency_multiplier_above_horizon=slowdown,
                baseline_calibration=timing['baseline_latency_calibration'],serial_calibration=ref(base/'serial-latency-calibration.json'),
                retained_startup_seconds=startup,retained_finalization_seconds=final,retained_drain_seconds=drain,
                selected_task_ids=[t.task_id for t in tasks],selected_game_timings=selected,missing_timing_bounds=bounds,
                historical_native_timing_audit=ref(a.timing_audit),reference_allocations=[e['allocation'] for e in references],
                timing_statuses=[e['timing_status'] for e in references],operational_shard_count=shards,
                method='Sum exact selected complete native-valid V7 game durations; bound each failed/missing reference by the maximum complete same-composition/support peer. Scale decision work15/14 and conservative measured V8 latency only; retain startup/finalization and implemented1800s drain once. Forty-minute margin including sub-minute expectation rounding.',
                timing_limitations='Historical incomplete shards are not complete timing samples. Same-profile full shadow logical intervals include failed work and lack per-game timestamps; retained as conservative slowdown bound. Baseline calibration has two game workers; its larger measured slowdown is a conservative additional bound. Hybrid interval scaling conservatively applies the bound to combined local/API work rather than assuming unmeasured request overlap.')
            runtime_path=base/(label+'-runtime.json');write_exclusive(runtime_path,runtime)
            command+=['--estimated-runtime-minutes',str(expected_minutes),'--runtime-reference',str(runtime_path),'--walltime-margin-minutes','40']
            result=subprocess.run(command+['--dry-run'],cwd=source,capture_output=True,text=True,check=True)
            (base/(label+'-public-plan.out')).write_text(result.stdout)
            final_job,=json.loads(result.stdout)['jobs']
            check=subprocess.run(command+['--preflight'],cwd=source,capture_output=True,text=True,check=True)
            (base/(label+'-public-preflight.out')).write_text(check.stdout)
            (base/(label+'-public-preflight.err')).write_text(check.stderr)
            if final_job['requires'] or final_job['games']!=len(tasks):raise ValueError('public native preflight workload differs')
            jobs.append(dict(label=label,job=final_job,launch_argv=command+['--launch'],runtime_reference=ref(runtime_path),
                native_definition_sha256=definition_hash,selected_task_ids=[t.task_id for t in tasks],native_preflight_passed=True))
            print(json.dumps(dict(label=label,games=len(tasks),walltime=planner.slurm_duration(walltime_seconds),bounded_missing_timings=len(bounds))),flush=True)
    expected={('scripted-mixtures',None):900,('disclosed-mixtures','random'):160,('disclosed-mixtures','majority'):160,
              ('gemma-luna-mixtures',None):320,('risk-random-mixtures','v8_caution'):160}
    if {key:len(ids) for key,ids in unions.items()}!=expected or sum(j['job']['games'] for j in jobs)!=1700:
        raise ValueError('exact registered1700-cell union required')
    write_exclusive(base/'preparation.json',dict(schema_version='pnas_v8_figure5_preparation_v1',cpu_job_id=os.environ['SLURM_JOB_ID'],
        source_checkout=str(source),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip(),
        total_games=1700,total_jobs=len(jobs),hybrid_reservation_usd=80,api_per_game_cap_usd=.25,
        timing_audit=ref(a.timing_audit),serial_latency=ref(base/'serial-latency-calibration.json'),
        jobs=jobs,scientific_contract=dict(num_agents=10,states=16,decisions=15,reward_rounds=list(range(1,16))),
        initial_union_counts=[dict(family=k[0],condition=k[1],games=len(ids)) for k,ids in unions.items()],
        publication=False,inference_calls=0,api_calls=0,submissions=0))


if __name__=='__main__':main()
