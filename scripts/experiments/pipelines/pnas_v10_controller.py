"""Native terminal audits and one-batch recovery preparation for the authorized V10 wave.

Auditing runs on CPU Slurm. This controller never starts inference or submits a
job. A claimed recovery is consumed before submission and always uses fresh roots.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import json
import os
from pathlib import Path
import re
import subprocess
from .pnas_v9_policy import sha256, canonical_hash, write_exclusive, claim_recovery

TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','PREEMPTED','BOOT_FAIL','DEADLINE','REVOKED'}
_TERMINAL_SNAPSHOT = ContextVar('pnas_v10_terminal_snapshot', default=None)


@contextmanager
def terminal_audit_snapshot():
    """Reuse terminal native reads, then reverify every cached audit before return.

    The read-only union audit may encounter the same prior receipt in many roots.
    No inference or ledger writes belong inside this context. Fresh exit checks
    detect changed bytes, newly appearing artifacts, and changed native results.
    """
    if os.environ.get('SLURM_JOB_PARTITION') != 'cpucourt' or not os.environ.get('SLURM_JOB_ID'):
        raise ValueError('terminal snapshots require CPU Slurm cpucourt')
    if _TERMINAL_SNAPSHOT.get() is not None:
        raise ValueError('terminal native snapshots cannot nest')
    cache = {}
    token = _TERMINAL_SNAPSHOT.set(cache)
    try:
        yield
    except BaseException:
        raise
    else:
        _TERMINAL_SNAPSHOT.reset(token)
        # A fresh traversal gets a fresh cache: nested old receipts are still
        # natively revalidated, once each, rather than once per new root.
        token = _TERMINAL_SNAPSHOT.set({})
        for path, (file_hash, saved) in cache.items():
            if sha256(path) != file_hash or verify_audit(path) != saved:
                raise ValueError('terminal native snapshot changed during audit')
    finally:
        if token is not None:
            _TERMINAL_SNAPSHOT.reset(token)


def terminal_job(job_id):
    if not str(job_id).isdigit():raise ValueError('native source requires exact numeric Slurm job ID')
    raw=subprocess.check_output(['sacct','-j',str(job_id),'-X','-nP','--format=JobID,State,ElapsedRaw'],text=True)
    rows=[row.split('|') for row in raw.splitlines() if row.split('|')[0]==str(job_id)]
    if len(rows)!=1 or rows[0][1].split()[0].rstrip('+') not in TERMINAL:
        raise ValueError(f'generating allocation {job_id} is not conclusively terminal')
    return dict(job_id=str(job_id),state=rows[0][1],elapsed_seconds=int(rows[0][2]))


def read_record(path):
    record=json.loads(Path(path).read_text())
    if 'job' in record:
        outer=record;record={**outer['job']}
        for key in ('job_id','source_commit'):
            if key in outer:record[key]=outer[key]
    for key in ('family','model','output','preflight_argv','job_id'):
        if key not in record:raise ValueError(f'submission record missing {key}')
    return record


def _module_options(record):
    argv=record['preflight_argv']
    index=argv.index('-m')
    options=[value for value in argv[index+2:] if value not in ('--preflight','--dry-run')]
    return argv[index+1],options


def _control_valid(module,args,task,game,definition,parents):
    controls=module.controls
    if game.get('definition_sha256')!=controls.fingerprint(definition):
        raise ValueError('control artifact differs from the frozen native definition')
    if args.family=='scripted-parents':return module.validate_scripted_parent(game,task)
    if args.family=='fixed-shadow':return module.validate_shadow(game,task,definition,parents[task['source_task_id']])
    if args.family=='rationale-probes':
        from consensus_dynamics import pnas_v10_rationale as rationale
        return rationale.validate_artifact(game,parents[task['parent_task_id']],task=task,definition=definition)
    if args.family=='belief-probes':return controls.validate_probe_artifact(game,parents[task['parent_task_id']],treatment=args.treatment)
    if args.family=='arrivals':
        validator=controls.validate_arrival_observation_window if args.collection_window=='figure2' else controls.validate_arrival_branch
        validator(game,{**task,'model':module.MODEL_KEY});return game
    # Withdrawal checkpoints contain child hashes. Validate every child natively;
    # a partial checkpoint is one failed parent task, never a valid completion.
    if args.treatment=='support-cycle':
        validator=controls.validate_support_cycle_observation_window if args.collection_window=='figure2' else controls.validate_support_cycle_keep
        validator(game,{**game['task'],'model':module.MODEL_KEY})
        index_path=module.artifact_path(args.output_root,task).with_suffix('.checkpoints.json')
        index=json.loads(index_path.read_text())
        refs=index['withdrawal_children']
        parent={'task_id':game['task_id'],'path':str(module.artifact_path(args.output_root,task).resolve()),
            'sha256':controls.file_sha256(module.artifact_path(args.output_root,task)),'game':game}
    else:
        if game.get('artifact_schema')!='pnas_v10_withdrawal_checkpoint_v1' or game.get('status')!='complete':
            raise ValueError('withdrawal checkpoint is incomplete')
        refs=game['arms'];parent=parents[task['source_task_id']]
    for ref in refs:
        path=Path(ref['path'])
        if sha256(path)!=ref['sha256']:raise ValueError('withdrawal child hash differs')
        child=json.loads(path.read_text())
        validator=controls.validate_withdrawal_observation_window if args.collection_window=='figure2' else controls.validate_withdrawal_branch
        validator(child,{**child['task'],'model':module.MODEL_KEY},parent=parent)
    return game


def _startup_source(record,root):
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if record.get('source_commit')!=commit:
        raise ValueError('startup recovery requires the exact clean frozen launch commit')
    if root.exists() and any(path.is_file() for path in root.rglob('*.json')):
        raise ValueError('native artifacts/journals without a frozen campaign definition require investigation')


def _frozen_startup_tasks(record):
    """Reconstruct a zero-artifact original with its exact immutable native source.

    New operational recovery code must never reinterpret an older missing
    definition using a different scientific implementation.
    """
    import sys
    project=None
    for value in record.get('argv',[]):
        if value.startswith('--export='):
            for setting in value.removeprefix('--export=').split(','):
                if setting.startswith('AMOS_PROJECT_DIR='):project=Path(setting.split('=',1)[1]).resolve()
    if project is None:raise ValueError('original startup source checkout is not recorded')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()
    if commit!=record.get('source_commit') or subprocess.check_output(
            ['git','status','--porcelain','--untracked-files=no'],cwd=project,text=True):
        raise ValueError('original startup requires its exact clean frozen source checkout')
    code=("import json,sys; from scripts.experiments.pipelines.pnas_v10_controller import source_tasks; "
          "r,t,w,c,d=source_tasks(json.loads(sys.argv[1])); "
          "print(json.dumps(dict(root=str(r),tasks=[(i,list(map(str,p))) for i,p,v in t],whole=sorted(w),costs=c,definitions=list(map(str,d)))))")
    environment={**os.environ,'PYTHONPATH':str(project),'PYTHONDONTWRITEBYTECODE':'1'}
    value=json.loads(subprocess.check_output([sys.executable,'-c',code,json.dumps(record)],cwd=project,env=environment,text=True))
    if value['definitions']:raise ValueError('frozen startup reconstruction unexpectedly has a definition')
    def absent():raise ValueError('original startup artifact appeared after its frozen missing-definition audit')
    return Path(value['root']),[(i,list(map(Path,p)),absent) for i,p in value['tasks']],set(value['whole']),value['costs'],[]


def _frozen_local_source_tasks(record):
    """Validate historical V10 local tasks with their exact recorded clean source.

    An operational recovery import changes the runner fingerprint. Historical
    definitions therefore keep their own native builder and validators; no
    scientific or source hash is normalized to the newer recovery checkout.
    """
    import sys
    project=None
    for argument in record.get('argv',[]):
        if argument.startswith('--export='):
            for setting in argument.removeprefix('--export=').split(','):
                if setting.startswith('AMOS_PROJECT_DIR='):project=Path(setting.split('=',1)[1]).resolve()
    if project is None:raise ValueError('historical V10 local source checkout is not recorded')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=project,text=True).strip()
    if commit!=record.get('source_commit') or subprocess.check_output(
            ['git','status','--porcelain'],cwd=project,text=True):
        raise ValueError('historical V10 local source must retain its exact clean launch commit')
    code="""import contextlib,io,json,sys
from pathlib import Path
from scripts.experiments.pipelines.pnas_v10_controller import source_tasks
from scripts.experiments.pipelines.pnas_v9_policy import sha256
record=json.loads(sys.argv[1])
with contextlib.redirect_stdout(io.StringIO()):
 root,tasks,whole,costs,definitions=source_tasks(record)
 paths=sorted(set(list(root.rglob('*.json'))+list(definitions)))
 before={str(p):sha256(p) for p in paths}
 rows=[]
 for task_id,task_paths,validate in tasks:
  result={'task_id':task_id,'paths':list(map(str,task_paths)),'valid':True}
  if any(p.is_file() for p in task_paths):
   try:validate()
   except Exception as exc:result.update(valid=False,error_type=type(exc).__name__,error=str(exc))
  rows.append(result)
 after={str(p):sha256(p) for p in paths}
 if before!=after:raise ValueError('historical V10 artifacts changed during native validation')
print(json.dumps(dict(root=str(root),tasks=rows,whole=sorted(whole),costs=costs,definitions=list(map(str,definitions)),hashes=after)))
"""
    environment={**os.environ,'PYTHONPATH':str(project),'PYTHONDONTWRITEBYTECODE':'1'}
    value=json.loads(subprocess.check_output([sys.executable,'-c',code,json.dumps(record)],cwd=project,env=environment,text=True))
    for path,expected_hash in value['hashes'].items():
        if sha256(path)!=expected_hash:raise ValueError('historical V10 native validation input changed')
    def validated(row):
        def check():
            if not row['valid']:raise type(row['error_type'],(Exception,),{})(row['error'])
        return check
    return Path(value['root']),[(r['task_id'],list(map(Path,r['paths'])),validated(r)) for r in value['tasks']],set(value['whole']),value['costs'],list(map(Path,value['definitions']))


def source_tasks(record):
    """Return exact registered IDs with native validators and cost accounting."""
    from . import run_pnas_individual_v10_local as local
    root=Path(record['output']).resolve();family=record['family'];model=record['model']
    if family=='all-supports' and model=='gemma4-31b' and record.get('source_commit'):
        current=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        if record['source_commit']!=current:return _frozen_local_source_tasks(record)
    expected=[];whole=[];costs={};definitions=[]
    if record.get('source_commit') and not any(root.rglob('*.json')):
        current=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        if record['source_commit']!=current:return _frozen_startup_tasks(record)
    if family in ('baseline','baseline-remaining') and model!='gpt-6-luna':
        runner=local.shared_runner();manifest_path=Path(record['manifest'])
        if manifest_path.is_file():
            manifest=json.loads(manifest_path.read_text());definitions.append(manifest_path)
        else:
            _startup_source(record,root)
            from .submit_pnas_individual_v10 import campaign_id
            argv=record['preflight_argv'];design=argv[5];tag=argv[9]
            runner=local.shared_runner()
            manifest=dict(prompt_version='v10',campaign_design=design,campaign_id=campaign_id(family,tag),
                execution_metadata={'model_path':str(local._default_model_path(model))},
                tasks=[runner.task_record(task) for task in runner.build_tasks(campaign_design=design)])
        if manifest.get('prompt_version')!='v10':raise ValueError('baseline source is not V10')
        design=manifest['campaign_design'];campaign_id=manifest['campaign_id']
        model_path=Path(manifest['execution_metadata']['model_path'])
        args=local._runner_args(model_key=model,model_path=model_path,base_url='http://127.0.0.1:8000/v1',
            output_root=root,job_id=record['job_id'],campaign_id=campaign_id,family=family,condition=None)
        args.campaign_design=design
        all_tasks=runner.build_tasks(campaign_design=design)
        whole=[f'support-{t.initial_correct_support:02d}/rep-{t.replicate:02d}' for t in all_tasks]
        cells={(r['initial_correct_support'],r['replicate']) for r in manifest['tasks']}
        for task in all_tasks:
            if (task.initial_correct_support,task.replicate) not in cells:continue
            task_id=f'support-{task.initial_correct_support:02d}/rep-{task.replicate:02d}'
            paths=list(runner.artifact_candidates(root,campaign_id,model,task))
            def validate(paths=paths,task=task):
                found=runner.find_valid_artifact_for_args(args,task)
                if found is None:raise ValueError('no native-valid baseline completion')
                return found[1]
            expected.append((task_id,paths,validate))
    elif model=='gpt-6-luna':
        from . import run_pnas_individual_v10_luna as luna
        _,argv=_module_options(record);args=luna._build_parser().parse_args(argv)
        all_tasks=luna.build_tasks(args.stage,args.tag,condition=args.condition,memory_condition=args.memory_condition,output_root=root)
        whole=[f'support-{t.support:02d}/rep-{t.replicate:02d}' for t in all_tasks]
        tasks=luna.select_clue_task_cells(all_tasks,args.task_cells) if args.task_cells else all_tasks
        manifest_path=root/'campaign.json'
        if manifest_path.is_file():
            definitions.append(manifest_path);manifest=json.loads(manifest_path.read_text())
        else:
            _startup_source(record,root)
            manifest=dict(prompt_version='v10',campaign_tag=args.tag,campaign_design=all_tasks[0].design_id,
                prompt_condition=args.condition,memory_condition=args.memory_condition,
                tasks=[luna.task_record(task) for task in tasks])
        if (manifest.get('prompt_version')!='v10' or manifest.get('campaign_tag')!=args.tag
                or manifest.get('campaign_design')!=all_tasks[0].design_id
                or manifest.get('prompt_condition')!=args.condition or manifest.get('memory_condition')!=args.memory_condition):
            raise ValueError('Luna native manifest scientific identity differs')
        if {r['task_sha256'] for r in manifest['tasks']}!={t.task_sha256 for t in tasks}:
            raise ValueError('Luna frozen task schedule differs from registry')
        baseline_parent=manifest.get('baseline_parent')
        if baseline_parent is not None:
            if args.baseline_ledger_root is None:
                raise ValueError('Luna baseline parent lacks its recorded native ledger source')
            actual_parent=luna._baseline_parent_record(luna._load_baseline_source(args.baseline_ledger_root))
            if baseline_parent!=actual_parent:raise ValueError('Luna baseline parent source changed')
        fresh_definition=luna.campaign_definition(args.stage,args.tag,tasks,condition=args.condition,
            memory_condition=args.memory_condition,output_root=root,max_cost_usd=args.max_cost_usd,
            max_cost_per_game_usd=args.max_cost_per_game_usd,baseline_parent=baseline_parent,
            timeout_seconds=(args.timeout_seconds if 'api_transport' in manifest.get('serving',{})
                             else None))
        if manifest_path.is_file() and any(manifest.get(key)!=value for key,value in fresh_definition.items()):
            raise ValueError('Luna frozen native definition fields differ from its exact registered preflight')
        for task in tasks:
            tid=f'support-{task.support:02d}/rep-{task.replicate:02d}'
            expected.append((tid,[task.output_path],lambda task=task:luna.validate_task_artifact(
                task,require_journals=True,timeout_seconds=(args.timeout_seconds
                    if 'api_transport' in manifest.get('serving',{}) else None))))
            charged,known,unknown,complete=luna._task_cost(task)
            costs[tid]=dict(known_api_cost_usd=known,unknown_usage_reserve_usd=unknown,cost_accounting_complete=complete)
    elif family=='gemma-luna-mixtures':
        from . import run_pnas_individual_v10_hybrid as hybrid
        _,argv=_module_options(record);args=hybrid._build_parser().parse_args(argv)
        manifest_path=root/'campaign.json'
        if manifest_path.is_file():
            definitions.append(manifest_path);definition=json.loads(manifest_path.read_text())
        else:
            _startup_source(record,root);definition=hybrid.campaign_definition(args)
        if definition.get('prompt_version')!='v10':raise ValueError('hybrid source is not V10')
        fresh_definition=hybrid.campaign_definition(args)
        if any(definition.get(key)!=value for key,value in fresh_definition.items()):
            raise ValueError('hybrid frozen native definition differs from its exact registered preflight')
        whole=[t.task_id for t in hybrid.build_tasks()]
        for task in hybrid.selected_tasks(args):
            path=hybrid.task_paths(root,task)[0]
            expected.append((task.task_id,[path],lambda path=path,task=task:hybrid.validate_game(path,task,definition)))
            known,unknown,complete=hybrid.usage_accounting(path.parent,task,definition)
            costs[task.task_id]=dict(known_api_cost_usd=known,unknown_usage_reserve_usd=unknown,cost_accounting_complete=complete)
    elif family in ('scripted-parents','fixed-shadow','arrivals','withdrawals','belief-probes','rationale-probes'):
        from scripts.experiments.control.probes import run_pnas_v10_controls as module
        _,argv=_module_options(record);args=module.arguments(argv)
        definition_path=root/'definition.json'
        if definition_path.is_file():
            definitions.append(definition_path);definition=json.loads(definition_path.read_text())
            args.base_url=definition['base_url']
        else:
            _startup_source(record,root);definition=None
        plan=module.preflight(args)
        if definition is None:definition=plan['definition']
        if definition!=plan['definition']:raise ValueError('control definition no longer matches registered native preflight')
        _,parents=module.input_manifest(args)
        all_args=__import__('copy').copy(args)
        all_args.shard_index=0;all_args.shard_count=1;all_args.task_ids_file=None
        whole=[row['task_id'] for row in module.preflight(all_args)['definition']['tasks']]
        for task in definition['tasks']:
            path=module.artifact_path(root,task)
            expected.append((task['task_id'],[path],lambda path=path,task=task:_control_valid(module,args,task,json.loads(path.read_text()),definition,parents)))
    else:
        _,argv=_module_options(record);args=local._parser().parse_args(argv)
        args.model_path=args.model_path or local._default_model_path(args.model)
        definition,tasks,model_root,revision=local.build_plan(args)
        definition_path=root/'definition.json'
        if definition_path.is_file():
            definitions.append(definition_path)
            if json.loads(definition_path.read_text())!=definition:
                raise ValueError('frozen V10 local definition differs from the immutable launch source')
        else:_startup_source(record,root)
        whole=[t.task_id for t in local._all_tasks(family,model,args.condition,args.campaign_tag)]
        if "smoke" in record.get("name","").split("-"):
            if family!="other-models" or len(tasks)!=1 or tasks[0].support!=1 or tasks[0].replicate!=1:
                raise ValueError("end-to-end smoke must select only registered support1/rep1")
            whole=[tasks[0].task_id]
        for task in tasks:
            path=local._paths(task,root)[0]
            expected.append((task.task_id,[path],lambda path=path,task=task:local._validate_task_artifact(path,task,model_key=model,
                tag=args.campaign_tag,definition_sha256=definition['definition_sha256'],campaign_id=definition['campaign_id'],model_revision=revision)))
    if 'smoke' in record.get('name','').split('-'):
        if family not in ('baseline','other-models') or len(expected)!=1 or 'support-01/rep-01' not in expected[0][0]:
            raise ValueError('smoke must select one baseline/model full-horizon support1/rep1 cell')
        whole=[expected[0][0]]
    return root,expected,set(whole),costs,definitions


def audit_sources(source_records,logical_campaign):
    if not os.environ.get('SLURM_JOB_ID'):raise ValueError('native audit requires CPU Slurm')
    rows={};expected_all=set();whole=None;inputs=[];terminal=[];roots=[];costs_by_root={};unexpected=[]
    identity=None
    for source_path in source_records:
        record=read_record(source_path)
        key=(record['family'],record['model'],record.get('condition'))
        if identity is None:identity=key
        if identity!=key:raise ValueError('a logical campaign must have one family/model/condition across all shards')
        terminal.append(terminal_job(record['job_id']))
        root,tasks,full,costs,definitions=source_tasks(record)
        if whole is None:whole=full
        if whole!=full:raise ValueError('source shards disagree about their full registered schedule')
        recovery_receipt=None;wave_ledger=None
        for value in record.get('argv',[]):
            if value.startswith('--export='):
                for setting in value.removeprefix('--export=').split(','):
                    if setting.startswith('AMOS_PNAS_V10_RECOVERY_RECEIPT='):recovery_receipt=Path(setting.split('=',1)[1])
                    if setting.startswith('AMOS_PNAS_V10_WAVE_LEDGER='):wave_ledger=Path(setting.split('=',1)[1])
        if recovery_receipt is not None:
            from .pnas_v10_policy import require_recovery_selection
            receipt=require_recovery_selection(recovery_receipt,ledger_path=wave_ledger,campaign_root=root,
                selected_ids=[task[0] for task in tasks],logical_campaign=f"{key[0]}/{key[1]}/{key[2] or 'baseline'}")
        roots.append(str(root));expected_all|={t[0] for t in tasks}
        inputs.append(dict(path=str(Path(source_path).resolve()),sha256=sha256(source_path),kind='submission_record'))
        for path in definitions:inputs.append(dict(path=str(path.resolve()),sha256=sha256(path),kind='native_definition'))
        expected_paths={str(path.resolve()) for _,paths,_ in tasks for path in paths}
        known=sum(row['known_api_cost_usd'] for row in costs.values());unknown=sum(row['unknown_usage_reserve_usd'] for row in costs.values())
        costs_by_root[str(root)]=dict(known_api_cost_usd=known,unknown_usage_reserve_usd=unknown)
        for path in sorted(root.rglob('*.json')):
            inputs.append(dict(path=str(path.resolve()),sha256=sha256(path),kind='preserved_artifact_or_journal'))
            try:value=json.loads(path.read_text())
            except (ValueError,OSError):continue
            # Child withdrawal branches are validated through their checkpoint hashes.
            if isinstance(value,dict) and 'rounds' in value and str(path.resolve()) not in expected_paths and record['family']!='withdrawals':
                unexpected.append(str(path.resolve()))
        for task_id,paths,validate in tasks:
            if task_id in rows and recovery_receipt is None:
                raise ValueError('task appears in multiple original shards without an audited recovery')
            existing=[path for path in paths if path.is_file()]
            attempt=dict(root=str(root),job_id=str(record['job_id']),paths=[str(p.resolve()) for p in existing])
            if not existing:attempt.update(status='missing')
            else:
                try:validate();attempt.update(status='valid')
                except Exception as exc:attempt.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            previous=rows.get(task_id)
            if previous is None:rows[task_id]={**attempt,'attempts':[attempt]}
            else:
                if previous['status']=='valid':
                    raise ValueError('a valid completion was replayed by a later attempt')
                attempts=previous['attempts']+[attempt]
                selected=attempt if attempt['status'] in ('valid','failed') else previous
                rows[task_id]={**selected,'attempts':attempts}
    if expected_all!=whole:raise ValueError('terminal audit must include every original shard of the logical campaign')
    canonical=f"{identity[0]}/{identity[1]}/{identity[2] or 'baseline'}"
    if logical_campaign!=canonical:raise ValueError(f'logical campaign identity is frozen as {canonical}')
    result=dict(schema_version='pnas_v10_native_terminal_audit_v1',logical_campaign=logical_campaign,
        native_validation=True,terminal_inputs=True,roots=roots,terminal_slurm=terminal,
        family=identity[0],model=identity[1],condition=identity[2],
        source_records=[str(Path(path).resolve()) for path in source_records],inputs=inputs,
        smoke=all('smoke' in read_record(path).get('name','').split('-') for path in source_records),
        expected_task_ids=sorted(expected_all),valid_task_ids=sorted(tid for tid,r in rows.items() if r['status']=='valid'),
        failed_task_ids=sorted(tid for tid,r in rows.items() if r['status']=='failed'),
        missing_task_ids=sorted(tid for tid,r in rows.items() if r['status']=='missing'),
        tasks=rows,costs_by_root=costs_by_root,unexpected_artifacts=unexpected)
    result['audit_sha256']=canonical_hash(result)
    return result


def verify_audit(path):
    path = str(Path(path).resolve())
    cache = _TERMINAL_SNAPSHOT.get()
    if cache is not None and path in cache:
        return copy.deepcopy(cache[path][1])
    saved=json.loads(Path(path).read_text())
    for record in saved['inputs']:
        if sha256(record['path'])!=record['sha256']:raise ValueError('native audit input changed')
    fresh=audit_sources(saved['source_records'],saved['logical_campaign'])
    if fresh!=saved:raise ValueError('fresh native audit disagrees with saved recovery audit')
    if cache is not None:
        cache[path] = (sha256(path), copy.deepcopy(fresh))
    return fresh


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    a=sub.add_parser('audit');a.add_argument('--source-record',type=Path,action='append',required=True)
    a.add_argument('--logical-campaign',required=True);a.add_argument('--output',type=Path,required=True)
    r=sub.add_parser('claim-recovery');r.add_argument('--audit',type=Path,required=True)
    r.add_argument('--logical-campaign',required=True);r.add_argument('--ledger',type=Path,required=True)
    r.add_argument('--new-root',type=Path,action='append',required=True);r.add_argument('--output',type=Path,required=True)
    t=sub.add_parser('settle');t.add_argument('--audit',type=Path,required=True);t.add_argument('--ledger',type=Path,required=True);t.add_argument('--output',type=Path,required=True)
    args=p.parse_args(argv)
    if args.mode=='audit':result=audit_sources(args.source_record,args.logical_campaign)
    elif args.mode=='settle':
        from .pnas_v9_policy import settle
        audit=verify_audit(args.audit)
        ledger=json.loads(args.ledger.read_text());result={}
        for root,costs in audit['costs_by_root'].items():
            if root in ledger['campaigns']:
                result[root]=settle(args.ledger,campaign_root=root,known=costs['known_api_cost_usd'],unknown=costs['unknown_usage_reserve_usd'],native_audit=args.audit)
    else:
        verify_audit(args.audit)
        result=claim_recovery(args.ledger,logical_campaign=args.logical_campaign,audit_path=args.audit,new_roots=args.new_root)
    if args.mode=='claim-recovery':
        write_exclusive(args.output.with_suffix('.task-ids.json'),result['task_ids'])
    write_exclusive(args.output,result);print(json.dumps(result,indent=2));return 0
if __name__=='__main__':raise SystemExit(main())
