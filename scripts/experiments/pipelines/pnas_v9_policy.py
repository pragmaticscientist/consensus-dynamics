"""Shared launch, budget, and recovery policy for the V10 reproduction."""
from __future__ import annotations
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

BUCKET_CAPS = {'main-baseline':25.0,'clues':30.0,'hybrid':80.0}
TOTAL_CAP_USD = 135.0
RESPONSE_PLAN = {
    'schema_version':'pnas_v9_response_plan_v1',
    'owner_authorized':False,
    'api_budget_authorized':False,
    'approval_record':None,
    'pending_after_seconds':10800,
    'pending_action':'notify_and_wait',
    'normal_updates':'combined_milestones_only',
    'unchanged_hourly_chat':False,
    'healthy_isolated_game_errors':'continue',
    'outage_or_budget_stop':'stop_admission_and_investigate',
    'startup_or_resource_failure':'preserve_investigate_one_audited_recovery_if_feasible',
    'unexpected_artifact':'report_and_block',
    'terminal_native_validated':'heavy_fits_and_simulations_on_cpu_slurm_plots_local_or_login',
    'terminal_incomplete':'close_watchers_and_report_honest_coverage',
    'recovery_batches_per_logical_campaign':1,
    'recovery_scope':'terminal_native_audited_failed_or_missing_across_all_shards',
    'recovery_roots':'fresh',
    'valid_replays':False,
    'request_resends':False,
    'setting_changes':False,
    'ablations':'approved_v9_frozen_wording_after_main_figures',
    'execution_order':'figures1_and2_parallel_independent_figure3_then4_to5_then_supplements',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def validate_response_plan(path, *, requires_api=False):
    """Accept an explicit V10 launch authorization with the frozen response rules."""
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    operational = {k: v for k, v in RESPONSE_PLAN.items()
                   if k not in ('owner_authorized', 'api_budget_authorized', 'approval_record')}
    if ({k: value.get(k) for k in operational} != operational
            or set(value) != set(RESPONSE_PLAN) or value.get('owner_authorized') is not True):
        raise ValueError('launch requires the explicit approved V9 response plan')
    approval = value.get('approval_record')
    if not isinstance(approval, dict) or set(approval) != {'path', 'sha256'}:
        raise ValueError('V9 response plan requires its new hash-bound owner approval record')
    record_path = Path(approval['path']).resolve()
    if not record_path.is_file() or sha256(record_path) != approval['sha256']:
        raise ValueError('V9 owner approval record is absent or changed')
    record = json.loads(record_path.read_text())
    if record.get('prompt_version') != 'v10' or record.get('launch_authorized') is not True:
        raise ValueError('historical approval cannot authorize the new V9 launch')
    if requires_api and (value.get('api_budget_authorized') is not True
            or record.get('api_spend_authorized') is not True
            or record.get('api_bucket_caps_usd') != BUCKET_CAPS
            or record.get('total_api_cap_usd') != TOTAL_CAP_USD):
        raise ValueError('fresh V9 API spending requires its own approved policy')
    return {'path': str(path), 'sha256': sha256(path)}


def write_exclusive(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')


@contextmanager
def locked_ledger(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(path.suffix+'.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        ledger=json.loads(path.read_text()) if path.exists() else {
            'schema_version':'pnas_v9_wave_ledger_v1','bucket_caps_usd':BUCKET_CAPS,
            'total_cap_usd':TOTAL_CAP_USD,'campaigns':{},'recovery_batches':{}}
        if ledger.get('schema_version') != 'pnas_v9_wave_ledger_v1' or ledger.get('bucket_caps_usd')!=BUCKET_CAPS or ledger.get('total_cap_usd')!=TOTAL_CAP_USD:
            raise ValueError('V9 wave ledger has incompatible ceilings')
        yield ledger
        temporary=path.with_suffix(path.suffix+f'.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(ledger,indent=2)+'\n');os.replace(temporary,path)


def budget_totals(ledger):
    result={bucket:0.0 for bucket in BUCKET_CAPS}
    for record in ledger['campaigns'].values():
        components=[float(record.get(key,0)) for key in ('known_api_cost_usd','unknown_usage_reserve_usd','unattempted_reservation_usd')]
        if any(not math.isfinite(value) or value<0 for value in components):raise ValueError("invalid cumulative API component")
        charge=sum(components)
        if not math.isfinite(charge) or charge<0:raise ValueError('invalid cumulative API charge')
        result[record['bucket']]+=charge
    if any(result[b]>BUCKET_CAPS[b]+1e-9 for b in result) or sum(result.values())>TOTAL_CAP_USD+1e-9:
        raise ValueError('cumulative known, unknown, and outstanding reservations exceed V9 ceilings')
    return {**result,'total':sum(result.values())}


FIGURE5_HYBRID_BUDGET_PROFILE = "pnas_v9_figure5_nine_supports_serial_cap80_v1"


def hybrid_reservation(games, per_game_cap, campaign_cap):
    """Only the full revised serial campaign may reserve its enforced hard cap.

    Every admission reserves one entire game cap before starting that game.
    The runner stops on unknown usage; only one game is in flight. Selected
    recoveries and all other native API families keep sum-of-game-cap reserves.
    """
    if games == 360 and per_game_cap == .25 and campaign_cap == 80:
        return 80.0, FIGURE5_HYBRID_BUDGET_PROFILE
    amount = games * per_game_cap
    if campaign_cap + 1e-12 < amount:
        raise ValueError("API ceiling must cover the selected at-most-once reservation")
    return amount, None


def reserve(path, *, campaign_root, logical_campaign, bucket, games, per_game_cap=.25,
            campaign_cap=None, budget_profile=None):
    if bucket not in BUCKET_CAPS or type(games) is not int or games<1 or per_game_cap!=.25:
        raise ValueError('invalid approved V9 API reservation')
    amount=games*per_game_cap
    if budget_profile is not None:
        if (budget_profile != FIGURE5_HYBRID_BUDGET_PROFILE or bucket != 'hybrid'
                or logical_campaign != 'gemma-luna-mixtures/gemma4-31b/baseline'
                or hybrid_reservation(games, per_game_cap, campaign_cap) != (80.0, budget_profile)):
            raise ValueError('scoped hybrid reservation requires its exact serial nine-support campaign')
        amount=80.0
    elif campaign_cap is not None:
        raise ValueError('bounded reservation requires the registered native budget profile')
    root=str(Path(campaign_root).resolve())
    with locked_ledger(path) as ledger:
        record=dict(bucket=bucket,logical_campaign=logical_campaign,root=root,
            unattempted_reservation_usd=amount,known_api_cost_usd=0,
            unknown_usage_reserve_usd=0,status='reserved')
        if budget_profile is not None:
            record.update(budget_profile=budget_profile,hard_campaign_cap_usd=campaign_cap,games=games,per_game_cap_usd=per_game_cap)
        previous=ledger['campaigns'].get(root)
        if previous is not None:
            if previous!=record:raise ValueError('campaign reservation already consumed or differs')
            return budget_totals(ledger)
        ledger['campaigns'][root]=record
        return budget_totals(ledger)


def settle(path, *, campaign_root, known, unknown, native_audit):
    if not all(math.isfinite(v) and v>=0 for v in (known,unknown)):
        raise ValueError('nonnegative finite settled API costs required')
    from .pnas_v10_controller import verify_audit
    audit=verify_audit(native_audit)
    if audit.get('native_validation') is not True or audit.get('terminal_inputs') is not True or audit.get('unexpected_artifacts'):
        raise ValueError('settlement requires terminal native audit; uncertainty remains reserved')
    root=str(Path(campaign_root).resolve())
    with locked_ledger(path) as ledger:
        record=ledger['campaigns'][root]
        audited=audit.get('costs_by_root',{}).get(root)
        if (audit.get('logical_campaign')!=record['logical_campaign'] or audited is None
                or known!=audited['known_api_cost_usd'] or unknown!=audited['unknown_usage_reserve_usd']):
            raise ValueError('settlement costs/root/logical campaign differ from native audit')
        if known+unknown>record['unattempted_reservation_usd']+record['known_api_cost_usd']+record['unknown_usage_reserve_usd']+1e-9:
            raise ValueError('native costs exceed the previously authorized reservation')
        record.update(known_api_cost_usd=known,unknown_usage_reserve_usd=unknown,
            unattempted_reservation_usd=0,status='terminal',native_audit_sha256=sha256(native_audit))
        return budget_totals(ledger)


def claim_recovery(path, *, logical_campaign, audit_path, new_roots, root_task_ids=None):
    from .pnas_v10_controller import verify_audit
    audit=verify_audit(audit_path)
    if (audit.get('native_validation') is not True or audit.get('terminal_inputs') is not True
            or audit.get('logical_campaign')!=logical_campaign
            or audit.get('unexpected_artifacts')):
        raise ValueError('recovery requires exact terminal native audit without unexpected artifacts')
    expected=set(audit['expected_task_ids']);valid=set(audit['valid_task_ids'])
    selected=set(audit['failed_task_ids'])|set(audit['missing_task_ids'])
    if not selected or selected&valid or valid|selected!=expected:
        raise ValueError('recovery must select exactly failed/missing cells, excluding every valid cell')
    roots=[str(Path(root).resolve()) for root in new_roots]
    if not roots or len(set(roots))!=len(roots) or any(Path(root).exists() for root in roots):
        raise ValueError('recovery requires distinct fresh output roots')
    partitions = None
    if root_task_ids is not None:
        partitions = canonical_recovery_partitions(roots, root_task_ids, selected)
    with locked_ledger(path) as ledger:
        if logical_campaign in ledger['recovery_batches']:
            raise ValueError('the single recovery batch for this logical campaign is already consumed')
        receipt=dict(logical_campaign=logical_campaign,audit_path=str(Path(audit_path).resolve()),
            audit_sha256=sha256(audit_path),task_ids=sorted(selected),roots=roots,
            at_most_once=True,all_shards_included=True,status='claimed_before_submission')
        if partitions is not None:receipt['root_task_ids']=partitions
        ledger['recovery_batches'][logical_campaign]=receipt
        return receipt


def canonical_recovery_partitions(roots, partitions, selected):
    """A single batch may partition its exact audited gaps across fresh roots."""
    if not isinstance(partitions, dict):raise ValueError('recovery partitions must map roots to task IDs')
    canonical={}
    seen=set()
    for root, ids in partitions.items():
        normalized=str(Path(root).resolve())
        if normalized in canonical or not isinstance(ids,list) or not ids or any(not isinstance(t,str) for t in ids):
            raise ValueError('recovery partitions require distinct roots and nonempty task ID lists')
        tasks=set(ids)
        if len(tasks)!=len(ids) or tasks&seen:raise ValueError('recovery partitions overlap or duplicate task IDs')
        canonical[normalized]=sorted(tasks);seen.update(tasks)
    if set(canonical)!=set(roots) or seen!=set(selected):
        raise ValueError('recovery partitions must cover every claimed root and exactly all audited gaps')
    return {root:canonical[root] for root in sorted(canonical)}


def recovery_ids_for_root(receipt, campaign_root):
    root=str(Path(campaign_root).resolve())
    if root not in receipt['roots']:raise ValueError('recovery root is outside its consumed batch')
    if 'root_task_ids' not in receipt:return receipt['task_ids']
    mapping=canonical_recovery_partitions(receipt['roots'],receipt['root_task_ids'],receipt['task_ids'])
    if mapping!=receipt['root_task_ids']:raise ValueError('recovery partition is not canonical')
    return mapping[root]


def monitoring_action(event, *, pending_seconds=0):
    if event=='pending':return 'notify_and_wait' if pending_seconds>=10800 else 'wait'
    if event=='unchanged':return 'wait'
    if event=='milestone':return 'combined_milestone_update'
    if event=='isolated_error_healthy':return 'continue'
    if event in ('outage','budget_stop','stall'):return 'stop_admission_and_investigate'
    if event in ('startup_failure','resource_failure'):return 'preserve_investigate_recovery_gate'
    if event=='unexpected_artifact':return 'report_and_block'
    if event=='terminal_validated':return 'cpu_fit_plot_then_close_watcher'
    if event=='terminal_incomplete':return 'report_exact_coverage_then_close_watcher'
    raise ValueError('unregistered V9 watcher event')


def require_reservation(path, *, campaign_root, bucket, games, logical_campaign=None, campaign_cap=None, budget_profile=None):
    if path is None:
        raise ValueError('live V9 API work requires its shared AMOS_PNAS_V9_WAVE_LEDGER reservation')
    ledger=json.loads(Path(path).read_text())
    budget_totals(ledger)
    record=ledger['campaigns'].get(str(Path(campaign_root).resolve()))
    amount=games*.25
    if budget_profile is not None:
        amount,profile=hybrid_reservation(games,.25,campaign_cap)
        if (profile!=budget_profile or record is None or record.get('budget_profile')!=profile
                or record.get('hard_campaign_cap_usd')!=campaign_cap or record.get('games')!=games):
            raise ValueError('scoped native hybrid reservation does not bind this exact campaign cap')
    if (record is None or record.get('bucket')!=bucket or record.get('status')!='reserved'
            or logical_campaign is not None and record.get('logical_campaign')!=logical_campaign
            or record.get('unattempted_reservation_usd')!=amount):
        raise ValueError('exact V9 API campaign reservation is missing or already settled')


def require_recovery_selection(receipt_path, *, ledger_path, campaign_root, selected_ids, logical_campaign):
    if receipt_path is None or ledger_path is None:
        raise ValueError('selected V9 recovery requires the consumed audited batch receipt and shared ledger')
    receipt=json.loads(Path(receipt_path).read_text())
    ledger=json.loads(Path(ledger_path).read_text())
    if receipt.get('logical_campaign')!=logical_campaign or ledger['recovery_batches'].get(logical_campaign)!=receipt:
        raise ValueError('recovery receipt differs from the single consumed ledger batch')
    expected_ids=recovery_ids_for_root(receipt,campaign_root)
    if len(selected_ids)!=len(set(selected_ids)) or set(selected_ids)!=set(expected_ids):
        raise ValueError('recovery root or task selection differs from its consumed native-audited batch')
    from .pnas_v10_controller import verify_audit
    audit=verify_audit(receipt['audit_path'])
    if sha256(receipt['audit_path'])!=receipt['audit_sha256']:
        raise ValueError('recovery audit changed after batch admission')
    return receipt
