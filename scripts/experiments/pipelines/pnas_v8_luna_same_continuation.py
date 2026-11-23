"""The single, hash-bound 9 November owner exception for Luna SAME's 35 gaps.

This is not a configurable recovery-limit override. The first claim stays intact.
Only this exact decision and terminal inventory admit one fresh attempt per gap.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from . import pnas_v8_policy as policy

CONTINUATION_ID = 'figure4-luna-same-owner-20261109'
SCHEMA = 'pnas_v8_luna_same_owner_continuation_v1'
LOGICAL = 'clues/gpt-6-luna/v8_same_model'
OWNER_SHA = '94b74c6f7344d3d0f88f3b0067422356eea9aa9d660fac2e1be54feeb36a395e'
AUDIT_SHA = 'cca3b97c37350c164b81d681833b1017d4170bbab8e05f872f55eedde4e39481'
FIRST_RECEIPT_SHA = '9168526b783fd1b5b2b6f7a234f204f9b4f33ea66ee9f68349182e545eeb0cc2'
OPS = 'vllm-logs/pnas-v8-implementation'


def references(root):
    root = Path(root).resolve()
    return {
        'owner_decision': root / OPS / 'owner-luna-same-continuation-20261109.json',
        'audit': root / OPS / 'figure4-recovery-20261108/gpt-6-luna-v8_same_model-union-native.json',
        'first_receipt': root / OPS / 'figure4-recovery-20261108/preparation-r1/gpt-6-luna-v8_same_model-recovery-claim.json',
    }


def authority(root, ledger):
    refs = references(root)
    for key, expected in [('owner_decision', OWNER_SHA), ('audit', AUDIT_SHA),
                          ('first_receipt', FIRST_RECEIPT_SHA)]:
        if policy.sha256(refs[key]) != expected:
            raise ValueError(f'exact Luna SAME {key} bytes changed')
    first = json.loads(refs['first_receipt'].read_text())
    if ledger['recovery_batches'].get(LOGICAL) != first:
        raise ValueError('original single-batch ledger claim changed')
    return refs, first


def exact_gaps(audit):
    gaps = set(audit['failed_task_ids']) | set(audit['missing_task_ids'])
    valid = set(audit['valid_task_ids'])
    if (audit.get('logical_campaign') != LOGICAL or not audit.get('native_validation')
            or not audit.get('terminal_inputs') or audit.get('unexpected_artifacts')
            or len(gaps) != 35 or len(valid) != 5 or gaps & valid
            or gaps | valid != set(audit['expected_task_ids'])
            or len(audit['expected_task_ids']) != 40):
        raise ValueError('owner exception requires exactly the audited 35 gaps and five valid games')
    return sorted(gaps)


def claim(root, ledger_path, root_task_ids):
    from .pnas_v8_controller import verify_audit
    ledger = json.loads(Path(ledger_path).read_text())
    refs, first = authority(root, ledger)
    audit = verify_audit(refs['audit'])
    gaps = exact_gaps(audit)
    roots = sorted(str(Path(path).resolve()) for path in root_task_ids)
    partitions = policy.canonical_recovery_partitions(roots, root_task_ids, gaps)
    if len(roots) != 35 or any(len(ids) != 1 for ids in partitions.values()):
        raise ValueError('this continuation requires 35 independent singleton campaign roots')
    for target, ids in partitions.items():
        support, rep = cell(ids[0])
        if target != str(output_root(root, support, rep)) or Path(target).exists():
            raise ValueError('continuation must use its exact fresh cell-specific root')
    receipt = dict(schema_version=SCHEMA, continuation_id=CONTINUATION_ID,
        logical_campaign=LOGICAL, research_root=str(Path(root).resolve()),
        audit_path=str(refs['audit']), audit_sha256=AUDIT_SHA,
        owner_decision_path=str(refs['owner_decision']), owner_decision_sha256=OWNER_SHA,
        first_receipt_path=str(refs['first_receipt']), first_receipt_sha256=FIRST_RECEIPT_SHA,
        first_claim_sha256=policy.canonical_hash(first), task_ids=gaps, roots=roots,
        root_task_ids=partitions, at_most_once=True, all_shards_included=True,
        status='claimed_before_submission', maximum_reservation_usd=8.75)
    with policy.locked_ledger(ledger_path) as current:
        authority(root, current)
        claims = current.setdefault('owner_authorized_continuations', {})
        if CONTINUATION_ID in claims:
            raise ValueError('the one additional Luna SAME owner continuation is already consumed')
        if any(target in current['campaigns'] or Path(target).exists() for target in roots):
            raise ValueError('fresh continuation roots already exist or are reserved')
        claims[CONTINUATION_ID] = receipt
        for target in roots:
            current['campaigns'][target] = dict(bucket='clues', logical_campaign=LOGICAL,
                root=target, unattempted_reservation_usd=.25, known_api_cost_usd=0,
                unknown_usage_reserve_usd=0, status='reserved')
        policy.budget_totals(current)
    return receipt


def require_claim(receipt, ledger):
    if (receipt.get('schema_version') != SCHEMA or receipt.get('continuation_id') != CONTINUATION_ID
            or receipt.get('logical_campaign') != LOGICAL
            or ledger.get('owner_authorized_continuations', {}).get(CONTINUATION_ID) != receipt):
        raise ValueError('receipt differs from the exact consumed owner continuation')
    refs, first = authority(receipt['research_root'], ledger)
    gaps = exact_gaps(json.loads(refs['audit'].read_text()))
    if receipt.get('task_ids') != gaps or receipt.get('maximum_reservation_usd') != 8.75:
        raise ValueError('owner continuation gap set or reservation changed')
    mapping = policy.canonical_recovery_partitions(receipt['roots'], receipt['root_task_ids'], gaps)
    if len(mapping) != 35 or any(len(ids) != 1 or target != str(output_root(receipt['research_root'], *cell(ids[0])))
                                 for target, ids in mapping.items()):
        raise ValueError('owner continuation singleton partition changed')
    if (receipt.get('owner_decision_path') != str(refs['owner_decision'])
            or receipt.get('owner_decision_sha256') != OWNER_SHA
            or receipt.get('audit_path') != str(refs['audit']) or receipt.get('audit_sha256') != AUDIT_SHA
            or receipt.get('first_receipt_path') != str(refs['first_receipt'])
            or receipt.get('first_receipt_sha256') != FIRST_RECEIPT_SHA
            or receipt.get('first_claim_sha256') != policy.canonical_hash(first)):
        raise ValueError('owner authority, native inventory, or immutable first claim differs')


def settle_all(ledger_path, receipt_path, audit_path):
    """Native-verify once, then atomically settle only this continuation's roots."""
    from .pnas_v8_controller import terminal_audit_snapshot, verify_audit
    receipt = json.loads(Path(receipt_path).read_text())
    with terminal_audit_snapshot():
        audit = verify_audit(audit_path)
    if (audit.get('logical_campaign') != LOGICAL or audit.get('unexpected_artifacts')
            or not audit.get('terminal_inputs') or not audit.get('native_validation')):
        raise ValueError('continuation settlement requires a terminal complete native inventory')
    audit_hash = policy.sha256(audit_path)
    with policy.locked_ledger(ledger_path) as ledger:
        require_claim(receipt, ledger)
        settlements = ledger.setdefault('owner_continuation_settlements', {})
        if CONTINUATION_ID in settlements:
            raise ValueError('this continuation settlement was already consumed')
        for target in receipt['roots']:
            record = ledger['campaigns'][target]
            cost = audit['costs_by_root'].get(target)
            if (cost is None or record.get('status') != 'reserved'
                    or record.get('logical_campaign') != LOGICAL or record.get('bucket') != 'clues'
                    or record.get('unattempted_reservation_usd') != .25
                    or record.get('known_api_cost_usd') != 0 or record.get('unknown_usage_reserve_usd') != 0
                    or any(not isinstance(cost.get(key), (int, float)) or not math.isfinite(cost[key]) or cost[key] < 0
                           for key in ('known_api_cost_usd', 'unknown_usage_reserve_usd'))
                    or sum(cost.values()) > .25 + 1e-9):
                raise ValueError('fresh root costs or reservation differ from the native terminal inventory')
        for target in receipt['roots']:
            ledger['campaigns'][target].update(**audit['costs_by_root'][target],
                unattempted_reservation_usd=0, status='terminal', native_audit_sha256=audit_hash)
        settlements[CONTINUATION_ID] = dict(native_audit_path=str(Path(audit_path).resolve()),
            native_audit_sha256=audit_hash, roots=receipt['roots'])
        return policy.budget_totals(ledger)


def cell(task_id):
    support, rep = task_id.split('/')
    return int(support.removeprefix('support-')), int(rep.removeprefix('rep-'))


def campaign_tag(support, rep):
    return f'pnas-v8-fig4-same-owner-cont-20261109-s{support:02d}-r{rep:02d}'


def output_root(root, support, rep):
    return Path(root).resolve() / 'results/pnas_individual_v8_v1' / campaign_tag(support, rep) / 'clues/v8_same_model/gpt-6-luna'
