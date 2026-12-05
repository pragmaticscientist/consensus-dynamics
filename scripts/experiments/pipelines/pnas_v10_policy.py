"""Native V10 local all-supports recovery; shared ledger mechanics retain V9 guards."""
from __future__ import annotations
import json
from pathlib import Path
from .pnas_v9_policy import (
    locked_ledger, sha256, canonical_recovery_partitions, recovery_ids_for_root,
)

def claim_recovery(path, *, logical_campaign, audit_path, new_roots, root_task_ids=None):
    from .pnas_v10_controller import verify_audit
    audit=verify_audit(audit_path)
    if (audit.get('schema_version') != 'pnas_v10_native_terminal_audit_v1'
            or audit.get('family') != 'all-supports' or audit.get('model') != 'gemma4-31b'
            or audit.get('condition') is not None
            or audit.get('native_validation') is not True or audit.get('terminal_inputs') is not True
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



def require_recovery_selection(receipt_path, *, ledger_path, campaign_root, selected_ids, logical_campaign):
    if receipt_path is None or ledger_path is None:
        raise ValueError('selected V10 recovery requires consumed audited batch receipt and shared ledger')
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
    gaps=set(audit['failed_task_ids'])|set(audit['missing_task_ids'])
    valid=set(audit['valid_task_ids']);expected=set(audit['expected_task_ids'])
    if (audit.get('schema_version')!='pnas_v10_native_terminal_audit_v1'
            or audit.get('family')!='all-supports' or audit.get('model')!='gemma4-31b'
            or audit.get('condition') is not None or audit.get('logical_campaign')!=logical_campaign
            or not audit.get('native_validation') or not audit.get('terminal_inputs')
            or audit.get('unexpected_artifacts') or set(receipt['task_ids'])!=gaps
            or gaps&valid or gaps|valid!=expected):
        raise ValueError('V10 recovery receipt differs from its exact native terminal failed/missing union')
    return receipt
