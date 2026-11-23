"""Recovered baseline parents require native forty-cell unions and retained costs."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.experiments.pipelines import pnas_v8_controller as controller
from scripts.experiments.pipelines import run_pnas_individual_v8_luna as luna


class BaselineUnionTests(unittest.TestCase):
    def fixture(self, root):
        output = root / 'baseline'
        tasks = luna.build_tasks('baseline', 'pnas-v8-ledger-unit', output_root=output)
        definition = luna.campaign_definition('baseline', tasks[0].campaign_tag, tasks,
            condition=None, memory_condition=None, output_root=output,
            max_cost_usd=10, max_cost_per_game_usd=.25, timeout_seconds=1800)
        manifest = luna.manifest_template(definition)
        for row in manifest['outcomes']:
            row.update(status='complete', known_api_cost_usd=.01,
                unknown_usage_reserve_usd=0., estimated_api_cost_usd=.01,
                cost_accounting_complete=True)
        luna._finalize_manifest(manifest, finished=True)
        manifest_path = output / 'campaign.json'
        luna._atomic_json(manifest_path, manifest)
        ledger_root = root / 'ledger'
        luna._update_baseline_ledger(ledger_root, manifest, manifest_path,
            initial_tag=tasks[0].campaign_tag)
        ledger = json.loads(luna.ledger_path(ledger_root).read_text())
        ids = [f'support-{s:02d}/rep-{r:02d}' for s in range(1, 5) for r in range(1, 11)]
        audit = dict(schema_version='pnas_v8_native_terminal_audit_v1',
            logical_campaign='baseline/gpt-6-luna/baseline', family='baseline',
            model='gpt-6-luna', condition=None, native_validation=True,
            terminal_inputs=True, smoke=False, failed_task_ids=[], missing_task_ids=[],
            unexpected_artifacts=[], expected_task_ids=ids, valid_task_ids=ids,
            tasks={tid:dict(status='valid', attempts=[dict(status='valid')]) for tid in ids},
            inputs=[dict(path=str(manifest_path.resolve()), kind='native_definition',
                sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())],
            roots=['original', 'recovery'], source_records=['receipt-original', 'receipt-recovery'],
            costs_by_root={'original':dict(known_api_cost_usd=.4, unknown_usage_reserve_usd=.2),
                'recovery':dict(known_api_cost_usd=.1, unknown_usage_reserve_usd=0.)},
            audit_sha256='a'*64)
        audit_path = root / 'native-union.json'
        audit_path.write_text(json.dumps(audit))
        return ledger_root, ledger, audit_path, audit, manifest_path

    def union_ledger(self, ledger_root, ledger, audit_path):
        row = ledger['campaigns']['baseline']
        row.update(native_union=dict(path=str(audit_path),
            sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest()),
            known_api_cost_usd=.5, unknown_usage_reserve_usd=.2,
            budget_consumed_usd=.7, cost_accounting_complete=False)
        luna._atomic_json(luna.ledger_path(ledger_root), ledger)

    def test_legacy_single_manifest_parent_remains_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            root, ledger, _, _, _ = self.fixture(Path(td))
            source = luna._load_baseline_source(root)
            self.assertNotIn('native_union', source)
            self.assertNotIn('native_union', luna._baseline_parent_record(source))
            self.assertAlmostEqual(source['baseline']['budget_consumed_usd'], .4)

    def test_union_fills_unattempted_parent_without_changing_old_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root, ledger, audit_path, audit, manifest_path = self.fixture(Path(td))
            # A single manifest may have missing tasks; the native union supplies them.
            manifest = json.loads(manifest_path.read_text())
            manifest['outcomes'][0]['status'] = 'unattempted'
            luna._atomic_json(manifest_path, manifest)
            audit['inputs'][0]['sha256'] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            audit_path.write_text(json.dumps(audit))
            old_bytes = manifest_path.read_bytes()
            self.union_ledger(root, ledger, audit_path)
            with patch.object(controller, 'verify_audit', return_value=audit):
                source = luna._load_baseline_source(root)
            self.assertEqual(source['baseline']['unknown_usage_reserve_usd'], .2)
            self.assertEqual(source['baseline']['budget_consumed_usd'], .7)
            self.assertEqual(luna._baseline_parent_record(source)['native_union']['source_records'],
                ['receipt-original', 'receipt-recovery'])
            self.assertEqual(manifest_path.read_bytes(), old_bytes)

    def test_wrong_missing_duplicate_or_replayed_cells_are_rejected(self):
        mutations = [
            lambda a: a.update(model='gpt-5.6-luna'),
            lambda a: a['valid_task_ids'].pop(),
            lambda a: a['valid_task_ids'].__setitem__(0, a['valid_task_ids'][1]),
            lambda a: a['expected_task_ids'].__setitem__(0, 'support-05/rep-01'),
            lambda a: a['tasks'].pop('support-01/rep-01'),
            lambda a: a['tasks']['support-01/rep-01']['attempts'].append(dict(status='valid')),
            lambda a: a['failed_task_ids'].append('support-01/rep-01'),
            lambda a: a['inputs'][0].update(sha256='b'*64),
            lambda a: a['roots'].append('original'),
            lambda a: a['costs_by_root']['original'].update(unknown_usage_reserve_usd=0.),
        ]
        with tempfile.TemporaryDirectory() as td:
            root, ledger, audit_path, audit, _ = self.fixture(Path(td))
            self.union_ledger(root, ledger, audit_path)
            for i, mutate in enumerate(mutations):
                candidate = copy.deepcopy(audit); mutate(candidate)
                with self.subTest(case=i), patch.object(controller, 'verify_audit', return_value=candidate):
                    with self.assertRaises(ValueError):luna._load_baseline_source(root)

    def test_changed_audit_hash_is_rejected_before_native_read(self):
        with tempfile.TemporaryDirectory() as td:
            root, ledger, audit_path, _, _ = self.fixture(Path(td))
            self.union_ledger(root, ledger, audit_path)
            audit_path.write_text(audit_path.read_text() + '\n')
            with patch.object(controller, 'verify_audit') as verify:
                with self.assertRaisesRegex(ValueError, 'source hash'):luna._load_baseline_source(root)
                verify.assert_not_called()

    def test_native_verification_failure_is_never_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            root, ledger, audit_path, _, _ = self.fixture(Path(td))
            self.union_ledger(root, ledger, audit_path)
            with patch.object(controller, 'verify_audit', side_effect=ValueError('native input changed')):
                with self.assertRaisesRegex(ValueError, 'native input changed'):luna._load_baseline_source(root)


if __name__ == '__main__':unittest.main()
