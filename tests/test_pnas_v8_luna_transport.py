"""Exercise actual stdlib transport, timeout provenance and at-most-once failure."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from consensus_dynamics import experiment
from consensus_dynamics.validation import ValidationError
from scripts.experiments.pipelines import pnas_v8_controller as controller
from scripts.experiments.pipelines import run_pnas_individual_v8_luna as luna
from scripts.experiments.pipelines import submit_pnas_individual_v8 as planner


class Response:
    def __init__(self, ordinal): self.ordinal = ordinal
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self):
        return json.dumps({'id': f'fixture-{self.ordinal}', 'status': 'completed',
            'output': [{'type': 'message', 'content': [
                {'type': 'output_text', 'text': '{"action":"stay"}'}]}],
            'usage': {'input_tokens': 10, 'output_tokens': 1,
                'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 0}}}).encode()


class V8LunaTransportTests(unittest.TestCase):
    def definition(self, root, *, timeout=1800):
        tasks = luna.build_tasks('baseline', 'pnas-v8-transport-smoke-fixture', output_root=root)[:1]
        definition = luna.campaign_definition('baseline', tasks[0].campaign_tag, tasks,
            condition=None, memory_condition=None, output_root=root,
            max_cost_usd=.25, max_cost_per_game_usd=.25, timeout_seconds=timeout)
        return tasks, definition

    def test_timeout_changes_operational_definition_only(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'output'
            tasks, legacy = self.definition(root, timeout=None)
            _, shorter = self.definition(root, timeout=600)
            _, repaired = self.definition(root)
            self.assertFalse(root.exists())
            self.assertNotIn('api_transport', legacy['serving'])
            self.assertNotEqual(shorter['definition_sha256'], repaired['definition_sha256'])
            for key in ('tasks', 'task_sha256s', 'selected_tasks_sha256', 'protocol',
                        'protocol_id', 'prompt_fingerprints', 'schedule', 'pricing', 'cost'):
                self.assertEqual(legacy[key], repaired[key])
                self.assertEqual(shorter[key], repaired[key])
            self.assertEqual(repaired['serving']['api_transport'], luna.api_transport(1800))
            self.assertEqual(len(tasks), 1)
            for value in (0, -1, 1801, True, 600.0):
                with self.subTest(timeout=value), self.assertRaises(ValueError):
                    luna.api_transport(value)

    def test_public_planner_forwards_exact_timeout_to_preflight_and_submission(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as out:
            root = Path(td)/'absent'
            self.assertEqual(planner.main(['--stage', 'baseline', '--family', 'baseline',
                '--models', 'gpt-6-luna', '--smoke', '--campaign-tag', 'pnas-v8-transport-smoke-fixture',
                '--artifact-root', str(root), '--api-timeout-seconds', '1200', '--dry-run']), 0)
            job = json.loads(out.getvalue())['jobs'][0]
            for argv in (job['argv'], job['preflight_argv']):
                self.assertEqual(argv[argv.index('--timeout-seconds')+1], '1200')
            self.assertEqual(job['runtime_estimate']['api_transport'], luna.api_transport(1200))
            self.assertFalse(root.exists())

    def test_real_transport_full_game_records_timeout_and_native_audit_binds_it(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)/'output'
            tasks, definition = self.definition(root)
            calls = []
            lock = threading.Lock()
            def urlopen(request, *, timeout):
                with lock:
                    calls.append((timeout, json.loads(request.data)))
                    return Response(len(calls))
            luna._load_or_initialize_manifest(definition, root/'campaign.json', '999801')
            with patch.object(experiment.urllib.request, 'urlopen', side_effect=urlopen):
                luna.run_task(tasks[0], definition, 'fixture-only-key', job_id='999801')
            self.assertEqual(len(calls), 135)
            self.assertTrue(all(timeout == 1800 for timeout, _ in calls))
            self.assertTrue(all(payload['reasoning']['effort'] == 'medium' for _, payload in calls))
            self.assertTrue(all('seed' not in payload and 'temperature' not in payload for _, payload in calls))
            artifact = luna.validate_task_artifact(tasks[0], timeout_seconds=1800)
            self.assertEqual(len(artifact['rounds']), 16)
            self.assertEqual(artifact['config']['execution_metadata']['api_transport'], luna.api_transport(1800))
            with self.assertRaises(ValidationError):
                luna.validate_task_artifact(tasks[0], timeout_seconds=600)
            record = {'family': 'baseline', 'model': 'gpt-6-luna', 'condition': None,
                'name': 'pnas-v8-transport-smoke-fixture', 'output': str(root), 'job_id': '999801',
                'preflight_argv': ['python', '-m', 'scripts.experiments.pipelines.run_pnas_individual_v8_luna',
                    '--stage', 'baseline', '--campaign-tag', tasks[0].campaign_tag,
                    '--max-cost-usd', '.25', '--max-cost-per-game-usd', '.25',
                    '--output-root', str(root), '--task-cells', '1:1', '--timeout-seconds', '1800']}
            _, expected, _, _, _ = controller.source_tasks(record)
            self.assertEqual(len(expected), 1)
            expected[0][2]()
            journal_path = next(tasks[0].request_journal_dir.glob('*.json'))
            journal = json.loads(journal_path.read_text())
            journal['api_transport'] = luna.api_transport(600)
            journal_path.write_text(json.dumps(journal))
            with self.assertRaisesRegex(ValidationError, 'journal transport'):
                expected[0][2]()
            # Historical V8 definitions and artifacts remain auditable without
            # inventing transport metadata or changing any saved source bytes.
            _, legacy = self.definition(root, timeout=None)
            (root/'campaign.json').write_text(json.dumps(legacy))
            artifact['config']['execution_metadata'].pop('api_transport')
            tasks[0].output_path.write_text(json.dumps(artifact))
            for path in tasks[0].request_journal_dir.glob('*.json'):
                row = json.loads(path.read_text())
                row.pop('api_transport')
                path.write_text(json.dumps(row))
            _, historical_expected, _, _, _ = controller.source_tasks(record)
            historical_expected[0][2]()

    def test_socket_timeout_keeps_uncertain_journal_and_never_resends(self):
        with tempfile.TemporaryDirectory() as td:
            tasks, definition = self.definition(Path(td)/'output')
            task = tasks[0]
            client = luna.JournaledRecordingLunaResponsesClient('fixture-only-key', model=luna.MODEL_ID,
                task=task, timeout_seconds=1800, max_retries=0)
            call = dict(agent_index=1, instructions='fixture', prompt='fixture',
                previous_response_id=None, round_number=1)
            with patch.object(experiment.urllib.request, 'urlopen', side_effect=TimeoutError('fixture read timeout')) as send:
                with self.assertRaisesRegex(experiment.ExperimentError, 'read timeout'):
                    client.create_agent_action(**call)
                second = luna.JournaledRecordingLunaResponsesClient('fixture-only-key', model=luna.MODEL_ID,
                    task=task, timeout_seconds=1800, max_retries=0)
                with self.assertRaises(FileExistsError):
                    second.create_agent_action(**call)
                self.assertEqual(send.call_count, 1)
                self.assertEqual(send.call_args.kwargs['timeout'], 1800)
            journal = json.loads(luna._request_journal_path(task, 1, 1).read_text())
            self.assertEqual(journal['status'], 'started')
            self.assertEqual(journal['automatic_retries'], 0)
            self.assertEqual(journal['api_transport'], luna.api_transport(1800))
            self.assertNotIn('usage', journal)
            _, known, unknown, complete = luna._task_cost(task)
            self.assertEqual(known, 0)
            self.assertEqual(unknown, .25)
            self.assertFalse(complete)

    def test_mismatched_runtime_rejected_before_task_journal(self):
        with tempfile.TemporaryDirectory() as td:
            tasks, definition = self.definition(Path(td)/'output')
            with self.assertRaisesRegex(ValueError, 'runtime timeout'):
                luna.run_task(tasks[0], definition, 'fixture-only-key', timeout_seconds=600)
            self.assertFalse(tasks[0].task_journal_path.exists())


if __name__ == '__main__':
    unittest.main()
