"""Native shared-grid runtime bindings distinguish scientific/serving workloads."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from consensus_dynamics import pnas_individual_v8 as v8
from scripts.experiments.pipelines import run_pnas_individual_v8_local as local
from scripts.experiments.pipelines import submit_pnas_individual_v8 as planner
from tests.test_pnas_v8_runtime import snapshot


class BaselineRuntimeBindingTests(unittest.TestCase):
    def test_native_definition_is_job_independent_and_binds_exact_workload(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            args = local._runner_args(model_key='gemma4-31b', model_path=snapshot(root,'gemma4-31b'),
                base_url='http://127.0.0.1:18000/v1', output_root=root/'output',job_id='100',
                campaign_id='pnas-v8-baseline-binding',family='baseline',condition=None)
            runner = local.shared_runner()
            tasks = runner.select_task_cells(runner.build_tasks(campaign_design=v8.BASELINE_DESIGN),'4:6,4:7,4:8,4:9,4:10')
            with patch.object(runner.importlib.metadata,'version',return_value='0.26.0'):
                original = runner.v8_preflight_definition(args,tasks)
                changed = copy.copy(args);changed.job_id='101';changed.base_url='http://127.0.0.1:19000/v1'
                self.assertEqual(original,runner.v8_preflight_definition(changed,tasks))
                self.assertEqual(len(original['tasks']),5)
                self.assertNotEqual(v8.fingerprint(original),v8.fingerprint(runner.v8_preflight_definition(args,tasks[:-1])))
                for key,value in [('max_parallel_games',1),('max_output_tokens',2048),
                                  ('output_dir',root/'different'),('thinking_token_budget',1024)]:
                    changed = copy.copy(args);setattr(changed,key,value)
                    self.assertNotEqual(v8.fingerprint(original),v8.fingerprint(runner.v8_preflight_definition(changed,tasks)),key)
                args.prompt_version='v7'
                with self.assertRaisesRegex(ValueError,'requires prompt v8'):
                    runner.v8_preflight_definition(args,tasks)

    def test_typed_shared_grid_hash_and_native_json_are_strict(self):
        digest='a'*64
        line='campaign=x\nnative_definition_sha256='+digest+'\nserver_extra=unchanged\n'
        self.assertEqual(planner.preflight_definition_sha256(line,shared_grid=True),digest)
        self.assertIsNone(planner.preflight_definition_sha256(line))
        self.assertIsNone(planner.preflight_definition_sha256(line+line,shared_grid=True))
        self.assertIsNone(planner.preflight_definition_sha256(line.replace(digest,'invalid'),shared_grid=True))
        self.assertEqual(planner.preflight_definition_sha256(json.dumps({'definition_sha256':digest})),digest)

    def test_public_preflight_rejects_changed_definition(self):
        digest='a'*64
        job=SimpleNamespace(requires=[],family='baseline',model='gemma4-31b',
            preflight_environment={},preflight_argv=['native','--dry-run'],
            runtime_estimate={'native_definition_sha256':digest})
        args=SimpleNamespace(project_dir=Path('/tmp'))
        with patch.object(planner.subprocess,'run',return_value=SimpleNamespace(returncode=0,
                stdout='native_definition_sha256='+digest+'\n',stderr='')):
            self.assertIn(digest,planner.preflight_job(job,args))
        for output in ['tasks=5\n','native_definition_sha256='+'b'*64+'\n']:
            with patch.object(planner.subprocess,'run',return_value=SimpleNamespace(returncode=0,stdout=output,stderr='')):
                with self.assertRaisesRegex(ValueError,'definition differs'):
                    planner.preflight_job(job,args)


if __name__ == '__main__':unittest.main()
