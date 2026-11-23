"""Native V8 planner, shell guard, client transport, and saved-artifact checks.

These CPU fixtures never load weights, contact inference services, read
credentials, or submit jobs. Local game execution uses the actual versioned
runner and vLLM clients with only HTTP responses replaced.
"""
from __future__ import annotations

import contextlib
import io
import json
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from consensus_dynamics import pnas_individual_v8 as design
from consensus_dynamics.open_weight_campaign import serving_config_for_model
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.experiments.pipelines import run_pnas_individual_v8_local as local
from scripts.experiments.pipelines import run_pnas_individual_v8_luna as luna
from scripts.experiments.pipelines import run_pnas_individual_v8_hybrid as hybrid
from scripts.experiments.pipelines import submit_pnas_individual_v8 as planner
from scripts.experiments.pipelines import prepare_pnas_individual_v8 as preparation
from scripts.experiments.pipelines import pnas_v8_controller as controller, pnas_v8_policy as policy

REPOSITORY = Path(__file__).resolve().parents[1]


def snapshot(root: Path, model: str) -> Path:
    checkpoint = root / VLLM_MODEL_SPECS[model].model_dir
    checkpoint.mkdir(parents=True)
    (checkpoint / '.download-complete').write_text('{}\n')
    (checkpoint / 'config.json').write_text('{"model_type":"fixture"}\n')
    metadata=checkpoint/'.cache/huggingface/download/config.json.metadata'
    metadata.parent.mkdir(parents=True)
    metadata.write_text('a'*40+'\nfixture-etag\n0\n')
    (checkpoint / 'model.safetensors').write_bytes(b'fixture; no weights are loaded')
    return checkpoint


def local_options(root: Path, model='gemma4-31b', family='clues', condition='v8_coord', cells='1:1'):
    args = ['--family', family, '--model', model, '--campaign-tag', 'pnas-v8-native-fixture',
            '--output-root', str(root/'output'), '--model-path', str(snapshot(root, model)),
            '--base-url', 'http://127.0.0.1:18888/v1', '--job-id', '999001',
            '--job-deadline-unix', str(time.time()+36000)]
    if condition is not None:
        args += ['--condition', condition]
    if cells is not None:
        args += ['--task-cells', cells]
    return local._parser().parse_args(args)


class FixtureResponse:
    status = 200
    def __init__(self, value): self.value = value
    def __enter__(self): return self
    def __exit__(self, *args): return False
    def read(self): return json.dumps(self.value).encode()
    def getcode(self): return self.status


class NativeVllmHTTPFixture:
    def __init__(self, model):
        self.model = VLLM_MODEL_SPECS[model].served_model
        self.payloads = []
        self.lock = threading.Lock()

    def __call__(self, request, **kwargs):
        url = request if isinstance(request, str) else request.full_url
        if url.endswith('/models'):
            return FixtureResponse({'data': [{'id': self.model}]})
        if url.endswith('/health'):
            return FixtureResponse({'status': 'ok'})
        if not url.endswith('/chat/completions'):
            raise AssertionError(f'unexpected fixture HTTP request: {url}')
        payload = json.loads(request.data)
        with self.lock:
            self.payloads.append(payload)
            ordinal = len(self.payloads)
        return FixtureResponse({'id': f'fixture-{ordinal}', 'choices': [{
            'finish_reason': 'stop', 'message': {'content': '{"action":"stay"}',
                'reasoning': f'Preserved native fixture reasoning {ordinal}.'}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 1,
                      'prompt_tokens_details': {'cached_tokens': 0}}})


class V8NativeRuntimeTests(unittest.TestCase):
    def test_public_write_free_plan_has_exact_3560_scope_and_paper_order(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as out:
            root = Path(td)/'artifacts'
            self.assertEqual(planner.main(['--stage','all','--dry-run','--campaign-tag','pnas-v8-scope-fixture',
                '--project-dir',str(REPOSITORY),'--artifact-root',str(root)]), 0)
            plan = json.loads(out.getvalue())
            self.assertFalse(root.exists())
        jobs = plan['jobs']
        self.assertEqual(sum(row['games'] or 0 for row in jobs), 3560)
        self.assertEqual(sum(row['games'] or 0 for row in jobs if row['family']=='gemma-luna-mixtures'), 320)
        self.assertEqual(sum(row['games'] or 0 for row in jobs if row['family']=='other-models'), 240)
        self.assertFalse({'baseline-repeat','population-20','population-30'} & {row['family'] for row in jobs})
        self.assertEqual(jobs[0]['family'], 'baseline')
        self.assertTrue(all(not any('held_pending_frozen_wording_review' in reason for reason in row['requires'])
                            for row in jobs if row['family']=='ablations'))
        families=list(dict.fromkeys(row['family'] for row in jobs))
        self.assertEqual(families,list(planner.PAPER_FAMILY_ORDER))
        self.assertTrue(all(any('smoke' in reason for reason in row['requires'])
                            for row in jobs if row['family']=='other-models'))

    def test_initial_stage_contains_only_figure_one_baselines_and_figure_two_parents(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as out:
            root=Path(td)/'artifacts'
            self.assertEqual(planner.main(['--stage','initial','--dry-run',
                '--campaign-tag','pnas-v8-initial-order-fixture','--artifact-root',str(root)]),0)
            jobs=json.loads(out.getvalue())['jobs']
            self.assertEqual({row['family'] for row in jobs},{'baseline','scripted-parents'})
            self.assertEqual(sum(row['games'] for row in jobs if row['family']=='baseline'),80)
            self.assertEqual(sum(row['games'] for row in jobs if row['family']=='scripted-parents'),200)
            self.assertEqual(sum(row['games'] for row in jobs),280)
            out.seek(0);out.truncate(0)
            self.assertEqual(preparation.main(['--stage','initial','--campaign-tag',
                'pnas-v8-initial-order-fixture','--artifact-root',str(root)]),0)
            prepared=json.loads(out.getvalue())
            self.assertEqual(prepared['initial_games'],280)
            self.assertEqual(prepared['selected_stage_games'],280)
            self.assertEqual({row['family'] for row in prepared['jobs']},{'baseline','scripted-parents'})
            self.assertEqual(prepared['execution_order'],list(planner.PAPER_FAMILY_ORDER))
            self.assertEqual(prepared['response_plan']['execution_order'],
                'figures1_and2_parallel_then3_to5_then_supplements')
            self.assertFalse(root.exists())

    def test_cpu_coordinator_is_not_counted_as_gpu_and_unknown_gpu_fails_closed(self):
        queue=['123|amos-v8-revised-smoke-release|fixture']
        self.assertEqual(planner.active_v8_gpus(queue,user='fixture',
            scontrol_show_job=lambda _: 'ReqTRES=cpu=2,mem=8G,node=1,billing=2'),0)
        for details in ('NumCPUs=2', 'ReqTRES=cpu=2,gres/gpu:h100=1'):
            with self.subTest(details=details),self.assertRaisesRegex(ValueError,'TresPerJob'):
                planner.active_v8_gpus(queue,user='fixture',scontrol_show_job=lambda _,value=details:value)
        self.assertEqual(planner.active_v8_gpus(['124|amos-v8-gemma4-31b-baseline|fixture'],user='fixture',
            scontrol_show_job=lambda _: 'ReqTRES=cpu=16,gres/gpu:h100=2 TresPerJob=gres/gpu:h100:2'),2)

    def test_native_plan_keeps_frozen_tasks_when_selecting_exact_cells(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            options = local_options(root, cells=None)
            full, full_tasks, output, revision = local.build_plan(options)
            options.task_cells = '2:8,1:1'
            selected, tasks, selected_output, selected_revision = local.build_plan(options)
            self.assertEqual(len(full_tasks), 40)
            self.assertEqual([(task.support,task.replicate) for task in tasks], [(1,1),(2,8)])
            self.assertEqual(selected['tasks'], full['tasks'])
            self.assertEqual(selected_output, output)
            self.assertEqual(selected_revision, revision)
            self.assertEqual(selected['num_rounds'], 16)
            self.assertFalse(options.output_root.exists())
            for field in ('protocol','serving_profile','prompt_rules_sha256','uninformed_instruction_sha256'):
                self.assertEqual(selected[field], full[field])
            options.condition = 'v7_coord'
            with self.assertRaises(ValueError): local.build_plan(options)

    def test_all_other_model_clients_and_metadata_keep_registry_execution_profiles(self):
        for model in design.ADDITIONAL_MODELS:
            with self.subTest(model=model):
                profile = local.serving_config_for_family('other-models', model)
                expected = serving_config_for_model(model)
                client = local.build_client(model, 'http://127.0.0.1:18888/v1', 123, 2)
                self.assertEqual(profile, expected)
                self.assertEqual(client.thinking_token_budget, expected.thinking_token_budget)
                self.assertEqual(client.instruction_transport, VLLM_MODEL_SPECS[model].instruction_transport)
                self.assertEqual(profile.tensor_parallel_size, VLLM_MODEL_SPECS[model].tensor_parallel_size)
                self.assertEqual(client.request_retry_profile, 'none')
                self.assertEqual(client.model, VLLM_MODEL_SPECS[model].served_model)

    def test_actual_local_runner_and_real_vllm_transport_write_valid_full_games(self):
        for model, family, condition in (('gemma4-31b','clues','v8_coord'),
                                         ('qwen3.6-27b','other-models',None)):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
                root = Path(td)
                options = local_options(root, model, family, condition)
                definition, tasks, output, revision = local.build_plan(options)
                transport = NativeVllmHTTPFixture(model)
                with patch('consensus_dynamics.vllm.urllib.request.urlopen', side_effect=transport), \
                     patch.object(local.shared_runner().importlib.metadata, 'version', return_value='0.26.0'):
                    self.assertEqual(local._run(options, definition, tasks, output, revision), 0)
                artifact, journal = local._paths(tasks[0], output)
                game = local._validate_task_artifact(artifact, tasks[0], model_key=model,
                    tag=options.campaign_tag, definition_sha256=definition['definition_sha256'],
                    campaign_id=definition['campaign_id'], model_revision=revision)
                self.assertEqual(len(game['rounds']), 16)
                self.assertEqual(len(transport.payloads), 15*9)
                self.assertEqual(json.loads(journal.read_text())['status'], 'complete')
                manifest = json.loads((output/'jobs'/'999001.json').read_text())
                self.assertEqual(manifest['status'], 'complete')
                self.assertEqual(manifest['task_ids'], [tasks[0].task_id])
                source = game['source_index']
                for row in game['rounds'][1:]:
                    source_call = next(call for call in row['calls'] if call['agent']==source)
                    self.assertEqual(source_call['decision_type'], 'fixed_source_policy')
                    self.assertNotIn('response_id', source_call)
                expected_profile = serving_config_for_model(model)
                self.assertEqual(game['config']['execution_metadata']['thinking_token_budget'],
                                 expected_profile.thinking_token_budget)
                self.assertTrue(all(payload.get('thinking_token_budget')==expected_profile.thinking_token_budget
                                    for payload in transport.payloads))
                expected = design.role_instructions(False, prompt_condition=condition)
                self.assertTrue(all(payload['messages'][0]['content']==expected for payload in transport.payloads))
                final_calls = [call for call in game['rounds'][-1]['calls'] if not call['is_source']]
                self.assertTrue(all(call['reasoning_summaries'] for call in final_calls))
                self.assertTrue(any(any('reasoning' in message for message in payload['messages'][:-1])
                                    for payload in transport.payloads))
                original_calls = len(transport.payloads)
                options.job_id = '999002'
                with patch('consensus_dynamics.vllm.urllib.request.urlopen', side_effect=transport), \
                     patch.object(local.shared_runner().importlib.metadata, 'version', return_value='0.26.0'):
                    self.assertEqual(local._run(options, definition, tasks, output, revision), 0)
                self.assertEqual(len(transport.payloads), original_calls)

    def test_native_memory_transports_preserve_only_the_registered_history(self):
        for condition in design.V8_MEMORY_CONDITIONS:
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
                root = Path(td)
                options = local_options(root,family='memory',condition=condition)
                definition,tasks,output,revision = local.build_plan(options)
                transport = NativeVllmHTTPFixture('gemma4-31b')
                with patch('consensus_dynamics.vllm.urllib.request.urlopen',side_effect=transport), \
                     patch.object(local.shared_runner().importlib.metadata,'version',return_value='0.26.0'):
                    self.assertEqual(local._run(options,definition,tasks,output,revision),0)
                artifact,_ = local._paths(tasks[0],output)
                game = local._validate_task_artifact(artifact,tasks[0],model_key='gemma4-31b',
                    tag=options.campaign_tag,definition_sha256=definition['definition_sha256'],
                    campaign_id=definition['campaign_id'],model_revision=revision)
                self.assertEqual(len(game['rounds']),16)
                self.assertEqual(game['config']['memory_treatment_fingerprint'],design.memory_fingerprint(condition))
                self.assertEqual(len(transport.payloads),135)
                self.assertTrue(all('reasoning' not in message for payload in transport.payloads
                                    for message in payload['messages']))
                source = game['source_index']
                self.assertTrue(all(next(call for call in row['calls'] if call['agent']==source)['decision_type']
                                    =='fixed_source_policy' for row in game['rounds'][1:]))
                if condition=='last_state_only':
                    self.assertTrue(all(len(payload['messages'])==2 for payload in transport.payloads))
                    self.assertTrue(all('round' not in payload['messages'][-1]['content'].lower()
                                        for payload in transport.payloads))
                else:
                    self.assertEqual(sorted(len(payload['messages']) for payload in transport.payloads),
                                     sorted(size for size in range(2,31,2) for _ in range(9)))
                    self.assertTrue(any(message['role']=='assistant' for payload in transport.payloads
                                        for message in payload['messages']))

    def test_api_native_preflight_never_reads_credentials_or_creates_outputs(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()) as out:
            root = Path(td)/'campaign'
            with patch.object(luna,'secure_ignored_env_file',side_effect=AssertionError('credentials read')), \
                 patch.object(luna,'load_env_file',side_effect=AssertionError('credentials loaded')):
                self.assertEqual(luna.main(['--stage','baseline','--campaign-tag','pnas-v8-api-fixture',
                    '--condition','v8_coord','--task-cells','1:1','--max-cost-usd','.25',
                    '--max-cost-per-game-usd','.25','--output-root',str(root),'--preflight']),0)
            self.assertFalse(root.exists())
            self.assertIn('no credentials inspected', out.getvalue())

    def test_hybrid_write_free_preflight_covers_exact_320_game_component(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            checkpoint = snapshot(root, 'gemma4-31b')
            args = hybrid._build_parser().parse_args(['--family','gemma-luna-mixtures','--model','gemma4-31b',
                '--campaign-tag','pnas-v8-hybrid-fixture','--output-root',str(root/'output'),
                '--base-url','http://127.0.0.1:18888/v1','--max-cost-usd','80','--max-cost-per-game-usd','.25'])
            with patch.object(hybrid.local_runner,'_default_model_path',return_value=checkpoint):
                definition = hybrid.campaign_definition(args)
            self.assertEqual(definition['schedule']['full_task_count'],320)
            self.assertEqual(definition['schedule']['selected_task_count'],320)
            self.assertEqual(definition['schedule']['num_rounds'],16)
            self.assertEqual(definition['cost']['reserved_usd'],80)
            self.assertFalse((root/'output').exists())
            self.assertEqual({task.seed for task in hybrid.build_tasks()},set(design.SEEDS))
            self.assertEqual(len({task.task_id for task in hybrid.build_tasks()}),320)

    def test_native_gemma_baseline_terminal_audit_keeps_all_unattempted_cells(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            output = root/'baseline'
            checkpoint = snapshot(root,'gemma4-31b')
            shared = local.shared_runner()
            args = local._runner_args(model_key='gemma4-31b',model_path=checkpoint,
                base_url='http://127.0.0.1:18888/v1',output_root=output,job_id='999003',
                campaign_id=planner.campaign_id('baseline','pnas-v8-native-audit'),family='baseline',condition=None)
            args.thinking_token_budget = serving_config_for_model('gemma4-31b').thinking_token_budget
            args.reasoning_history_template_override_sha256 = VLLM_MODEL_SPECS['gemma4-31b'].reasoning_template_output_sha256
            args.vllm_disable_any_whitespace = True
            transport = NativeVllmHTTPFixture('gemma4-31b')
            def stop_after_first(tasks, *, run_task, on_complete, **kwargs):
                on_complete(0,run_task(tasks[0]))
                return True  # Simulate terminal allocation loss after this complete game.
            with patch.object(shared,'parse_args',return_value=args), \
                 patch.object(shared,'run_bounded_tasks',side_effect=stop_after_first), \
                 patch.object(shared.importlib.metadata,'version',return_value='0.26.0'), \
                 patch('consensus_dynamics.vllm.urllib.request.urlopen',side_effect=transport):
                self.assertEqual(shared.main([]),1)
            manifest = shared.campaign_manifest_path(output,args.job_id)
            record = root/'submission.json'
            record.write_text(json.dumps({'family':'baseline','model':'gemma4-31b','condition':None,
                'name':'amos-v8-gemma4-31b-baseline-native-audit','output':str(output),
                'manifest':str(manifest),'job_id':args.job_id,
                'preflight_argv':['bash',str(REPOSITORY/'vllm'/'assigned_support_grid_campaign.sbatch')]}))
            with patch.object(controller,'terminal_job',return_value={'job_id':args.job_id,'state':'CANCELLED','elapsed_seconds':1}), \
                 patch.dict(os.environ,{'SLURM_JOB_ID':'999099'}):
                audit = controller.audit_sources([record],'baseline/gemma4-31b/baseline')
                self.assertEqual(len(audit['expected_task_ids']),40)
                self.assertEqual(audit['valid_task_ids'],['support-01/rep-01'])
                self.assertEqual(len(audit['missing_task_ids']),39)
                self.assertEqual(audit['failed_task_ids'],[])
                self.assertEqual(audit['unexpected_artifacts'],[])
                audit_path = root/'audit.json'
                audit_path.write_text(json.dumps(audit))
                self.assertEqual(controller.verify_audit(audit_path),audit)

    def test_native_luna_terminal_audit_binds_costs_and_single_recovery(self):
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            root = Path(td)
            output = root/'luna'
            tag = 'pnas-v8-luna-native-audit'
            tasks = luna.build_tasks('baseline',tag,output_root=output)
            definition = luna.campaign_definition('baseline',tag,tasks,condition=None,memory_condition=None,
                output_root=output,max_cost_usd=10.0,max_cost_per_game_usd=.25)
            manifest_path = output/'campaign.json'
            manifest = luna._load_or_initialize_manifest(definition,manifest_path,'999004')
            ids = itertools.count(1)
            payloads=[]
            def fake_send(payload):
                payloads.append(payload)
                return {'id':f'fixture-api-{next(ids)}','status':'completed','output':[{
                    'type':'message','content':[{'type':'output_text','text':'{"action":"stay"}'}]}],
                    'usage':{'input_tokens':10,'output_tokens':1,
                             'input_tokens_details':{'cached_tokens':0,'cache_write_tokens':0}}}
            with patch.object(luna.JournaledRecordingLunaResponsesClient,'_send_payload',side_effect=fake_send):
                outcome = luna.run_task(tasks[0],definition,'fixture-only-key',job_id='999004')
                with self.assertRaises(FileExistsError):
                    luna.run_task(tasks[0],definition,'fixture-only-key',job_id='999005')
            self.assertEqual(len(payloads),135)
            self.assertTrue(all('seed' not in value and 'temperature' not in value for value in payloads))
            charged,known,unknown,complete = luna._task_cost(tasks[0])
            self.assertTrue(complete)
            self.assertGreater(known,0)
            self.assertEqual(unknown,0)
            luna._set_outcome(manifest,tasks[0],{**outcome,'known_api_cost_usd':known,
                'unknown_usage_reserve_usd':unknown,'cost_accounting_complete':complete})
            luna._finalize_manifest(manifest,finished=True)
            luna._atomic_json(manifest_path,manifest)
            record = root/'submission.json'
            record.write_text(json.dumps({'family':'baseline','model':'gpt-6-luna','condition':None,
                'name':'amos-v8-gpt-6-luna-baseline-native-audit','output':str(output),'job_id':'999004',
                'preflight_argv':[sys.executable,'-m','scripts.experiments.pipelines.run_pnas_individual_v8_luna',
                    '--stage','baseline','--campaign-tag',tag,'--max-cost-usd','10',
                    '--max-cost-per-game-usd','.25','--output-root',str(output),'--preflight']}))
            with patch.object(controller,'terminal_job',return_value={'job_id':'999004','state':'CANCELLED','elapsed_seconds':1}), \
                 patch.dict(os.environ,{'SLURM_JOB_ID':'999099'}):
                logical = 'baseline/gpt-6-luna/baseline'
                audit = controller.audit_sources([record],logical)
                self.assertEqual(audit['valid_task_ids'],['support-01/rep-01'])
                self.assertEqual(len(audit['missing_task_ids']),39)
                self.assertEqual(audit['failed_task_ids'],[])
                self.assertEqual(audit['costs_by_root'][str(output)]['known_api_cost_usd'],known)
                audit_path = root/'audit.json'
                audit_path.write_text(json.dumps(audit))
                self.assertEqual(controller.verify_audit(audit_path),audit)
                ledger = root/'wave-ledger.json'
                policy.reserve(ledger,campaign_root=output,logical_campaign=logical,bucket='main-baseline',games=40)
                totals = policy.settle(ledger,campaign_root=output,known=known,unknown=unknown,native_audit=audit_path)
                self.assertAlmostEqual(totals['main-baseline'],known)
                receipt = policy.claim_recovery(ledger,logical_campaign=logical,audit_path=audit_path,
                                                new_roots=[root/'recovery'])
                self.assertEqual(set(receipt['task_ids']),set(audit['missing_task_ids']))
                self.assertNotIn('support-01/rep-01',receipt['task_ids'])
                with self.assertRaisesRegex(ValueError,'single recovery'):
                    policy.claim_recovery(ledger,logical_campaign=logical,audit_path=audit_path,
                                          new_roots=[root/'second-recovery'])
                receipt_path = root/'recovery-receipt.json'
                receipt_path.write_text(json.dumps(receipt))
                recovery_root = root/'recovery'
                recovery_tag = 'pnas-v8-luna-recovery-audit'
                recovery_tasks = luna.build_tasks('baseline',recovery_tag,output_root=recovery_root)[1:]
                recovery_definition = luna.campaign_definition('baseline',recovery_tag,recovery_tasks,
                    condition=None,memory_condition=None,output_root=recovery_root,
                    max_cost_usd=9.75,max_cost_per_game_usd=.25)
                recovery_manifest_path = recovery_root/'campaign.json'
                recovery_manifest = luna._load_or_initialize_manifest(recovery_definition,recovery_manifest_path,'999005')
                with patch.object(luna.JournaledRecordingLunaResponsesClient,'_send_payload',side_effect=fake_send):
                    recovered = luna.run_task(recovery_tasks[0],recovery_definition,'fixture-only-key',job_id='999005')
                _,recovered_known,recovered_unknown,recovered_complete = luna._task_cost(recovery_tasks[0])
                luna._set_outcome(recovery_manifest,recovery_tasks[0],{**recovered,
                    'known_api_cost_usd':recovered_known,'unknown_usage_reserve_usd':recovered_unknown,
                    'cost_accounting_complete':recovered_complete})
                luna._finalize_manifest(recovery_manifest,finished=True)
                luna._atomic_json(recovery_manifest_path,recovery_manifest)
                recovery_record = root/'recovery-submission.json'
                cells = ','.join(f'{task.support}:{task.replicate}' for task in recovery_tasks)
                recovery_record.write_text(json.dumps({'family':'baseline','model':'gpt-6-luna','condition':None,
                    'name':'amos-v8-gpt-6-luna-baseline-recovery','output':str(recovery_root),'job_id':'999005',
                    'argv':['sbatch','--export=NONE,AMOS_PNAS_V8_RECOVERY_RECEIPT='+str(receipt_path)+
                            ',AMOS_PNAS_V8_WAVE_LEDGER='+str(ledger)],
                    'preflight_argv':[sys.executable,'-m','scripts.experiments.pipelines.run_pnas_individual_v8_luna',
                        '--stage','baseline','--campaign-tag',recovery_tag,'--max-cost-usd','9.75',
                        '--max-cost-per-game-usd','.25','--output-root',str(recovery_root),
                        '--task-cells',cells,'--preflight']}))
                combined = controller.audit_sources([record,recovery_record],logical)
                self.assertEqual(combined['valid_task_ids'],['support-01/rep-01','support-01/rep-02'])
                self.assertEqual(len(combined['missing_task_ids']),38)
                recovered_attempts = combined['tasks']['support-01/rep-02']['attempts']
                self.assertEqual([attempt['status'] for attempt in recovered_attempts],['missing','valid'])
                self.assertEqual(set(combined['costs_by_root']),{str(output),str(recovery_root)})
                combined_path = root/'combined-audit.json'
                combined_path.write_text(json.dumps(combined))
                self.assertEqual(controller.verify_audit(combined_path),combined)
                policy.reserve(ledger,campaign_root=recovery_root,logical_campaign=logical,
                               bucket='main-baseline',games=39)
                combined_totals = policy.settle(ledger,campaign_root=recovery_root,
                    known=recovered_known,unknown=recovered_unknown,native_audit=combined_path)
                self.assertAlmostEqual(combined_totals['main-baseline'],known+recovered_known)
                record.write_text(record.read_text()+'\n')
                with self.assertRaisesRegex(ValueError,'input changed'):
                    controller.verify_audit(audit_path)

    def test_actual_shell_guards_and_profile_defaults_accept_smoke_serial_and_hybrid(self):
        launcher = REPOSITORY/'vllm'/'assigned_support_grid_campaign.sbatch'
        source = launcher.read_text()
        # Execute the actual shell prefix through every early dispatch guard and
        # model-specific automatic profile selection. Stop before model/runtime
        # setup; this cannot inspect weights, start a server, or create logs.
        boundary = 'case "$EXECUTION_PROFILE" in'
        prefix = source.split(boundary,1)[0]
        self.assertIn('if [[ -z "$EXECUTION_PROFILE" ]]',prefix)
        with tempfile.TemporaryDirectory() as td:
            project = Path(td)
            (project/'vllm').mkdir()
            (project/'vllm'/'offline_elicitation_controls.sh').write_text(
                (REPOSITORY/'vllm'/'offline_elicitation_controls.sh').read_text())
            (project/'vllm'/'assigned_support_grid_campaign.sbatch').write_text(prefix +
                '\nprintf "%s|%s|%s\\n" "$EXECUTION_PROFILE" "$MAX_PARALLEL_GAMES" "$SERVING_PROFILE"\n')
            cases = [('local','other-models',model,'1:1',None,2) for model in design.ADDITIONAL_MODELS]
            cases += [('local','scripted-mixtures','gemma4-31b',None,None,1),
                      ('hybrid','gemma-luna-mixtures','gemma4-31b',None,'/tmp/exact-native-task-ids.json',1),
                      ('controls','scripted-parents','gemma4-31b',None,'/tmp/exact-native-task-ids.json',20)]
            for driver,family,model,cells,ids,parallel in cases:
                with self.subTest(driver=driver,family=family,model=model):
                    env = {key:value for key,value in os.environ.items() if not key.startswith(('AMOS_','PNAS_'))}
                    env.update(AMOS_PROJECT_DIR=str(project),AMOS_PNAS_V8_DRIVER=driver,SLURM_JOB_ID='0',
                               AMOS_PNAS_V8_MAX_COST_USD='80',AMOS_PNAS_V8_MAX_COST_PER_GAME_USD='.25')
                    if cells: env['AMOS_PNAS_V8_TASK_CELLS']=cells
                    if ids: env['AMOS_PNAS_V8_TASK_IDS_FILE']=ids
                    result = subprocess.run(['bash',str(REPOSITORY/'vllm'/'run_pnas_individual_v8_local.sbatch'),
                        family,model,'none','pnas-v8-smoke-fixture',str(project/'output')],
                        env=env,text=True,capture_output=True)
                    self.assertEqual(result.returncode,0,result.stderr)
                    profile,actual_parallel,serving = result.stdout.strip().splitlines()[-1].split('|')
                    self.assertEqual(profile,serving_config_for_model(model).execution_profile)
                    self.assertEqual(int(actual_parallel),parallel)
                    self.assertEqual(serving,'gemma_online_mixture_h100_serial_v1' if parallel==1 else
                                     '' if parallel==20 else 'open_weight_comparison_h100_compiled_v1')


if __name__ == '__main__':
    unittest.main()
