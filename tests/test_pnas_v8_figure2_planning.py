"""Initial Figure 2 planning uses native window selection; no live inference."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from consensus_dynamics import pnas_individual_v8 as v8, pnas_v8_controls as controls
from scripts.experiments.control.probes import run_pnas_v8_controls as native
from scripts.experiments.pipelines import submit_pnas_individual_v8 as planner, pnas_v8_policy as policy
from tests.test_pnas_v8_controls import _scripted_parent, NativeActionFixture
from tests.test_pnas_v8_runtime import snapshot

REPOSITORY=Path(__file__).resolve().parents[1]


def parents_fixture(root, models, mode):
    args=native.arguments(['--family','scripted-parents','--model','gemma4-31b',
        '--campaign-tag','pnas-v8-fig2-planning-fixture','--output-root',str(root),
        '--checkpoint',str(models/'gemma-4-31B-it'),'--preflight'])
    plan=native.preflight(args)
    root.mkdir(parents=True)
    native.write_campaign_definition(args,plan)
    outcomes=[]
    for task in plan['definition']['tasks']:
        stay=mode=='stay' or mode=='mixed' and task['support']==1 and task['replicate']==1
        game=_scripted_parent(support=task['support'],replicate=task['replicate'],
            focal_switch_rounds=() if stay else (1,))
        game.update(definition_sha256=plan['definition_sha256'],serving=plan['definition']['serving'])
        path=native.artifact_path(root,task)
        controls.atomic_json(path,game)
        outcomes.append(dict(task_id=task['task_id'],artifact=str(path),sha256=controls.file_sha256(path)))
    return native.write_parent_manifest(args,plan,dict(outcomes=outcomes,job_id='fixture',
        status='complete',failed_tasks=[],unattempted_tasks=[]))


class Figure2InitialPlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary=tempfile.TemporaryDirectory();cls.root=Path(cls.temporary.name)
        cls.models=cls.root/'models';snapshot(cls.models,'gemma4-31b')
        cls.parents=parents_fixture(cls.root/'mixed',cls.models,'mixed')
        cls.no_arrivals=parents_fixture(cls.root/'all-enter',cls.models,'enter')
        cls.no_cycles=parents_fixture(cls.root/'all-stay',cls.models,'stay')
        # A small, complete, natively validated original simultaneous-window campaign.
        cls.arrival_root=cls.root/'arrival-windows'
        args=native.arguments(['--family','arrivals','--condition','simultaneous','--model','gemma4-31b',
            '--campaign-tag','pnas-v8-fig2-arrival-fixture','--output-root',str(cls.arrival_root),
            '--checkpoint',str(cls.models/'gemma-4-31B-it'),'--parent-manifest',str(cls.parents),
            '--fork-eligibility','focal-incorrect','--collection-window','figure2','--preflight'])
        plan=native.preflight(args);cls.arrival_root.mkdir();native.write_campaign_definition(args,plan)
        _,parents=native.input_manifest(args);outcomes=[]
        for task in plan['definition']['tasks']:
            path=native.artifact_path(cls.arrival_root,task)
            client=NativeActionFixture(switch_rounds=(task['fork_round']+1,))
            with patch.object(native,'client_for',return_value=client):
                native.run_arrival(args,task,path,plan['definition'],parents[task['parent_task_id']],job_id='fixture')
            outcomes.append(dict(task_id=task['task_id'],artifact=str(path),sha256=controls.file_sha256(path)))
        cls.arrivals=native.write_parent_manifest(args,plan,dict(outcomes=outcomes,job_id='fixture',
            status='complete',failed_tasks=[],unattempted_tasks=[]))

    @classmethod
    def tearDownClass(cls):cls.temporary.cleanup()

    def command(self,family='arrivals',condition='single',manifest=None):
        manifest=manifest or (self.arrivals if family=='withdrawals' and condition=='sweep' else self.parents)
        argv=['--stage','main','--family',family,'--condition',condition,'--models','gemma4-31b',
            '--campaign-tag','pnas-v8-fig2-initial-fixture','--project-dir',str(REPOSITORY),
            '--artifact-root',str(self.root/'outputs'),'--model-root',str(self.models),
            '--parent-manifest',str(manifest),'--collection-window','figure2']
        if family=='arrivals':argv+=['--fork-eligibility','focal-incorrect']
        return argv

    def plan(self,*args,**kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(planner.main(self.command(*args,**kwargs)+['--dry-run']),0)
        return json.loads(out.getvalue())

    def timed_command(self,family,condition):
        job=self.plan(family,condition)['jobs'][0]
        reference=self.root/f'{family}-{condition}-runtime.json'
        reference.write_text(json.dumps(dict(schema_version='pnas_v8_runtime_estimate_v1',
            family=family,model='gemma4-31b',condition=condition,shard_index=0,
            selected_games=job['games'],parallel_games=20,num_rounds=16,expected_seconds=300,
            supports=list(v8.family(family).supports),seed_values=list(v8.seeds_for_family(family)),
            native_definition_sha256=job['runtime_estimate']['native_definition_sha256'])))
        return self.command(family,condition)+['--estimated-runtime-minutes','5','--runtime-reference',str(reference)],reference

    def test_original_counts_windows_censoring_and_exact_native_identity(self):
        for family,condition in [('arrivals','single'),('arrivals','simultaneous'),('arrivals','consecutive'),
                                 ('withdrawals','support-cycle'),('withdrawals','sweep')]:
            with self.subTest(family=family,condition=condition):
                job=self.plan(family,condition)['jobs'][0]
                native_plan=native.preflight(native.arguments(job['preflight_argv'][3:]))
                selected=job['runtime_estimate']['native_initial_selection']
                self.assertGreater(job['games'],0)
                self.assertEqual(job['games'],native_plan['task_count'])
                self.assertEqual(selected['task_ids'],native_plan['shard']['task_ids'])
                self.assertEqual(selected['native_definition_sha256'],native_plan['definition_sha256'])
                self.assertEqual(selected['generated_calls'],native_plan['generated_calls'])
                self.assertEqual(selected['censored_count'],native_plan['censored_count'])
                self.assertEqual(selected['censored_candidates_sha256'],v8.fingerprint(native_plan['definition']['censored_candidates']))
                self.assertEqual(selected['parent_manifest']['sha256'],native_plan['definition']['source_manifest']['sha256'])
                self.assertEqual(selected['collection_window'],'figure2')
                self.assertIn('--collection-window',job['preflight_argv'])
                self.assertNotIn('--task-ids-file',job['preflight_argv'])
                self.assertNotIn('--recovery-receipt',job['preflight_argv'])
                self.assertEqual(job['requires'],['measured --estimated-runtime-minutes and --runtime-reference'])
                self.assertFalse(Path(job['output']).exists())
                if family=='arrivals':
                    self.assertEqual(selected['fork_eligibility'],'focal-incorrect')
                    self.assertEqual(selected['selection_audit'],native_plan['definition']['selection_audit'])
                elif condition=='support-cycle':self.assertIsNone(selected['generated_calls'])

    def test_explicit_runtime_matches_public_preflight_and_rejects_stale_native_hash(self):
        for family,condition in [('arrivals','single'),('withdrawals','support-cycle'),('withdrawals','sweep')]:
            command,reference=self.timed_command(family,condition)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(planner.main(command+['--dry-run']),0)
            job=json.loads(out.getvalue())['jobs'][0]
            self.assertEqual(job['runtime_estimate']['expected_seconds'],300)
            self.assertEqual(job['runtime_estimate']['safety_margin_seconds'],2400)
            self.assertIn('--time=00:45:00',job['argv'])
            self.assertEqual(job['requires'],[])
            actual=json.loads(planner.preflight_job(planner.Job(**job),SimpleNamespace(project_dir=REPOSITORY)))
            self.assertEqual(actual['definition_sha256'],job['runtime_estimate']['native_definition_sha256'])
            stale=json.loads(reference.read_text());stale['native_definition_sha256']='0'*64
            reference.write_text(json.dumps(stale))
            with contextlib.redirect_stderr(io.StringIO()) as error,self.assertRaises(SystemExit):
                planner.main(command+['--dry-run'])
            self.assertIn('explicit Figure 2 timing differs',error.getvalue())

    def test_zero_eligible_initial_plans_never_contact_slurm_or_create_outputs(self):
        response=self.root/'response-plan.json';response.write_text(json.dumps(policy.RESPONSE_PLAN))
        def clean_git(command,**kwargs):
            self.assertEqual(command,['git','-C',str(REPOSITORY),'status','--porcelain']);return ''
        for family,condition,manifest in [('arrivals','single',self.no_arrivals),
                                          ('withdrawals','support-cycle',self.no_cycles)]:
            with self.subTest(family=family):
                result=self.plan(family,condition,manifest)
                self.assertEqual(result['jobs'],[]);self.assertEqual(len(result['no_jobs']),1)
                self.assertEqual(result['no_jobs'][0]['task_count'],0)
                with patch.object(planner.subprocess,'check_output',side_effect=clean_git) as query, \
                        patch.object(planner.subprocess,'run',side_effect=AssertionError('no subprocess needed')), \
                        contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(planner.main(self.command(family,condition,manifest)+
                        ['--response-plan',str(response),'--launch']),0)
                    self.assertEqual(query.call_count,1)
                self.assertEqual(json.loads(out.getvalue())['submitted'],[])
                self.assertFalse((self.root/'outputs').exists())

    def test_native_parent_inventory_and_window_gates_are_not_relaxed(self):
        data=json.loads(self.parents.read_text());data['inputs'].pop()
        incomplete=self.root/'incomplete-parents.json';incomplete.write_text(json.dumps(data))
        commands=[self.command(manifest=incomplete),self.command('withdrawals','sweep',self.parents),
                  self.command('withdrawals','withdraw-one')]
        wrong_focal=self.command();wrong_focal[wrong_focal.index('--fork-eligibility')+1]='all';commands.append(wrong_focal)
        for command in commands:
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                planner.main(command+['--dry-run'])

    def test_selected_recovery_still_requires_genuine_receipt(self):
        job=self.plan()['jobs'][0];selected=self.root/'recovery-selection.json'
        selected.write_text(json.dumps(job['runtime_estimate']['native_initial_selection']['task_ids'][:1]))
        response=self.root/'recovery-response.json';response.write_text(json.dumps(policy.RESPONSE_PLAN))
        with patch.object(planner.subprocess,'check_output',return_value=''), \
                contextlib.redirect_stderr(io.StringIO()) as error,self.assertRaises(SystemExit):
            planner.main(self.command()+['--task-ids-file',str(selected),
                '--response-plan',str(response),'--launch'])
        self.assertIn('selected recovery requires --recovery-receipt',error.getvalue())


if __name__=='__main__':unittest.main()
