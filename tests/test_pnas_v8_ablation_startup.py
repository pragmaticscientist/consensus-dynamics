"""The initial-ablation startup option preserves science and registered serving."""
import contextlib
import io
import json
import tempfile
import unittest

from scripts.experiments.pipelines import submit_pnas_individual_v8 as planner


class AblationStartupTests(unittest.TestCase):
    def plan(self, root, *options):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            planner.main(['--family','ablations','--models','gemma4-31b',
                '--campaign-tag','pnas-v8-ablation-fixture','--artifact-root',str(root),
                *options,'--dry-run'])
        return json.loads(output.getvalue())['jobs']

    def test_four_full_jobs_differ_only_in_operational_export_and_hold(self):
        with tempfile.TemporaryDirectory() as td:
            baseline=self.plan(td)
            scoped=self.plan(td,'--ablation-startup-admission','--hold-for-startup-admission')
            self.assertEqual(len(scoped),4)
            self.assertEqual(sum(row['games'] for row in scoped),160)
            for original,operational in zip(baseline,scoped):
                command=operational['argv']
                self.assertIn('--hold',command)
                exports=next(value for value in command if value.startswith('--export='))
                self.assertIn('AMOS_PNAS_V8_ABLATION_STARTUP=20261109',exports)
                self.assertIn('MAX_PARALLEL_GAMES=2',exports)
                self.assertIn('MAX_NUM_SEQS=10',exports)
                self.assertIn('AMOS_VLLM_EXECUTION_MODE=compiled',exports)
                self.assertNotIn('AMOS_FIGURE5_STARTUP_RECOVERY',exports)
                cleaned=[arg for arg in command if arg!='--hold']
                cleaned=[','.join(item for item in arg.split(',') if not item.startswith(
                    ('AMOS_PNAS_V8_ABLATION_STARTUP=','AMOS_PNAS_V8_ABLATION_READY_DIR=')))
                    if arg.startswith('--export=') else arg for arg in cleaned]
                self.assertEqual({**operational,'argv':cleaned},original)
                self.assertEqual(operational['gpu_count'],1)
                self.assertEqual(operational['reservation_usd'],0)

    def test_wrong_families_models_and_selected_recovery_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for options in (['--family','baseline','--models','gpt-6-luna'],
                            ['--family','scripted-mixtures'],
                            ['--family','ablations','--task-cells','1:1'],
                            ['--family','ablations','--figure5-startup-recovery']):
                with self.subTest(options=options),self.assertRaises(SystemExit):
                    planner.main(['--campaign-tag','pnas-v8-bad-startup',*options,
                        '--ablation-startup-admission','--dry-run'])


if __name__=='__main__':unittest.main()
