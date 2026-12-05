"""Reviewed V10 prompt, complete100 schedule, and native support10 mechanics."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from consensus_dynamics import experiment as engine, pnas_individual_v9 as v9, pnas_individual_v10 as v10
from consensus_dynamics.validation import validate_artifact,ValidationError
from scripts.experiments.pipelines import run_pnas_individual_v10_local as local
from scripts.experiments.pipelines import run_pnas_individual_v10_luna as luna
from scripts.experiments.pipelines import submit_pnas_individual_v10 as planner
from tests.test_pnas_v8_engine import MemoryAwareClient as NativeActionClient

class V10(unittest.TestCase):
 def play(self,support,client=None):
  with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
   return engine.run_stay_switch_experiment(client or NativeActionClient(),output_path=Path(td)/'game.json',seed=v10.SEEDS[0],
    model='google/gemma-4-31B-it',num_rounds=16,post_consensus_rounds=None,initialization='exact_correct_support',initial_correct_support=support,
    instruction_variant='individual_goal',prompt_version='v10',protocol_variant=v10.BASELINE_DESIGN)
 def test_reviewed_prompt_and_legacy_contracts(self):
  self.assertEqual(v10.fingerprint(v10.render()),'6cfd7dbbbb5300b6b44e314e644e67491876b6ae5c6e88165c5c9c76309fe699')
  self.assertNotIn('r(T)=',v10.render());self.assertIn('In each decision round t = 1, ..., T:',v10.render())
  self.assertIn('v10',v10.protocol_id());self.assertIn('v10_no_coord',v10.CONDITIONS)
  v10.check_prompt_contract();v9.check_prompt_contract()
  self.assertEqual(v9.fingerprint(v9.UNINFORMED_INSTRUCTIONS),'74a17486a7d076fb5bf6b4792a27a1368ef3c920cfa03da799e809b3ef9b6115')
 def test_full_and_disjoint_ordered_schedules(self):
  a=local._all_tasks('all-supports','gemma4-31b',None,'pnas-v10-baseline-r1')
  b=luna.build_tasks('baseline','pnas-v10-wrong-r1');c=luna.build_tasks('baseline-remaining','pnas-v10-remaining-r1')
  self.assertEqual([len(a),len(b),len(c)],[100,40,60])
  expected={(s,r,z) for s in range(1,11) for r,z in enumerate(v10.SEEDS,1)}
  self.assertEqual({(t.support,t.replicate,t.seed) for t in a},expected)
  self.assertEqual({(t.support,t.replicate,t.seed) for t in b+c},expected)
  self.assertTrue({(t.support,t.replicate) for t in b}.isdisjoint({(t.support,t.replicate) for t in c}))
  self.assertEqual([t.support for t in a],sorted(t.support for t in a))
  self.assertEqual({t.support for t in a[:40]},{1,2,3,4})
  self.assertEqual({t.support for t in c},{5,6,7,8,9,10})
 def test_native_support10_and_fifteen_decisions(self):
  for support in (1,5,10):
   client=NativeActionClient();game=self.play(support,client);validate_artifact(game)
   self.assertEqual(game['config']['prompt_version'],'v10');self.assertEqual(len(game['rounds']),16)
   self.assertEqual(len(client.records),135);self.assertEqual(game['rounds'][0]['calls'],[])
   self.assertEqual(game['rounds'][0]['correct_support'],support)
   self.assertEqual({r['instructions'] for r in client.records},{v10.UNINFORMED_INSTRUCTIONS})
   for state in game['rounds']:
    self.assertEqual(state['votes'][game['source_index']],game['correct_bit'])
    self.assertTrue(all(c['agree_count']+c['disagree_count']==9 for c in state['calls']))
   if support==10:self.assertEqual(game['summary']['first_correct_consensus_round'],0)
 def test_reject_legacy_identity_and_unapproved_settings(self):
  for d in v9.DESIGNS:
   with self.assertRaises(ValueError):v10.protocol_id(family=d)
  for condition in ('v9_coord','v10_unknown'):
   with self.assertRaises(ValueError):v10.render(condition=condition)
  with patch.object(v10,'UNINFORMED_INSTRUCTIONS',v10.UNINFORMED_INSTRUCTIONS+' '):
   with self.assertRaisesRegex(ValueError,'V10 frozen prompt fingerprint'):self.play(10)
 def test_public_plan_only_exact_authorized_jobs(self):
  for family,model,games in [('all-supports','gemma4-31b',100),('wrong-majority','gpt-6-luna',40),('remaining','gpt-6-luna',60)]:
   with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()) as out:
    planner.main(['--stage',family,'--family',family,'--models',model,'--campaign-tag','pnas-v10-baseline-r1',
      '--artifact-root',td,'--max-cost-usd',str(games*.25),'--dry-run'])
    job=json.loads(out.getvalue())['jobs'][0]
   self.assertEqual(job['games'],games);self.assertIn('pnas_individual_v10_v1',job['output'])
   self.assertNotIn('v9',job['name']);self.assertNotIn('--condition',job['preflight_argv'])
   if model=='gemma4-31b':self.assertIn('--gpus=h100:1',job['argv'])
   else:self.assertEqual(job['reservation_usd'],games*.25)
