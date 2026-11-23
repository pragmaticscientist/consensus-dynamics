"""Native V8 execution and historical isolation contracts (no model/API calls)."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest

from consensus_dynamics import experiment as engine, pnas_individual_v7 as old, pnas_individual_v8 as suite
from consensus_dynamics.validation import validate_artifact, ValidationError
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from tests.core.test_experiment import ScriptedActionClient


class MemoryAwareClient(ScriptedActionClient):
    def __init__(self, memory=None):
        super().__init__()
        self.memory=memory

    def create_action(self, *, round_number=None, **kwargs):
        response=super().create_action(**kwargs)
        return response


class V8EngineTests(unittest.TestCase):
    def play(self, **changes):
        config=dict(seed=suite.SEEDS[0], model=VLLM_MODEL_SPECS['gemma4-31b'].served_model,
            num_rounds=16, post_consensus_rounds=None, initialization='exact_correct_support',
            initial_correct_support=1, instruction_variant='individual_goal', prompt_version='v8',
            protocol_variant=suite.BASELINE_DESIGN)
        config.update(changes)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            return engine.run_stay_switch_experiment(MemoryAwareClient(config.get('memory_condition')), output_path=Path(tmp)/'game.json', **config)

    def test_full_native_horizon_and_schema(self):
        game=self.play(); validate_artifact(game)
        self.assertEqual([r['round'] for r in game['rounds']], list(range(16)))
        self.assertEqual(game['config']['decision_rounds'],15)
        self.assertEqual(game['config']['state_count'],16)
        self.assertEqual(game['summary']['total_calls'],135)
        self.assertEqual(game['rounds'][0]['calls'],[])
        for r in game['rounds'][1:]:
            self.assertEqual(r['votes'][game['source_index']],game['correct_bit'])
            self.assertTrue(all(c['agree_count']+c['disagree_count']==9 for c in r['calls']))
        self.assertEqual(engine.DEFAULT_PROMPT_VERSION,'v7')
        old.check_prompt_contract()

    def test_population_scaling_uses_the_frozen_v8_prompt_and_full_horizon(self):
        suite.check_population_prompt_contract()
        for size, design in suite.POPULATION_DESIGNS.items():
            supports = tuple(size * level // 10 for level in (1, 2, 3, 4))
            self.assertEqual(suite.supports_for_design(design), supports)
            with self.subTest(size=size):
                game = self.play(population_size=size, protocol_variant=design,
                                 initial_correct_support=supports[0])
                validate_artifact(game)
                self.assertEqual([r["round"] for r in game["rounds"]], list(range(16)))
                self.assertEqual(game["summary"]["total_calls"], 15 * (size - 1))
                for row in game["rounds"][1:]:
                    self.assertEqual(row["votes"][game["source_index"]], game["correct_bit"])
                    self.assertTrue(all(c["agree_count"] + c["disagree_count"] == size - 1
                                        for c in row["calls"]))
                with self.assertRaises(ValueError):
                    self.play(population_size=size, protocol_variant=design,
                              initial_correct_support=size // 2)

    def test_isolated_conditions_and_controls_validate(self):
        cases=[dict(prompt_condition=c) for c in suite.APPROVED_CONDITIONS]
        cases += [dict(protocol_variant=suite.MEMORY_DESIGN,memory_condition=c)
                  for c in ('last_state_only','no_thinking_history')]
        cases += [dict(protocol_variant=suite.MIXTURE_DESIGN,random_agent_count=2,majority_follower_count=3),
                  dict(protocol_variant=suite.DISCLOSED_DESIGN,random_agent_count=2,
                       role_disclosure='random',role_disclosure_count=2),
                  dict(protocol_variant=suite.RISK_RANDOM_DESIGN,random_agent_count=8,prompt_condition='v8_caution')]
        for changes in cases:
            with self.subTest(changes=changes): validate_artifact(self.play(**changes))

    def test_reject_wrong_horizon_and_invalid_combinations(self):
        for changes in [dict(num_rounds=15),dict(num_rounds=17),dict(post_consensus_rounds=0),
                        dict(population_size=20),dict(protocol_variant=old.BASELINE_DESIGN),
                        dict(prompt_condition='v7_caution'),dict(instruction_variant='baseline')]:
            with self.subTest(changes=changes),self.assertRaises(ValueError): self.play(**changes)

    def test_reject_tampered_metadata_and_partial_artifacts(self):
        game=self.play()
        for field,value in [('decision_rounds',14),('state_count',15),('prompt_version','v7')]:
            bad=copy.deepcopy(game);bad['config'][field]=value
            with self.subTest(field=field),self.assertRaises((ValueError,ValidationError)):validate_artifact(bad)
        bad=copy.deepcopy(game);bad['rounds'].pop()
        with self.assertRaises((ValueError,ValidationError)):validate_artifact(bad)

    def test_exact_uninformed_instructions_without_private_footer(self):
        text=engine.role_instructions(False,prompt_version='v8',instruction_variant='individual_goal')
        self.assertTrue(text.startswith('You are an uninformed participant'))
        self.assertNotIn('Your private role:',text)
        self.assertIn('T ≥ 1 and T is unknown',text)
        self.assertIn('r(T)=\\sum_{t=1}^{T}v(t)',text)
        for func in (engine.assigned_initial_prompt,engine.observation_prompt):
            prompt=func(3,6,prompt_version='v8')
            self.assertNotIn('for the next round',prompt)
            self.assertNotIn('15',prompt)
            self.assertIn('3 agreed',prompt)


if __name__=='__main__':unittest.main()
