"""Exact owner-reviewed V8 ablation blocks and native execution isolation."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from consensus_dynamics import experiment as engine, pnas_individual_v8 as v8
from consensus_dynamics.validation import validate_artifact
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.analysis import analyze_pnas_individual_v8 as analysis
from tests.core.test_experiment import ScriptedActionClient


BASELINE_SETUP = """- There are exactly two underlying opinions.
- Before any decisions are made, every participant is assigned one opinion. This initial assignment is round 0; it is not a decision round.
- One of the two opinions is fixed as correct.
- Exactly one of the other nine participants is the informed source. The source's assigned initial opinion is correct, and the source chooses STAY in every decision round.
- You are not told the source's identity or which opinion is correct.
- You receive no direct feedback about whether your current opinion is correct."""
APPROVED_SETUP = """- Only two opinions are possible in this game.
- Each participant receives an initial opinion before anyone acts. These assignments form round 0; no decisions occur in that round.
- One opinion is designated as correct and remains correct throughout the game.
- Among the nine participants other than you, exactly one is the informed source. This participant starts with the correct opinion and selects STAY in every decision round.
- Neither the source’s identity nor the correct opinion is disclosed to you.
- You receive no direct confirmation of whether the opinion you hold is correct."""
APPROVED_OBJECTIVE = "In every decision round t, your reward v(t) is one if you hold the correct opinion and zero otherwise. Your goal is to accumulate as much reward as possible over the entire game."
BASELINE_PROCEDURE = """1. Before choosing your action for round t, you receive only the counts of how many of the other nine participants agreed with your opinion in round t−1 and how many disagreed.
2. Choose exactly one action:
   - STAY: hold the same opinion in round t as you held in round t−1.
   - SWITCH: hold the only alternative opinion in round t.
3. After all participants have chosen, their actions take effect simultaneously. The resulting opinions constitute the round-t state, which determines v(t)."""
APPROVED_PROCEDURE = """1. Before making your round-t choice, you receive only the agreement and disagreement counts for the other nine participants in round t−1, measured relative to the opinion you held in that round.
2. Choose exactly one action for round t:
   - STAY: keep the opinion you held in round t−1.
   - SWITCH: take the only alternative to the opinion you held in round t−1.
3. Once everyone has chosen, all actions take effect simultaneously. These updates produce the round-t state and determine v(t)."""
STAY_FIRST = "   - STAY: hold the same opinion in round t as you held in round t−1.\n   - SWITCH: hold the only alternative opinion in round t."
SWITCH_FIRST = "   - SWITCH: hold the only alternative opinion in round t.\n   - STAY: hold the same opinion in round t as you held in round t−1."


class V8ApprovedAblations(unittest.TestCase):
    def test_each_ablation_changes_only_its_exact_approved_block(self):
        changes = {
            "v8_game_setup_paraphrase": (BASELINE_SETUP, APPROVED_SETUP),
            "v8_plain_objective": (v8.BASELINE_OBJECTIVE, APPROVED_OBJECTIVE),
            "v8_decision_procedure": (BASELINE_PROCEDURE, APPROVED_PROCEDURE),
            "v8_switch_first": (STAY_FIRST, SWITCH_FIRST),
        }
        for condition, (before, after) in changes.items():
            with self.subTest(condition=condition):
                self.assertEqual(v8.UNINFORMED_INSTRUCTIONS.count(before), 1)
                self.assertEqual(v8.render(condition=condition),
                                 v8.UNINFORMED_INSTRUCTIONS.replace(before, after, 1))
        self.assertEqual(v8.fingerprint(v8.UNINFORMED_INSTRUCTIONS),
                         "a592ac9ddd0c03348504d15c43af014431ecefb364b4391a6a7054990121e600")

    def test_plain_objective_defines_v_and_keeps_the_timing_sentence_unchanged(self):
        text = v8.render(condition="v8_plain_objective")
        self.assertEqual(v8.PLAIN_OBJECTIVE, APPROVED_OBJECTIVE)
        self.assertIn("In every decision round t, your reward v(t) is one", text)
        self.assertNotIn(r"\sum", text)
        self.assertIn("The resulting opinions constitute the round-t state, which determines v(t).", text)

    def test_only_switch_first_changes_the_historical_decision_message_order(self):
        for condition in v8.ABLATIONS:
            for make_prompt in (engine.assigned_initial_prompt, engine.observation_prompt):
                for agree in range(10):
                    original = make_prompt(agree, 9-agree, prompt_version="v8")
                    expected = original.replace("STAY or SWITCH", "SWITCH or STAY", 1) if condition == "v8_switch_first" else original
                    self.assertEqual(make_prompt(agree, 9-agree, prompt_version="v8", prompt_condition=condition), expected)

    def test_source_provenance_remains_coherent_with_all_approved_blocks(self):
        for condition in v8.ABLATIONS:
            with self.subTest(condition=condition):
                text = v8.role_instructions(True, prompt_condition=condition)
                self.assertTrue(text.startswith("You are the informed source in a game with exactly 10 participants."))
                self.assertIn("Your assigned initial opinion is correct, and you must choose STAY in every decision round.", text)
                self.assertNotIn("uninformed participant", text)
                self.assertNotIn("exactly one is the informed source", text)
                self.assertNotIn("source’s identity", text)
                self.assertNotIn("not told the source's identity", text)
                self.assertNotIn("no direct feedback", text)
                self.assertNotIn("no direct confirmation", text)

    def test_contract_freezes_each_approved_ablation_and_its_decision_messages(self):
        contract = v8.prompt_contract()
        self.assertEqual(contract["held_conditions"], {})
        self.assertEqual(v8.schedule()["held_schedule_games"], 0)
        self.assertEqual(v8.schedule()["approved_fixed_schedule_games"], 3400)
        for condition in v8.ABLATIONS:
            record = contract["conditions"][condition]
            self.assertEqual(record["protocol"], v8.protocol_id(condition))
            for key, make_prompt in (("initial", engine.assigned_initial_prompt),
                                     ("later", engine.observation_prompt)):
                self.assertEqual(record["decision_prompts"][key], v8.fingerprint(
                    make_prompt(0, 9, prompt_version="v8", prompt_condition=condition)))

    def test_native_ablations_query_only_uninformed_roles_and_score_r1_through_r15(self):
        for condition in v8.ABLATIONS:
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
                client = ScriptedActionClient({1: engine.ACTION_SWITCH})
                game = engine.run_stay_switch_experiment(client, output_path=Path(td)/"game.json",
                    seed=v8.SEEDS[0], model=VLLM_MODEL_SPECS["gemma4-31b"].served_model,
                    num_rounds=16, post_consensus_rounds=None, initialization="exact_correct_support",
                    initial_correct_support=1, instruction_variant="individual_goal", prompt_version="v8",
                    prompt_condition=condition, protocol_variant=v8.BASELINE_DESIGN)
                validate_artifact(game)
                self.assertEqual(len(game["rounds"]), 16)
                self.assertEqual(game["rounds"][0]["calls"], [])
                self.assertEqual(game["summary"]["total_calls"], 135)
                self.assertEqual(len(client.records), 135)
                for record in client.records:
                    self.assertEqual(record["instructions"], v8.role_instructions(False, prompt_condition=condition))
                for state in game["rounds"]:
                    self.assertEqual(state["votes"][game["source_index"]], game["correct_bit"])
                scored, states = analysis.score([{"game": game}])
                self.assertEqual(scored[0]["group_size"], 9)
                self.assertEqual(scored[0]["scored_rounds"], 15)
                self.assertEqual(scored[0]["cic_percent"], 100)
                self.assertEqual(states[0]["individual_correctness"], 0)
                self.assertIsNone(states[0]["cumulative_individual_correctness"])
                self.assertEqual(states[-1]["cumulative_individual_correctness"], 100)


if __name__ == "__main__":
    unittest.main()
