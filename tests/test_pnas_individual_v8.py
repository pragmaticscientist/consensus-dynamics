"""Frozen V8 owner prompt and exact previous-wave scientific schedule."""
from pathlib import Path
import unittest

from consensus_dynamics import experiment as engine
from consensus_dynamics import pnas_individual_v7 as v7, pnas_individual_v8 as v8


class V8RegistryContracts(unittest.TestCase):
    def test_canonical_uninformed_owner_prompt_has_no_footer(self):
        instructions = engine.role_instructions(False, prompt_version="v8", instruction_variant="individual_goal")
        self.assertEqual(instructions, v8.UNINFORMED_INSTRUCTIONS)
        self.assertTrue(instructions.startswith("You are an uninformed participant in a game with exactly 10 participants."))
        self.assertIn("Here, T ≥ 1 and T is unknown.", instructions)
        self.assertIn(r"$r(T)=\sum_{t=1}^{T}v(t)$", instructions)
        self.assertNotIn("Your private role:", instructions)
        self.assertNotIn("next round", instructions)
        self.assertNotIn("15", instructions)
        self.assertEqual(v8.render("ignored V7 baseline"), instructions)

    def test_family_cues_preserve_exact_old_text_and_only_append_privately(self):
        baseline = engine.role_instructions(False, prompt_version="v8", instruction_variant="individual_goal")
        source = engine.role_instructions(True, prompt_version="v8", instruction_variant="individual_goal")
        expected = {key.replace("v7_", "v8_"): clue for key, clue in v7.CLUES.items()}
        expected.update({
            "v8_no_coord": v7.CLUES["v7_coord"].replace("can coordinate", "must not coordinate"),
            "v8_no_coord_plus": v7.CLUES["v7_coord_plus"].replace("can coordinate", "must not coordinate"),
        })
        self.assertEqual(v8.CLUES, expected)
        for condition, clue in expected.items():
            self.assertEqual(engine.rules_for_instruction_variant("individual_goal", prompt_version="v8",
                             prompt_condition=condition), baseline)
            self.assertEqual(engine.role_instructions(False, prompt_version="v8", instruction_variant="individual_goal",
                             prompt_condition=condition), baseline + "\n\n" + clue)
            self.assertEqual(engine.role_instructions(True, prompt_version="v8", instruction_variant="individual_goal",
                             prompt_condition=condition), source)
        self.assertNotIn("uninformed participant", source)
        self.assertIn("you must choose STAY in every decision round", source)

    def test_punishment_changes_only_zero_to_minus_one(self):
        base = v8.role_instructions(False)
        changed = v8.role_instructions(False, prompt_condition="v8_punishment")
        self.assertEqual(changed, base.replace("and 0 otherwise.", "and −1 otherwise."))
        self.assertEqual(base.count("and 0 otherwise."), 1)

    def test_fixed_schedule_is_3400_with_approved_ablations_and_baseline_first(self):
        expected = {"baseline": 80, "baseline-remaining": 100, "scripted-parents": 200,
            "memory": 80, "fixed-shadow": 360, "caution-punishment": 80, "clues": 400,
            "scripted-mixtures": 900, "disclosed-mixtures": 320, "gemma-luna-mixtures": 320,
            "risk-random-mixtures": 160, "ablations": 160, "other-models": 240}
        self.assertEqual({family.key: family.games for family in v8.FAMILIES if not family.dynamic}, expected)
        plan = v8.schedule()
        self.assertEqual((plan["fixed_schedule_games"], plan["held_schedule_games"],
                          plan["approved_fixed_schedule_games"]), (3400, 0, 3400))
        self.assertEqual(plan["families"][0]["key"], "baseline")
        self.assertEqual((v8.NUM_DECISIONS, v8.NUM_ROUNDS), (15, 16))
        self.assertEqual((v8.SCORING_START_ROUND, v8.NUM_SCORED_ROUNDS), (1, 15))
        self.assertEqual(len(v8.seeds_for_family("scripted-parents")), 50)
        for family in v8.FAMILIES:
            if family.key == "rationale-probes":
                self.assertEqual(v8.seeds_for_family(family.key), v8.SEEDS)
            else:
                self.assertEqual(v8.seeds_for_family(family.key), v7.seeds_for_family(family.key))
        for invalid in ("baseline-repeat", "population-20", "population-30"):
            with self.assertRaises(ValueError): v8.family(invalid)

    def test_ablations_are_registered_after_explicit_frozen_wording_review(self):
        self.assertFalse(v8.family("ablations").held_for_review)
        self.assertEqual(v8.HELD_ABLATIONS, ())
        for condition in v8.ABLATIONS:
            self.assertIn(condition, v8.APPROVED_CONDITIONS)
            self.assertTrue(v8.protocol_id(condition).endswith(condition.removeprefix("v8_")))
            self.assertEqual(v8.render(condition=condition), v8.role_instructions(False, prompt_condition=condition))
            with self.assertRaisesRegex(ValueError, "held"):
                v8.preview_held_ablation(condition)

    def test_frozen_contract_and_legacy_contract_both_hold(self):
        v8.check_prompt_contract()
        v7.check_prompt_contract()
        contract = v8.prompt_contract()
        self.assertEqual((contract["decision_rounds"], contract["state_count"]), (15, 16))
        self.assertEqual((contract["scoring_start_round"], contract["scored_rounds"]), (1, 15))
        self.assertEqual(set(contract["conditions"]), {"baseline", *v8.APPROVED_CONDITIONS})
        for key in ("initial", "later"):
            self.assertEqual(len(contract["decision_prompts"][key]), 64)
        with self.assertRaises(ValueError): v8.protocol_id(population_size=20)
        with self.assertRaises(ValueError): v8.protocol_id(family=v7.BASELINE_DESIGN)
        with self.assertRaises(ValueError): v8.protocol_id("v7_coord")
        with self.assertRaises(ValueError): v8.memory_fingerprint("unknown")


if __name__ == "__main__":
    unittest.main()
