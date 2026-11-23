"""The owner changed only the V8 objective's lower summation bound."""
import hashlib
import unittest

from consensus_dynamics import experiment as engine, pnas_individual_v8 as v8


class V8DecisionRewardPromptContract(unittest.TestCase):
    def test_uninformed_prompt_has_exactly_the_one_character_approved_change(self):
        original_formula = r"$r(T)=\sum_{t=0}^{T}v(t)$"
        approved_formula = r"$r(T)=\sum_{t=1}^{T}v(t)$"
        actual = v8.UNINFORMED_INSTRUCTIONS
        self.assertEqual(actual.count(approved_formula), 1)
        self.assertNotIn(original_formula, actual)
        restored = actual.replace(approved_formula, original_formula, 1)
        self.assertEqual(len(actual), len(restored))
        self.assertEqual(sum(before != after for before, after in zip(restored, actual)), 1)
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(),
                         "a0814e46c06f0f7b788cee1f63f1480f37f6efb325453c347d7bc833e2438c7c")
        self.assertIn(v8.BASELINE_OBJECTIVE, actual)

    def test_source_prompt_changes_only_the_same_summation_bound(self):
        source = v8.role_instructions(True)
        restored = source.replace(r"\sum_{t=1}^{T}", r"\sum_{t=0}^{T}", 1)
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(),
                         "4eaf94f4476e6a01fff59fa39eb2e14bb21ebf5a284c1bf08bfe46774fb179f1")

    def test_decision_messages_keep_the_frozen_initial_and_later_wording(self):
        self.assertEqual(v8.fingerprint(engine.assigned_initial_prompt(0, 9, prompt_version="v8")),
                         "065b03e08302b3e46cc7dc240bd55bea828272df5437e29b5ad906dce0eb8661")
        self.assertEqual(v8.fingerprint(engine.observation_prompt(0, 9, prompt_version="v8")),
                         "bd19c514a515e14371fe5ba5c6d5f0164f53b5fffad11faf291f806f0a125483")

    def test_protocol_revision_and_scoring_remain_separate_from_ablation_approval(self):
        base = "relative_feedback_stay_switch_individual_objective_v8_decision_reward_v1"
        self.assertEqual(v8.protocol_id(), base)
        self.assertEqual(v8.protocol_id("v8_coord"), base + "_coord")
        self.assertEqual(v8.SCORING_START_ROUND, 1)
        self.assertEqual(v8.NUM_SCORED_ROUNDS, v8.NUM_DECISIONS)
        self.assertEqual(v8.HELD_ABLATIONS, ())


if __name__ == "__main__":
    unittest.main()
