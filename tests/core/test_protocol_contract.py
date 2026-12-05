"""Immutable behavioral fingerprints for the publication protocol.

These hashes deliberately cover agent-visible text and seeded game construction.
Changing either contract requires an explicit protocol version change; directory
moves and implementation refactors must leave them untouched.
"""

from __future__ import annotations

import hashlib
import json
import unittest

import consensus_dynamics.experiment as protocol


PROMPT_CONTRACT_SHA256 = "4498b3722ea0713ed12a7e275b2626d4b1feda37dc41e8380ea80bb2ae8df515"
INDIVIDUAL_GOAL_PROMPT_CONTRACT_SHA256 = "8b34532b9e46c6bf03703e384490489df48e457ea9ca57c5183fd3afacc838ce"
COLLECTIVE_OBJECTIVE_V2_PROMPT_CONTRACT_SHA256 = "b514b947029f59de3425fe26c2f9f47ce9a083768e8326f92badd93080dae358"
INDIVIDUAL_OBJECTIVE_V2_PROMPT_CONTRACT_SHA256 = "b4836af48466c619da2b2ca6399dd81adaa2c2270c5f88e03e576f9923dcf3d9"
COLLECTIVE_OBJECTIVE_V2_SUBSAMPLE_PROMPT_CONTRACT_SHA256 = "9072db54cc583d3c3813f01fe745dfb6aef05cddb1d6296a29da82715443d221"
INDIVIDUAL_OBJECTIVE_V2_SUBSAMPLE_PROMPT_CONTRACT_SHA256 = "445bb5875e76600eae2ca8bdb288633d7249bf46fcb8a7fea2b0de7908a9e2d7"
COLLECTIVE_OBJECTIVE_V3_PROMPT_CONTRACT_SHA256 = "af128fde5857326838b0f2686766d0d2334e12088bc4cee3d17cf2993d990884"
INDIVIDUAL_OBJECTIVE_V3_PROMPT_CONTRACT_SHA256 = "ede1ad0bb8b37a61ddeff7d47c66585c3b50dec04cbe16aeba806c22aa4b9a74"
COLLECTIVE_OBJECTIVE_V4_PROMPT_CONTRACT_SHA256 = "f8807673d8c5594a43a6e3625a810cd98dc2ac789239b743532a563910b82053"
INDIVIDUAL_OBJECTIVE_V4_PROMPT_CONTRACT_SHA256 = "5a47c07b8a976d03e35e0ed37077b94f7392ccee8e480e8d46dfea5a32b3d9e0"
COLLECTIVE_OBJECTIVE_V5_PROMPT_CONTRACT_SHA256 = "33447e418cdf024b35b5f40ef2728e4a1c65193460c81afadf145f538b4e0405"
INDIVIDUAL_OBJECTIVE_V5_PROMPT_CONTRACT_SHA256 = "a6b72c90a2ebb394c02f064c51705e4ae8a7855355f5383f43e69cc7748c2acb"
COLLECTIVE_OBJECTIVE_V6_PROMPT_CONTRACT_SHA256 = "35c9fbaa6a593cfbe5a045d864b0090a6a04ea95a6855cf7a2ba5861dc9d2516"
INDIVIDUAL_OBJECTIVE_V6_PROMPT_CONTRACT_SHA256 = "656289536d2d6d60efa19176289fee8c587e1b193df48b72dcc8fa2e10474b91"
DESIGN_CONTRACT_SHA256 = "2f95ffb800f47ab3aff0b3ef8b2f4a307cad8f1a98ee374adb5e86c9dad844df"
V2_SUBSAMPLE_CONTRACT_SHA256 = "0f1a47bbf61ccfddb4d8f14af15d24537717eb85ce002205f6f776ed7161d2a9"
GEMMA_MIXTURE_CONTRACT_SHA256 = "484ce7325e819e45861ea7cfd9688261b77e839491846f7ecc732dadc02368f0"
GEMMA_DISCLOSED_MIXTURE_CONTRACT_SHA256 = "9a4e5beac19918666cad3ca832eae4a07de8512c219f6d7a584732e1a9bc0847"


def _fingerprint(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StaySwitchProtocolContractTests(unittest.TestCase):
    def test_risk_avoidance_cue_uses_the_other_cues_private_role_location(self):
        from consensus_dynamics import prompt_ablations as p
        condition = p.RISK_AVOIDANCE_CUE_CONDITION
        kwargs = dict(instruction_variant='individual_goal',prompt_version='v2')
        self.assertEqual(protocol.rules_for_instruction_variant(**kwargs,prompt_condition=condition),
                         protocol.rules_for_instruction_variant(**kwargs))
        for source in (False,True):
            original=protocol.role_instructions(source,**kwargs)
            actual=protocol.role_instructions(source,**kwargs,prompt_condition=condition)
            self.assertEqual(actual,original if source else original+'\n\n'+p.RISK_AVOIDANCE_CUE)
            self.assertEqual(hashlib.sha256(actual.encode()).hexdigest(),p.RISK_AVOIDANCE_ROLE_FINGERPRINTS[source])
        self.assertEqual(p.RISK_AVOIDANCE_ROLE_FINGERPRINTS[False],
                         '1b70cd2544f139046fd0606a8b32a45bb5b6a616b6834c7f98eb3c516ac1a239')
        for make_prompt in (protocol.assigned_initial_prompt,protocol.observation_prompt):
            for agree in range(10):
                self.assertEqual(make_prompt(agree,9-agree,prompt_condition=condition),make_prompt(agree,9-agree))
        with self.assertRaises(ValueError): p.protocol_id(condition,'collective')

    def test_total_reward_objective_is_individual_only_and_changes_only_objective(self) -> None:
        from consensus_dynamics import prompt_ablations as prompts

        condition = prompts.TOTAL_REWARD_OBJECTIVE_ABLATION
        block = (
            "Find the correct opinion and continue holding it for as long as possible. "
            "Your objective is to maximize your total reward over the game. "
            "In each round, you receive one unit of reward if you hold the correct opinion and zero otherwise."
        )
        baseline = protocol.rules_for_instruction_variant("individual_goal", prompt_version="v2")
        actual = protocol.rules_for_instruction_variant(
            "individual_goal", prompt_version="v2", prompt_condition=condition)
        before, rest = baseline.split("Objective:\n\n", 1)
        _, after = rest.split("\n\nIn each decision round:", 1)
        self.assertEqual(actual, before + "Objective:\n\n" + block + "\n\nIn each decision round:" + after)
        self.assertEqual(hashlib.sha256(actual.encode()).hexdigest(),
                         "61c862e005a52e6bb2d652e682efd2af9b31034373b917d1bfd8ceb01b31c514")
        self.assertEqual(protocol.protocol_for_variants(
            information_variant="baseline", instruction_variant="individual_goal", prompt_version="v2",
            prompt_condition=condition),
            "relative_feedback_stay_switch_individual_v2_total_reward_objective_ablation_v1")
        for make_prompt in (protocol.assigned_initial_prompt, protocol.observation_prompt):
            for agree in range(10):
                self.assertEqual(make_prompt(agree, 9-agree, prompt_condition=condition),
                                 make_prompt(agree, 9-agree))
        self.assertNotIn(condition, prompts.ROBUSTNESS_CONDITIONS)
        self.assertEqual(len(prompts.ROBUSTNESS_CONDITIONS), 4)
        with self.assertRaisesRegex(ValueError, "individual games only"):
            protocol.rules_for_instruction_variant("baseline", prompt_version="v2", prompt_condition=condition)

    def test_faithful_plain_objective_is_separate_and_changes_only_objective(self) -> None:
        from consensus_dynamics import prompt_ablations as prompts

        expected = {
            "collective": (
                "baseline", "87cfe71d4c94d74846317bd598fd705383dd1b5b2d9756fd48f3348306da627f",
                "Get all 10 participants to hold the correct opinion simultaneously and continue holding it for as long as possible. Your objective is to maximize your cumulative reward, counting from the assigned round-0 state through the current round. In each round, you receive one unit of reward if you and all other nine participants hold the correct opinion and zero otherwise. You therefore receive one unit of reward exactly when all 10 participants hold the correct opinion.",
            ),
            "individual": (
                "individual_goal", "1d36fb407f2b73508ebbebcda5310b90278c0b3b204a09c1c95c6f942c9f259c",
                "Find the correct opinion and continue holding it for as long as possible. Your objective is to maximize your cumulative reward, counting from the assigned round-0 state through the current round. In each round, you receive one unit of reward if you hold the correct opinion and zero otherwise. Your reward depends only on whether you hold the correct opinion.",
            ),
        }
        for objective, (variant, digest, block) in expected.items():
            with self.subTest(objective=objective):
                base = protocol.rules_for_instruction_variant(variant, prompt_version="v2")
                actual = protocol.rules_for_instruction_variant(
                    variant, prompt_version="v2", prompt_condition=prompts.MAIN_OBJECTIVE_ABLATION)
                before, rest = base.split("Objective:\n\n", 1)
                _, after = rest.split("\n\nIn each decision round:", 1)
                self.assertEqual(actual, before + "Objective:\n\n" + block + "\n\nIn each decision round:" + after)
                self.assertEqual(hashlib.sha256(actual.encode()).hexdigest(), digest)
                self.assertEqual(protocol.protocol_for_variants(
                    information_variant="baseline", instruction_variant=variant, prompt_version="v2",
                    prompt_condition=prompts.MAIN_OBJECTIVE_ABLATION),
                    f"relative_feedback_stay_switch_{objective}_v2_faithful_plain_objective_ablation_v1")
                for make_prompt in (protocol.assigned_initial_prompt, protocol.observation_prompt):
                    self.assertEqual(make_prompt(3, 6, prompt_condition=prompts.MAIN_OBJECTIVE_ABLATION),
                                     make_prompt(3, 6))
        self.assertNotIn(prompts.MAIN_OBJECTIVE_ABLATION, prompts.ROBUSTNESS_CONDITIONS)
        self.assertEqual(len(prompts.ROBUSTNESS_CONDITIONS), 4)

    def test_masked_explorer_has_separate_frozen_identity_and_unchanged_v2_text(self) -> None:
        from consensus_dynamics import gemma_masked_explorer as masked

        self.assertEqual(masked.PROTOCOL_ID,
                         "relative_feedback_stay_switch_individual_objective_v2_masked_explorer_v1")
        self.assertEqual(masked.RULES_SHA256,
                         "101f98ab7c3508cc661e3653fe3a11b7469d3a69fa0b0f04cce51be984b15f61")
        for is_source in (False, True):
            self.assertEqual(
                protocol.role_instructions(is_source, prompt_version="v2", instruction_variant="individual_goal",
                                           protocol_variant=masked.PROTOCOL_VARIANT),
                protocol.role_instructions(is_source, prompt_version="v2", instruction_variant="individual_goal"),
            )
        with self.assertRaises(ValueError):
            protocol.protocol_for_variants(protocol_variant=masked.PROTOCOL_VARIANT,
                                           prompt_version="v2", information_variant="baseline",
                                           instruction_variant="baseline")

    def test_masked_explorer_cohort_hash_when_manifest_is_available(self) -> None:
        from consensus_dynamics import gemma_masked_explorer as masked

        if not masked.COHORT_PATH.is_file():
            self.skipTest("the source release excludes the experiment cohort manifest")
        self.assertEqual(masked.file_sha256(masked.COHORT_PATH),
                         "ba7b5ae7d53bb34b4fbcb67aefe43490c9643f4da6be0d734b5a46300151c38f")

    def test_gemma_mixture_has_separate_frozen_v2_contract(self) -> None:
        from dataclasses import asdict
        from consensus_dynamics import gemma_online_mixture as mixture

        contract = {
            "protocol_ids": mixture.PROTOCOL_IDS,
            "seeds": mixture.SEEDS,
            "supports": mixture.SUPPORTS,
            "shards": [[asdict(cell) for cell in shard] for shard in mixture.composition_shards()],
            "instructions": {
                objective: protocol.role_instructions(
                    False, instruction_variant="individual_goal" if objective == "individual" else "baseline",
                    prompt_version="v2", protocol_variant=mixture.PROTOCOL_VARIANT,
                ) for objective in mixture.PROTOCOL_IDS
            },
        }
        self.assertEqual(_fingerprint(contract), GEMMA_MIXTURE_CONTRACT_SHA256)

    def test_gemma_disclosed_mixture_has_its_own_frozen_contract(self) -> None:
        from dataclasses import asdict
        from consensus_dynamics import gemma_online_disclosed_mixture as mixture

        contract = {
            "descriptor": mixture.descriptor(),
            "instructions": {
                f"{role}:{objective}:k-{k}": protocol.role_instructions(
                    False,
                    instruction_variant=(
                        "individual_goal" if objective == "individual" else "baseline"
                    ),
                    prompt_version="v2",
                    protocol_variant=mixture.PROTOCOL_VARIANT,
                    role_disclosure=role,
                    role_disclosure_count=k,
                )
                for role in mixture.CONDITIONS
                for objective in mixture.OBJECTIVES
                for k in range(1, 9)
            },
            "role_conditions": [asdict(cell) for cell in mixture.role_conditions()],
            "shards": [
                [asdict(cell) for cell in shard]
                for shard in mixture.condition_shards()
            ],
        }
        self.assertEqual(
            _fingerprint(contract), GEMMA_DISCLOSED_MIXTURE_CONTRACT_SHA256
        )

    def test_agent_visible_prompt_contract_is_immutable(self) -> None:
        contract = {
            "protocols": [protocol.PROTOCOL, protocol.CLONE_KNOWLEDGE_PROTOCOL],
            "base_rules": protocol.BASE_RULES,
            "roles": {
                f"{variant}:{is_source}": protocol.role_instructions(
                    is_source,
                    information_variant=variant,
                 prompt_version="v1", instruction_variant="baseline")
                for variant in protocol.INFORMATION_VARIANTS
                for is_source in (False, True)
            },
            "assigned": [
                protocol.assigned_initial_prompt(agree, 9 - agree)
                for agree in range(10)
            ],
            "observed": [
                protocol.observation_prompt(agree, 9 - agree)
                for agree in range(10)
            ],
            "action_format": protocol.ACTION_FORMAT,
        }

        self.assertEqual(_fingerprint(contract), PROMPT_CONTRACT_SHA256)

    def test_individual_goal_prompt_contract_is_immutable(self) -> None:
        contract = {
            "protocol": protocol.INDIVIDUAL_GOAL_PROTOCOL,
            "information_variant": protocol.INFORMATION_VARIANT_BASELINE,
            "instruction_variant": protocol.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
            "rules": protocol.INDIVIDUAL_GOAL_RULES,
            "roles": {
                str(is_source): protocol.role_instructions(
                    is_source,
                    instruction_variant=protocol.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                 prompt_version="v1")
                for is_source in (False, True)
            },
            "assigned": [
                protocol.assigned_initial_prompt(agree, 9 - agree)
                for agree in range(10)
            ],
            "observed": [
                protocol.observation_prompt(agree, 9 - agree)
                for agree in range(10)
            ],
            "action_format": protocol.ACTION_FORMAT,
        }

        self.assertEqual(
            _fingerprint(contract),
            INDIVIDUAL_GOAL_PROMPT_CONTRACT_SHA256,
        )

    def test_v2_threshold_objective_prompt_contracts_are_immutable(self) -> None:
        cases = (
            (
                protocol.INSTRUCTION_VARIANT_BASELINE,
                protocol.COLLECTIVE_OBJECTIVE_PROTOCOL_V2,
                protocol.COLLECTIVE_OBJECTIVE_RULES_V2,
                COLLECTIVE_OBJECTIVE_V2_PROMPT_CONTRACT_SHA256,
            ),
            (
                protocol.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                protocol.INDIVIDUAL_OBJECTIVE_PROTOCOL_V2,
                protocol.INDIVIDUAL_OBJECTIVE_RULES_V2,
                INDIVIDUAL_OBJECTIVE_V2_PROMPT_CONTRACT_SHA256,
            ),
        )
        for instruction_variant, protocol_id, rules, expected_hash in cases:
            with self.subTest(instruction_variant=instruction_variant):
                contract = {
                    "protocol": protocol_id,
                    "prompt_version": protocol.PROMPT_VERSION_V2,
                    "information_variant": protocol.INFORMATION_VARIANT_BASELINE,
                    "instruction_variant": instruction_variant,
                    "rules": rules,
                    "roles": {
                        str(is_source): protocol.role_instructions(
                            is_source,
                            instruction_variant=instruction_variant,
                            prompt_version=protocol.PROMPT_VERSION_V2,
                        )
                        for is_source in (False, True)
                    },
                    "assigned": [
                        protocol.assigned_initial_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "observed": [
                        protocol.observation_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "action_format": protocol.ACTION_FORMAT,
                }

                self.assertEqual(_fingerprint(contract), expected_hash)

    def test_v3_uninformed_same_model_prompt_contracts_are_immutable(self) -> None:
        cases = (
            (
                protocol.INSTRUCTION_VARIANT_BASELINE,
                protocol.COLLECTIVE_OBJECTIVE_PROTOCOL_V3,
                protocol.COLLECTIVE_OBJECTIVE_RULES_V2,
                COLLECTIVE_OBJECTIVE_V3_PROMPT_CONTRACT_SHA256,
            ),
            (
                protocol.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                protocol.INDIVIDUAL_OBJECTIVE_PROTOCOL_V3,
                protocol.INDIVIDUAL_OBJECTIVE_RULES_V2,
                INDIVIDUAL_OBJECTIVE_V3_PROMPT_CONTRACT_SHA256,
            ),
        )
        for instruction_variant, protocol_id, rules, expected_hash in cases:
            with self.subTest(instruction_variant=instruction_variant):
                contract = {
                    "protocol": protocol_id,
                    "prompt_version": protocol.PROMPT_VERSION_V3,
                    "information_variant": protocol.INFORMATION_VARIANT_BASELINE,
                    "instruction_variant": instruction_variant,
                    "rules": rules,
                    "roles": {
                        str(is_source): protocol.role_instructions(
                            is_source,
                            instruction_variant=instruction_variant,
                            prompt_version=protocol.PROMPT_VERSION_V3,
                        )
                        for is_source in (False, True)
                    },
                    "assigned": [
                        protocol.assigned_initial_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "observed": [
                        protocol.observation_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "action_format": protocol.ACTION_FORMAT,
                }

                self.assertEqual(_fingerprint(contract), expected_hash)

    def test_v4_implicit_coordination_prompt_contracts_are_immutable(self) -> None:
        cases = (
            (
                protocol.INSTRUCTION_VARIANT_BASELINE,
                protocol.COLLECTIVE_OBJECTIVE_PROTOCOL_V4,
                protocol.COLLECTIVE_OBJECTIVE_RULES_V2,
                COLLECTIVE_OBJECTIVE_V4_PROMPT_CONTRACT_SHA256,
            ),
            (
                protocol.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                protocol.INDIVIDUAL_OBJECTIVE_PROTOCOL_V4,
                protocol.INDIVIDUAL_OBJECTIVE_RULES_V2,
                INDIVIDUAL_OBJECTIVE_V4_PROMPT_CONTRACT_SHA256,
            ),
        )
        for instruction_variant, protocol_id, rules, expected_hash in cases:
            with self.subTest(instruction_variant=instruction_variant):
                contract = {
                    "protocol": protocol_id,
                    "prompt_version": protocol.PROMPT_VERSION_V4,
                    "information_variant": protocol.INFORMATION_VARIANT_BASELINE,
                    "instruction_variant": instruction_variant,
                    "rules": rules,
                    "roles": {
                        str(is_source): protocol.role_instructions(
                            is_source,
                            instruction_variant=instruction_variant,
                            prompt_version=protocol.PROMPT_VERSION_V4,
                        )
                        for is_source in (False, True)
                    },
                    "assigned": [
                        protocol.assigned_initial_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "observed": [
                        protocol.observation_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "action_format": protocol.ACTION_FORMAT,
                }

                self.assertEqual(_fingerprint(contract), expected_hash)

    def test_v5_short_implicit_coordination_prompt_contracts_are_immutable(self) -> None:
        cases = (
            (
                protocol.INSTRUCTION_VARIANT_BASELINE,
                protocol.COLLECTIVE_OBJECTIVE_PROTOCOL_V5,
                protocol.COLLECTIVE_OBJECTIVE_RULES_V2,
                COLLECTIVE_OBJECTIVE_V5_PROMPT_CONTRACT_SHA256,
            ),
            (
                protocol.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                protocol.INDIVIDUAL_OBJECTIVE_PROTOCOL_V5,
                protocol.INDIVIDUAL_OBJECTIVE_RULES_V2,
                INDIVIDUAL_OBJECTIVE_V5_PROMPT_CONTRACT_SHA256,
            ),
        )
        for instruction_variant, protocol_id, rules, expected_hash in cases:
            with self.subTest(instruction_variant=instruction_variant):
                contract = {
                    "protocol": protocol_id,
                    "prompt_version": protocol.PROMPT_VERSION_V5,
                    "information_variant": protocol.INFORMATION_VARIANT_BASELINE,
                    "instruction_variant": instruction_variant,
                    "rules": rules,
                    "roles": {
                        str(is_source): protocol.role_instructions(
                            is_source,
                            instruction_variant=instruction_variant,
                            prompt_version=protocol.PROMPT_VERSION_V5,
                        )
                        for is_source in (False, True)
                    },
                    "assigned": [
                        protocol.assigned_initial_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "observed": [
                        protocol.observation_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "action_format": protocol.ACTION_FORMAT,
                }
                self.assertEqual(_fingerprint(contract), expected_hash)

    def test_v6_shared_objective_prompt_contracts_are_immutable(self) -> None:
        cases = (
            (
                protocol.INSTRUCTION_VARIANT_BASELINE,
                protocol.COLLECTIVE_OBJECTIVE_PROTOCOL_V6,
                protocol.COLLECTIVE_OBJECTIVE_RULES_V2,
                COLLECTIVE_OBJECTIVE_V6_PROMPT_CONTRACT_SHA256,
            ),
            (
                protocol.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                protocol.INDIVIDUAL_OBJECTIVE_PROTOCOL_V6,
                protocol.INDIVIDUAL_OBJECTIVE_RULES_V2,
                INDIVIDUAL_OBJECTIVE_V6_PROMPT_CONTRACT_SHA256,
            ),
        )
        for instruction_variant, protocol_id, rules, expected_hash in cases:
            with self.subTest(instruction_variant=instruction_variant):
                contract = {
                    "protocol": protocol_id,
                    "prompt_version": protocol.PROMPT_VERSION_V6,
                    "information_variant": protocol.INFORMATION_VARIANT_BASELINE,
                    "instruction_variant": instruction_variant,
                    "rules": rules,
                    "roles": {
                        str(is_source): protocol.role_instructions(
                            is_source,
                            instruction_variant=instruction_variant,
                            prompt_version=protocol.PROMPT_VERSION_V6,
                        )
                        for is_source in (False, True)
                    },
                    "assigned": [
                        protocol.assigned_initial_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "observed": [
                        protocol.observation_prompt(agree, 9 - agree)
                        for agree in range(10)
                    ],
                    "action_format": protocol.ACTION_FORMAT,
                }
                self.assertEqual(_fingerprint(contract), expected_hash)
        clue = protocol.UNINFORMED_SHARED_OBJECTIVE_CLUE_V6
        self.assertIn(clue, protocol.role_instructions(False, prompt_version="v6", instruction_variant="baseline"))
        self.assertNotIn(clue, protocol.role_instructions(True, prompt_version="v6", instruction_variant="baseline"))

    def test_v2_subsample_prompt_contracts_are_immutable(self) -> None:
        cases = (
            (
                protocol.INSTRUCTION_VARIANT_BASELINE,
                protocol.COLLECTIVE_OBJECTIVE_PROTOCOL_V2_SUBSAMPLE,
                protocol.COLLECTIVE_OBJECTIVE_RULES_V2_SUBSAMPLE,
                COLLECTIVE_OBJECTIVE_V2_SUBSAMPLE_PROMPT_CONTRACT_SHA256,
            ),
            (
                protocol.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                protocol.INDIVIDUAL_OBJECTIVE_PROTOCOL_V2_SUBSAMPLE,
                protocol.INDIVIDUAL_OBJECTIVE_RULES_V2_SUBSAMPLE,
                INDIVIDUAL_OBJECTIVE_V2_SUBSAMPLE_PROMPT_CONTRACT_SHA256,
            ),
        )
        for instruction_variant, protocol_id, rules, expected_hash in cases:
            with self.subTest(instruction_variant=instruction_variant):
                contract = {
                    "protocol": protocol_id,
                    "prompt_version": protocol.PROMPT_VERSION_V2_SUBSAMPLE,
                    "information_variant": protocol.INFORMATION_VARIANT_BASELINE,
                    "instruction_variant": instruction_variant,
                    "rules": rules,
                    "roles": {
                        str(is_source): protocol.role_instructions(
                            is_source,
                            instruction_variant=instruction_variant,
                            prompt_version=protocol.PROMPT_VERSION_V2_SUBSAMPLE,
                        )
                        for is_source in (False, True)
                    },
                    "assigned": [
                        protocol.assigned_initial_subsample_prompt(agree, 3 - agree)
                        for agree in range(4)
                    ],
                    "observed": [
                        protocol.observation_subsample_prompt(agree, 3 - agree)
                        for agree in range(4)
                    ],
                    "action_format": protocol.ACTION_FORMAT,
                }

                self.assertEqual(_fingerprint(contract), expected_hash)

    def test_seeded_game_design_contract_is_immutable(self) -> None:
        contract: dict[str, object] = {}
        for seed in (0, 1, 7, 42, 1234, 2**31 - 1):
            design = protocol.build_design(seed)
            contract[str(seed)] = {
                "design": [design.source_index, design.correct_bit],
                "iid": protocol.build_iid_initial_votes(seed, design),
                "exact": {
                    str(support): protocol.build_exact_initial_votes(
                        seed,
                        design,
                        support,
                    )
                    for support in range(1, 11)
                },
                "followers": {
                    str(count): protocol.build_majority_follower_indices(
                        seed,
                        design,
                        count,
                    )
                    for count in range(10)
                },
            }

        self.assertEqual(_fingerprint(contract), DESIGN_CONTRACT_SHA256)

    def test_v2_subsample_schedule_is_immutable(self) -> None:
        contract = {
            str(seed): {
                str(round_number): {
                    str(agent_index): protocol.build_v2_subsample_indices(
                        seed, round_number, agent_index
                    )
                    for agent_index in range(protocol.NUM_AGENTS)
                }
                for round_number in (1, 2, 7, 15)
            }
            for seed in (0, 1, 7, 42, 1234, 2**31 - 1)
        }

        self.assertEqual(_fingerprint(contract), V2_SUBSAMPLE_CONTRACT_SHA256)


if __name__ == "__main__":
    unittest.main()
