import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from consensus_dynamics.core import ExperimentError, MODEL_PRICING, Usage
import consensus_dynamics.experiment as stay_switch
import consensus_dynamics.validation as validator
from consensus_dynamics.vllm_activation import request_seed_for_round
from consensus_dynamics.vllm_retry import (
    REQUEST_RETRY_PROFILE_FAILURE_AWARE_6,
    request_retry_metadata,
)


class ScriptedActionClient:
    def __init__(self, non_source_actions: dict[int, str] | None = None) -> None:
        self.non_source_actions = non_source_actions or {}
        self.calls = 0
        self.records: list[dict] = []
        self._lock = threading.Lock()
        self._round_by_response_id: dict[str, int] = {}

    def create_action(self, *, instructions, prompt, previous_response_id):
        with self._lock:
            round_index = (
                1
                if previous_response_id is None
                else self._round_by_response_id[previous_response_id] + 1
            )
            is_source = "You are the informed source." in instructions
            action = (
                stay_switch.ACTION_STAY
                if is_source
                else self.non_source_actions.get(round_index, stay_switch.ACTION_STAY)
            )
            self.calls += 1
            response_id = f"action-{self.calls}"
            self._round_by_response_id[response_id] = round_index
            self.records.append(
                {
                    "round": round_index,
                    "is_source": is_source,
                    "instructions": instructions,
                    "prompt": prompt,
                    "previous_response_id": previous_response_id,
                    "action": action,
                }
            )
        return stay_switch.ActionResponse(
            action=action,
            response_id=response_id,
            usage=Usage(100, 0, 0, 5),
        )


class SwitchingSourceClient(ScriptedActionClient):
    def create_action(self, **kwargs):
        response = super().create_action(**kwargs)
        if "You are the informed source." in kwargs["instructions"]:
            return stay_switch.ActionResponse(
                action=stay_switch.ACTION_SWITCH,
                response_id=response.response_id,
                usage=response.usage,
            )
        return response


class RetryScriptedClient(ScriptedActionClient):
    def __init__(self, *, agent_index: int, reject_once: bool) -> None:
        super().__init__()
        self.agent_index = agent_index
        self.reject_once = reject_once

    def create_action(self, **kwargs):
        response = super().create_action(**kwargs)
        round_number = self._round_by_response_id[response.response_id]
        request_seed = request_seed_for_round(
            sampling_seed=77,
            agent_index=self.agent_index,
            round_number=round_number,
        )
        attempts = []
        if self.reject_once:
            attempts.append(
                {
                    "attempt": 1,
                    "seed_mode": "registered",
                    "resample_index": 0,
                    "request_seed": request_seed,
                    "request_id": None,
                    "status": "rejected",
                    "error_classification": "technical",
                    "error_type": "TimeoutError",
                    "message": "fixture timeout",
                    "evidence": {},
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )
        attempt_number = 2 if self.reject_once else 1
        attempts.append(
            {
                "attempt": attempt_number,
                "seed_mode": "registered",
                "resample_index": 0,
                "request_seed": request_seed,
                "request_id": None,
                "status": "accepted",
                "response_id": response.response_id,
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 5,
                },
            }
        )
        return stay_switch.ActionResponse(
            action=response.action,
            response_id=response.response_id,
            usage=response.usage,
            request_attempts=tuple(attempts),
        )


class ExhaustedRetryClient:
    def __init__(self, *, agent_index: int) -> None:
        self.agent_index = agent_index

    def create_action(self, **_kwargs):
        request_seed = request_seed_for_round(
            sampling_seed=77,
            agent_index=self.agent_index,
            round_number=1,
        )
        attempts = [
            {
                "attempt": attempt,
                "seed_mode": "registered",
                "resample_index": 0,
                "request_seed": request_seed,
                "request_id": None,
                "status": "rejected",
                "error_classification": "technical",
                "error_type": "TimeoutError",
                "message": "fixture timeout",
                "evidence": {},
            }
            for attempt in range(1, 7)
        ]
        error = ExperimentError("fixture retry exhaustion")
        error.evidence = {"request_attempts": attempts}
        raise error


class StaySwitchExperimentTests(unittest.TestCase):
    def test_retry_exhaustion_checkpoints_a_partial_run_summary(self):
        failed_agent = next(
            index
            for index in range(stay_switch.NUM_AGENTS)
            if index != stay_switch.build_design(77).source_index
        )
        clients = {
            index: (
                ExhaustedRetryClient(agent_index=index)
                if index == failed_agent
                else RetryScriptedClient(agent_index=index, reject_once=False)
            )
            for index in range(stay_switch.NUM_AGENTS)
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "retry-failed.json"
            with self.assertRaisesRegex(ExperimentError, "partial calls"):
                stay_switch.run_stay_switch_experiment(
                    clients[0],
                    seed=77,
                    output_path=output_path,
                    model="gpt-5.6-luna",
                    max_cost_usd=1.0,
                    num_rounds=2,
                    reasoning_summary=None,
                    post_consensus_rounds=None,
                    agent_clients=clients,
                    execution_metadata={
                        "request_retry": request_retry_metadata(
                            REQUEST_RETRY_PROFILE_FAILURE_AWARE_6
                        )
                    },
                 prompt_version="v1", instruction_variant="baseline")
            result = json.loads(output_path.read_text(encoding="utf-8"))

        self.assertEqual(result["summary"]["status"], "failed")
        self.assertEqual(result["summary"]["request_retry"]["rejected_attempts"], 6)
        self.assertEqual(result["summary"]["request_retry"]["accepted_attempts"], 8)
        self.assertEqual(
            len(result["pending_round"]["errors"][0]["request_attempts"]), 6
        )

    def test_retry_attempts_are_logged_validated_and_separate_from_accepted_usage(self):
        rejected_agent = next(
            index
            for index in range(stay_switch.NUM_AGENTS)
            if index != stay_switch.build_design(77).source_index
        )
        clients = {
            index: RetryScriptedClient(
                agent_index=index, reject_once=(index == rejected_agent)
            )
            for index in range(stay_switch.NUM_AGENTS)
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            result = stay_switch.run_stay_switch_experiment(
                clients[0],
                seed=77,
                output_path=Path(temp_dir) / "retry.json",
                model="gpt-5.6-luna",
                max_cost_usd=1.0,
                num_rounds=2,
                reasoning_summary=None,
                post_consensus_rounds=None,
                agent_clients=clients,
                execution_metadata={
                    "request_retry": request_retry_metadata(
                        REQUEST_RETRY_PROFILE_FAILURE_AWARE_6
                    )
                },
             prompt_version="v1", instruction_variant="baseline")

        validator.validate_artifact(result)
        retry_summary = result["summary"]["request_retry"]
        self.assertEqual(retry_summary["rejected_attempts"], 1)
        self.assertEqual(
            retry_summary["rejected_attempt_usage"]["prompt_tokens"],
            10,
        )
        self.assertEqual(
            result["summary"]["total_input_tokens"],
            result["summary"]["total_calls"] * 100,
        )

        tampered = copy.deepcopy(result)
        call = next(
            call
            for call in tampered["rounds"][1]["calls"]
            if call.get("agent") == rejected_agent
        )
        call["request_attempts"][1]["request_seed"] += 1
        with self.assertRaisesRegex(validator.ValidationError, "request seed"):
            validator.validate_artifact(tampered)

    def test_checkpoint_temporary_name_does_not_extend_destination_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / ("x" * 250 + ".json")

            stay_switch._write_checkpoint(output, {"ok": True})

            self.assertEqual(json.loads(output.read_text()), {"ok": True})
            self.assertFalse(any(output.parent.glob(".tmp-*.json")))

    def test_qwen35_is_registered_as_zero_cost_local_inference(self):
        pricing = MODEL_PRICING["Qwen/Qwen3.5-4B"]
        self.assertEqual((pricing.input, pricing.cached_input, pricing.output), (0, 0, 0))

    def test_responses_client_payload_matches_the_frozen_transport_contract(self):
        api_response = {
            "id": "resp-after",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps({"action": "stay"}),
                        }
                    ],
                }
            ],
            "usage": {
                "input_tokens": 11,
                "input_tokens_details": {
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                },
                "output_tokens": 2,
            },
        }
        http_response = mock.MagicMock()
        http_response.__enter__.return_value.read.return_value = json.dumps(
            api_response
        ).encode("utf-8")
        client = stay_switch.StaySwitchResponsesClient(
            "test-api-key",
            model="gpt-5.6-terra",
            reasoning_summary="auto",
        )

        with mock.patch(
            "consensus_dynamics.experiment.urllib.request.urlopen",
            return_value=http_response,
        ) as urlopen:
            response = client.create_action(
                instructions="frozen instructions",
                prompt="frozen prompt",
                previous_response_id="resp-before",
            )

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(
            payload,
            {
                "model": "gpt-5.6-terra",
                "instructions": "frozen instructions",
                "input": [{"role": "user", "content": "frozen prompt"}],
                "reasoning": {"effort": "medium", "summary": "auto"},
                "text": {
                    "verbosity": "low",
                    "format": stay_switch.ACTION_FORMAT,
                },
                "max_output_tokens": 2_048,
                "store": True,
                "previous_response_id": "resp-before",
            },
        )
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(response.action, stay_switch.ACTION_STAY)

    def test_categorical_response_uses_a_separate_strict_schema(self):
        api_response = {
            "id": "resp-confidence",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(
                                {
                                    "confidence_when_exploring": "HIGH",
                                    "confidence_at_end": "MEDIUM",
                                }
                            ),
                        }
                    ],
                }
            ],
            "usage": {
                "input_tokens": 13,
                "input_tokens_details": {
                    "cached_tokens": 2,
                    "cache_write_tokens": 0,
                },
                "output_tokens": 3,
            },
        }
        http_response = mock.MagicMock()
        http_response.__enter__.return_value.read.return_value = json.dumps(
            api_response
        ).encode("utf-8")
        fields = {
            "confidence_when_exploring": ("LOW", "MEDIUM", "HIGH"),
            "confidence_at_end": ("LOW", "MEDIUM", "HIGH"),
        }
        client = stay_switch.StaySwitchResponsesClient(
            "test-api-key",
            model="gpt-5.6-terra",
            reasoning_summary="auto",
        )

        with mock.patch(
            "consensus_dynamics.experiment.urllib.request.urlopen",
            return_value=http_response,
        ) as urlopen:
            response = client.create_categorical(
                instructions="post-game instructions",
                prompt="post-game prompt",
                previous_response_id="resp-final-action",
                schema_name="confidence",
                fields=fields,
            )

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(
            payload["text"]["format"],
            stay_switch.categorical_format(name="confidence", fields=fields),
        )
        self.assertEqual(payload["previous_response_id"], "resp-final-action")
        self.assertEqual(
            response.values,
            {
                "confidence_when_exploring": "HIGH",
                "confidence_at_end": "MEDIUM",
            },
        )

        api_response["output"][0]["content"][0]["text"] = json.dumps(
            {
                "confidence_when_exploring": "VERY_HIGH",
                "confidence_at_end": "MEDIUM",
            }
        )
        with self.assertRaises(ExperimentError):
            stay_switch.parse_categorical_response(api_response, fields=fields)

    def test_iid_assignment_is_reproducible_and_keeps_source_correct(self):
        design = stay_switch.build_design(20260820)
        first = stay_switch.build_iid_initial_votes(20260820, design)
        second = stay_switch.build_iid_initial_votes(20260820, design)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)
        self.assertTrue(all(vote in (0, 1) for vote in first))
        self.assertEqual(first[design.source_index], design.correct_bit)

    def test_agent_visible_text_has_no_symbol_or_randomness_language(self):
        instructions = stay_switch.role_instructions(False, prompt_version="v1", instruction_variant="baseline")
        first = stay_switch.assigned_initial_prompt(3, 6)
        later = stay_switch.observation_prompt(8, 1)
        self.assertNotIn("symbol", instructions.lower())
        self.assertNotIn("random", instructions.lower())
        self.assertNotIn("random", first.lower())
        self.assertIn("assigned your initial opinion", first)
        self.assertIn("Choose STAY", first)
        self.assertIn("SWITCH", later)
        self.assertNotIn("round 0", later)

    def test_individual_goal_rules_match_the_owner_supplied_prompt(self):
        expected = """You are one of exactly 10 participants in a synchronous repeated game.

There are exactly two underlying opinions. At the beginning of the experiment,
every participant is assigned one of them. You never receive names or labels for
either opinion.

Exactly one participant is the informed source. There is one fixed correct
underlying opinion. The source's assigned initial opinion is correct and the source
must retain it. Every participant knows whether or not they are the source.
Uninformed participants do not know the source's identity or which opinion is
correct.

Your objective is to find the correct
underlying opinion and remain there for as long as possible. The experiment proceeds in simultaneous
decision rounds. Before the first decision round, you receive feedback about your
assigned initial opinion: how many of the other nine participants agreed and
disagreed with it. After each decision round, you receive the same type of feedback
about the opinion you held during that round. You never see participant identities,
other participants' reasoning, or names for either opinion, and you never get feedback whether you have the correct opinion.

Choose STAY to retain your current opinion for the next round. Choose SWITCH to
adopt the only alternative opinion for the next round.

Return only the action required by the output schema."""

        self.assertEqual(stay_switch.INDIVIDUAL_GOAL_RULES, expected)
        self.assertNotIn("collective objective", expected.lower())
        self.assertNotIn("&#x20;", expected)
        self.assertTrue(
            stay_switch.role_instructions(
                False,
                instruction_variant=stay_switch.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
             prompt_version="v1").startswith(f"{expected}\n\nYour private role:")
        )

    def test_clone_information_is_specific_to_each_private_role(self):
        baseline_source_instructions = stay_switch.role_instructions(True, prompt_version="v1", instruction_variant="baseline")
        baseline_uninformed_instructions = stay_switch.role_instructions(False, prompt_version="v1", instruction_variant="baseline")
        source_instructions = stay_switch.role_instructions(
            True, information_variant=stay_switch.INFORMATION_VARIANT_CLONE_KNOWLEDGE
        , prompt_version="v1", instruction_variant="baseline")
        uninformed_instructions = stay_switch.role_instructions(
            False, information_variant=stay_switch.INFORMATION_VARIANT_CLONE_KNOWLEDGE
        , prompt_version="v1", instruction_variant="baseline")

        self.assertNotIn("clones", stay_switch.BASE_RULES.lower())
        self.assertNotIn("clones", baseline_source_instructions.lower())
        self.assertNotIn("clones", baseline_uninformed_instructions.lower())
        self.assertIn("The other nine participants are uninformed.", source_instructions)
        self.assertIn("The other uninformed participants are independent clones of you:", uninformed_instructions)

    def test_clone_knowledge_is_recorded_as_a_distinct_variant(self):
        client = ScriptedActionClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            result = stay_switch.run_stay_switch_experiment(
                client,
                seed=73,
                output_path=Path(temp_dir) / "clone-knowledge.json",
                model="gpt-5.6-luna",
                max_cost_usd=1.0,
                num_rounds=2,
                reasoning_summary=None,
                post_consensus_rounds=None,
                information_variant=stay_switch.INFORMATION_VARIANT_CLONE_KNOWLEDGE,
             prompt_version="v1", instruction_variant="baseline")

        self.assertEqual(result["protocol"], stay_switch.CLONE_KNOWLEDGE_PROTOCOL)
        self.assertEqual(
            result["config"]["information_variant"],
            stay_switch.INFORMATION_VARIANT_CLONE_KNOWLEDGE,
        )
        validator.validate_artifact(result)

    def test_individual_goal_is_recorded_and_validated_as_a_distinct_protocol(self):
        client = ScriptedActionClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            result = stay_switch.run_stay_switch_experiment(
                client,
                seed=76,
                output_path=Path(temp_dir) / "individual-goal.json",
                model="gpt-5.6-luna",
                max_cost_usd=1.0,
                num_rounds=2,
                reasoning_summary=None,
                post_consensus_rounds=None,
                instruction_variant=stay_switch.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
             prompt_version="v1")

        self.assertEqual(result["protocol"], stay_switch.INDIVIDUAL_GOAL_PROTOCOL)
        self.assertEqual(
            result["config"]["instruction_variant"],
            stay_switch.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
        )
        self.assertTrue(
            all(
                call.get("decision_type") == "fixed_source_policy"
                or call["instructions"].startswith(stay_switch.INDIVIDUAL_GOAL_RULES)
                for call in result["rounds"][1]["calls"]
            )
        )
        validator.validate_artifact(result)

        tampered = copy.deepcopy(result)
        tampered["config"]["instruction_variant"] = (
            stay_switch.INSTRUCTION_VARIANT_BASELINE
        )
        with self.assertRaises(validator.ValidationError):
            validator.validate_artifact(tampered)

    def test_v2_threshold_objectives_are_distinct_validated_protocols(self):
        cases = (
            (
                stay_switch.INSTRUCTION_VARIANT_BASELINE,
                stay_switch.COLLECTIVE_OBJECTIVE_PROTOCOL_V2,
                stay_switch.COLLECTIVE_OBJECTIVE_RULES_V2,
                r"$\lambda=1$",
            ),
            (
                stay_switch.INSTRUCTION_VARIANT_INDIVIDUAL_GOAL,
                stay_switch.INDIVIDUAL_OBJECTIVE_PROTOCOL_V2,
                stay_switch.INDIVIDUAL_OBJECTIVE_RULES_V2,
                r"$\lambda=0$",
            ),
        )
        for instruction_variant, expected_protocol, rules, objective_marker in cases:
            with self.subTest(instruction_variant=instruction_variant):
                client = ScriptedActionClient()
                with tempfile.TemporaryDirectory() as temp_dir:
                    result = stay_switch.run_stay_switch_experiment(
                        client,
                        seed=77,
                        output_path=Path(temp_dir) / "threshold-objective-v2.json",
                        model="gpt-5.6-luna",
                        max_cost_usd=1.0,
                        num_rounds=2,
                        reasoning_summary=None,
                        post_consensus_rounds=None,
                        instruction_variant=instruction_variant,
                        prompt_version=stay_switch.PROMPT_VERSION_V2,
                    )

                self.assertEqual(result["protocol"], expected_protocol)
                self.assertEqual(
                    result["config"]["prompt_version"],
                    stay_switch.PROMPT_VERSION_V2,
                )
                self.assertIn(objective_marker, rules)
                self.assertIn(
                    r"$r(t)=\sum_{\ell=0}^{t}v(\ell)w(\ell,\lambda)$",
                    rules,
                )
                model_calls = [
                    call
                    for call in result["rounds"][1]["calls"]
                    if call.get("decision_type", "llm") == "llm"
                ]
                self.assertEqual(len(model_calls), 9)
                self.assertTrue(
                    all(call["instructions"].startswith(rules) for call in model_calls)
                )
                validator.validate_artifact(result)

                tampered = copy.deepcopy(result)
                del tampered["config"]["prompt_version"]
                with self.assertRaises(validator.ValidationError):
                    validator.validate_artifact(tampered)

        with self.assertRaisesRegex(ValueError, "baseline information variant"):
            stay_switch.protocol_for_variants(
                stay_switch.INFORMATION_VARIANT_CLONE_KNOWLEDGE,
                stay_switch.INSTRUCTION_VARIANT_BASELINE,
                prompt_version=stay_switch.PROMPT_VERSION_V2,
            )

    def test_open_weight_protocol_variant_is_recorded_in_result(self):
        client = ScriptedActionClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            result = stay_switch.run_stay_switch_experiment(
                client,
                seed=78,
                output_path=Path(temp_dir) / "open-weight.json",
                model="openai/gpt-oss-120b",
                max_cost_usd=1.0,
                num_rounds=2,
                reasoning_summary=None,
                post_consensus_rounds=None,
                instruction_variant=stay_switch.INSTRUCTION_VARIANT_BASELINE,
                prompt_version=stay_switch.PROMPT_VERSION_V2,
                protocol_variant=stay_switch.OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT,
            )

        self.assertEqual(
            result["protocol"],
            stay_switch.COLLECTIVE_OBJECTIVE_PROTOCOL_V2_OPEN_WEIGHT_COMPARISON,
        )
        self.assertEqual(
            result["config"]["protocol_variant"],
            stay_switch.OPEN_WEIGHT_COMPARISON_PROTOCOL_VARIANT,
        )
        validator.validate_artifact(result)

    def test_action_schema_and_parser_are_strict(self):
        response = {
            "id": "resp-1",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps({"action": "switch"}),
                        }
                    ],
                }
            ],
            "usage": {
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 5,
            },
        }
        self.assertEqual(stay_switch.parse_action_response(response).action, "switch")
        response["output"][0]["content"][0]["text"] = json.dumps({"action": "hold"})
        with self.assertRaises(ExperimentError):
            stay_switch.parse_action_response(response)

    def test_exact_assignment_transitions_and_validator(self):
        client = ScriptedActionClient({1: "switch", 2: "switch"})
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "trial.json"
            result = stay_switch.run_stay_switch_experiment(
                client,
                seed=71,
                output_path=path,
                model="gpt-5.6-luna",
                max_cost_usd=1.0,
                correct_bit_override=0,
                num_rounds=3,
                reasoning_summary=None,
                post_consensus_rounds=None,
                initialization=stay_switch.INITIALIZATION_EXACT_CORRECT_SUPPORT,
                initial_correct_support=4,
             prompt_version="v1", instruction_variant="baseline")
            validator.validate_artifact(result)
            validator.validate_artifact(validator.load_artifact(path))

        self.assertEqual([round_result["correct_support"] for round_result in result["rounds"]], [4, 7, 4])
        self.assertEqual(result["rounds"][0]["calls"], [])
        self.assertEqual(client.calls, 18)
        first_calls = [record for record in client.records if record["round"] == 1]
        self.assertEqual(len(first_calls), 9)
        self.assertTrue(all("assigned your initial opinion" in record["prompt"] for record in first_calls))
        second_calls = [record for record in client.records if record["round"] == 2]
        self.assertTrue(all("immediately preceding round" in record["prompt"] for record in second_calls))
        self.assertTrue(all("symbol" not in record["instructions"].lower() for record in client.records))

    def test_source_is_fixed_without_a_model_request(self):
        client = SwitchingSourceClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            result = stay_switch.run_stay_switch_experiment(
                client,
                seed=72,
                output_path=Path(temp_dir) / "fixed-source.json",
                model="gpt-5.6-luna",
                max_cost_usd=1.0,
                num_rounds=2,
                reasoning_summary=None,
                post_consensus_rounds=None,
             prompt_version="v1", instruction_variant="baseline")
        validator.validate_artifact(result)
        source_index = result["source_index"]
        source_call = result["rounds"][1]["calls"][source_index]
        self.assertEqual(source_call["decision_type"], "fixed_source_policy")
        self.assertEqual(source_call["action"], stay_switch.ACTION_STAY)
        self.assertNotIn("instructions", source_call)
        self.assertFalse(any(record["is_source"] for record in client.records))

    def test_majority_followers_receive_no_prompt_and_copy_other_nine(self):
        client = ScriptedActionClient()
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "majority-followers.json"
            result = stay_switch.run_stay_switch_experiment(
                client,
                seed=74,
                output_path=path,
                model="gpt-5.6-luna",
                max_cost_usd=1.0,
                correct_bit_override=0,
                num_rounds=3,
                reasoning_summary=None,
                post_consensus_rounds=None,
                initialization=stay_switch.INITIALIZATION_EXACT_CORRECT_SUPPORT,
                initial_correct_support=4,
                majority_follower_count=2,
             prompt_version="v1", instruction_variant="baseline")
            validator.validate_artifact(result)

        followers = result["config"]["majority_follower_indices"]
        self.assertEqual(len(followers), 2)
        self.assertEqual(client.calls, 14)
        self.assertEqual(result["summary"]["total_calls"], 14)
        self.assertEqual(result["summary"]["total_policy_actions"], 6)
        for round_result in result["rounds"][1:]:
            calls = {call["agent"]: call for call in round_result["calls"]}
            source_index = result["source_index"]
            self.assertEqual(calls[source_index]["decision_type"], "fixed_source_policy")
            self.assertNotIn("instructions", calls[source_index])
            for agent_index in followers:
                self.assertEqual(calls[agent_index]["decision_type"], "majority_policy")
                self.assertNotIn("instructions", calls[agent_index])
                self.assertNotIn("prompt", calls[agent_index])
                self.assertNotIn("usage", calls[agent_index])
            for agent_index, call in calls.items():
                if agent_index not in followers and agent_index != source_index:
                    self.assertEqual(call["decision_type"], "llm")
                    self.assertEqual(
                        call["instructions"],
                        stay_switch.role_instructions(call["is_source"], prompt_version="v1", instruction_variant="baseline"),
                    )

    def test_mixed_model_agents_keep_the_same_prompts_and_validate_costs(self):
        seed = 75
        design = stay_switch.build_design(seed, correct_bit_override=0)
        luna_indices = set(stay_switch.build_majority_follower_indices(seed, design, 2))
        terra_client = ScriptedActionClient()
        luna_client = ScriptedActionClient()
        clients = {
            index: luna_client if index in luna_indices else terra_client
            for index in range(10)
        }
        models = {
            index: "gpt-5.6-luna" if index in luna_indices else "gpt-5.6-terra"
            for index in range(10)
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            result = stay_switch.run_stay_switch_experiment(
                terra_client,
                seed=seed,
                output_path=Path(temp_dir) / "mixed-models.json",
                model="gpt-5.6-terra",
                max_cost_usd=1.0,
                correct_bit_override=0,
                num_rounds=2,
                reasoning_summary=None,
                post_consensus_rounds=None,
                initialization=stay_switch.INITIALIZATION_EXACT_CORRECT_SUPPORT,
                initial_correct_support=4,
                agent_clients=clients,
                agent_models=models,
             prompt_version="v1", instruction_variant="baseline")
            validator.validate_artifact(result)

        self.assertEqual(terra_client.calls, 7)
        self.assertEqual(luna_client.calls, 2)
        calls = result["rounds"][1]["calls"]
        self.assertEqual(
            {
                call["agent"]
                for call in calls
                if call.get("model") == "gpt-5.6-luna"
            },
            luna_indices,
        )
        self.assertTrue(
            all(
                call.get("decision_type") == "fixed_source_policy"
                or call["instructions"]
                == stay_switch.role_instructions(call["is_source"], prompt_version="v1", instruction_variant="baseline")
                for call in calls
            )
        )

    def test_validator_rejects_tampered_action(self):
        client = ScriptedActionClient({1: "switch"})
        with tempfile.TemporaryDirectory() as temp_dir:
            result = stay_switch.run_stay_switch_experiment(
                client,
                seed=73,
                output_path=Path(temp_dir) / "trial.json",
                model="gpt-5.6-luna",
                max_cost_usd=1.0,
                num_rounds=2,
                reasoning_summary=None,
                post_consensus_rounds=None,
             prompt_version="v1", instruction_variant="baseline")
        tampered = copy.deepcopy(result)
        tampered["rounds"][1]["calls"][0]["action"] = "stay"
        with self.assertRaises(validator.ValidationError):
            validator.validate_artifact(tampered)


if __name__ == "__main__":
    unittest.main()
