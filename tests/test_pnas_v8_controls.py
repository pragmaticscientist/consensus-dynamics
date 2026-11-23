"""V8 control provenance, extended observation windows, and isolated probes."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from consensus_dynamics.core import Usage
from scripts.experiments.control.probes import run_pnas_v8_controls as runner

from consensus_dynamics import pnas_individual_v8 as v8, pnas_v8_controls as controls
from consensus_dynamics import gemma_departure_probe_v2 as legacy
from consensus_dynamics.experiment import (
    assigned_initial_prompt, observation_prompt, role_instructions, rules_for_instruction_variant,
)
from consensus_dynamics.vllm_activation import request_seed_for_round
from scripts.experiments.control.probes._fixed_majority_runtime import (
    build_fixed_majority_design, prepare_round,
)

def _scripted_parent(*, support: int = 1, replicate: int = 1,
                     focal_switch_rounds: tuple[int, ...] = ()) -> dict:
    seed = v8.seeds_for_family("scripted-parents")[replicate - 1]
    assignment = build_fixed_majority_design(seed,
        assignment_namespace=controls.PARENT_ASSIGNMENT_NAMESPACE,
        initial_correct_support=support, focal_initially_correct=False)
    design = v8.PARENT_DESIGN
    rules = rules_for_instruction_variant("individual_goal", prompt_version="v8")
    instructions = role_instructions(False, instruction_variant="individual_goal", prompt_version="v8",
                                     protocol_variant=design)
    prompts = {"initial": assigned_initial_prompt(0, 9, population_size=10, prompt_version="v8"),
               "later": observation_prompt(0, 9, population_size=10, prompt_version="v8")}
    task_id = f"support-{support:02d}/rep-{replicate:02d}"
    config = {"model": controls.v8_model("gemma4-31b"), "prompt_version": "v8",
        "instruction_variant": "individual_goal", "num_agents": 10, "population_size": 10,
        "num_rounds": 16, "decision_rounds": 15, "state_count": 16, "post_consensus_rounds": None, "initialization": "exact_correct_support",
        "initial_correct_support": support, "protocol_variant": design,
        "focal_agent": assignment.focal_index,
        "majority_follower_indices": list(assignment.majority_follower_indices),
        "custom_initializer": "gemma4_scripted_explorer_v1",
        "prompt_sha256": v8.fingerprint(rules),
        "decision_prompt_sha256": {key: v8.fingerprint(value) for key, value in prompts.items()}}
    game = {"artifact_schema": "pnas_v8_scripted_parent_game_v1", "experiment_id": v8.PARENT_DESIGN,
        "protocol": v8.protocol_id(family=design), "status": "complete",
        "task": {"task_id": task_id, "model": "gemma4-31b", "support": support,
                 "replicate": replicate, "seed": seed},
        "task_id": task_id, "seed": seed, "source_index": assignment.source_index,
        "correct_bit": assignment.correct_bit, "config": config,
        "contract_sha256": v8.fingerprint({"protocol": v8.protocol_id(family=design),
            "rules": rules, "instructions": instructions}),
        "rounds": [{"round": 0, "origin": "assigned_initial_state",
            "votes": list(assignment.initial_votes), "correct_support": support, "calls": []}]}
    for round_number in range(1, 16):
        votes = game["rounds"][-1]["votes"]
        prepared = prepare_round(votes, assignment)
        agree, disagree = controls.counts(votes, assignment.focal_index)
        prompt = (assigned_initial_prompt if round_number == 1 else observation_prompt)(agree, disagree, prompt_version="v8")
        focal_call = {"agent": assignment.focal_index, "is_source": False, "decision_type": "llm",
            "agree_count": agree, "disagree_count": disagree, "instructions": instructions,
            "prompt": prompt, "request_seed": request_seed_for_round(sampling_seed=seed,
                agent_index=assignment.focal_index, round_number=round_number),
            "action": "switch" if round_number in focal_switch_rounds else "stay",
            "response_id": f"response-{round_number}", "usage": {k: 0 for k in controls.USAGE_FIELDS},
            "reasoning_summaries": []}
        game["rounds"].append(controls.round_from_calls(votes, source_index=assignment.source_index,
            correct_bit=assignment.correct_bit, round_number=round_number, focal_call=focal_call,
            scripted_calls=prepared.scripted_calls, origin="synchronous_action"))
    game["summary"] = {"generated_llm_calls": 15, "total_usage": {k: 0 for k in controls.USAGE_FIELDS},
                       "termination_reason": "max_rounds"}
    return game



class NativeActionFixture:
    """Exercise runner request construction and replay without network/model work."""
    def __init__(self, switch_rounds=()):
        self.switch_rounds = set(switch_rounds)
        self.requests = []
        self.restored = []

    def restore_history(self, history):
        self.restored.append(copy.deepcopy(history))
        return "restored-prefix"

    def create_action(self, **request):
        self.requests.append(request)
        r = request["round_number"]
        return SimpleNamespace(action="switch" if r in self.switch_rounds else "stay",
            response_id=f"native-response-{r}", usage=Usage(1, 0, 0, 1),
            reasoning_summaries=(f"Native trace R{r}.",))


class V8ControlsContracts(unittest.TestCase):
    def test_native_parent_runner_writes_valid_sixteen_state_artifact(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "parent.json"
            client = NativeActionFixture()
            task = runner.scripted_parent_tasks()[0]
            args = SimpleNamespace(base_url="http://127.0.0.1:8000/v1")
            with patch.object(runner, "client_for", return_value=client):
                game = runner.run_scripted_parent(args, task, target, {"serving": {}}, job_id="cpu-fixture")
            controls.validate_scripted_parent(game, task)
            self.assertEqual(json.loads(target.read_text()), game)
            self.assertEqual(len(game["rounds"]), 16)
            self.assertEqual([request["round_number"] for request in client.requests], list(range(1, 16)))
            self.assertEqual(game["summary"]["generated_llm_calls"], 15)
            self.assertTrue(all(request["instructions"] == v8.UNINFORMED_INSTRUCTIONS for request in client.requests))
            self.assertIsNone(client.requests[0]["previous_response_id"])
            self.assertEqual(client.requests[-1]["previous_response_id"], "native-response-14")
            self.assertEqual(game["config"]["decision_prompt_sha256"], v8.prompt_contract()["decision_prompts"])

    def test_native_last_arrivals_preserve_saved_focal_trace_and_respond_by_r15(self):
        for pattern, fork, responses in (("one", 14, [15]), ("simultaneous", 14, [15]),
                                          ("staggered", 13, [14, 15])):
            with self.subTest(pattern=pattern), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                parent_path = root / "parent.json"
                args = SimpleNamespace(base_url="http://127.0.0.1:8000/v1", collection_window="full")
                with patch.object(runner, "client_for", return_value=NativeActionFixture()):
                    parent = runner.run_scripted_parent(args, runner.scripted_parent_tasks()[0], parent_path,
                                                        {"serving": {}}, job_id="cpu-fixture")
                record = {"task_id": parent["task_id"], "path": str(parent_path), "game": parent,
                          "sha256": controls.file_sha256(parent_path), "meta": parent["task"]}
                task = next(row for row in controls.arrival_tasks({parent["task_id"]: record},
                    treatment=pattern)[0] if row["fork_round"] == fork)
                task["model"] = "gemma4-31b"
                client = NativeActionFixture()
                with patch.object(runner, "client_for", return_value=client):
                    child = runner.run_arrival(args, task, root / "arrival.json", {"serving": {}}, record,
                                               job_id="cpu-fixture")
                controls.validate_arrival_branch(child, task)
                self.assertEqual([request["round_number"] for request in client.requests], responses)
                self.assertEqual(len(child["rounds"]), 16)
                self.assertIn(f"Native trace R{fork}.", json.dumps(client.restored[0]))
                self.assertEqual(child["rounds"][:fork], parent["rounds"][:fork])
                self.assertEqual(child["summary"]["generated_llm_calls"], len(responses))

    def test_native_q13_withdrawals_collect_both_responses_and_reuse_first(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            parent_path = root / "parent.json"
            args = SimpleNamespace(base_url="http://127.0.0.1:8000/v1", collection_window="figure2",
                                   family="withdrawals", treatment="sweep", output_root=root)
            with patch.object(runner, "client_for", return_value=NativeActionFixture()):
                parent = runner.run_scripted_parent(args, runner.scripted_parent_tasks()[0], parent_path,
                                                    {"serving": {}}, job_id="cpu-fixture")
            record = {"task_id": parent["task_id"], "path": str(parent_path), "game": parent,
                      "sha256": controls.file_sha256(parent_path), "meta": parent["task"]}
            task = next(row for row in controls.figure2_arrival_tasks({parent["task_id"]: record},
                treatment="simultaneous")[0] if row["fork_round"] == 12)
            task["model"] = "gemma4-31b"
            keep_path = root / "arrival.json"
            with patch.object(runner, "client_for", return_value=NativeActionFixture(switch_rounds=(13,))):
                keep = runner.run_arrival(args, task, keep_path, {"serving": {}}, record, job_id="cpu-fixture")
            keep_record = {**record, "task_id": keep["task_id"], "path": str(keep_path), "game": keep,
                           "sha256": controls.file_sha256(keep_path)}
            tasks, _ = runner.derive_tasks(args, {keep["task_id"]: keep_record})
            withdrawal = next(row for row in tasks if row["checkpoint_round"] == 13)
            client = NativeActionFixture()
            with patch.object(runner, "client_for", return_value=client):
                result = runner.run_withdrawal(args, withdrawal, root / "checkpoint.json", {"serving": {}},
                                               keep_record, job_id="cpu-fixture")
            self.assertEqual(len(client.requests), 5)
            self.assertEqual(set(request["round_number"] for request in client.requests), {14, 15})
            self.assertEqual(len(result["arms"]), 3)
            for ref in result["arms"]:
                child = json.loads(Path(ref["path"]).read_text())
                controls.validate_withdrawal_observation_window(child, child["task"], parent=keep_record)
                self.assertEqual(child["collection_end_round"], 15)
                self.assertEqual(child["summary"]["shared_inherited_llm_calls"],
                                 int(child["task"]["arm"] == "withdraw_consecutive"))

    def test_scripted_parent_is_fresh_v8_with_fifteen_synchronous_decisions(self):
        game = _scripted_parent()
        controls.validate_scripted_parent(game, game["task"])
        self.assertEqual(len(game["rounds"]), 16)
        self.assertTrue(all(len(row["calls"]) == 10 for row in game["rounds"][1:]))
        source = game["source_index"]
        self.assertTrue(all(next(call for call in row["calls"] if call["agent"] == source)["action"] == "stay"
                            for row in game["rounds"][1:]))
        bad = copy.deepcopy(game)
        bad["config"]["prompt_version"] = "v7"
        with self.assertRaises(ValueError):
            controls.validate_scripted_parent(bad, bad["task"])
        bad = copy.deepcopy(game)
        source_call = next(call for call in bad["rounds"][1]["calls"] if call["agent"] == source)
        source_call["decision_type"] = "llm"
        source_call["response_id"] = "unapproved-source-call"
        with self.assertRaisesRegex(ValueError, "source must be scripted"):
            controls.validate_v8_game(bad, bad["task"], expected_design=v8.PARENT_DESIGN)

    def test_arrivals_keep_last_observable_response_and_explicitly_censor_later_forks(self):
        game = _scripted_parent()
        parent = {"task_id": game["task_id"], "path": "/tmp/v8-parent.json", "sha256": "a" * 64,
                  "game": game, "meta": game["task"]}
        for pattern, last in (("one", 14), ("simultaneous", 14), ("staggered", 13)):
            tasks, censored = controls.arrival_tasks({parent["task_id"]: parent}, treatment=pattern,
                                                    fork_eligibility="focal-incorrect")
            self.assertEqual([task["fork_round"] for task in tasks], list(range(1, last + 1)))
            self.assertEqual([task["fork_round"] for task in censored], list(range(last + 1, 16)))
            self.assertTrue(all(row["status"] == "right_censored" and row["last_game_round"] == 15
                                for row in censored))
            audit = controls.arrival_selection_audit(tasks, censored, treatment=pattern,
                                                    fork_eligibility="focal-incorrect")
            self.assertEqual(audit["candidate_count"], 15)
            self.assertEqual(audit["selected_count"], last)
            self.assertEqual(audit["right_censored_followup_count"], 15 - last)
            self.assertTrue(all(task["focal_history_sha256"] and task["parent_prefix_sha256"] for task in tasks))

    def test_return_checkpoint_thirteen_has_two_responses_in_horizon(self):
        votes = [1, 1, 1] + [0] * 7
        game = {"correct_bit": 1, "config": {"prompt_version": "v8", "focal_agent": 1},
                "rounds": [{"round": r, "votes": votes[:], "correct_support": 3} for r in range(16)]}
        checkpoints, reasons = controls.arrival_withdrawal_checkpoints(game, fork_round=1,
            explorers=(2,), pattern="one")
        self.assertIn(13, checkpoints)
        self.assertNotIn(14, checkpoints)
        self.assertEqual(reasons["two_followup_decisions_after_R15"], 2)
        parent = {"task_id": "parent", "entry_round": 1, "companions": [0, 2], "focal_agent": 1}
        cycle, _ = controls.support_cycle_checkpoints(game, parent, arrival_pattern="together")
        self.assertEqual(cycle[-1]["checkpoint_round"], 13)
        self.assertTrue(all(row["checkpoint_round"] + 2 <= 15 for row in cycle))

    def test_r15_probe_uses_unchanged_question_and_only_predecision_history(self):
        game = _scripted_parent(focal_switch_rounds=(15,))
        focal = game["config"]["focal_agent"]
        for row in game["rounds"][1:]:
            next(call for call in row["calls"] if call["agent"] == focal)["reasoning_summaries"] = [f"trace-{row['round']}"]
        original = copy.deepcopy(game)
        for question in controls.QUESTION_TYPES:
            ctx = controls.probe_context(game, agent=focal, round_number=15, question=question,
                                        design=v8.PROBE_V2_DESIGNS[0])
            self.assertEqual((ctx["relative_agree_count"], ctx["relative_disagree_count"]), (8, 1))
            expected = legacy.OBSERVATION + "\n\n" + {
                "belief": legacy.BELIEF_QUESTION, "confidence": legacy.CONFIDENCE_QUESTION,
                "terminal_action": legacy.TERMINAL_QUESTION}[question]
            self.assertEqual(ctx["prompt"], expected)
            self.assertEqual(ctx["source_prefix_sha256"], controls.fingerprint(game["rounds"][:15]))
            history = json.dumps(ctx["messages"])
            self.assertNotIn("trace-15", history)
            self.assertIn("trace-14", history)
        self.assertEqual(game, original)

    def test_legacy_parents_rejected_before_dynamic_selection(self):
        game = _scripted_parent()
        game["config"]["prompt_version"] = "v7"
        parent = {"task_id": game["task_id"], "game": game, "meta": game["task"]}
        with self.assertRaises(ValueError): controls.arrival_tasks({"parent": parent}, treatment="one")
        with self.assertRaises(ValueError): controls.departure_events(game, probe_version="v2")
        with self.assertRaises(ValueError): controls.first_entry_candidates({"parent": parent})
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "v7-input.json"
            path.write_text(json.dumps({"campaign_family": "pnas_individual_v7_v1", "prompt_version": "v7",
                                        "objective": "individual", "kind": "baseline", "inputs": []}))
            with self.assertRaises(ValueError):
                controls.read_parent_manifest(path, expected_kind="baseline", expected_design=v8.BASELINE_DESIGN)

    def test_parent_hash_mismatch_rejected_before_artifact_reuse(self):
        game = _scripted_parent()
        with tempfile.TemporaryDirectory() as td:
            artifact = Path(td) / "game.json"
            artifact.write_text(json.dumps(game))
            manifest = Path(td) / "parents.json"
            manifest.write_text(json.dumps({"campaign_family": v8.CAMPAIGN_FAMILY, "prompt_version": "v8",
                "objective": "individual", "kind": "baseline", "protocol_design": v8.BASELINE_DESIGN,
                "inputs": [{**game["task"], "task_id": "gemma4-31b/support-01/rep-01",
                            "model": "gemma4-31b", "path": str(artifact), "sha256": "0" * 64}]}))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                controls.read_parent_manifest(manifest, expected_kind="baseline", expected_design=v8.BASELINE_DESIGN)


if __name__ == "__main__":
    unittest.main()
