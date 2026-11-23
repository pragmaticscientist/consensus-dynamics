"""CPU integration fixtures for isolated retrospective reasons; no live requests."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from consensus_dynamics import pnas_individual_v8 as v8, pnas_v8_controls as controls, pnas_v8_rationale as design
from consensus_dynamics.gemma_departure_probe_v2 import ACTION_ONLY
from consensus_dynamics.gemma_masked_explorer import history_for_agent
from scripts.experiments.control.probes import run_pnas_v8_controls as runner
from scripts.experiments.pipelines import pnas_v8_controller as controller
from scripts.analysis import analyze_pnas_v8_rationale as analysis, analyze_pnas_individual_v8 as games
from tests.test_pnas_v8_controls import _scripted_parent
from tests.test_pnas_v8_runtime import FixtureResponse


def parent(root, round_number=1, support=1, replicate=1):
    game = _scripted_parent(support=support, replicate=replicate, focal_switch_rounds=(round_number,))
    focal = game["config"]["focal_agent"]
    for row in game["rounds"][1:]:
        next(c for c in row["calls"] if c["agent"] == focal)["reasoning_summaries"] = [f"native-private-trace-R{row['round']}"]
    path = root / f"parent-{round_number}-{support}-{replicate}.json"
    path.write_text(json.dumps(game))
    return {"task_id": game["task_id"], "path": str(path), "sha256": controls.file_sha256(path),
            "game": game, "meta": game["task"]}


class RationaleContractTests(unittest.TestCase):
    def test_frozen_text_only_replaces_output_instruction(self):
        design.check_contract();v8.check_prompt_contract()
        self.assertEqual(design.OPENING, "You have just chosen SWITCH. Before that decision, the opinion you adopted was held by a minority of participants.")
        self.assertEqual(design.OPEN_QUESTION, "What was your main reason for choosing SWITCH in the decision you just made? Answer in one sentence.")
        self.assertEqual(design.CATEGORICAL_QUESTION, "Which option best describes your main reason for choosing SWITCH in the decision you just made? Choose one.")
        for fmt, output in (("open", design.OPEN_OUTPUT), ("categorical", design.CATEGORICAL_OUTPUT)):
            self.assertEqual(design.instructions(fmt), v8.UNINFORMED_INSTRUCTIONS.replace(ACTION_ONLY, output, 1))
        self.assertNotIn("exactly", design.prompt("open"))
        self.assertNotIn("exactly", design.prompt("categorical", "AB"))
        self.assertEqual(design.prompt("open").count(design.CORRECTNESS), 0)
        for order in ("AB", "BA"):
            self.assertIn("(c) " + design.OTHER, design.prompt("categorical", order))
        self.assertEqual(len(set(design.protocol_ids().values())), 4)
        self.assertEqual(v8.schedule()["fixed_schedule_games"], 3400)
        with self.assertRaisesRegex(ValueError, "analyze_pnas_v8_rationale"):
            games.collect([], "rationale-probes")

    def test_native_r1_r15_history_and_client_seed_without_future_or_other_copy(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for decision in (1, 15):
                p = parent(root, decision)
                original = copy.deepcopy(p["game"])
                tasks = design.derive_tasks({p["task_id"]: p}, "departure")
                self.assertEqual(len(tasks), 2)
                for task in tasks:
                    ctx = design.request_context(p["game"], task)
                    native = history_for_agent(p["game"]["rounds"][:decision + 1], task["agent"])
                    self.assertEqual(ctx["history_sha256"], design.fingerprint(native))
                    self.assertEqual(ctx["messages"][1:-1], native[1:])
                    self.assertIn(f"native-private-trace-R{decision}", json.dumps(ctx["messages"]))
                    self.assertNotIn(f"native-private-trace-R{decision+1}", json.dumps(ctx["messages"]))
                    self.assertEqual(json.loads(ctx["messages"][-2]["content"]), {"action": "switch"})
                    self.assertEqual(len(ctx["messages"]), 2 + 2 * decision)
                    self.assertEqual(ctx["diagnostic_turn_index"], decision + 1)
                    client = runner.client_for("http://127.0.0.1:8000/v1", seed=task["seed"], agent=task["agent"])
                    previous = client.restore_history(ctx["messages"][:-1])
                    actual = client._messages_for_turn(instructions=ctx["instructions"], prompt=ctx["prompt"], previous_response_id=previous)
                    self.assertEqual(actual, ctx["messages"])
                    self.assertEqual(client._request_seed(actual), ctx["request_seed"])
                    self.assertEqual(sum(m["role"] == "user" for m in actual), decision + 1)
                    if task["format"] == "open":
                        self.assertNotIn(design.CORRECTNESS, json.dumps(actual))
                        self.assertNotIn(design.EXPLORATION, json.dumps(actual))
                self.assertEqual(p["game"], original)

    def test_supported_tie_is_retained_using_predecision_minorities(self):
        with tempfile.TemporaryDirectory() as td:
            p = parent(Path(td), support=3)
            focal = p["game"]["config"]["focal_agent"]
            after = p["game"]["rounds"][1]
            target = after["votes"][focal]
            # Diagnostic selector fixture: postupdate label cannot censor an event.
            after["votes"] = [target] * 5 + [1-target] * 5
            after["votes"][focal], after["votes"][0] = target, after["votes"][focal]
            tasks = design.derive_tasks({p["task_id"]: p}, "supported")
            self.assertEqual(len(tasks), 2)
            self.assertEqual(tasks[0]["disagree_count"], 3)
            self.assertNotEqual(tasks[0]["post_switch_status"], "minority")
            ctx = design.request_context(p["game"], tasks[0])
            self.assertNotIn("post_switch_support", ctx)
            self.assertFalse(ctx["new_population_feedback"])

    def test_assignments_are_stable_and_c_is_fixed(self):
        with tempfile.TemporaryDirectory() as td:
            parents = {}
            for replicate in range(1, 11):
                p = parent(Path(td), replicate=replicate)
                parents[p["task_id"]] = p
            first = design.derive_tasks(parents, "departure")
            second = design.derive_tasks(dict(reversed(list(parents.items()))), "departure")
            self.assertEqual(first, second)
            frozen = design.assignment_manifest(first)
            self.assertEqual(frozen["counts"], {"AB": 5, "BA": 5})
            self.assertEqual(frozen["assignments"][0]["counterbalance_order"], "AB")
            self.assertTrue(all(t["choice_mapping"]["c"] == "other" for t in first))
            selected = controls.select_task_ids(first, {"task_ids": [first[-1]["task_id"]]})
            self.assertEqual(selected, [first[-1]])
            with self.assertRaises(ValueError):
                controls.select_task_ids(first, {"task_ids": ["unknown-format-task"]})

    def test_strict_json_accepts_free_text_and_flags_sentences_manually(self):
        for text in ("I tested reactions.", "Mr. A seemed right. I switched.", "理由", "a\nb"):
            design.validate_values("open", {"reason": text})
        for values in ({"reason": " "}, {"reason": 1}, {"reason": "x", "choice": "a"}, {"choice": "a"}):
            with self.assertRaises(ValueError):design.validate_values("open", values)
        for choice in ("a", "b", "c"):design.validate_values("categorical", {"choice": choice})
        for choice in ("A", "correctness", "ab", 1):
            with self.assertRaises(ValueError):design.validate_values("categorical", {"choice": choice})
        with self.assertRaises(ValueError):design.decode_values('{"choice":"a","choice":"b"}')

    def test_actual_request_payload_response_artifact_and_hash_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td);p = parent(root, 15)
            task = design.derive_tasks({p["task_id"]: p}, "departure")[0]
            definition = {"tasks": [task], "serving": runner.serving_metadata(parallel_games=1)}
            args = SimpleNamespace(base_url="http://127.0.0.1:18888/v1")
            payloads = []
            def request(req, **kwargs):
                payloads.append(json.loads(req.data))
                return FixtureResponse({"id": "native-rationale-response", "choices": [{"finish_reason": "stop",
                    "message": {"content": '{"reason":"I wanted to test reactions."}', "reasoning": "new diagnostic trace"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20}})
            with patch("urllib.request.urlopen", side_effect=request):
                record = runner.run_rationale(args, task, root / "response.json", definition, p, job_id="fixture")
            self.assertEqual(len(payloads), 1)
            payload = payloads[0]
            self.assertEqual(payload["messages"], record["request_context"]["messages"])
            self.assertEqual(payload["seed"], record["request_context"]["request_seed"])
            self.assertEqual(payload["response_format"]["json_schema"]["schema"], design.schema("departure", "open")["schema"])
            self.assertEqual(record["response"]["reasoning_summaries"], ["new diagnostic trace"])
            design.validate_artifact(record, p, task=task, definition=definition)
            self.assertEqual(controls.classify_v8_artifact(record), "rationale-probe")
            bad = copy.deepcopy(record);bad["request_context"]["messages"][-2]["reasoning"] = "changed"
            with self.assertRaises(ValueError):design.validate_artifact(bad, p, task=task, definition=definition)
            Path(p["path"]).write_text("changed source")
            with self.assertRaises(ValueError):design.validate_artifact(record, p, task=task, definition=definition)

    def test_blinded_export_and_manual_join_retain_disagreement(self):
        rows = [dict(cohort="departure", source_history_id="source", format="open", status="valid",
                     reason="I tested reactions.", path="/tmp/source.json", sha256="a"*64),
                dict(cohort="departure", source_history_id="source", format="categorical", status="valid", normalized_choice="correctness")]
        review = analysis.review_export(rows)[0]
        self.assertFalse({"choice", "normalized_choice", "choice_mapping", "counterbalance_order"} & set(review))
        with self.assertRaises(ValueError):analysis.join_review(rows, [review])
        review.update(reviewer="human", sentence_compliance="yes", theme="exploration", mixed="no", unclear="no")
        joined = analysis.join_review(rows, [review])[0]
        self.assertFalse(joined["theme_matches_categorical"])
        self.assertEqual(joined["theme"], "exploration")
        self.assertEqual(joined["categorical_choice"], "correctness")
        summary = analysis.summarize(rows)
        correct = next(row for row in summary if row.get("reason_category") == "correctness" and row["cohort"] == "departure")
        self.assertEqual(correct["percent_of_valid"], 100)

    def test_native_replay_guard_does_not_send_existing_valid_task(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=parent(root)
            task=design.derive_tasks({p["task_id"]:p}, "departure")[0]
            output=root/"output";output.mkdir()
            runner.artifact_path(output,task).write_text('{"status":"complete"}')
            args=SimpleNamespace(output_root=output, family="rationale-probes", treatment="departure", job_id="999001", task_ids_file=None, base_url="http://127.0.0.1:8000/v1")
            plan={"definition":{"tasks":[task],"shard":{"index":0,"count":1}},"definition_sha256":"a"*64}
            with patch.object(runner,"check_vllm_server_health",return_value=(True,"healthy")), patch.object(runner,"run_rationale") as send:
                result=runner.run_campaign(args,plan,{p["task_id"]:p})
            send.assert_not_called()
            self.assertEqual(result["status"],"incomplete")
            self.assertEqual(result["failed_tasks"][0]["task_id"],task["task_id"])


if __name__ == "__main__":unittest.main()

class AuditedRecoveryUnionTests(unittest.TestCase):
    def test_failed_original_valid_recovery_preserves_both_and_requires_native_authority(self):
        original = {"task_id": "event/open", "root": "/original", "status": "invalid", "sha256": "a"*64}
        recovered = {"task_id": "event/open", "root": "/recovery", "status": "valid", "sha256": "b"*64}
        audit = {"roots": ["/original", "/recovery"], "tasks": {"event/open": {"attempts": [
            {"root": "/original", "status": "failed"}, {"root": "/recovery", "status": "valid"}]}}}
        with self.assertRaisesRegex(ValueError, "verified native"):
            analysis.reconcile_attempts([original, recovered], [])
        selected = analysis.reconcile_attempts([original, recovered], [audit])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["status"], "valid")
        self.assertEqual([item["sha256"] for item in selected[0]["attempts"]], ["a"*64, "b"*64])
        with self.assertRaisesRegex(ValueError, "duplicate valid"):
            analysis.reconcile_attempts([{**original, "status": "valid"}, recovered], [audit])
        with self.assertRaisesRegex(ValueError, "differ"):
            analysis.reconcile_attempts([original, {**recovered, "status": "missing"}], [audit])

    def test_missing_original_and_journaled_uncertainty_are_visible_after_recovery(self):
        original = {"task_id": "event/categorical", "root": "/original", "status": "invalid", "journal_without_response": True}
        recovered = {"task_id": "event/categorical", "root": "/recovery", "status": "valid"}
        audit = {"roots": ["/original", "/recovery"], "tasks": {"event/categorical": {"attempts": [
            {"root": "/original", "status": "missing"}, {"root": "/recovery", "status": "valid"}]}}}
        selected = analysis.reconcile_attempts([original, recovered], [audit])[0]
        self.assertEqual(selected["attempts"][0]["status"], "invalid")
        self.assertTrue(selected["attempts"][0]["journal_without_response"])

class TransportAndRuntimeTests(unittest.TestCase):
    def test_both_formats_use_strict_native_payload_with_empty_reasoning_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            p=parent(Path(td))
            tasks=design.derive_tasks({p["task_id"]:p},"departure")
            for task in tasks:
                context=design.request_context(p["game"],task)
                client=runner.client_for("http://127.0.0.1:8000/v1",seed=task["seed"],agent=task["agent"])
                previous=client.restore_history(context["messages"][:-1])
                values={"reason":"I tested reactions."} if task["format"]=="open" else {"choice":"b"}
                calls=[]
                def send(request, **kwargs):
                    calls.append(json.loads(request.data))
                    return FixtureResponse({"id":"response", "choices":[{"finish_reason":"stop",
                        "message":{"content":json.dumps(values)}}],"usage":{"prompt_tokens":10,"completion_tokens":10}})
                with patch("urllib.request.urlopen",side_effect=send):
                    result=runner._create_confidence(client,context,previous,
                        validator=lambda v:design.validate_values(task["format"],v),label="rationale",json_decoder=design.decode_values)
                self.assertEqual(len(calls),1)
                self.assertEqual(result.values,values)
                self.assertEqual(result.reasoning_summaries,())
                self.assertEqual(calls[0]["messages"],context["messages"])
                self.assertEqual(calls[0]["response_format"]["json_schema"]["schema"],context["schema"]["schema"])
                self.assertEqual(calls[0]["thinking_token_budget"],2048)
                self.assertTrue(calls[0]["include_reasoning"])

    def test_rationale_runtime_has_no_game_multiplier_and_binds_audited_request_counts(self):
        from scripts.experiments.pipelines import submit_pnas_individual_v8 as public
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            post=root/"post.json"
            post.write_text(json.dumps({"schema_version":"pnas_v8_rationale_historical_post_timing_v1",
                "native_valid_requests":324,"reference_parallel_requests":1,"maximum_observed_request_seconds":2,
                "measured_startup_seconds":10,"measured_finalization_seconds":10}))
            runtime={"schema_version":"pnas_v8_runtime_estimate_v1","family":"rationale-probes","model":"gemma4-31b",
                "condition":"departure","selected_games":94,"parallel_games":1,"num_rounds":16,
                "expected_seconds":240,"supports":list(v8.SUPPORTS),"seed_values":list(v8.SEEDS),
                "native_definition_sha256":"a"*64,"decision_workload_multiplier":1,
                "workload_unit":"one post-SWITCH diagnostic request",
                "historical_post_reference":{"path":str(post),"sha256":controls.file_sha256(post)}}
            path=root/"runtime.json";path.write_text(json.dumps(runtime))
            args=SimpleNamespace(runtime_evidence=None,estimated_runtime_minutes=4,runtime_reference=str(path),walltime_margin_minutes=40)
            plan=public.runtime_plan(args,"rationale-probes","gemma4-31b",94,condition="departure")
            self.assertEqual(plan["walltime_seconds"],2640)
            with self.assertRaises(ValueError):public.runtime_plan(args,"rationale-probes","gemma4-31b",58,condition="departure")
            runtime["decision_workload_multiplier"]=15/14;path.write_text(json.dumps(runtime))
            with self.assertRaisesRegex(ValueError,"post diagnostics"):
                public.runtime_plan(args,"rationale-probes","gemma4-31b",94,condition="departure")
            args.runtime_evidence=path
            with self.assertRaisesRegex(ValueError,"no 15/14"):
                public.runtime_plan(args,"rationale-probes","gemma4-31b",94,condition="departure")
