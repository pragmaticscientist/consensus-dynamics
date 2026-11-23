"""Initial dynamic probe plans use native V8 parents; no model or Slurm calls."""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from consensus_dynamics import experiment, pnas_individual_v8 as v8, pnas_v8_controls as controls
from consensus_dynamics.core import Usage
from consensus_dynamics.vllm_model_registry import VLLM_MODEL_SPECS
from scripts.analysis import analyze_pnas_individual_v8 as analysis
from scripts.experiments.control.probes import run_pnas_v8_controls as native
from scripts.experiments.pipelines import submit_pnas_individual_v8 as planner
from scripts.experiments.pipelines import pnas_v8_policy as policy
from tests.test_pnas_v8_runtime import snapshot


REPOSITORY = Path(__file__).resolve().parents[1]


class OneDepartureClient:
    """One initially wrong participant switches at R2; all others stay."""
    def __init__(self, support, *, switch=True):
        self.support, self.switch = support, switch
        self.responses = {}
        self.chosen = False
        self.lock = threading.Lock()

    def create_action(self, *, instructions, prompt, previous_response_id):
        with self.lock:
            if previous_response_id is None:
                round_number = 1
                focal = not self.chosen and f"{9-self.support} agreed with you" in prompt
                self.chosen |= focal
            else:
                previous_round, focal = self.responses[previous_response_id]
                round_number = previous_round + 1
            action = "switch" if self.switch and focal and round_number == 2 else "stay"
            response_id = f"fixture-{len(self.responses)}"
            self.responses[response_id] = (round_number, focal)
        return experiment.ActionResponse(action=action, response_id=response_id,
            usage=Usage(1, 0, 0, 1),
            reasoning_summaries=(f"native-fixture-r{round_number:02d}-{action}",))


def baseline_fixture(root, *, switch=True):
    games = root / "games"
    games.mkdir(parents=True)
    with contextlib.redirect_stdout(io.StringIO()):
        for support in v8.SUPPORTS:
            for replicate, seed in enumerate(v8.SEEDS, 1):
                experiment.run_stay_switch_experiment(OneDepartureClient(support, switch=switch),
                    seed=seed, model=VLLM_MODEL_SPECS["gemma4-31b"].served_model,
                    num_rounds=16, post_consensus_rounds=None, initialization="exact_correct_support",
                    initial_correct_support=support, instruction_variant="individual_goal",
                    prompt_version="v8", protocol_variant=v8.BASELINE_DESIGN,
                    output_path=games / f"support-{support:02d}-rep-{replicate:02d}.json")
    rows, invalid = analysis.collect([games], "baseline", ("gemma4-31b",))
    if len(rows) != 40 or invalid:
        raise AssertionError("baseline fixture must pass native forty-cell validation")
    manifest = root / "cohort-manifest.json"
    manifest.write_text(json.dumps(dict(campaign_family=v8.CAMPAIGN_FAMILY,
        prompt_version="v8", objective="individual", kind="baseline", status="complete",
        protocol_design=v8.BASELINE_DESIGN,
        inputs=[{key: value for key, value in row.items() if key != "game"} for row in rows])))
    return manifest


class InitialProbePlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.manifest = baseline_fixture(cls.root / "departures")
        cls.empty_manifest = baseline_fixture(cls.root / "empty", switch=False)
        cls.models = cls.root / "models"
        snapshot(cls.models, "gemma4-31b")
        cls.evidence = cls.root / "runtime.json"
        cls.evidence.write_text(json.dumps({"entries": [dict(family="belief-probes",
            model="gemma4-31b", condition=condition, shard_index=0,
            source_prompt_version="v7", reference_decision_rounds=14,
            reference_games=3, reference_parallel_games=1, reference_work_seconds=60,
            retained_startup_seconds=300, retained_finalization_seconds=10,
            retained_drain_seconds=0) for condition in ("departure", "supported")]}))

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def command(self, condition="departure", *, manifest=None, timing=True):
        argv = ["--stage", "main", "--family", "belief-probes", "--models", "gemma4-31b",
            "--condition", condition, "--probe-version", "v2", "--campaign-tag", "pnas-v8-probe-fixture",
            "--project-dir", str(REPOSITORY), "--artifact-root", str(self.root / "outputs"),
            "--model-root", str(self.models), "--parent-manifest", str(manifest or self.manifest)]
        if timing:
            argv += ["--runtime-evidence", str(self.evidence)]
        return argv

    def public_plan(self, condition="departure", **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(planner.main(self.command(condition, **kwargs) + ["--dry-run"]), 0)
        return json.loads(output.getvalue())

    def test_exact_initial_counts_identity_and_native_public_preflight(self):
        for condition, histories in (("departure", 10), ("supported", 30)):
            with self.subTest(condition=condition):
                job = self.public_plan(condition)["jobs"][0]
                selection = job["runtime_estimate"]["native_initial_selection"]
                self.assertEqual(job["games"], 3 * histories)
                self.assertEqual((selection["parent_count"], selection["histories"]), (40, histories))
                self.assertEqual(len(selection["task_ids"]), 3 * histories)
                self.assertEqual(selection["parent_manifest"]["sha256"], controls.file_sha256(self.manifest))
                self.assertEqual(selection["probe_version"], "v2")
                self.assertEqual(job["requires"], [])
                self.assertNotIn("--task-ids-file", job["preflight_argv"])
                self.assertNotIn("--recovery-receipt", job["preflight_argv"])
                self.assertEqual(job["runtime_estimate"]["native_definition_sha256"],
                                 selection["native_definition_sha256"])
                self.assertEqual(job["runtime_estimate"]["selected_games"], 3 * histories)
                result = json.loads(planner.preflight_job(planner.Job(**job),
                    SimpleNamespace(project_dir=REPOSITORY)))
                self.assertEqual(result["definition_sha256"], selection["native_definition_sha256"])
                self.assertEqual(result["shard"]["task_ids"], selection["task_ids"])
                self.assertEqual((result["generated_calls"], result["histories"]), (3 * histories, histories))
                self.assertFalse(Path(job["output"]).exists())

    def test_native_probe_context_excludes_current_action_and_reasoning(self):
        for condition in ("departure", "supported"):
            job = self.public_plan(condition)["jobs"][0]
            options = native.arguments(job["preflight_argv"][3:])
            plan = native.preflight(options)
            task = plan["definition"]["tasks"][0]
            _, parents = native.input_manifest(options)
            game = parents[task["parent_task_id"]]["game"]
            self.assertEqual(task["decision_round"], 2)
            current = next(call for call in game["rounds"][2]["calls"] if call["agent"] == task["agent"])
            self.assertEqual(current["action"], "switch")
            self.assertIn("native-fixture-r02-switch", current["reasoning_summaries"])
            for question in controls.QUESTION_TYPES:
                context = controls.probe_context(game, agent=task["agent"], round_number=2,
                    question=question, design=plan["definition"]["protocol_design"],
                    supported=condition == "supported")
                messages = json.dumps(context["messages"])
                self.assertNotIn("native-fixture-r02-switch", messages)
                self.assertIn("native-fixture-r01-stay", messages)
                answers = [message for message in context["messages"] if message["role"] == "assistant"]
                self.assertEqual(len(answers), 1)
                self.assertEqual(json.loads(answers[0]["content"])["action"], "stay")
                self.assertEqual(context["source_prefix_sha256"], controls.fingerprint(game["rounds"][:2]))

    def test_empty_selection_reports_no_job_without_slurm_contact(self):
        with patch.object(planner.subprocess, "check_output") as process:
            plan = self.public_plan(manifest=self.empty_manifest)
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(planner.main(self.command(manifest=self.empty_manifest) + ["--preflight"]), 0)
            process.assert_not_called()
        self.assertEqual(plan["jobs"], [])
        self.assertEqual(len(plan["no_jobs"]), 1)
        self.assertEqual(plan["no_jobs"][0]["task_count"], 0)
        self.assertEqual(plan["no_jobs"][0]["histories"], 0)
        self.assertEqual(json.loads(output.getvalue())["no_jobs"], plan["no_jobs"])
        response = self.root / "empty-response-plan.json"
        response.write_text(json.dumps(policy.RESPONSE_PLAN))
        def only_clean_git(command, **kwargs):
            self.assertEqual(command, ["git", "-C", str(REPOSITORY), "status", "--porcelain"])
            return ""
        with patch.object(planner.subprocess, "check_output", side_effect=only_clean_git) as process, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(planner.main(self.command(manifest=self.empty_manifest) +
                ["--response-plan", str(response), "--launch"]), 0)
            self.assertEqual(process.call_count, 1)
        launched = json.loads(output.getvalue())
        self.assertEqual(launched["submitted"], [])
        self.assertEqual(launched["no_jobs"], plan["no_jobs"])
        self.assertFalse((self.root / "outputs").exists())

    def test_initial_parent_identity_and_complete_inventory_are_required(self):
        original = json.loads(self.manifest.read_text())
        for label, mutate in (
            ("missing", lambda data: data["inputs"].pop()),
            ("hash", lambda data: data["inputs"][0].update(sha256="0" * 64)),
            ("legacy", lambda data: data.update(prompt_version="v7")),
        ):
            data = copy.deepcopy(original)
            mutate(data)
            path = self.root / f"invalid-{label}.json"
            path.write_text(json.dumps(data))
            with self.subTest(case=label), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.public_plan(manifest=path)

    def test_initial_v1_and_stale_explicit_runtime_definition_are_rejected(self):
        command = self.command()
        command[command.index("--probe-version") + 1] = "v1"
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            planner.main(command + ["--dry-run"])
        reference = self.root / "stale-v8-estimate.json"
        reference.write_text(json.dumps(dict(schema_version="pnas_v8_runtime_estimate_v1",
            family="belief-probes", model="gemma4-31b", condition="departure", shard_index=0,
            selected_games=30, parallel_games=1, num_rounds=16, expected_seconds=300,
            supports=list(v8.SUPPORTS), seed_values=list(v8.SEEDS), native_definition_sha256="0" * 64)))
        with contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            planner.main(self.command(timing=False) + ["--estimated-runtime-minutes", "5",
                "--runtime-reference", str(reference), "--dry-run"])
        self.assertIn("explicit probe timing differs", error.getvalue())

    def test_selected_recovery_still_requires_a_native_receipt(self):
        job = self.public_plan()["jobs"][0]
        task_ids = self.root / "recovery-task-ids.json"
        task_ids.write_text(json.dumps(job["runtime_estimate"]["native_initial_selection"]["task_ids"][:1]))
        response = self.root / "response-plan.json"
        response.write_text(json.dumps(policy.RESPONSE_PLAN))
        with patch.object(planner.subprocess, "check_output", return_value=""), \
                contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            planner.main(self.command() + ["--task-ids-file", str(task_ids),
                "--response-plan", str(response), "--launch"])
        self.assertIn("selected recovery requires --recovery-receipt", error.getvalue())


if __name__ == "__main__":
    unittest.main()
