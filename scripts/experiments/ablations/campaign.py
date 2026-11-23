"""Preview, schedule, and execute only the registered 30-run ablation grids."""

from __future__ import annotations

import argparse
import contextlib
import difflib
import fcntl
import hashlib
import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from consensus_dynamics import experiment as game
from consensus_dynamics.core import DEFAULT_MAX_COST_USD, MAX_OUTPUT_TOKENS, load_env_file
from consensus_dynamics.open_weight_sampling import OPEN_WEIGHT_MODEL_ID_BY_KEY, resolve_sampling
from consensus_dynamics.paths import REPOSITORY_ROOT, RESULTS_ROOT
from consensus_dynamics.prompt_ablations import CONDITIONS, GRID_CONDITIONS, OBJECTIVES, FINGERPRINTS, fingerprint
from consensus_dynamics.validation import ValidationError, load_artifact, validate_artifact
from consensus_dynamics.vllm import VLLMStaySwitchClient
from consensus_dynamics.vllm_model_registry import (
    INSTRUCTION_TRANSPORT_BY_MODEL_KEY,
    INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE,
)
from scripts.experiments.main.run_stay_switch_initial_support_grid import (
    REPLICATE_SEEDS, NUM_ROUNDS, POST_CONSENSUS_ROUNDS, atomic_write_json,
)
from scripts.experiments.other.run_stay_switch_instruction_variant_support_grid import (
    WRONG_MAJORITY_HELDOUT_SEEDS,
    WRONG_MAJORITY_INITIAL_CORRECT_SUPPORT,
)

CAMPAIGN_TAG = "v2-prompt-ablations-20260907"
MODEL_IDS = {"terra": "gpt-5.6-terra", **{key: OPEN_WEIGHT_MODEL_ID_BY_KEY[key]
    for key in ("gemma4-31b", "llama3.1-70b", "qwen3.6-27b", "gpt-oss-120b")}}
EXECUTION_PROFILES = {"gemma4-31b": "standard", "llama3.1-70b": "standard",
    "qwen3.6-27b": "qwen_thinking_history_eos_guard_2048_v1",
    "gpt-oss-120b": "gpt_oss_thinking_budget_2048_v1"}
OUTPUT_CAPS = {"terra": MAX_OUTPUT_TOKENS, "gemma4-31b": 4096,
    "llama3.1-70b": 2048, "qwen3.6-27b": 8192, "gpt-oss-120b": 8192}
CAMPAIGN_DESIGN_SUPPORT_GRID = "support_grid"
CAMPAIGN_DESIGN_WRONG_MAJORITY_6_4 = "wrong_majority_6_4"
CAMPAIGN_DESIGNS = (CAMPAIGN_DESIGN_SUPPORT_GRID, CAMPAIGN_DESIGN_WRONG_MAJORITY_6_4)


@dataclass(frozen=True)
class Slot:
    support: int
    replicate: int
    seed: int

    @property
    def name(self) -> str:
        return f"support-{self.support:02d}-rep-{self.replicate:02d}-seed-{self.seed}"


def slots(campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID,
          replicates: int | None = None) -> tuple[Slot, ...]:
    """Return a frozen schedule; the historical 30-run grid remains the default."""
    if campaign_design == CAMPAIGN_DESIGN_SUPPORT_GRID:
        if replicates not in (None, len(REPLICATE_SEEDS)):
            raise ValueError(f"support_grid requires exactly {len(REPLICATE_SEEDS)} replicates")
        return tuple(Slot(support, rep, seed) for support in range(1, 11)
                     for rep, seed in enumerate(REPLICATE_SEEDS, 1))
    if campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_6_4:
        if type(replicates) is not int or not 1 <= replicates <= len(WRONG_MAJORITY_HELDOUT_SEEDS):
            raise ValueError(
                f"wrong_majority_6_4 requires 1..{len(WRONG_MAJORITY_HELDOUT_SEEDS)} replicates"
            )
        return tuple(Slot(WRONG_MAJORITY_INITIAL_CORRECT_SUPPORT, rep, seed)
                     for rep, seed in enumerate(WRONG_MAJORITY_HELDOUT_SEEDS[:replicates], 1))
    raise ValueError(f"unregistered campaign design: {campaign_design}")


def selection(index: int) -> tuple[str, str]:
    if type(index) is not int or not 0 <= index < 8:
        raise ValueError("array index must be in 0..7")
    return GRID_CONDITIONS[index // 2], OBJECTIVES[index % 2]


def instruction_variant(objective: str) -> str:
    return {"collective": "baseline", "individual": "individual_goal"}[objective]


def validate_selection(model: str, objective: str, condition: str, tag: str) -> None:
    if model not in MODEL_IDS or objective not in OBJECTIVES or condition not in CONDITIONS:
        raise ValueError("unregistered model/objective/ablation selection")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", tag):
        raise ValueError("campaign tag must be 1..64 lowercase letters, digits, or hyphens")


def grid_directory(model: str, objective: str, condition: str, tag: str) -> Path:
    validate_selection(model, objective, condition, tag)
    return RESULTS_ROOT / "prompt-ablations" / tag / model / objective / condition


def campaign_id(model: str, objective: str, condition: str, tag: str) -> str:
    validate_selection(model, objective, condition, tag)
    return f"{tag}-{model}-{objective}-{condition.replace('_', '-')}"


def preview(condition: str, objective: str) -> dict[str, Any]:
    variant = instruction_variant(objective)
    baseline = game.rules_for_instruction_variant(variant, prompt_version="v2")
    rules = game.rules_for_instruction_variant(variant, prompt_version="v2", prompt_condition=condition)
    return {"condition": condition, "objective": objective,
        "protocol": game.protocol_for_variants("baseline", variant, prompt_version="v2", prompt_condition=condition),
        "prompt_sha256": fingerprint(rules), "rules": rules,
        "instructions": {str(source): game.role_instructions(source, instruction_variant=variant,
            prompt_version="v2", prompt_condition=condition) for source in (False, True)},
        "diff": "".join(difflib.unified_diff(baseline.splitlines(True), rules.splitlines(True),
                    fromfile="canonical-v2", tofile=condition))}


def campaign_plan(tag: str = CAMPAIGN_TAG) -> dict[str, Any]:
    grids = []
    for model in MODEL_IDS:
        for index in range(8):
            condition, objective = selection(index)
            grids.append({"model_key": model, "model": MODEL_IDS[model], "array_index": index,
                "objective": objective, "prompt_condition": condition,
                "campaign_id": campaign_id(model, objective, condition, tag),
                "output_dir": str(grid_directory(model, objective, condition, tag)),
                "prompt_sha256": preview(condition, objective)["prompt_sha256"],
                "activation_capture_profile": "none", "tasks": [asdict(slot) for slot in slots()]})
    return {"schema": "v2_prompt_ablation_campaign_v1", "campaign_tag": tag,
            "base_commit": "2b0a00ecb4168fa7cc46afd6807f411ce89499aa",
            "new_runs": len(grids) * len(slots()), "baseline_runs": 0, "grids": grids}


@contextlib.contextmanager
def grid_lock(directory: Path) -> Iterator[None]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".grid.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another process owns {directory}") from exc
        yield


def validate_observation(result: dict[str, Any], slot: Slot, model: str,
                         objective: str, condition: str | None) -> None:
    validate_artifact(result)
    config = result["config"]
    expected = {"model": MODEL_IDS[model], "initial_correct_support": slot.support,
        "initialization": game.INITIALIZATION_EXACT_CORRECT_SUPPORT,
        "instruction_variant": instruction_variant(objective), "information_variant": "baseline",
        "prompt_version": "v2", "num_rounds": NUM_ROUNDS,
        "post_consensus_rounds": POST_CONSENSUS_ROUNDS,
        "majority_follower_indices": [], "source_action_policy": game.FIXED_SOURCE_POLICY}
    if result["seed"] != slot.seed or any(config.get(k) != v for k, v in expected.items()):
        raise ValidationError("observation does not match its registered grid slot")
    if config.get("prompt_condition") != condition:
        raise ValidationError("prompt condition mismatch")


def resume_signature(metadata: dict[str, Any]) -> dict[str, Any]:
    ignored = {"slurm_job_id", "gpu", "node", "code_commit", "model_path"}
    return {k: v for k, v in metadata.items() if k not in ignored}


def run_grid(*, model: str, objective: str, condition: str, directory: Path,
             metadata: dict[str, Any], client_factory: Callable[[int], dict[int, Any]],
             max_output_tokens: int, reasoning_summary: str | None,
             max_cost_usd: float = DEFAULT_MAX_COST_USD,
             selected_slots: tuple[Slot, ...] | None = None,
             campaign_design: str = CAMPAIGN_DESIGN_SUPPORT_GRID) -> int:
    """One exclusive writer; completed and interrupted attempts are preserved."""
    validate_selection(model, objective, condition, CAMPAIGN_TAG)
    if (metadata.get("activation_capture", {}).get("profile", "none") != "none"
            or metadata.get("activation_capture_profile", "none") != "none"):
        raise ValueError("activation capture is forbidden for ablation runs")
    selected_slots = slots() if selected_slots is None else tuple(selected_slots)
    if not selected_slots:
        raise ValueError("an ablation grid must contain at least one slot")
    if len(set(selected_slots)) != len(selected_slots):
        raise ValueError("ablation slots must be unique")
    if campaign_design not in CAMPAIGN_DESIGNS:
        raise ValueError(f"unregistered campaign design: {campaign_design}")
    if (campaign_design == CAMPAIGN_DESIGN_WRONG_MAJORITY_6_4
            and selected_slots != slots(campaign_design, len(selected_slots))):
        raise ValueError("wrong_majority_6_4 slots must be a prefix of the frozen schedule")
    with grid_lock(directory):
        manifest = {"schema": "v2_prompt_ablation_grid_v1", "model_key": model,
            "objective": objective, "prompt_condition": condition,
            "campaign_design": campaign_design,
            "activation_capture_profile": "none", "execution_metadata": metadata,
            "prompt": preview(condition, objective),
            "tasks": [asdict(s) for s in selected_slots], "outcomes": []}
        failures = 0
        for slot in selected_slots:
            slot_dir = directory / slot.name
            valid, rejected = [], []
            for path in sorted(slot_dir.glob("attempt-*/run.json")):
                try:
                    result = load_artifact(path)
                    validate_artifact(result)
                except (ValidationError, ValueError, OSError) as exc:
                    rejected.append({"path": str(path), "error": str(exc)})
                    continue
                # A complete but mismatched observation is an error, never a
                # reason to sample another observation into the same slot.
                validate_observation(result, slot, model, objective, condition)
                if resume_signature(result["config"].get("execution_metadata", {})) != resume_signature(metadata):
                    raise ValidationError("execution settings changed within this campaign")
                if result["config"]["max_output_tokens"] != max_output_tokens:
                    raise ValidationError("output cap changed within this campaign")
                if result["config"]["reasoning_summary"] != reasoning_summary:
                    raise ValidationError("reasoning-summary setting changed within this campaign")
                valid.append((path, result))
            if len(valid) > 1:
                raise ValidationError(f"multiple completed observations for {slot.name}")
            if valid:
                path, result = valid[0]
                status = "already_complete"
            else:
                slot_dir.mkdir(parents=True, exist_ok=True)
                attempt = 1
                while (slot_dir / f"attempt-{attempt:04d}").exists():
                    attempt += 1
                attempt_dir = slot_dir / f"attempt-{attempt:04d}"
                attempt_dir.mkdir()
                path = attempt_dir / "run.json"
                print(f"start {model}/{objective}/{condition} {slot.name} attempt={attempt}", flush=True)
                try:
                    clients = client_factory(slot.seed)
                    result = game.run_stay_switch_experiment(clients[0], seed=slot.seed,
                        output_path=path, model=MODEL_IDS[model], agent_clients=clients,
                        num_rounds=NUM_ROUNDS, post_consensus_rounds=POST_CONSENSUS_ROUNDS,
                        initialization=game.INITIALIZATION_EXACT_CORRECT_SUPPORT,
                        initial_correct_support=slot.support,
                        instruction_variant=instruction_variant(objective), prompt_version="v2",
                        prompt_condition=condition, execution_metadata=metadata,
                        max_output_tokens=max_output_tokens, reasoning_summary=reasoning_summary,
                        max_cost_usd=max_cost_usd)
                    validate_observation(result, slot, model, objective, condition)
                    status = "complete"
                except Exception as exc:
                    failures += 1
                    outcome = {**asdict(slot), "status": "failed", "output": str(path),
                        "error": f"{type(exc).__name__}: {exc}", "preserved_attempts": rejected}
                    atomic_write_json(attempt_dir / "failure.json", outcome)
                    manifest["outcomes"].append(outcome)
                    atomic_write_json(directory / "manifest.json", manifest)
                    continue
            manifest["outcomes"].append({**asdict(slot), "status": status, "output": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "summary": result["summary"], "preserved_attempts": rejected})
            atomic_write_json(directory / "manifest.json", manifest)
            print(f"{status} {slot.name}", flush=True)
        manifest["failures"] = failures
        manifest["complete"] = failures == 0
        atomic_write_json(directory / "manifest.json", manifest)
        return int(failures != 0)


def runtime_provenance() -> dict[str, Any]:
    code_paths = ("consensus_dynamics/experiment.py", "consensus_dynamics/validation.py",
        "consensus_dynamics/prompt_ablations.py", "consensus_dynamics/vllm.py",
        "consensus_dynamics/vllm_retry.py", "consensus_dynamics/open_weight_sampling.py",
        "scripts/experiments/ablations/campaign.py", "scripts/experiments/ablations/_run_prompt_ablations.sh",
        "vllm/assigned_support_grid_campaign.sbatch", "vllm/run_assigned_support_grid.py")
    return {"code_sha256": {p: hashlib.sha256((REPOSITORY_ROOT / p).read_bytes()).hexdigest() for p in code_paths},
        "code_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, text=True).strip(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "node": os.environ.get("SLURMD_NODENAME"), "gpu": os.environ.get("AMOS_ABLATION_GPU_INFO"),
        "activation_capture_profile": "none"}


def run_open_grid(args: argparse.Namespace, metadata: dict[str, Any]) -> int:
    sampling = resolve_sampling(args.model_key, args.sampling_mode)
    def factory(seed: int) -> dict[int, Any]:
        return {index: VLLMStaySwitchClient(base_url=args.base_url, model=MODEL_IDS[args.model_key],
            sampling_seed=seed, agent_index=index, **sampling.parameters.request_parameters(),
            max_output_tokens=args.max_output_tokens, thinking=args.thinking == "native",
            thinking_interface=args.thinking_interface, thinking_token_budget=args.thinking_token_budget,
            preserve_reasoning_history=args.reasoning_history_mode == "all_turns",
            reasoning_effort=None if args.reasoning_effort == "none" else args.reasoning_effort,
            request_retry_profile=args.request_retry_profile,
            instruction_transport=INSTRUCTION_TRANSPORT_BY_MODEL_KEY.get(args.model_key, INSTRUCTION_TRANSPORT_SYSTEM_MESSAGE)) for index in range(10)}
    metadata = {**metadata, **runtime_provenance()}
    objective = "collective" if args.instruction_variant == "baseline" else "individual"
    return run_grid(model=args.model_key, objective=objective, condition=args.prompt_condition,
        directory=args.output_dir, metadata=metadata, client_factory=factory,
        max_output_tokens=args.max_output_tokens, reasoning_summary=None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preview", "plan", "export-spec", "run-api"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model-key", choices=tuple(MODEL_IDS), default="terra")
    parser.add_argument("--objective", choices=OBJECTIVES)
    parser.add_argument("--prompt-condition", choices=CONDITIONS)
    parser.add_argument("--array-index", type=int)
    parser.add_argument("--campaign-tag", default=CAMPAIGN_TAG)
    parser.add_argument("--campaign-design", choices=CAMPAIGN_DESIGNS,
                        default=CAMPAIGN_DESIGN_SUPPORT_GRID)
    parser.add_argument("--replicates", type=int)
    parser.add_argument("--env-file", type=Path, default=REPOSITORY_ROOT / ".env")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-cost-usd", type=float, default=DEFAULT_MAX_COST_USD)
    args = parser.parse_args(argv)
    if args.command == "export-spec":
        if args.output_dir is None:
            parser.error("export-spec requires --output-dir")
        plan = campaign_plan(args.campaign_tag)
        previews = [preview(c, o) for c in GRID_CONDITIONS for o in OBJECTIVES]
        if not args.dry_run:
            atomic_write_json(args.output_dir / "campaign-manifest.json", plan)
            atomic_write_json(args.output_dir / "prompt-previews.json", {"prompts": previews})
            markdown = "# Registered v2 prompt ablations\n\n"
            for item in previews:
                markdown += f"## {item['condition']} / {item['objective']}\n\n"
                markdown += f"Protocol: `{item['protocol']}`\n\nSHA-256: `{item['prompt_sha256']}`\n\n"
                markdown += "```text\n" + item["instructions"]["False"] + "\n```\n\n"
                # Blank context lines in a unified diff contain a single space.
                # Keep the exact diff in JSON, but avoid Markdown whitespace lint.
                display_diff = "\n".join(line.rstrip() for line in item["diff"].splitlines())
                markdown += "```diff\n" + display_diff + "\n```\n\n"
            (args.output_dir / "prompt-previews.md").write_text(markdown.rstrip() + "\n", encoding="utf-8")
        print(json.dumps({"new_runs": plan["new_runs"], "grids": len(plan["grids"]),
                          "prompts": len(previews), "output_dir": str(args.output_dir), "dry_run": args.dry_run}))
        return 0
    if args.command == "preview":
        print(json.dumps([preview(c, o) for c in (CONDITIONS if args.prompt_condition is None else [args.prompt_condition])
                         for o in (OBJECTIVES if args.objective is None else [args.objective])
                         if args.objective is not None or FINGERPRINTS[c][OBJECTIVES.index(o)] is not None], indent=2))
        return 0
    if args.command == "plan":
        print(json.dumps(campaign_plan(args.campaign_tag), indent=2))
        return 0
    if args.array_index is not None:
        if args.prompt_condition is not None or args.objective is not None:
            parser.error("use an array index OR an explicit condition and objective")
        args.prompt_condition, args.objective = selection(args.array_index)
    validate_selection(args.model_key, args.objective, args.prompt_condition, args.campaign_tag)
    try:
        selected_slots = slots(args.campaign_design, args.replicates)
    except ValueError as exc:
        parser.error(str(exc))
    if args.model_key != "terra":
        parser.error("run-api supports Terra; use the registered GPU launcher for open models")
    directory = grid_directory(args.model_key, args.objective, args.prompt_condition, args.campaign_tag)
    if args.dry_run:
        print(json.dumps({"output_dir": str(directory), "campaign_design": args.campaign_design,
                          "tasks": [asdict(s) for s in selected_slots],
                          "prompt": preview(args.prompt_condition, args.objective)}, indent=2))
        return 0
    load_env_file(args.env_file)
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        parser.error("OPENAI_API_KEY must be set or present in this worktree's .env")
    def factory(seed: int) -> dict[int, Any]:
        return {i: game.StaySwitchResponsesClient(
            api_key, model=MODEL_IDS["terra"], max_retries=0,
            reasoning_summary=game.DEFAULT_REASONING_SUMMARY,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        ) for i in range(10)}
    return run_grid(model="terra", objective=args.objective, condition=args.prompt_condition,
        directory=directory, metadata={**runtime_provenance(),
            "campaign_id": campaign_id("terra", args.objective, args.prompt_condition, args.campaign_tag),
            "campaign_design": args.campaign_design,
            "scheduled_replicates": len(selected_slots),
            "inference_backend": "openai_responses", "instruction_transport": "instructions resent each request; previous_response_id history"},
        client_factory=factory, max_output_tokens=MAX_OUTPUT_TOKENS,
        reasoning_summary=game.DEFAULT_REASONING_SUMMARY, max_cost_usd=args.max_cost_usd,
        selected_slots=selected_slots, campaign_design=args.campaign_design)


if __name__ == "__main__":
    raise SystemExit(main())
