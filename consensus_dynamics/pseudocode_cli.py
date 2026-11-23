"""Collect independent pseudocode protocols; never play or simulate the game."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
from pathlib import Path
from typing import Callable, Sequence

from consensus_dynamics import pseudocode as design
from consensus_dynamics import pseudocode_campaign as campaign
from consensus_dynamics.paths import REPOSITORY_ROOT, RESULTS_ROOT
from consensus_dynamics.open_weight_campaign import OPEN_WEIGHT_COMPARISON_SERVING_PROFILE
from consensus_dynamics.credentials import secure_ignored_env_file


def repository_path(value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else REPOSITORY_ROOT / path).resolve()


def assignments(values: Sequence[str]) -> dict[str, str]:
    result = {}
    for value in values:
        key, separator, setting = value.partition("=")
        if not separator or not key or not setting or key in result:
            raise ValueError("model assignments must be unique MODEL=VALUE pairs")
        result[key] = setting
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=("all", *design.MODELS), default=["all"])
    parser.add_argument("--objectives", nargs="+", choices=design.OBJECTIVES, default=list(design.OBJECTIVES))
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--attempts", nargs="+", type=int, help="Selected indices within 1..replicates; frozen in the manifest")
    parser.add_argument("--campaign-tag", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--prompt-condition", choices=design.prompt_ablations.ROBUSTNESS_CONDITIONS,
        help="registered v2 ablation condition; use only with the ablation pseudocode cohort",
    )
    parser.add_argument(
        "--elicitation-condition", choices=design.ELICITATION_CONDITIONS,
        help="registered v2 offline-generation control condition",
    )
    parser.add_argument(
        "--elicitation-recovery", action="store_true",
        help="use the local-only 16,384 completion profile while retaining the 6,144 thinking budget",
    )
    parser.add_argument(
        "--elicitation-api-recovery", action="store_true",
        help="use the separate 16,384 total-output profile for exact truncated V2 Luna control responses",
    )
    parser.add_argument(
        "--recovery-source-inventory", type=Path,
        help="original inventory containing the exact truncated cells selected for recovery",
    )
    parser.add_argument("--vllm-endpoint", action="append", default=[], metavar="MODEL=URL",
                        help="Open-weight server base URL including /v1; repeat per model")
    parser.add_argument("--model-revision", action="append", default=[], metavar="MODEL=REVISION",
                        help="Declared checkpoint revision/digest; required for live open-weight collection")
    parser.add_argument(
        "--serving-profile", choices=(OPEN_WEIGHT_COMPARISON_SERVING_PROFILE,),
        default=None, help="optional registered serving profile for open-weight collection",
    )
    parser.add_argument(
        "--seed-namespace", choices=design.PROMPT_VERSIONS,
        help="optional registered seed namespace; v3/v4/v5 may be paired to v2 seeds",
    )
    parser.add_argument("--env-file", type=Path, default=REPOSITORY_ROOT / ".env")
    parser.add_argument("--max-cost-usd", type=float, help="Campaign-wide estimated-cost ceiling, including prior attempts")
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument(
        "--preflight", action="store_true",
        help="check a new or resumable campaign before starting local vLLM; no writes or requests",
    )
    mode.add_argument("--validate-only", action="store_true", help="Validate existing artifacts without writes or requests")
    mode.add_argument("--report-only", action="store_true", help="Validate and rebuild reports from saved responses")
    return parser.parse_args(argv)


def run(
    args: argparse.Namespace, *, prompt_version: str,
    load_environment: Callable, responses_client: Callable, vllm_client: Callable,
) -> int:
    try:
        elicitation_condition = getattr(args, "elicitation_condition", None)
        elicitation_recovery = args.elicitation_recovery
        elicitation_api_recovery = args.elicitation_api_recovery
        recovery_source_inventory = args.recovery_source_inventory
        if recovery_source_inventory is not None:
            recovery_source_inventory = str(repository_path(recovery_source_inventory))
        if recovery_source_inventory is not None and not (
            elicitation_recovery or elicitation_api_recovery
        ):
            raise ValueError("--recovery-source-inventory requires an elicitation recovery profile")
        identifier = design.experiment_id(
            prompt_version=prompt_version, prompt_condition=args.prompt_condition,
            elicitation_condition=elicitation_condition,
        )
        # Validate the tag even for saved-data operations before resolving paths.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", args.campaign_tag):
            raise ValueError("invalid campaign tag")
        root = repository_path(args.output_dir) if args.output_dir else RESULTS_ROOT / identifier / args.campaign_tag
        if args.preflight:
            if "all" in args.models and args.models != ["all"]:
                raise ValueError("--models all cannot be combined with individual models")
            models = list(design.DEFAULT_MODELS) if args.models == ["all"] else args.models
            definition = campaign.campaign_definition(
                campaign_tag=args.campaign_tag, models=models, objectives=args.objectives,
                replicates=args.replicates, attempts=args.attempts,
                endpoints=assignments(args.vllm_endpoint),
                model_revisions=assignments(args.model_revision),
                prompt_version=prompt_version, prompt_condition=args.prompt_condition,
                serving_profile=args.serving_profile,
                seed_namespace=args.seed_namespace,
                elicitation_condition=elicitation_condition,
                elicitation_recovery=elicitation_recovery,
                elicitation_api_recovery=elicitation_api_recovery,
                recovery_source_inventory=recovery_source_inventory,
            )
            manifest_path = root / "manifest.json"
            if manifest_path.exists():
                if not args.resume:
                    raise ValueError("campaign already exists; use --resume or a new campaign tag")
                manifest = campaign.load_json(manifest_path)
                saved = campaign.validate_manifest(manifest)
                if saved["experiment_id"] != identifier:
                    raise ValueError(f"this CLI requires {identifier}; saved campaign is {saved['experiment_id']}")
                if saved["campaign_tag"] != args.campaign_tag:
                    raise ValueError("campaign tag does not match the saved manifest")
                if saved.get("serving_profile") != args.serving_profile:
                    raise ValueError("serving profile does not match the saved manifest")
                if saved.get("prompt_condition") != args.prompt_condition:
                    raise ValueError("prompt condition does not match the saved manifest")
                if saved.get("elicitation_condition") != elicitation_condition:
                    raise ValueError("elicitation condition does not match the saved manifest")
                if saved.get("elicitation_recovery", False) != elicitation_recovery:
                    raise ValueError("elicitation recovery profile does not match the saved manifest")
                if saved.get("elicitation_api_recovery", False) != elicitation_api_recovery:
                    raise ValueError("API elicitation recovery profile does not match the saved manifest")
                if not campaign.definitions_match_for_resume(saved, definition):
                    raise ValueError("resume selection, prompts, settings, endpoints, checkpoint revisions, or pricing differ from the manifest")
                lock_path = root / ".collection.lock"
                with lock_path.open("r") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise ValueError("another process owns this campaign") from exc
                    inventory = campaign.inspect_campaign(root, manifest)
                print(json.dumps({
                    "preflight": True, "resume": True,
                    "output_directory": str(root),
                    "definition_sha256": manifest["definition_sha256"],
                    "scheduled_requests": inventory["scheduled"],
                    "counts": inventory["counts"],
                }, indent=2, ensure_ascii=False))
                return 0
            if args.resume:
                raise ValueError("cannot resume without an existing campaign manifest")
            if root.exists() and any(path.name != ".collection.lock" for path in root.iterdir()):
                raise ValueError("new campaign output directory must be empty")
            print(json.dumps({
                "preflight": True, "resume": False,
                "output_directory": str(root),
                "scheduled_requests": len(definition["tasks"]),
                "definition_sha256": design.fingerprint(definition),
            }, indent=2, ensure_ascii=False))
            return 0
        # An explicit output directory must not bypass the entry point's version.
        # Check before credentials, locks, reports, or collection side effects.
        if (args.resume or args.validate_only or args.report_only) and not args.dry_run:
            manifest = campaign.load_json(root / "manifest.json")
            saved = campaign.validate_manifest(manifest)
            if saved["experiment_id"] != identifier:
                raise ValueError(f"this CLI requires {identifier}; saved campaign is {saved['experiment_id']}")
            if saved["campaign_tag"] != args.campaign_tag:
                raise ValueError("campaign tag does not match the saved manifest")
            if saved.get("serving_profile") != args.serving_profile:
                raise ValueError("serving profile does not match the saved manifest")
            if saved.get("prompt_condition") != args.prompt_condition:
                raise ValueError("prompt condition does not match the saved manifest")
            if saved.get("elicitation_condition") != elicitation_condition:
                raise ValueError("elicitation condition does not match the saved manifest")
            if saved.get("elicitation_recovery", False) != elicitation_recovery:
                raise ValueError("elicitation recovery profile does not match the saved manifest")
            if saved.get("elicitation_api_recovery", False) != elicitation_api_recovery:
                raise ValueError("API elicitation recovery profile does not match the saved manifest")
        if args.validate_only or args.report_only:
            with (root / ".collection.lock").open("r") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                inventory = (campaign.write_reports(root, manifest) if args.report_only
                             else campaign.inspect_campaign(root, manifest))
            print(json.dumps(inventory, indent=2, ensure_ascii=False))
            return 0
        if "all" in args.models and args.models != ["all"]:
            raise ValueError("--models all cannot be combined with individual models")
        models = list(design.DEFAULT_MODELS) if args.models == ["all"] else args.models
        definition = campaign.campaign_definition(
            campaign_tag=args.campaign_tag, models=models, objectives=args.objectives,
            replicates=args.replicates, attempts=args.attempts,
            endpoints=assignments(args.vllm_endpoint), model_revisions=assignments(args.model_revision),
            prompt_version=prompt_version,
            prompt_condition=args.prompt_condition,
            serving_profile=args.serving_profile,
            seed_namespace=args.seed_namespace,
            elicitation_condition=elicitation_condition,
            elicitation_recovery=elicitation_recovery,
            elicitation_api_recovery=elicitation_api_recovery,
            recovery_source_inventory=recovery_source_inventory,
        )
        if args.dry_run:
            print(json.dumps({
                "dry_run": True, "output_directory": str(root),
                "scheduled_requests": len(definition["tasks"]),
                "maximum_estimated_api_cost_usd": sum(task["reserved_cost_usd"] for task in definition["tasks"]),
                "definition_sha256": design.fingerprint(definition), "definition": definition,
            }, indent=2, ensure_ascii=False))
            return 0
        open_models = [key for key in models if key not in design.API_MODELS]
        for key in open_models:
            if key not in definition["endpoints"] or key not in definition["declared_model_revisions"]:
                raise ValueError(f"live {key} collection requires --vllm-endpoint and --model-revision")
        api_key = None
        if any(key in design.API_MODELS for key in models):
            if args.max_cost_usd is None:
                raise ValueError("live API collection requires --max-cost-usd")
            env_path = repository_path(args.env_file)
            secure_ignored_env_file(env_path, REPOSITORY_ROOT)
            load_environment(env_path)
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is missing from the environment or .env")

        def client_factory(task):
            key = task["model_key"]
            if key in design.API_MODELS:
                kwargs = {"model_key": key, "api_key": api_key}
                if elicitation_condition is not None:
                    kwargs["elicitation_condition"] = elicitation_condition
                    kwargs["elicitation_api_recovery"] = elicitation_api_recovery
                return responses_client(**kwargs)
            kwargs = {
                "model_key": key, "base_url": definition["endpoints"][key],
                "seed": task["seed"], "serving_profile": args.serving_profile,
                "prompt_version": prompt_version,
            }
            if elicitation_condition is not None:
                kwargs["elicitation_condition"] = elicitation_condition
                kwargs["elicitation_recovery"] = elicitation_recovery
            return vllm_client(**kwargs)

        inventory = campaign.run_campaign(root, definition, client_factory=client_factory,
                                          max_cost_usd=args.max_cost_usd, resume=args.resume)
        print(json.dumps({key: value for key, value in inventory.items() if key != "rows"}, indent=2))
        return 0 if inventory["all_attempts_completed"] else 1
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
