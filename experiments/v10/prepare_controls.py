"""Prepare V10 control inputs from results generated in the current checkout."""

from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from consensus_dynamics.gemma_departure_probe import first_event
from consensus_dynamics.gemma_supported_minority_probe import select_events
from scripts.experiments.control.probes import run_pnas_v10_controls as controls
from scripts.experiments.control.probes.pnas_v10_batch_invariant import BATCH_INVARIANT_TAG, read_runtime
from scripts.experiments.pipelines import run_pnas_individual_v10_local as local


def binding(path):
    return {"path": str(path.resolve()), "sha256": local.sha256_file(path)}


def parent_selection(audit_path, reference=None):
    audit = json.loads(audit_path.read_bytes())
    if reference is None:
        trials = audit["tasks"]
        rows = [
            (task_id, Path(row["paths"][0]), row["job_id"])
            for task_id, row in trials.items()
            if int(task_id.split("/")[2].rsplit("-", 1)[1]) in range(1, 5)
        ]
    else:
        rows = [(row["parent_task_id"], Path(row["path"]), None) for row in audit["valid"]]
    parents = []
    for task_id, path, source_job in rows:
        game = json.loads(path.read_bytes())
        event = first_event(game)
        departure = [] if event is None else [{"agent": a, "decision_round": event[0]} for a in event[1]]
        parents.append(dict(binding(path), task_id=task_id,
                            source_job=game["job_id"] if source_job is None else source_job,
                            focal_agents=[a for a in range(10) if a != game["source_index"]],
                            departure=departure,
                            supported=[{"agent": e["agent"], "decision_round": e["departure_round"]}
                                       for e in select_events(game)]))
    result = dict(audit=str(audit_path.resolve()), audit_sha256=local.sha256_file(audit_path), parents=parents)
    if reference is not None:
        result.update(schema_version=controls.RERUN_PARENT_SCHEMA, campaign_tag=BATCH_INVARIANT_TAG,
                      reference_manifest=str(reference.resolve()), reference_manifest_sha256=local.sha256_file(reference))
    return result


def prepare_ready(definitions, runtime=None):
    bindings = {}
    result = {"definitions": bindings}
    for path, root in definitions:
        definition = json.loads(path.read_bytes())
        family = definition["family"]
        if family in ("arrivals", "withdrawals"):
            if len(definitions) != 1 or runtime is not None:
                raise ValueError("a fork ready proof binds one definition")
            return {"sha256": local.sha256_json(definition), "output": str(root.resolve())}
        shard = definition["shard"][0]
        if family == "fixed-shadow":
            key = f"{definition['condition'] or 'shadow'}-{shard}"
        else:
            key = definition["condition"] or family
        if key in bindings:
            raise ValueError(f"multiple definitions for {key}")
        bindings[key] = {"sha256": local.sha256_json(definition), "outputs": str(root.resolve())}
    if runtime is not None:
        proof = json.loads(runtime.read_bytes())
        result["batch_invariant_runtime"] = read_runtime(runtime, proof["job_id"])
    return result


def complete_shadow_shards(paths, expected):
    reports = {}
    for path in paths:
        report = json.loads(path.read_bytes())
        if (not report.get("native_validation") or not report.get("terminal_inputs")
                or not report.get("scientific_complete") or len(report["valid"]) != report["expected"]
                or any(report.get(key) for key in ("failed", "missing", "unexpected"))):
            raise ValueError(f"shadow shard lacks complete native validation: {path}")
        key = f"{report['protocol']}/{report['shard'][0]}"
        if key in reports:
            raise ValueError(f"duplicate shadow shard: {key}")
        reports[key] = report
    if sum(row["expected"] for row in reports.values()) != expected:
        raise ValueError(f"expected {expected} validated shadow runs")
    return reports


def combine_shadow_audits(args):
    from scripts.analysis.summarize_pnas_v10_shadow_correctness import summarize

    single = complete_shadow_shards(args.single, 360)
    multi = complete_shadow_shards(args.multi, 720)
    if args.single_output.exists() or args.output.exists() or args.single_output.resolve() == args.output.resolve():
        raise ValueError("choose distinct, fresh audit output paths")
    merged = dict(native_validation=True, terminal_inputs=True, scientific_complete=True, expected=360,
                  valid=[record for report in single.values() for record in report["valid"]],
                  failed=[], missing=[], unexpected=[], source_audits=list(map(binding, args.single)))
    result = dict(native_validation=True, expected=720, valid=720, decision_rounds=[1, 15],
                  failed=[], missing=[], unexpected=[], cohorts=multi,
                  reference={"unmasked": binding(args.unmasked)}, source_audits=list(map(binding, args.multi)))
    with TemporaryDirectory() as scratch:
        temporary = Path(scratch) / "single-shadow-audit.json"
        local.atomic_json(temporary, merged, exclusive=True)
        result["reference"]["single_focal"] = binding(temporary)
        summarize(result)
    local.atomic_json(args.single_output, merged, exclusive=True)
    result["reference"]["single_focal"] = binding(args.single_output)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("launch-plan", help="bind your explicit run approval to the shared launch policy")
    launch.add_argument("--approval", type=Path, required=True)
    launch.add_argument("--output", type=Path, required=True)
    parents = commands.add_parser("parents", help="select the forty wrong-majority starting games")
    parents.add_argument("--audit", type=Path, required=True)
    parents.add_argument("--reference", type=Path, help="original parents when selecting a batch-invariant rerun")
    parents.add_argument("--output", type=Path, required=True)
    forks = commands.add_parser("fork-parents", help="bind the native audits for scripted continuations")
    forks.add_argument("--kind", choices=("scripted-parents", "arrivals"), required=True)
    forks.add_argument("--audit", type=Path, action="append", required=True)
    forks.add_argument("--output", type=Path, required=True)
    shadow = commands.add_parser("shadow-audit", help="combine completed shadow shards for scoring")
    shadow.add_argument("--unmasked", type=Path, required=True)
    shadow.add_argument("--single", type=Path, action="append", required=True)
    shadow.add_argument("--multi", type=Path, action="append", required=True)
    shadow.add_argument("--single-output", type=Path, required=True)
    shadow.add_argument("--output", type=Path, required=True)
    ready = commands.add_parser("ready", help="bind one or more runner preflight definitions to their output roots")
    ready.add_argument("--definition", nargs=2, type=Path, action="append", required=True,
                       metavar=("PREFLIGHT_JSON", "SHARD_OUTPUT"),
                       help="preflight JSON and the exact output path for the corresponding shard")
    ready.add_argument("--runtime", type=Path, help="the unmasked baseline runtime proof")
    ready.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "launch-plan":
        from scripts.experiments.pipelines.pnas_v9_policy import BUCKET_CAPS, RESPONSE_PLAN, TOTAL_CAP_USD

        approval = json.loads(args.approval.read_bytes())
        if approval.get("prompt_version") != "v10" or approval.get("launch_authorized") is not True:
            raise ValueError("a V10 approval must explicitly authorize launch")
        api = approval.get("api_spend_authorized") is True
        if api and (approval.get("api_bucket_caps_usd") != BUCKET_CAPS or approval.get("total_api_cap_usd") != TOTAL_CAP_USD):
            raise ValueError("the approval must record the registered API budget ceilings")
        output = dict(RESPONSE_PLAN, owner_authorized=True, api_budget_authorized=api,
                      approval_record=binding(args.approval))
    elif args.command == "parents":
        output = parent_selection(args.audit, args.reference)
        # The native reader checks the exact task grid, artifact hashes, and
        # event selections before the selection is recorded for launch.
        if args.reference is not None:
            controls.read_rerun_parents(args.output, output)
        else:
            controls.read_original_parents(output)
    elif args.command == "fork-parents":
        for path in args.audit:
            audit = json.loads(path.read_bytes())
            if (audit.get("native_validation") is not True or audit.get("scientific_complete") is not True
                    or len(audit["valid"]) != audit["expected"]):
                raise ValueError(f"fork parent audit is incomplete: {path}")
        output = {"kind": args.kind, "audits": [binding(path) for path in args.audit]}
    elif args.command == "shadow-audit":
        output = combine_shadow_audits(args)
    else:
        output = prepare_ready(args.definition, args.runtime)
    local.atomic_json(args.output, output, exclusive=True)


if __name__ == "__main__":
    main()
