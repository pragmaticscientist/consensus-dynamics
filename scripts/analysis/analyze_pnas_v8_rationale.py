"""Audit retrospective reasons, export blinded review, and join completed manual review.

Categorical percentages use valid responses within each cohort. Open sentences
are exported without their paired categorical answers. Human review is required
before joining formats; no semantic coding is inferred from generated text.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

from consensus_dynamics import pnas_v8_controls as controls, pnas_v8_rationale as design
from scripts.experiments.control.probes import run_pnas_v8_controls as runner

REVIEW_FIELDS = ("source_history_id", "cohort", "reason", "artifact_path", "artifact_sha256",
                "reviewer", "sentence_compliance", "theme", "mixed", "unclear", "review_notes")


def reconcile_attempts(attempts, audits):
    selected = {}
    for row in attempts:
        task_id = row["task_id"]
        previous = selected.get(task_id)
        history = (previous.get("attempts", [previous]) if previous else []) + [row]
        if previous is not None:
            if previous["status"] == "valid":
                raise ValueError("duplicate valid completion or replay of a valid rationale task")
            authorities = [audit for audit in audits if task_id in audit.get("tasks", {})
                and {item["root"] for item in history}.issubset(audit["roots"])]
            if len(authorities) != 1:
                raise ValueError("overlapping rationale tasks require one verified native recovery-union audit")
            native = authorities[0]["tasks"][task_id]["attempts"]
            for item in history:
                matches = [attempt for attempt in native if attempt["root"] == item["root"]]
                expected = {"valid": "valid", "invalid": "failed", "missing": "missing"}[item["status"]]
                # A journal without a saved response is natively missing; preserve
                # its attempted/invalid label in this descriptive inventory.
                if len(matches) != 1 or matches[0]["status"] != expected and not (
                        item.get("journal_without_response") and matches[0]["status"] == "missing"):
                    raise ValueError("analysis attempts differ from the verified native recovery audit")
            chosen = row if row["status"] in ("valid", "invalid") else previous
        else:
            chosen = row
        selected[task_id] = {**chosen, "attempts": history}
    return list(selected.values())


def collect(roots, native_audits=()):
    from scripts.experiments.pipelines.pnas_v8_controller import verify_audit
    rows, inputs, audits = [], [], []
    for path in native_audits:
        audit = verify_audit(path)
        if (audit.get("family") != "rationale-probes" or audit.get("model") != "gemma4-31b"
                or audit.get("unexpected_artifacts")):
            raise ValueError("rationale recovery union requires its exact verified native audit")
        audits.append(audit)
        inputs.extend(audit["inputs"])
        inputs.append({"path": str(Path(path).resolve()), "sha256": controls.file_sha256(path), "kind": "native_union_audit"})
    for root in roots:
        root = Path(root).resolve()
        path = root / "definition.json"
        controls.validated_saved_schedule(path)
        definition = json.loads(path.read_text())
        if definition["kind"] != "rationale-probes":
            raise ValueError("rationale analysis accepts only its versioned family")
        args = runner.arguments(["--family", "rationale-probes", "--condition", definition["treatment"],
            "--campaign-tag", "pnas-v8-rationale-analysis", "--output-root", str(root),
            "--parent-manifest", definition["source_manifest"]["manifest_path"],
            "--checkpoint", definition["checkpoint"]["path"], "--preflight"])
        _, parents = runner.input_manifest(args)
        inputs.append({"path": str(path), "sha256": controls.file_sha256(path), "kind": "definition"})
        expected_paths = {runner.artifact_path(root, task) for task in definition["tasks"]}
        extras = set(root.glob("*.json")) - expected_paths - {path, root / "cohort-manifest.json"}
        extras = {p for p in extras if not p.name.endswith(".attempt.json")}
        if extras:
            raise ValueError(f"unexpected rationale artifacts: {sorted(map(str, extras))}")
        for task in definition["tasks"]:
            artifact = runner.artifact_path(root, task)
            row = {**task, "cohort": task["treatment"], "path": str(artifact), "root": str(root), "status": "missing"}
            journal = artifact.with_name(artifact.stem + ".attempt.json")
            if journal.exists():
                inputs.append({"path": str(journal), "sha256": controls.file_sha256(journal), "kind": "attempt_journal"})
            if artifact.exists():
                digest = controls.file_sha256(artifact)
                row["sha256"] = digest
                try:
                    record = design.validate_artifact(json.loads(artifact.read_text()),
                        parents[task["parent_task_id"]], task=task, definition=definition)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    row.update(status="invalid", error=str(exc))
                else:
                    row.update(status="valid", **record["response"]["values"])
                    if task["format"] == "categorical":
                        row["normalized_choice"] = task["choice_mapping"][row["choice"]]
                inputs.append({"path": str(artifact), "sha256": digest, "status": row["status"]})
            elif journal.exists():
                row.update(status="invalid", journal_without_response=True,
                           error="attempt journal without a saved completion")
            rows.append(row)
    return reconcile_attempts(rows, audits), inputs


def summarize(rows):
    result = []
    for cohort in design.COHORTS:
        for fmt in design.FORMATS:
            selected = [row for row in rows if row["cohort"] == cohort and row["format"] == fmt]
            counts = Counter(row["status"] for row in selected)
            common = {"cohort": cohort, "format": fmt, "expected": len(selected),
                      **{key: counts[key] for key in ("valid", "invalid", "missing")}}
            if fmt == "categorical":
                answers = Counter(row["normalized_choice"] for row in selected if row["status"] == "valid")
                for choice in ("correctness", "exploration", "other"):
                    result.append({**common, "reason_category": choice, "count": answers[choice],
                        "percent_of_valid": 100 * answers[choice] / counts["valid"] if counts["valid"] else None})
            else:
                result.append(common)
    return result


def review_export(rows):
    opened = [row for row in rows if row["format"] == "open" and row["status"] == "valid"]
    opened.sort(key=lambda row: design.fingerprint("blinded-review:" + row["source_history_id"]))
    return [{"source_history_id": row["source_history_id"], "cohort": row["cohort"],
             "reason": row["reason"], "artifact_path": row["path"], "artifact_sha256": row["sha256"],
             **{field: "" for field in REVIEW_FIELDS[5:]}} for row in opened]


def join_review(rows, reviews):
    opened = {(row["cohort"], row["source_history_id"]): row for row in review_export(rows)}
    categorical = {(row["cohort"], row["source_history_id"]): row for row in rows
                   if row["format"] == "categorical"}
    joined, seen = [], set()
    for review in reviews:
        key = review["cohort"], review["source_history_id"]
        source = opened.get(key)
        if source is None or any(review.get(field) != source[field] for field in REVIEW_FIELDS[:5]):
            raise ValueError("manual review source ID, text or artifact hash differs")
        identity = (*key, review.get("reviewer"))
        if not review.get("reviewer", "").strip() or identity in seen:
            raise ValueError("manual reviews require a named reviewer and unique reviewer/history")
        seen.add(identity)
        if (review.get("sentence_compliance") not in ("yes", "no", "unclear")
                or review.get("theme") not in ("correctness", "exploration", "other", "mixed", "unclear")
                or review.get("mixed") not in ("yes", "no") or review.get("unclear") not in ("yes", "no")):
            raise ValueError("complete manual sentence/theme/mixed/unclear fields before joining")
        answer = categorical.get(key, {"status": "missing"})
        normalized = answer.get("normalized_choice")
        joined.append({**review, "categorical_status": answer["status"],
            "categorical_choice": normalized,
            "theme_matches_categorical": review["theme"] == normalized if normalized else None})
    return joined


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--native-audit", type=Path, action="append", default=[],
                        help="verified terminal union audit required for overlapping recovery roots")
    parser.add_argument("--review-csv", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    rows, inputs = collect(args.root, args.native_audit)
    report = {"experiment_id": design.EXPERIMENT_ID, "summary": summarize(rows),
        "interpretation": "retrospective self-reports; no reward or full-game CIC; no automatic open-text coding"}
    if args.run:
        if not os.environ.get("SLURM_JOB_ID") or args.output_root is None:
            parser.error("writes require --output-root inside a CPU Slurm allocation")
        args.output_root.mkdir(parents=True, exist_ok=True)
        write_csv(args.output_root / "categorical-and-coverage.csv", report["summary"])
        write_csv(args.output_root / "open-blinded-review.csv", review_export(rows), REVIEW_FIELDS)
        if args.review_csv:
            with args.review_csv.open(newline="") as stream:
                reviewed = list(csv.DictReader(stream))
            write_csv(args.output_root / "reviewed-pairs.csv", join_review(rows, reviewed))
            inputs.append({"path": str(args.review_csv.resolve()), "sha256": controls.file_sha256(args.review_csv)})
        output_hashes = {p.name: controls.file_sha256(p) for p in args.output_root.iterdir() if p.is_file()}
        with (args.output_root / "provenance.json").open("x") as stream:
            json.dump({**report, "inputs": inputs, "outputs": output_hashes,
                       "contract_sha256": design.fingerprint(design.contract())}, stream, indent=2)
            stream.write("\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
