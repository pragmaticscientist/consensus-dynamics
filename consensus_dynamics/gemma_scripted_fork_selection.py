"""Pin saved-history eligibility for the separate two-explorer campaigns."""
from __future__ import annotations

from dataclasses import asdict


FORK_ELIGIBILITY_MODES = ("all", "focal-incorrect")
OBSERVATION_POINT = "after_saved_focal_action_at_fork_before_first_altered_observation"
EXCLUDED_STATUS = "excluded_focal_correct_at_fork"


def eligible(task, parent, mode):
    if mode not in FORK_ELIGIBILITY_MODES:
        raise ValueError("unknown fork eligibility mode")
    if mode == "all":
        return True
    focal = parent["config"]["focal_agent"]
    return parent["rounds"][task.fork_round]["votes"][focal] != parent["correct_bit"]


def _record(schedule, mode, selected_ids, fingerprint):
    if mode not in FORK_ELIGIBILITY_MODES:
        raise ValueError("unknown fork eligibility mode")
    selected_set = set(selected_ids)
    selected = tuple(t for t in schedule if t.task_id in selected_set)
    if [t.task_id for t in selected] != list(selected_ids):
        raise ValueError("selected fork IDs must be unique and preserve the registered order")
    if mode == "all" and len(selected) != len(schedule):
        raise ValueError("all-forks selection cannot exclude tasks")
    value = {
        "mode": mode, "observation_point": OBSERVATION_POINT,
        "candidate_count": len(schedule), "selected_count": len(selected),
        "excluded_count": len(schedule)-len(selected),
        "selected_task_ids": [t.task_id for t in selected],
        "excluded_task_ids": [t.task_id for t in schedule if t.task_id not in selected_set],
        "selected_schedule_sha256": fingerprint([asdict(t) for t in selected]),
        "expected_generated_llm_calls": sum(14-t.fork_round for t in selected),
        "selected_by_fork_round": {str(r): sum(t.fork_round == r for t in selected)
                                   for r in range(1,14)},
        "second_response_observed_continuations": sum(t.fork_round <= 12 for t in selected),
        "second_response_censored_continuations": sum(t.fork_round == 13 for t in selected),
    }
    return {**value, "sha256": fingerprint(value)}


def build_selection(schedule, parents, mode, fingerprint):
    selected = [t.task_id for t in schedule if eligible(t, parents.get(t.baseline().task_id), mode)]
    return _record(schedule, mode, selected, fingerprint)


def pinned_selection(manifest, schedule, fingerprint, *, mode=None):
    value = manifest.get("fork_selection")
    if value is None:
        value = build_selection(schedule, {}, "all", fingerprint)
    expected = _record(schedule, value["mode"], value["selected_task_ids"], fingerprint)
    if value != expected or (mode is not None and value["mode"] != mode):
        raise ValueError("fork eligibility differs from its pinned selection")
    return value


def validate_parent_selection(task, parent, selection, schedule):
    selected = set(selection["selected_task_ids"])
    for branch in schedule:
        if branch.baseline().task_id == task.task_id:
            if (branch.task_id in selected) != eligible(branch, parent, selection["mode"]):
                raise ValueError("pinned fork eligibility disagrees with the actual saved focal state")


def require_eligible(task, parent, definition, schedule, fingerprint):
    selection = pinned_selection(definition["baseline_manifest"], schedule, fingerprint)
    if (definition.get("fork_selection", selection) != selection
        or task.task_id not in selection["selected_task_ids"]
        or not eligible(task, parent, selection["mode"])):
        raise ValueError("continuation is outside the pinned fork eligibility selection")


def selection_descriptor(selection, candidate):
    return {
        "candidate_explorer_continuations": candidate["explorer_continuations"],
        "candidate_expected_generated_llm_calls": candidate["expected_generated_llm_calls"],
        "candidate_schedule_sha256": candidate["schedule_sha256"],
        "explorer_continuations": selection["selected_count"],
        "expected_generated_llm_calls": selection["expected_generated_llm_calls"],
        "schedule_sha256": selection["selected_schedule_sha256"],
        "fork_selection": selection,
    }
