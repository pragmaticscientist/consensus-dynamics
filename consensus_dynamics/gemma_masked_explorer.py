"""Frozen individual V2 cohort and observer-specific majority-follower mask."""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS, serving_config_for_model, serving_profile_metadata
from .paths import REPOSITORY_ROOT
from .vllm_model_registry import VLLM_MODEL_SPECS

CAMPAIGN_DESIGN = PROTOCOL_VARIANT = "gemma4_masked_explorer_v1"
PROTOCOL_ID = "relative_feedback_stay_switch_individual_objective_v2_masked_explorer_v1"
MODEL_KEY = "gemma4-31b"
# Reuse the existing registry-derived serial Gemma serving profile.
SERVING_PROFILE = "gemma_online_mixture_h100_serial_v1"
DEFAULT_TAG = "masked-v1-h100-r1"
SOURCE_MANIFEST = REPOSITORY_ROOT / "results/open-weight-v2-comparison-50-analysis-v1/cohort-manifest.json"
SOURCE_MANIFEST_SHA256 = "b7354395e621baf4990037720ff7aa66f9a30eebf46589d1b282ab5d86b7764f"
COHORT_PATH = REPOSITORY_ROOT / "results" / CAMPAIGN_DESIGN / "cohort-manifest.json"
DEFAULT_SOURCE_ROOT = Path.cwd()
MODEL_REVISION = "842da3794eaa0b77d5f08bae87a17459d91ff475"
EXPECTED_COUNTS = {1: 5, 2: 9, 3: 8, 4: 7}
# vLLM 0.26.0 calls XGrammar with any_whitespace=False and no explicit
# separators: json.dumps defaults, including the single space after ':'.
HISTORY_ACTION_SEPARATORS = (", ", ": ")
ACTION_GRAMMAR_SHA256 = "8dffba06afa8303262948737132c71a729125409a2696387264fa1ac74653289"
RULES = {
    "selection": "first departure from nine-person side after 9:1; exactly one total switch",
    "fork": "after all synchronous departure-round actions, before next observations",
    "shadow_initialization": "focal pre-departure opinion",
    "shadow_update": "majority of actual other nine at preceding round",
    "receivers": "eight non-focal uninformed agents, through R14",
    "focal_feedback": "actual other nine",
    "primary_score": "mean actual correctness on fork+1 through R14",
    "secondary_score": "mean actual correctness on R0 through R14",
    "aggregation": "mean paired game differences within support, then equal supports 1..4",
}


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


RULES_SHA256 = fingerprint(RULES)


def verify_runtime_action_grammar() -> None:
    """Prove saved actions replay with the installed baseline grammar formatting.

    Called only in the inference environment, on a Slurm node before model
    startup. Ordinary offline readers do not depend on XGrammar or vLLM.
    """
    import importlib.metadata
    from xgrammar import Grammar
    from xgrammar.testing import _is_grammar_accept_string
    from .experiment import ACTION_FORMAT

    if importlib.metadata.version("vllm") != "0.26.0":
        raise ValueError("history reconstruction requires pinned vLLM 0.26.0")
    grammar = Grammar.from_json_schema(ACTION_FORMAT["schema"], any_whitespace=False)
    if fingerprint(str(grammar)) != ACTION_GRAMMAR_SHA256:
        raise ValueError("runtime action grammar fingerprint changed")
    for action in ("stay", "switch"):
        expected = json.dumps({"action": action}, separators=HISTORY_ACTION_SEPARATORS)
        if not _is_grammar_accept_string(grammar, expected):
            raise ValueError("runtime action grammar differs from replay format")
        for invalid in (json.dumps({"action": action}, separators=(",", ":")),
                        " " + expected, expected + " ", expected.replace(": ", ":  ")):
            if _is_grammar_accept_string(grammar, invalid):
                raise ValueError("runtime action grammar does not pin replay whitespace")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serving_config():
    return replace(serving_config_for_model(MODEL_KEY), profile_id=SERVING_PROFILE, parallel_games=1)


def serving_metadata():
    return {**serving_profile_metadata(MODEL_KEY), **asdict(serving_config())}


def first_departure(game: dict) -> tuple[int, tuple[int, ...]] | None:
    """Select before filtering simultaneous departures; never search a later event."""
    for before, after in zip(game["rounds"], game["rounds"][1:]):
        counts = Counter(before["votes"])
        if sorted(counts.values()) != [1, 9]:
            continue
        majority = max(counts, key=counts.get)
        switched = tuple(c["agent"] for c in after["calls"] if c.get("action") == "switch")
        if any(before["votes"][i] == majority for i in switched):
            return after["round"], switched
    return None


def history_for_agent(rounds: list[dict], agent: int) -> list[dict]:
    messages: list[dict] = []
    instruction = None
    for row in rounds[1:]:
        call = next(c for c in row["calls"] if c["agent"] == agent)
        if instruction is None:
            instruction = call["instructions"]
            messages.append({"role": "system", "content": instruction})
        if call["instructions"] != instruction:
            raise ValueError("source instructions changed within history")
        messages.append({"role": "user", "content": call["prompt"]})
        assistant = {"role": "assistant", "content": json.dumps(
            {"action": call["action"]}, separators=HISTORY_ACTION_SEPARATORS)}
        traces = call.get("reasoning_summaries", [])
        if traces:
            if len(traces) != 1:
                raise ValueError("cannot reconstruct a non-verbatim multi-trace assistant turn")
            assistant["reasoning"] = traces[0]
        messages.append(assistant)
    return messages


def observed_counts(votes: list[int], agent: int, *, focal: int, source: int, shadow: int) -> tuple[int, int]:
    own = votes[agent]
    agree = sum((shadow if i == focal and agent not in (focal, source) else vote) == own
                for i, vote in enumerate(votes) if i != agent)
    return agree, 9 - agree


def shadow_next(votes: list[int], focal: int) -> int:
    # Nine voters: no tie and no dependence on the focal's actual opinion.
    return int(sum(v for i, v in enumerate(votes) if i != focal) >= 5)


@dataclass(frozen=True)
class ContinuationCheckpoint:
    source_game: dict
    fork_round: int
    focal_agent: int
    source_task_id: str
    source_sha256: str

    def validate(self) -> None:
        from .validation import validate_artifact
        validate_artifact(self.source_game)
        g = self.source_game
        c = g["config"]
        if (c.get("protocol_variant") != "open_weight_comparison_50_v1" or c.get("prompt_version") != "v2"
            or c.get("instruction_variant") != "individual_goal" or c.get("information_variant") != "baseline"
            or c.get("model") != VLLM_MODEL_SPECS[MODEL_KEY].served_model
            or c.get("num_rounds") != 15 or c.get("post_consensus_rounds") is not None
            or c.get("initial_correct_support") not in EXPECTED_COUNTS
            or c.get("majority_follower_indices") or c.get("random_agent_indices")
            or g["seed"] not in OPEN_WEIGHT_COMPARISON_SEEDS):
            raise ValueError("checkpoint must be a canonical individual V2 Gemma baseline")
        if first_departure(g) != (self.fork_round, (self.focal_agent,)):
            raise ValueError("checkpoint is not the first isolated majority departure")
        before = g["rounds"][self.fork_round - 1]["votes"]
        if sum(v == g["correct_bit"] for v in before) != 1:
            raise ValueError("checkpoint must depart from an incorrect nine-person majority")
        if not 1 <= self.fork_round < 14 or self.focal_agent == g["source_index"]:
            raise ValueError("invalid focal agent or continuation window")
        if len(self.source_sha256) != 64:
            raise ValueError("missing source artifact hash")
        for a in range(10):
            if a != g["source_index"]:
                history_for_agent(self.prefix(), a)

    def prefix(self) -> list[dict]:
        return copy.deepcopy(self.source_game["rounds"][:self.fork_round + 1])

    def metadata(self) -> dict:
        g = self.source_game
        return {
            "source_task_id": self.source_task_id, "source_sha256": self.source_sha256,
            "source_protocol": g["protocol"], "fork_round": self.fork_round,
            "focal_agent": self.focal_agent, "prefix_sha256": fingerprint(self.prefix()),
            "initial_shadow_opinion": g["rounds"][self.fork_round - 1]["votes"][self.focal_agent],
            "masked_agents": [a for a in range(10) if a not in (self.focal_agent, g["source_index"])],
            "rules_sha256": RULES_SHA256,
        }


def build_cohort(source_root: Path = DEFAULT_SOURCE_ROOT) -> dict:
    from .validation import validate_artifact
    from .experiment import role_instructions, assigned_initial_prompt, observation_prompt
    if file_sha256(SOURCE_MANIFEST) != SOURCE_MANIFEST_SHA256:
        raise ValueError("pinned baseline manifest changed")
    manifest = json.loads(SOURCE_MANIFEST.read_text())
    candidates = [r for r in manifest["game_inputs"] if r["model"] == MODEL_KEY and r["objective"] == "individual"]
    if len(candidates) != 50:
        raise ValueError("expected 50 individual baseline cells")
    tasks = []
    for cell in candidates:
        path = source_root / cell["path"]
        if file_sha256(path) != cell["sha256"]:
            raise ValueError(f"source hash mismatch: {path}")
        game = json.loads(path.read_text())
        validate_artifact(game, label=str(path))
        event = first_departure(game)
        if event is None or len(event[1]) != 1:
            continue
        fork, (focal,) = event
        cp = ContinuationCheckpoint(game, fork, focal, cell["task_id"], cell["sha256"])
        cp.validate()
        meta = game["config"]["execution_metadata"]
        spec = VLLM_MODEL_SPECS[MODEL_KEY]
        if (meta["model_revision"] != MODEL_REVISION or meta["vllm_version"] != "0.26.0"
            or meta["reasoning_history_template_override_sha256"] != spec.reasoning_template_output_sha256
            or meta["sampling"]["temperature"] != 1.0 or meta["sampling"]["top_p"] != .95
            or meta["sampling"]["top_k"] != 64 or meta["vllm_execution_mode"] != "compiled"
            or meta["reasoning_history_mode"] != "all_turns"
            or meta.get("vllm_structured_output_backend") != "xgrammar"
            or meta.get("vllm_disable_any_whitespace") is not True):
            raise ValueError("source serving settings differ from the pinned baseline")
        instruction = role_instructions(False, prompt_version="v2", instruction_variant="individual_goal",
                                        protocol_variant="open_weight_comparison_50_v1")
        for r in range(1, fork + 1):
            previous = game["rounds"][r-1]["votes"]
            for call in game["rounds"][r]["calls"]:
                if call["is_source"]:
                    continue
                a = call["agent"]
                agree = sum(v == previous[a] for i, v in enumerate(previous) if i != a)
                prompt = (assigned_initial_prompt if r == 1 else observation_prompt)(agree, 9-agree)
                if call["instructions"] != instruction or call["prompt"] != prompt:
                    raise ValueError("source history differs from canonical V2 text")
        tasks.append({**cell, "fork_round": fork, "focal_agent": focal,
                      "prefix_sha256": fingerprint(cp.prefix()),
                      "history_sha256": {str(a): fingerprint(history_for_agent(cp.prefix(), a))
                                         for a in range(10) if a != game["source_index"]}})
    tasks.sort(key=lambda t: (t["support"], t["replicate"]))
    counts = dict(Counter(t["support"] for t in tasks))
    if counts != EXPECTED_COUNTS or sum((14-t["fork_round"])*9 for t in tasks) != 2988:
        raise ValueError(f"unexpected selected cohort: {counts}")
    return {"experiment_id": CAMPAIGN_DESIGN, "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
            "rules": RULES, "rules_sha256": RULES_SHA256,
            "history_action_separators": list(HISTORY_ACTION_SEPARATORS), "tasks": tasks}


def load_cohort(source_root: Path = DEFAULT_SOURCE_ROOT) -> dict:
    frozen = json.loads(COHORT_PATH.read_text())
    if frozen != build_cohort(source_root):
        raise ValueError("frozen cohort differs from the hash-validated baseline selection")
    return frozen


def checkpoint_for(task: dict, source_root: Path) -> ContinuationCheckpoint:
    path = source_root / task["path"]
    if file_sha256(path) != task["sha256"]:
        raise ValueError("source game changed")
    return ContinuationCheckpoint(json.loads(path.read_text()), task["fork_round"],
                                  task["focal_agent"], task["task_id"], task["sha256"])


def validate_mask_metadata(result: dict) -> dict:
    """Validate self-contained mask provenance; campaign validator binds it to frozen inputs."""
    from .validation import ValidationError
    def require(condition, message):
        if not condition:
            raise ValidationError(message)
    c = result["config"]
    mask = c.get("focal_observation_mask")
    require(type(mask) is dict, "missing focal observation mask")
    fork, focal = mask.get("fork_round"), mask.get("focal_agent")
    require(type(fork) is int and 1 <= fork < 14, "invalid mask fork round")
    require(type(focal) is int and 0 <= focal < 10 and focal != result["source_index"], "invalid mask focal")
    require(c.get("num_rounds") == 15 and c.get("post_consensus_rounds") is None
            and c.get("instruction_variant") == "individual_goal" and c.get("initial_correct_support") in EXPECTED_COUNTS
            and c.get("model") == VLLM_MODEL_SPECS[MODEL_KEY].served_model
            and result["seed"] in OPEN_WEIGHT_COMPARISON_SEEDS
            and not c.get("majority_follower_indices") and not c.get("random_agent_indices")
            and c.get("source_action_policy") == "fixed_informed_source_stay", "invalid masked experiment schedule")
    require(mask.get("rules_sha256") == RULES_SHA256, "mask rules fingerprint mismatch")
    require(mask.get("masked_agents") == [a for a in range(10) if a not in (focal, result["source_index"])], "mask receiver mismatch")
    require(type(mask.get("source_sha256")) is str and len(mask["source_sha256"]) == 64
            and type(mask.get("source_task_id")) is str
            and mask.get("source_protocol") == "relative_feedback_stay_switch_individual_objective_v2_open_weight_comparison_50_v1", "missing mask source identity")
    prefix = result["rounds"][:fork+1]
    require(len(prefix) == fork+1 and fingerprint(prefix) == mask.get("prefix_sha256"), "inherited prefix hash mismatch")
    require(first_departure({"rounds": prefix}) == (fork, (focal,)), "mask fork is not first isolated departure")
    require(sum(v == result["correct_bit"] for v in prefix[-2]["votes"]) == 1,
            "mask fork must have an incorrect nine-person majority")
    require(mask.get("initial_shadow_opinion") == prefix[-2]["votes"][focal], "initial shadow mismatch")
    return mask
