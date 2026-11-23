"""Scientific contract for one-Gemma, persistent scripted-explorer continuations."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import hashlib
from pathlib import Path

from .experiment import ACTION_FORMAT, assigned_initial_prompt, observation_prompt, role_instructions
from .gemma_masked_explorer import MODEL_REVISION, file_sha256, fingerprint
from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS, serving_config_for_model, serving_profile_metadata
from .open_weight_sampling import resolve_sampling
from .paths import REPOSITORY_ROOT
from scripts.experiments.control.probes._fixed_majority_runtime import build_fixed_majority_design
from scripts.experiments.control.probes._runtime import atomic_write_json

EXPERIMENT_ID = "gemma4_scripted_explorer_v1"
MODEL_KEY = "gemma4-31b"
PROTOCOL_ID = "relative_feedback_stay_switch_individual_objective_v2_scripted_explorer_v1"
SERVING_PROFILE = "gemma_scripted_explorer_h100_parallel20_v1"
DEFAULT_TAG = "scripted-explorer-v1-h100-r1"
SUPPORTS = (1, 2, 3, 4)
REPLICATES = 50
FORK_ROUNDS = tuple(range(1, 14))
ASSIGNMENT_NAMESPACE = EXPERIMENT_ID
RAW_ROOT = REPOSITORY_ROOT / "vllm-results" / EXPERIMENT_ID
RESULTS_ROOT = REPOSITORY_ROOT / "results" / "gemma4-scripted-explorer-v1"


def replicate_seeds() -> tuple[int, ...]:
    extra = tuple(int.from_bytes(hashlib.sha256(
        f"{EXPERIMENT_ID}:replicate:{r}".encode()).digest()[:8], "big") >> 1
        for r in range(11, REPLICATES + 1))
    seeds = (*OPEN_WEIGHT_COMPARISON_SEEDS, *extra)
    if len(seeds) != REPLICATES or len(set(seeds)) != REPLICATES:
        raise ValueError("replicate seed collision or invalid schedule")
    return seeds


SEEDS = replicate_seeds()


@dataclass(frozen=True)
class Task:
    stage: str
    support: int
    replicate: int
    seed: int
    fork_round: int | None = None

    @property
    def task_id(self) -> str:
        base = f"support-{self.support:02d}/rep-{self.replicate:02d}"
        return f"baseline/{base}" if self.stage == "baseline" else f"explorer/{base}/fork-{self.fork_round:02d}"

    def baseline(self) -> Task:
        return Task("baseline", self.support, self.replicate, self.seed)


@lru_cache(maxsize=3)
def tasks(stage: str = "all") -> tuple[Task, ...]:
    if stage not in ("baseline", "branches", "all"):
        raise ValueError("stage must be baseline, branches, or all")
    parents = tuple(Task("baseline", s, r, seed)
                    for r, seed in enumerate(SEEDS, 1) for s in SUPPORTS)
    children = tuple(Task("explorer", p.support, p.replicate, p.seed, f)
                     for p in parents for f in FORK_ROUNDS)
    children = tuple(sorted(children, key=lambda t: hashlib.sha256(
        f"{EXPERIMENT_ID}:task-order:{t.task_id}".encode()).digest()))
    return parents if stage == "baseline" else children if stage == "branches" else parents + children


@lru_cache(maxsize=1)
def instructions() -> str:
    return role_instructions(False, instruction_variant="individual_goal", prompt_version="v2",
                             protocol_variant="open_weight_comparison_50_v1")


def prompt(round_number: int, agree: int, disagree: int) -> str:
    return (assigned_initial_prompt if round_number == 1 else observation_prompt)(agree, disagree)


@lru_cache(maxsize=2800)
def population(task: Task):
    return build_fixed_majority_design(task.seed, assignment_namespace=ASSIGNMENT_NAMESPACE,
                                      initial_correct_support=task.support, focal_initially_correct=False)


def serving_config():
    return replace(serving_config_for_model(MODEL_KEY), profile_id=SERVING_PROFILE,
                   parallel_games=20, max_num_seqs=10)


def serving_metadata() -> dict:
    resolved = resolve_sampling(MODEL_KEY, "model_recommended")
    return {**serving_profile_metadata(MODEL_KEY), **asdict(serving_config()),
            "sampling": resolved.parameters.request_parameters(), "sampling_provenance": asdict(resolved)}


RULES = {
    "objective": "individual", "population_size": 10, "num_rounds": 15,
    "initialization": "exact correct support; focal initially incorrect; R0 assigned",
    "source": "fixed correct", "baseline_others": "eight majority-of-other-nine followers",
    "fork_rounds": list(FORK_ROUNDS),
    "intervention": "lowest-index follower in wrong majority SWITCHes at fork, then STAYs through R14",
    "timing": "retain actual focal action/reasoning at fork; first new response at fork+1",
    "control": "recorded baseline suffix", "response_repetitions": 1,
    "native_history": "preserve all returned reasoning and completed action turns verbatim",
    "consensus_stopping": False,
    "seed_scheme": "first ten V2 seeds; SHA256 first eight bytes big-endian >>1 for replicate 11..50",
    "assignment_namespace": ASSIGNMENT_NAMESPACE,
    "trend_interpretation": "combined response to growth and current support; no matched-count control",
}


def contract() -> dict:
    return {"experiment_id": EXPERIMENT_ID, "protocol": PROTOCOL_ID, "rules": RULES,
            "instructions": instructions(), "action_format": ACTION_FORMAT,
            "observations": {f"{kind}/{a}": fn(a, 9-a)
                             for kind, fn in (("initial", assigned_initial_prompt), ("later", observation_prompt))
                             for a in range(10)}}


CONTRACT_SHA256 = fingerprint(contract())
EXPECTED_CONTRACT_SHA256 = "37a078c9525a06bd83dea78459835f117a8d6ea0bc850bc4aab09ecb55e12cd5"
if CONTRACT_SHA256 != EXPECTED_CONTRACT_SHA256:
    raise ValueError("scripted-explorer V1 scientific or canonical prompt contract changed")


def descriptor() -> dict:
    return {"experiment_id": EXPERIMENT_ID, "contract_sha256": CONTRACT_SHA256,
            "contract": contract(), "supports": list(SUPPORTS), "seeds": list(SEEDS),
            "baseline_games": 200, "explorer_continuations": 2600,
            "expected_generated_llm_calls": 21000, "serving": serving_metadata(),
            "model_revision": MODEL_REVISION,
            "schedule_sha256": fingerprint([asdict(t) for t in tasks()])}


def audit_schedule() -> dict:
    schedule = tasks()
    if len(schedule) != 2800 or len({t.task_id for t in schedule}) != 2800:
        raise ValueError("schedule is not the approved 200 + 2600 unique cells")
    for task in tasks("baseline"):
        pop = population(task)
        if (pop.initial_votes[pop.focal_index] == pop.correct_bit
            or pop.initial_votes[pop.source_index] != pop.correct_bit
            or len(pop.majority_follower_indices) != 8
            or sum(v == pop.correct_bit for v in pop.initial_votes) != task.support):
            raise ValueError("assigned initial state violates scientific contract")
    calls = sum(14 if t.stage == "baseline" else 14-t.fork_round for t in schedule)
    if calls != 21000:
        raise ValueError("generated-call schedule differs from approved horizon")
    return {"baseline_assignments": 200, "unique_tasks": 2800, "generated_llm_calls": calls}


def atomic_json(path: Path, value: dict) -> None:
    atomic_write_json(path, value)
