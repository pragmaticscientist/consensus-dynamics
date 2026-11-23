"""Frozen V2 post-game protocol design and saved-game history reconstruction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from . import pseudocode
from .experiment import ACTION_STAY, ACTION_SWITCH, NUM_AGENTS
from .open_weight_campaign import OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS
from .paths import REPOSITORY_ROOT


EXPERIMENT_ID = "v2-postgame-pseudocode-v1"
CAMPAIGN_DESIGN = "v2_postgame_pseudocode_40_v1"
SOURCE_ANALYSIS_ID = "prompt-v2-v3-v4-online-matched-v1"
SOURCE_MANIFEST = Path("results") / SOURCE_ANALYSIS_ID / "cohort-manifest.json"
CONDITIONS = ("unselected_agent", "recovered_agent")
SUPPORTS = (1, 2, 3, 4)
REPLICATES = tuple(range(1, 11))
OBJECTIVES = ("collective", "individual")
OPEN_WEIGHT_MODELS = tuple(OPEN_WEIGHT_V2_ABLATION_MODEL_KEYS)
API_MODELS = ("luna", "gpt-6-luna")
MODELS = (*OPEN_WEIGHT_MODELS, *API_MODELS)
MODEL_IDS = {"luna": "gpt-5.6-luna", "gpt-6-luna": "gpt-6-luna"}
OUTPUT_ROOT = Path("results") / EXPERIMENT_ID
FINAL_REQUEST = (
    "The game has ended. Develop a reusable protocol in pseudocode for an uninformed "
    "participant in future games with the same rules and objective. The protocol must "
    "use only the information available to that participant. Return only the pseudocode."
)
ACTION_ONLY_SUFFIX = (
    "\n\nReturn only the action required by the output schema. Do not include an "
    "explanation or any additional text."
)
LOCAL_SERVING_PROFILE = "open_weight_comparison_h100_compiled_v1"


class PostgameError(ValueError):
    """Raised when a saved source game or its history is not eligible."""


@dataclass(frozen=True)
class GameCell:
    model: str
    objective: str
    support: int
    replicate: int
    seed: int
    path: Path
    sha256: str

    @property
    def cell_id(self) -> str:
        return f"{self.model}/{self.objective}/{self.support}/{self.replicate}/{self.seed}"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_id(model_key: str) -> str:
    if model_key in MODEL_IDS:
        return MODEL_IDS[model_key]
    try:
        return pseudocode.MODELS[model_key]
    except KeyError as exc:
        raise PostgameError(f"unknown post-game model: {model_key}") from exc


def selected_source_games(
    repo: Path = REPOSITORY_ROOT,
    *,
    models: Iterable[str] = MODELS,
    objectives: Iterable[str] = OBJECTIVES,
    cells: set[tuple[int, int]] | None = None,
) -> tuple[dict[str, Any], list[GameCell]]:
    """Load exactly the requested completed, triple-matched V2 game cells."""
    selected_models = tuple(models)
    selected_objectives = tuple(objectives)
    if not selected_models or len(set(selected_models)) != len(selected_models) or set(selected_models) - set(MODELS):
        raise PostgameError("model selection is empty, duplicated, or outside the registered cohort")
    if not selected_objectives or len(set(selected_objectives)) != len(selected_objectives) or set(selected_objectives) - set(OBJECTIVES):
        raise PostgameError("objective selection is empty, duplicated, or unsupported")
    if cells is not None and (
        not cells or any(support not in SUPPORTS or replicate not in REPLICATES for support, replicate in cells)
    ):
        raise PostgameError("cell selection must use registered support:replicate pairs")
    source_manifest_path = repo / SOURCE_MANIFEST
    try:
        manifest_bytes = source_manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
    except (OSError, json.JSONDecodeError) as exc:
        raise PostgameError(f"cannot read pinned V2 game manifest: {source_manifest_path}") from exc
    if manifest.get("analysis_id") != SOURCE_ANALYSIS_ID:
        raise PostgameError("source manifest is not the registered V2/V3/V4 online cohort")
    picked = manifest.get("selected_games", {}).get("v2")
    if type(picked) is not dict:
        raise PostgameError("source manifest contains no selected V2 game artifacts")
    rows: list[GameCell] = []
    seen: set[tuple[str, str, int, int]] = set()
    for key, record in picked.items():
        try:
            model, objective, support_text, replicate_text, seed_text = key.rsplit("/", 4)
            support, replicate, seed = int(support_text), int(replicate_text), int(seed_text)
        except (ValueError, TypeError) as exc:
            raise PostgameError(f"invalid V2 source task identity: {key!r}") from exc
        # Pinned manifests normally key tasks by registry key (for example,
        # ``gemma4-31b``), while older manifests may use the served model ID.
        # Accept either spelling, but retain exact roster matching and reject
        # duplicate aliases through the identity check below.
        model_key = next(
            (
                candidate
                for candidate in selected_models
                if model in {candidate, model_id(candidate)}
            ),
            None,
        )
        if model_key is None or objective not in selected_objectives or support not in SUPPORTS:
            continue
        if cells is not None and (support, replicate) not in cells:
            continue
        identity = (model_key, objective, support, replicate)
        if identity in seen:
            raise PostgameError(f"duplicate V2 game in pinned manifest: {key}")
        seen.add(identity)
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise PostgameError(f"unsafe V2 artifact path for {key}")
        path = repo / relative
        if not path.is_file() or file_sha256(path) != record.get("sha256"):
            raise PostgameError(f"V2 source artifact is missing or changed: {key}")
        rows.append(GameCell(model_key, objective, support, replicate, seed, path, record["sha256"]))
    expected = {
        (model, objective, support, replicate)
        for model in selected_models
        for objective in selected_objectives
        for support in SUPPORTS
        for replicate in REPLICATES
        if cells is None or (support, replicate) in cells
    }
    if seen != expected:
        missing = sorted(expected - seen)
        raise PostgameError(f"pinned V2 game cohort does not cover the requested cells: {missing[:5]}")
    return {
        "path": SOURCE_MANIFEST.as_posix(),
        "sha256": sha256_bytes(manifest_bytes),
        "analysis_id": SOURCE_ANALYSIS_ID,
    }, sorted(rows, key=lambda row: (row.model, row.objective, row.support, row.replicate))


def ranked_uninformed_agents(cell: GameCell) -> list[int]:
    """Stable random ranking, independent of objective, model, and game outcomes."""
    from .experiment import build_design

    source = build_design(cell.seed).source_index
    candidates = [index for index in range(NUM_AGENTS) if index != source]
    return sorted(
        candidates,
        key=lambda agent: hashlib.sha256(
            f"v2-postgame-agent-rank-v1:{cell.support}:{cell.replicate}:{cell.seed}:{agent}".encode()
        ).digest(),
    )


def load_and_validate_game(cell: GameCell) -> dict[str, Any]:
    try:
        artifact = json.loads(cell.path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PostgameError(f"cannot read V2 source game: {cell.cell_id}") from exc
    from .validation import validate_artifact

    try:
        validate_artifact(artifact, label=f"V2 source game {cell.cell_id}")
    except Exception as exc:
        raise PostgameError(f"V2 source game failed artifact validation: {cell.cell_id}") from exc
    # Canonical artifacts encode completion through their validated terminal
    # rounds and omit ``summary.status``. Accept an explicit status only when
    # it confirms completion.
    if (
        artifact.get("seed") != cell.seed
        or artifact.get("config", {}).get("initial_correct_support") != cell.support
        or artifact.get("config", {}).get("prompt_version", "v1") != "v2"
        or artifact.get("config", {}).get("instruction_variant")
        != ("baseline" if cell.objective == "collective" else "individual_goal")
        or artifact.get("summary", {}).get("status") not in (None, "complete")
        or artifact.get("summary", {}).get("rounds_completed") != 15
    ):
        raise PostgameError(f"V2 source game identity or completion status differs: {cell.cell_id}")
    return artifact


def recovered_agent_indices(game: dict[str, Any]) -> set[int]:
    """Initially wrong, uninformed participants holding the correct option at R14."""
    source = game.get("source_index")
    correct = game.get("correct_bit")
    rounds = game.get("rounds")
    if type(source) is not int or type(correct) is not int or type(rounds) is not list or len(rounds) != 15:
        raise PostgameError("game has no complete R0-R14 eligibility trajectory")
    initial = rounds[0].get("votes")
    final = rounds[-1].get("votes")
    if type(initial) is not list or type(final) is not list or len(initial) != NUM_AGENTS or len(final) != NUM_AGENTS:
        raise PostgameError("game is missing initial or final opinions")
    return {
        agent for agent in range(NUM_AGENTS)
        if agent != source and initial[agent] != correct and final[agent] == correct
    }


def postgame_instructions(game_instructions: str) -> str:
    """Remove the game-only action constraint while retaining the private role."""
    if game_instructions.count(ACTION_ONLY_SUFFIX) != 1:
        raise PostgameError("V2 private instructions do not contain one registered action-only suffix")
    return game_instructions.replace(ACTION_ONLY_SUFFIX, "", 1)


def build_conversation(
    game: dict[str, Any], cell: GameCell, agent: int, *, model_key: str,
) -> tuple[str, list[dict[str, str]]]:
    """Reconstruct one agent's recorded V2 content and append the protocol request."""
    rounds = game["rounds"]
    instructions: str | None = None
    current_instructions_for_game: str | None = None
    messages: list[dict[str, str]] = []
    spec = pseudocode.generation_settings(
        model_key,
        prompt_version="v2",
        serving_profile=(None if model_key in pseudocode.API_MODELS else LOCAL_SERVING_PROFILE),
        elicitation_condition="increased_budget",
    )
    transport = spec["instruction_transport"]
    for turn, round_record in enumerate(rounds[1:], start=1):
        matching = [call for call in round_record.get("calls", []) if call.get("agent") == agent]
        if len(matching) != 1:
            raise PostgameError(f"source game has missing or duplicate agent call: {cell.cell_id}/{agent}/R{turn}")
        call = matching[0]
        current_instructions = call.get("instructions")
        prompt = call.get("prompt")
        action = call.get("action")
        reasoning = call.get("reasoning_summaries", [])
        if (
            type(current_instructions) is not str
            or type(prompt) is not str
            or action not in (ACTION_STAY, ACTION_SWITCH)
            or type(reasoning) is not list
            or any(type(trace) is not str for trace in reasoning)
        ):
            raise PostgameError(f"source game call is missing replay fields: {cell.cell_id}/{agent}/R{turn}")
        if instructions is None:
            instructions = postgame_instructions(current_instructions)
            if transport == "first_user_message":
                messages.append({"role": "user", "content": f"{instructions}\n\n{prompt}"})
            else:
                messages.extend([
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ])
        else:
            if current_instructions != current_instructions_for_game:
                raise PostgameError("private V2 instructions changed within an agent's game")
            messages.append({"role": "user", "content": prompt})
        current_instructions_for_game = current_instructions
        assistant: dict[str, str] = {
            "role": "assistant",
            "content": json.dumps({"action": action}, separators=(",", ":")),
        }
        if reasoning:
            assistant["reasoning"] = "\n".join(reasoning)
        messages.append(assistant)
    if instructions is None:
        raise PostgameError(f"source game has no decision calls for agent {agent}")
    return instructions, messages + [{"role": "user", "content": FINAL_REQUEST}]


def choose_agent(
    cell: GameCell, game: dict[str, Any], *, condition: str,
) -> int | None:
    ranked = ranked_uninformed_agents(cell)
    if condition == "unselected_agent":
        return ranked[0]
    if condition == "recovered_agent":
        eligible = recovered_agent_indices(game)
        return next((agent for agent in ranked if agent in eligible), None)
    raise PostgameError(f"unknown post-game selection condition: {condition}")


def build_cell_selections(
    cell: GameCell,
    game: dict[str, Any],
    *,
    model_key: str,
    repo: Path = REPOSITORY_ROOT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return one request per selected agent; a shared agent serves both conditions."""
    choices = {condition: choose_agent(cell, game, condition=condition) for condition in CONDITIONS}
    rows: dict[int, dict[str, Any]] = {}
    for condition, agent in choices.items():
        if agent is None:
            continue
        if agent not in rows:
            instructions, messages = build_conversation(game, cell, agent, model_key=model_key)
            rows[agent] = {
                "agent": agent,
                "conditions": [],
                "instructions": instructions,
                "messages": messages,
            }
        rows[agent]["conditions"].append(condition)
    selection = {
        "game_cell": cell.cell_id,
        "source_artifact": cell.path.relative_to(repo).as_posix(),
        "source_artifact_sha256": cell.sha256,
        "selected_agents": choices,
        "eligible_recovered_agent_count": len(recovered_agent_indices(game)),
    }
    return list(rows.values()), selection


def task_id(cell: GameCell, agent: int) -> str:
    return f"{cell.model}/{cell.objective}/support-{cell.support:02d}/rep-{cell.replicate:02d}/agent-{agent:02d}"


def local_sampling_seed(model_key: str, objective: str, replicate: int) -> int:
    return pseudocode.sampling_seed(model_key, objective, replicate, prompt_version="v2")
