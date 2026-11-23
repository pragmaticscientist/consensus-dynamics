"""Frozen full-game individual Gemma intervention: the focal's R0 shadow stays fixed."""
from __future__ import annotations

import json
from pathlib import Path

from . import gemma_departure_probe as baseline
from .experiment import ACTION_FORMAT, assigned_initial_prompt, observation_prompt
from .paths import REPOSITORY_ROOT

from .gemma_departure_probe import (
    DEFAULT_SOURCE_ROOT, MODEL_KEY, MODEL_REVISION, SOURCE_MANIFEST,
    SOURCE_MANIFEST_SHA256, atomic_json, file_sha256, fingerprint,
    serving_config, serving_metadata,
)

EXPERIMENT_ID = 'gemma4_fixed_shadow_v1'
PROTOCOL_ID = 'relative_feedback_stay_switch_individual_objective_v2_fixed_shadow_v1'
DEFAULT_TAG = 'fixed-shadow-v1-h100-r1'
COHORT_PATH = REPOSITORY_ROOT/'results'/EXPERIMENT_ID/'cohort-manifest.json'
SUPPORTS = (1, 2, 3, 4)
RULES = {
    'population': 'nine real uninformed Gemma agents and one fixed correct source',
    'cohort': 'all 40 individual V2 support-1..4 games; each of nine uninformed agents focal once',
    'initialization': 'exact baseline R0 state; no baseline decisions or private history replayed',
    'horizon': 'R0..R14; R0 assigned externally; no early stopping',
    'shadow': 'focal assigned R0 opinion; constant through R14',
    'observation': 'eight peers replace only focal contribution with fixed shadow; own actual vote is reference',
    'focal_observation': 'truthful actual other nine',
    'updates': 'all decisions use preceding state; apply actions synchronously',
    'seed': 'unchanged baseline game/agent/round seeds across focal conditions',
    'shards': '(replicate-1)%2; all nine focal conditions from one baseline stay together',
    'primary': 'actual correctness on R0..R14 for focal and eight peers, excluding source',
    'secondary': 'same window in both branches: after first baseline focal SWITCH through R14, if nonempty',
    'aggregation': 'nine focals within baseline game, games within support, then equal four supports',
    'difference': 'visible minus fixed-shadow, percentage points',
}


def instructions():
    return baseline.instructions('individual', 'terminal_action')


def contract():
    return {'experiment_id': EXPERIMENT_ID, 'protocol': PROTOCOL_ID, 'rules': RULES,
            'instructions': instructions(), 'action_schema': ACTION_FORMAT,
            'prompts': {stage: [fn(a, 9-a) for a in range(10)]
                       for stage, fn in (('initial', assigned_initial_prompt), ('later', observation_prompt))}}


CONTRACT_SHA256 = fingerprint(contract())


def load_baseline(task, source_root=DEFAULT_SOURCE_ROOT):
    game = baseline.source_game(task, source_root)
    if task['objective'] != 'individual' or task['support'] not in SUPPORTS:
        raise ValueError('fixed-shadow sources must be individual baseline supports 1..4')
    return game


def build_cohort(source_root: Path = DEFAULT_SOURCE_ROOT):
    if file_sha256(SOURCE_MANIFEST) != SOURCE_MANIFEST_SHA256:
        raise ValueError('baseline input manifest changed')
    cells = [r for r in json.loads(SOURCE_MANIFEST.read_text())['game_inputs']
             if r['model'] == MODEL_KEY and r['objective'] == 'individual' and r['support'] in SUPPORTS]
    cells.sort(key=lambda r: (r['support'], r['replicate']))
    if len(cells) != 40 or {(r['support'], r['replicate']) for r in cells} != {
            (s, r) for s in SUPPORTS for r in range(1, 11)}:
        raise ValueError('expected all 40 unique non-tie individual baseline games')
    tasks = []
    for cell in cells:
        game = load_baseline(cell, source_root)
        for focal in range(10):
            if focal == game['source_index']:
                continue
            switched = [r['round'] for r in game['rounds'][1:]
                        if next(c for c in r['calls'] if c['agent'] == focal)['action'] == 'switch']
            tasks.append({**cell, 'source_task_id': cell['task_id'],
                'task_id': f"individual/support-{cell['support']:02d}/rep-{cell['replicate']:02d}/focal-{focal:02d}",
                'focal_agent': focal, 'source_index': game['source_index'],
                'shadow_opinion': game['rounds'][0]['votes'][focal],
                'initial_focal_correct': game['rounds'][0]['votes'][focal] == game['correct_bit'],
                'initial_state_sha256': fingerprint(game['rounds'][0]),
                'baseline_first_switch_round': switched[0] if switched else None,
                'shard_index': (cell['replicate']-1) % 2})
    if len(tasks) != 360 or sum(t['initial_focal_correct'] for t in tasks) != 60:
        raise ValueError('unexpected fixed-shadow focal inventory')
    return {'experiment_id': EXPERIMENT_ID, 'contract_sha256': CONTRACT_SHA256,
            'source_manifest_sha256': SOURCE_MANIFEST_SHA256, 'contract': contract(), 'tasks': tasks}


def load_cohort(source_root=DEFAULT_SOURCE_ROOT):
    frozen = json.loads(COHORT_PATH.read_text())
    if frozen != build_cohort(source_root):
        raise ValueError('fixed-shadow cohort changed')
    return frozen


def selected_tasks(cohort, shard):
    if shard not in (0, 1):
        raise ValueError('shard must be 0 or 1')
    return [t for t in cohort['tasks'] if t['shard_index'] == shard]


def counts(votes, observer, focal, shadow, source):
    own = votes[observer]
    true_agree = sum(v == own for i, v in enumerate(votes) if i != observer)
    delivered = sum((shadow if i == focal and observer not in (focal, source) else v) == own
                    for i, v in enumerate(votes) if i != observer)
    return {'agree_count': delivered, 'disagree_count': 9-delivered,
            'true_agree_count': true_agree, 'true_disagree_count': 9-true_agree}
