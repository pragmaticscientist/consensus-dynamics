"""Independent post-SWITCH diagnostics before subsequent population feedback."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import gemma_departure_probe_v2 as previous
from .experiment import ACTION_FORMAT, categorical_format
from .gemma_masked_explorer import history_for_agent
from .paths import REPOSITORY_ROOT
from .vllm_activation import request_seed_for_round
from .gemma_departure_probe_v2 import (
    ACTION_ONLY, BELIEF_CHOICES, BELIEF_OUTPUT, BELIEF_QUESTION,
    DEFAULT_SOURCE_ROOT, MODEL_KEY, MODEL_REVISION, OBJECTIVES,
    SOURCE_MANIFEST_SHA256, atomic_json, file_sha256, fingerprint,
    serving_config, serving_metadata, source_game,
)

EXPERIMENT_ID = 'gemma4_postdeparture_belief_terminal_v1'
DEFAULT_TAG = 'postdeparture-v1-h100-r1'
COHORT_PATH = REPOSITORY_ROOT/'results'/EXPERIMENT_ID/'cohort-manifest.json'
PARENT_COHORT_SHA256 = '3bba887f868109dc04c7ac714c9555d7175fd70e9f545ec79ee79f89f8a0a30a'
PRE_CAMPAIGN_TAG = 'departure-v2-h100-r1'
PRE_PROVENANCE_SHA256 = '7fbcc4db0a132c5982ae1119eed92e5e36ece7807281dd9fb633ef9c274423d9'
PRE_PROVENANCE_PATH = (REPOSITORY_ROOT/'results'/previous.EXPERIMENT_ID
                       /PRE_CAMPAIGN_TAG/'provenance.json')
QUESTIONS = ('belief', 'confidence', 'terminal_action')
PROTOCOL_IDS = {q: f'gemma4_postdeparture_{q}_v1' for q in QUESTIONS}
CONFIDENCE_FIELD = 'adopted_correct_confidence'
CONFIDENCE_OUTPUT = (
    'Return only a JSON object with the field "adopted_correct_confidence", '
    'whose value is an integer from 0 to 10.'
)
OPENING = ('You have just chosen SWITCH. You now hold the opinion you adopted '
           'in that decision.')
CONFIDENCE_QUESTION = (
    'Based only on the information available to you so far, how likely do you think it is '
    'that the opinion you just adopted by choosing SWITCH is correct?\n\n'
    'Give a whole number from 0 to 10, where 0 means you are certain the opinion you held '
    'before switching is correct, 5 means the two opinions are equally likely to be correct, '
    'and 10 means you are certain the opinion you just adopted is correct.\n\n'
    + CONFIDENCE_OUTPUT
)
TERMINAL_QUESTION = (
    'Reconsider the decision you just made. Suppose that decision had been the final '
    'decision round of the game, with no rounds afterward. Your objective and all other '
    'rules would remain unchanged.\n\n'
    'Thinking back to the opinion you held immediately before that decision, which '
    'action would you have chosen?\n\n'
    'Choose STAY to keep the opinion you held before that decision, or SWITCH to adopt '
    'the opinion you now hold.\n\n'
    'Return only {"action": "stay"} or {"action": "switch"}.'
)
RULES = {
    'selection': 'exact 108 histories of the frozen predeparture V2 cohort',
    'timing': 'after natural SWITCH and native reasoning, before subsequent population feedback',
    'branches': 'three independent context copies; no probe-answer or probe-reasoning replay',
    'confidence': 'adopted opinion; 0=previous certain, 5=equal, 10=adopted certain',
    'terminal_action': 'retrospective original decision; STAY=previous, SWITCH=adopted',
    'seed': 'original game/agent namespace at diagnostic conversation turn departure_round+1',
    'repeats': 1, 'question_order': list(QUESTIONS),
    'terminal_knowledge': 'no statement about other participants knowledge',
}


def instructions(objective, question):
    if objective not in OBJECTIVES or question not in QUESTIONS:
        raise ValueError('unregistered objective or question')
    base = previous.instructions(objective, 'terminal_action')
    if base.count(ACTION_ONLY) != 1:
        raise ValueError('canonical output instruction changed')
    output = {'belief': BELIEF_OUTPUT, 'confidence': CONFIDENCE_OUTPUT}.get(question)
    return base.replace(ACTION_ONLY, output, 1) if output else base


def prompt(question):
    if question not in QUESTIONS:
        raise ValueError('unknown question')
    return OPENING+'\n\n'+{'belief': BELIEF_QUESTION, 'confidence': CONFIDENCE_QUESTION,
                              'terminal_action': TERMINAL_QUESTION}[question]


def schema(question):
    if question == 'belief':
        return categorical_format(name=PROTOCOL_IDS[question],
                                  fields={'more_likely_correct': BELIEF_CHOICES})
    if question == 'terminal_action':
        return ACTION_FORMAT
    if question == 'confidence':
        return {'type': 'json_schema', 'name': PROTOCOL_IDS[question], 'strict': True,
                'schema': {'type': 'object', 'properties': {
                    CONFIDENCE_FIELD: {'type': 'integer', 'enum': list(range(11))}},
                    'required': [CONFIDENCE_FIELD], 'additionalProperties': False}}
    raise ValueError('unknown question')


def validate_values(question, values):
    if question != 'confidence':
        return previous.validate_values(question, values)
    if (type(values) is not dict or set(values) != {CONFIDENCE_FIELD}
        or type(values[CONFIDENCE_FIELD]) is not int or not 0 <= values[CONFIDENCE_FIELD] <= 10):
        raise ValueError('adopted confidence must be exactly one integer field from 0 to 10')


def contract():
    return {'experiment_id': EXPERIMENT_ID, 'protocol_ids': PROTOCOL_IDS, 'rules': RULES,
            'instructions': {f'{o}/{q}': instructions(o, q) for o in OBJECTIVES for q in QUESTIONS},
            'prompts': {q: prompt(q) for q in QUESTIONS},
            'schemas': {q: schema(q) for q in QUESTIONS}}


CONTRACT_SHA256 = fingerprint(contract())


def pinned_pre_provenance():
    if file_sha256(PRE_PROVENANCE_PATH) != PRE_PROVENANCE_SHA256:
        raise ValueError('completed predeparture analysis provenance changed')
    result = json.loads(PRE_PROVENANCE_PATH.read_text())
    if (result.get('valid_requests') != 324 or result.get('complete_triplets') != 108
        or result.get('provisional') is not False
        or result.get('cohort_file_sha256') != PARENT_COHORT_SHA256):
        raise ValueError('expected the completed frozen predeparture V2 comparison')
    if len(result['inputs']) != 324 or any(not item['valid'] for item in result['inputs']):
        raise ValueError('predeparture provenance must pin all 324 valid raw responses')
    for item in result['inputs']:
        if file_sha256(Path(item['path'])) != item['sha256']:
            raise ValueError('predeparture raw response changed')
    return result


def postdecision_history(game, agent):
    r, a = agent['departure_round'], agent['agent']
    history = history_for_agent(game['rounds'][:r+1], a)
    call = next(c for c in game['rounds'][r]['calls'] if c['agent'] == a)
    if (history[0]['content'] != previous.instructions(agent['objective'], 'terminal_action')
        or call['action'] != 'switch' or json.loads(history[-1]['content']) != {'action': 'switch'}):
        raise ValueError('postdeparture history must end at the natural canonical SWITCH')
    return history


def build_cohort(source_root=DEFAULT_SOURCE_ROOT):
    if file_sha256(previous.COHORT_PATH) != PARENT_COHORT_SHA256:
        raise ValueError('predeparture V2 cohort changed')
    parent = previous.load_cohort(source_root)
    pinned_pre_provenance()
    agents, games = [], {}
    for original in parent['agents']:
        agent = copy.deepcopy(original)
        if agent['source_task_id'] not in games:
            games[agent['source_task_id']] = source_game(agent, source_root)
        game = games[agent['source_task_id']]
        agent.update(post_history_sha256=fingerprint(postdecision_history(game, agent)),
            post_prefix_sha256=fingerprint(game['rounds'][:agent['departure_round']+1]),
            diagnostic_turn_index=agent['departure_round']+1)
        agents.append(agent)
    return {'experiment_id': EXPERIMENT_ID, 'source_manifest_sha256': SOURCE_MANIFEST_SHA256,
            'parent_cohort_sha256': PARENT_COHORT_SHA256,
            'pre_campaign_tag': PRE_CAMPAIGN_TAG, 'pre_provenance_sha256': PRE_PROVENANCE_SHA256,
            'contract_sha256': CONTRACT_SHA256, 'contract': contract(), 'agents': agents}


def load_cohort(source_root=DEFAULT_SOURCE_ROOT):
    frozen = json.loads(COHORT_PATH.read_text())
    if frozen != build_cohort(source_root):
        raise ValueError('frozen postdeparture cohort differs from its source or protocol')
    return frozen


def tasks(cohort):
    return [{**a, 'question': q, 'probe_id': f"{a['task_id']}/{q}"}
            for a in cohort['agents'] for q in QUESTIONS]


def request_context(game, task):
    r = task['departure_round']
    history = postdecision_history(game, task)
    if (fingerprint(previous.predecision_history(game, task)) != task['history_sha256']
        or fingerprint(game['rounds'][:r]) != task['prefix_sha256']
        or fingerprint(history) != task['post_history_sha256']
        or fingerprint(game['rounds'][:r+1]) != task['post_prefix_sha256']
        or task['diagnostic_turn_index'] != r+1):
        raise ValueError('frozen pre/post decision history changed')
    effective = copy.deepcopy(history)
    effective[0]['content'] = instructions(task['objective'], task['question'])
    text = prompt(task['question'])
    effective.append({'role': 'user', 'content': text})
    return {'protocol_id': PROTOCOL_IDS[task['question']],
            'query_stage': 'post_switch_pre_feedback',
            'history_sha256': task['post_history_sha256'],
            'instructions': effective[0]['content'], 'prompt': text, 'messages': effective,
            'request_seed': request_seed_for_round(sampling_seed=task['seed'], agent_index=task['agent'],
                                                   round_number=task['diagnostic_turn_index']),
            'diagnostic_turn_index': task['diagnostic_turn_index'],
            'last_observed_relative_agree_count': 8, 'last_observed_relative_disagree_count': 1,
            'last_observation_reference': 'opinion_before_departure',
            'new_population_feedback': False, 'terminal_action_reference': 'original_departure_decision',
            'schema': schema(task['question'])}
