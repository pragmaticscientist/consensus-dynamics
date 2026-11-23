"""Dedicated synchronous game loop and validator for the fixed-shadow protocol."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import copy
import json
from pathlib import Path
import re

from . import gemma_fixed_shadow as design
from .core import ExperimentError
from .experiment import assigned_initial_prompt, observation_prompt
from .vllm import VLLMStaySwitchClient
from .vllm_activation import request_seed_for_round
from .vllm_model_registry import VLLM_MODEL_SPECS


def clients_for(task, base_url):
    spec = VLLM_MODEL_SPECS[design.MODEL_KEY]
    return {a: VLLMStaySwitchClient(base_url=base_url, model=spec.served_model,
                sampling_seed=task['seed'], agent_index=a, **design.serving_metadata()['sampling'],
                max_output_tokens=spec.max_output_tokens, thinking=spec.thinking,
                thinking_interface=spec.thinking_interface, thinking_token_budget=spec.thinking_token_budget,
                reasoning_effort=spec.reasoning_effort, preserve_reasoning_history=True,
                instruction_transport=spec.instruction_transport)
            for a in range(10) if a != task['source_index']}


def config_for(task):
    return {'model': VLLM_MODEL_SPECS[design.MODEL_KEY].served_model, 'prompt_version': 'v2',
            'instruction_variant': 'individual_goal', 'initialization': 'exact_correct_support',
            'initial_correct_support': task['support'], 'population_size': 10,
            'num_rounds': 15, 'post_consensus_rounds': None,
            'focal_agent': task['focal_agent'], 'shadow_opinion': task['shadow_opinion']}


def step_requests(votes, task, round_number):
    fn = assigned_initial_prompt if round_number == 1 else observation_prompt
    result = {}
    for a in range(10):
        observed = design.counts(votes, a, task['focal_agent'], task['shadow_opinion'], task['source_index'])
        result[a] = {**observed}
        if a != task['source_index']:
            result[a].update(instructions=design.instructions(),
                prompt=fn(observed['agree_count'], observed['disagree_count']),
                request_seed=request_seed_for_round(sampling_seed=task['seed'], agent_index=a,
                                                    round_number=round_number))
    return result


def summary_for(rounds):
    calls = [c for row in rounds[1:] for c in row['calls'] if not c['is_source']]
    return {'generated_llm_calls': len(calls), 'inherited_llm_calls': 0,
            'total_usage': {k: sum(c['usage'][k] for c in calls)
                            for k in ('input_tokens', 'cached_input_tokens', 'cache_write_tokens', 'output_tokens')},
            'termination_reason': 'max_rounds'}


def play(task, baseline, output_path, definition, *, clients, job_id, code_commit):
    """Fresh requests from R0, with an independent client for every real Gemma agent."""
    if set(clients) != set(range(10)) - {task['source_index']}:
        raise ValueError('exactly nine uninformed clients required')
    result = {'artifact_schema': 'gemma_fixed_shadow_game_v1', 'experiment_id': design.EXPERIMENT_ID,
        'protocol': design.PROTOCOL_ID, 'status': 'in_progress', 'task': copy.deepcopy(task),
        'seed': task['seed'], 'source_index': baseline['source_index'], 'correct_bit': baseline['correct_bit'],
        'config': config_for(task), 'contract_sha256': design.CONTRACT_SHA256,
        'definition_sha256': design.fingerprint(definition), 'cohort_sha256': definition['cohort_sha256'],
        'serving': design.serving_metadata(), 'job_id': job_id, 'code_commit': code_commit,
        'rounds': [copy.deepcopy(baseline['rounds'][0])]}
    previous_ids = {a: None for a in clients}
    design.atomic_json(output_path, result)
    for r in range(1, 15):
        prior = result['rounds'][-1]['votes']
        requests = step_requests(prior, task, r)
        source = task['source_index']
        calls = [{'agent': source, 'is_source': True, 'decision_type': 'fixed_source_policy',
                  'action': 'stay', **requests[source]}]
        result['pending_round'] = {'round': r, 'status': 'in_progress',
            'planned_requests': {str(a): requests[a] for a in clients}, 'calls': calls, 'errors': []}
        design.atomic_json(output_path, result)
        with ThreadPoolExecutor(max_workers=9) as executor:
            futures = {executor.submit(clients[a].create_action,
                instructions=requests[a]['instructions'], prompt=requests[a]['prompt'],
                previous_response_id=previous_ids[a], round_number=r): a for a in clients}
            for future in as_completed(futures):
                a = futures[future]
                try:
                    response = future.result()
                    if response.action not in ('stay', 'switch'):
                        raise ExperimentError('invalid action')
                    call = {'agent': a, 'is_source': False, 'decision_type': 'llm', **requests[a],
                            'action': response.action, 'response_id': response.response_id,
                            'usage': asdict(response.usage), 'reasoning_summaries': list(response.reasoning_summaries)}
                    validate_llm_call(call)
                    calls.append(call)
                    previous_ids[a] = response.response_id
                except Exception as exc:
                    error = {'agent': a, 'error_type': type(exc).__name__, 'message': str(exc)}
                    if hasattr(exc, 'evidence'):
                        error['evidence'] = exc.evidence
                    result['pending_round']['errors'].append(error)
                design.atomic_json(output_path, result)
        if result['pending_round']['errors']:
            result['status'] = 'failed'
            result['pending_round']['status'] = 'failed'
            design.atomic_json(output_path, result)
            raise ExperimentError(f"round {r}: {len(result['pending_round']['errors'])} failed decisions")
        by_agent = {c['agent']: c for c in calls}
        votes = [1-v if by_agent[a]['action'] == 'switch' else v for a, v in enumerate(prior)]
        correct_support = sum(v == result['correct_bit'] for v in votes)
        result['rounds'].append({'round': r, 'origin': 'fixed_shadow_action', 'votes': votes,
            'correct_support': correct_support, 'switches': sum(c['action'] == 'switch' for c in calls),
            'unanimous': len(set(votes)) == 1, 'correct_consensus': correct_support == 10,
            'shadow_opinion': task['shadow_opinion'],
            'focal_differs_before_round': prior[task['focal_agent']] != task['shadow_opinion'],
            'calls': sorted(calls, key=lambda c: c['agent'])})
        result.pop('pending_round')
        design.atomic_json(output_path, result)
        print(f"round {r}: correct_support={correct_support}/10 switches={result['rounds'][-1]['switches']}", flush=True)
    result.update(status='complete', summary=summary_for(result['rounds']))
    validate_game(result, task, baseline, definition)
    design.atomic_json(output_path, result)
    return result


def validate_llm_call(call):
    if call.get('action') not in ('stay', 'switch'):
        raise ValueError('invalid Gemma action')
    if type(call.get('response_id')) is not str or not call['response_id']:
        raise ValueError('missing response identifier')
    usage = call.get('usage')
    keys = {'input_tokens', 'cached_input_tokens', 'cache_write_tokens', 'output_tokens'}
    if (type(usage) is not dict or set(usage) != keys
        or any(type(v) is not int or v < 0 for v in usage.values())
        or usage['cached_input_tokens'] + usage['cache_write_tokens'] > usage['input_tokens']
        or usage['output_tokens'] > VLLM_MODEL_SPECS[design.MODEL_KEY].max_output_tokens):
        raise ValueError('invalid Gemma usage')
    if (type(call.get('reasoning_summaries')) is not list
        or any(type(s) is not str for s in call['reasoning_summaries'])):
        raise ValueError('invalid native reasoning')


def validate_game(value, task, baseline, definition):
    result = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value
    expected = {'artifact_schema': 'gemma_fixed_shadow_game_v1', 'experiment_id': design.EXPERIMENT_ID,
        'protocol': design.PROTOCOL_ID, 'status': 'complete', 'task': task, 'seed': task['seed'],
        'source_index': baseline['source_index'], 'correct_bit': baseline['correct_bit'],
        'config': config_for(task), 'contract_sha256': design.CONTRACT_SHA256,
        'definition_sha256': design.fingerprint(definition), 'cohort_sha256': definition['cohort_sha256'],
        'serving': design.serving_metadata()}
    if any(result.get(k) != v for k, v in expected.items()):
        raise ValueError('fixed-shadow artifact identity mismatch')
    if (type(result.get('code_commit')) is not str or not re.fullmatch(r'[0-9a-f]{40}', result['code_commit'])
        or type(result.get('job_id')) is not str or not result['job_id']):
        raise ValueError('missing code/job provenance')
    if 'pending_round' in result or len(result.get('rounds', [])) != 15:
        raise ValueError('game is incomplete')
    if result['rounds'][0] != baseline['rounds'][0] or design.fingerprint(result['rounds'][0]) != task['initial_state_sha256']:
        raise ValueError('assigned initial state differs from baseline')
    if (task['focal_agent'] == task['source_index']
        or task['shadow_opinion'] != baseline['rounds'][0]['votes'][task['focal_agent']]):
        raise ValueError('invalid fixed focal shadow')
    for r in range(1, 15):
        row = result['rounds'][r]
        prior = result['rounds'][r-1]['votes']
        requests = step_requests(prior, task, r)
        calls = row.get('calls', [])
        if (len(calls) != 10 or any(type(c.get('agent')) is not int for c in calls)
            or {c.get('agent') for c in calls} != set(range(10))):
            raise ValueError('round must contain exactly one call per participant')
        by_agent = {c['agent']: c for c in calls}
        for a, call in by_agent.items():
            if call.get('is_source') is not (a == task['source_index']):
                raise ValueError('source identity changed')
            if any(call.get(k) != v for k, v in requests[a].items()):
                raise ValueError('delivered count, actual count, prompt, instruction, or seed mismatch')
            if a == task['source_index']:
                if call.get('action') != 'stay' or call.get('decision_type') != 'fixed_source_policy':
                    raise ValueError('source must stay correct')
            else:
                if call.get('decision_type') != 'llm':
                    raise ValueError('uninformed agents must be actual Gemma players')
                validate_llm_call(call)
        votes = [1-v if by_agent[a]['action'] == 'switch' else v for a, v in enumerate(prior)]
        correct = sum(v == baseline['correct_bit'] for v in votes)
        checks = {'round': r, 'origin': 'fixed_shadow_action', 'votes': votes,
            'correct_support': correct, 'switches': sum(c['action'] == 'switch' for c in calls),
            'unanimous': len(set(votes)) == 1, 'correct_consensus': correct == 10,
            'shadow_opinion': task['shadow_opinion'],
            'focal_differs_before_round': prior[task['focal_agent']] != task['shadow_opinion']}
        if (any(row.get(k) != v for k, v in checks.items())
            or type(row.get('votes')) is not list or any(type(v) is not int or v not in (0, 1) for v in row['votes'])
            or votes[task['source_index']] != baseline['correct_bit']):
            raise ValueError('synchronous state or fixed-shadow audit mismatch')
    if result.get('summary') != summary_for(result['rounds']):
        raise ValueError('generated-call accounting mismatch')
    return result
