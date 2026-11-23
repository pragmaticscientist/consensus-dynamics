"""Owner-approved original V2 seed 6--10 extension of live Gemma/Luna mixtures."""
from __future__ import annotations

from dataclasses import replace
import random

from . import gemma_luna_online_mixture as original
from .open_weight_campaign import OPEN_WEIGHT_COMPARISON_SEEDS
from .vllm_model_registry import VLLM_MODEL_SPECS

CAMPAIGN_DESIGN = 'gemma4_gpt6_luna_online_mixture_seeds6to10_v1'
DEFAULT_TAG = 'seeds6to10-h100-r1'
SEEDS = OPEN_WEIGHT_COMPARISON_SEEDS[5:10]
REPLICATE_INDICES = (6, 7, 8, 9, 10)
MODEL_KEY = original.MODEL_KEY
LUNA_MODEL = original.LUNA_MODEL
MAX_OUTPUT_TOKENS = original.MAX_OUTPUT_TOKENS
SERVING_PROFILE = original.SERVING_PROFILE
SUPPORTS = original.SUPPORTS
LUNA_COUNTS = original.LUNA_COUNTS
NUM_ROUNDS = original.NUM_ROUNDS
OBJECTIVES = original.OBJECTIVES
MODEL_ASSIGNMENT_SCHEME = original.MODEL_ASSIGNMENT_SCHEME
Task = original.Task
serving_config = original.serving_config
serving_metadata = original.serving_metadata
luna_serving_metadata = original.luna_serving_metadata
protocol_id = original.protocol_id


def tasks(objectives):
    return tuple(replace(t, replicate=t.replicate+5, seed=SEEDS[t.replicate-1])
                 for t in original.tasks(objectives))


def agent_groups(task):
    from .experiment import build_design
    if (task.n_luna not in LUNA_COUNTS or task.seed not in SEEDS
            or task.replicate != REPLICATE_INDICES[SEEDS.index(task.seed)]):
        raise ValueError('remaining-seed mixture requires global replicate indices 6--10')
    source = build_design(task.seed).source_index
    indices = [i for i in range(10) if i != source]
    random.Random(f'{MODEL_ASSIGNMENT_SCHEME}:{task.seed}').shuffle(indices)
    return source, tuple(sorted(indices[task.n_luna:])), tuple(sorted(indices[:task.n_luna]))


def agent_settings(task):
    _, _, luna = agent_groups(task)
    spec = VLLM_MODEL_SPECS[MODEL_KEY]
    return (
        {i: LUNA_MODEL if i in luna else spec.served_model for i in range(10)},
        {i: MAX_OUTPUT_TOKENS if i in luna else spec.max_output_tokens for i in range(10)},
        {i: 'auto' if i in luna else None for i in range(10)},
    )


def descriptor():
    return {**original.descriptor(), 'campaign_design': CAMPAIGN_DESIGN,
            'parent_campaign_design': original.CAMPAIGN_DESIGN,
            'replicate_seeds': list(SEEDS), 'replicate_indices': list(REPLICATE_INDICES),
            'seed_source': 'OPEN_WEIGHT_COMPARISON_SEEDS[5:10]'}
