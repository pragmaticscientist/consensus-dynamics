"""V2 caution cue crossed with undisclosed random-agent mixtures."""
from dataclasses import asdict
from . import gemma_online_mixture as original
CAMPAIGN_DESIGN = "gemma4_risk_random_mixture_v1"
PROTOCOL_VARIANT = CAMPAIGN_DESIGN
PROTOCOL_IDS = {"individual": "relative_feedback_stay_switch_individual_v2_risk_random_mixture_v1"}
PROMPT_CONDITION = "v2_risk_avoidance_cue"
DEFAULT_TAG = "risk-random-v1-h100-r1"
MODEL_KEY = original.MODEL_KEY
SERVING_PROFILE = original.SERVING_PROFILE
SEEDS = original.SEEDS
SUPPORTS = (1, 2, 3, 4)
NUM_ROUNDS = 15
SHARD_COUNT = 1
Task = original.Task
serving_config = original.serving_config
serving_metadata = original.serving_metadata

def compositions():
    return tuple(original.Composition(k, 0) for k in range(1, 9))

def composition_shards():
    return (compositions(),)

def tasks(objectives, shard_index):
    if objectives != ("individual",) or shard_index != 0:
        raise ValueError("risk/random requires individual objective and its single partition")
    return tuple(Task("individual", c.k_r, 0, s, i, seed)
                 for c in compositions() for s in SUPPORTS for i, seed in enumerate(SEEDS, 1))

def descriptor():
    return {**original.descriptor(), "campaign_design": CAMPAIGN_DESIGN,
            "protocol_ids": PROTOCOL_IDS, "prompt_condition": PROMPT_CONDITION,
            "support_levels": list(SUPPORTS), "shard_count": SHARD_COUNT,
            "compositions": [asdict(c) for c in compositions()],
            "shards": [[asdict(c) for c in compositions()]]}

def validate_settings(**kw):
    if (kw["seed"] not in SEEDS or kw["population_size"] != 10
        or kw["initialization"] != "exact_correct_support"
        or kw["initial_correct_support"] not in SUPPORTS or kw["num_rounds"] != 15
        or kw["post_consensus_rounds"] is not None or kw["correct_bit_override"] is not None
        or kw["majority_follower_count"] != 0 or type(kw["random_agent_count"]) is not int
        or kw["random_agent_count"] not in range(1, 9)):
        raise ValueError("risk/random schedule requires its frozen 160-cell individual design")
    from .vllm_model_registry import VLLM_MODEL_SPECS
    if kw["model"] != VLLM_MODEL_SPECS[MODEL_KEY].served_model:
        raise ValueError("risk/random requires registered Gemma4-31B")
