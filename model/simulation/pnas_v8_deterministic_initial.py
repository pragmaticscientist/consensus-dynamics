"""V8 horizon adapter for the trusted eight-parameter deterministic-initial policy.

The policy, phase updates, initialization, seed and all per-agent draw slots are
unchanged. Only the number of synchronous decisions extends from 14 to 15.
Historical simulation modules retain their exact bytes and defaults.
"""
from collections import Counter

import numpy as np

from consensus_dynamics.pnas_individual_v8 import NUM_ROUNDS
from model.fitting import gemma4_deterministic_initial_policy_v1 as policy

State = policy.State
phases = policy.phases
probabilities = policy.probabilities

def simulate(record, support, rollouts, seed, mask="full", k_r=0, k_m=0, randomized=False):
    if not (1 <= support <= 9 and rollouts >= 1 and k_r >= 0 and k_m >= 0 and k_r+k_m <= 8):
        raise ValueError("invalid support, rollout count or population composition")
    condition = record.get("reduction", "full")
    rng = np.random.default_rng(seed)
    v = np.zeros((rollouts, 10), dtype=int)
    v[:, 0] = 1
    if randomized and support > 1:
        choices = np.argsort(rng.random((rollouts, 9)), axis=1)[:, :support-1]
        v[np.arange(rollouts)[:, None], choices+1] = 1
    else:
        v[:, :support] = 1
    state = State(rollouts, condition)
    history = [v.copy()]
    exposure = Counter()
    # Retain every historical draw, including at deterministic first decisions,
    # so later focal and scripted-agent random streams remain coupled.
    slots = {"locked": 0, "follower": 1, "tie": 2,
             "explore": 3, "settling": 4, "committed": 5}
    for r in range(1, NUM_ROUNDS):
        context = state.observe(v, r)
        p = probabilities(context, state, record, mask)
        following = v.copy()
        for agent in range(1+k_r+k_m, 10):
            draws = rng.random((8, rollouts))
            u = np.zeros(rollouts)
            for phase in (*phases(condition), "locked"):
                selected = context["phase"][:, agent] == phase
                if phase == "initial":
                    slot = np.where(context["own"][:, agent] < 5, 1, 4)
                    candidate = draws[slot, np.arange(rollouts)]
                elif phase == "pooled":
                    slot = np.where(state.activation[:, agent] < 0, 4, 3)
                    candidate = draws[slot, np.arange(rollouts)]
                else:
                    candidate = draws[slots[phase]]
                u[selected] = candidate[selected]
            following[:, agent] ^= u < p[:, agent]
            exposure.update(context["phase"][:, agent].tolist())
        for agent in range(1+k_r, 1+k_r+k_m):
            following[:, agent] ^= context["own"][:, agent] <= 5
        for agent in range(1, 1+k_r):
            following[:, agent] ^= rng.random(rollouts) < .5
        state.advance(context, following)
        v = following
        history.append(v.copy())
    return np.stack(history, axis=1), dict(exposure)
