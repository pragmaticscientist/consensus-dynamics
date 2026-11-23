"""Three individual-policy baselines; no clock, trend or commitment features.

All share majority-of-other-nine at R1 and absorbing unanimity. The constant
and Markov rules subsequently sample SWITCH, rather than a noisy majority vote.
The Markov state is the agreeing-peer count immediately before the decision.
"""
from collections import Counter
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

KINDS = ("majority", "constant", "markov")


def logit_map(n, switches):
    """Bernoulli MLE; retain p=1/2 as a convention for unseen counts."""
    if not 0 <= switches <= n:
        raise ValueError("invalid Bernoulli counts")
    p = switches/n if n else .5
    beta = math.log(p/(1-p)) if 0 < p < 1 else None
    return dict(n_actions=n, n_switches=switches, logit=beta, probability=p,
                identified=n > 0, mle_status="no_data" if not n else
                "boundary" if p in (0, 1) else "finite")


def fit(rows, kind):
    if kind not in KINDS:
        raise ValueError(kind)
    if not rows:
        raise ValueError("empty training cohort")
    counts = Counter(row["game"] for row in rows)
    if len(set(counts.values())) != 1:
        raise ValueError("this fixed-horizon analysis requires equally sized games")
    initial = [r for r in rows if r["round"] == 1]
    unanimous = [r for r in rows if r["round"] > 1 and r["agree"] == 9]
    if any(r["switch"] != int(r["agree"] <= 4) for r in initial):
        raise ValueError("training contradicts shared R1 majority following")
    if any(r["switch"] for r in unanimous):
        raise ValueError("training contradicts shared absorbing unanimity")
    selected = [r for r in rows if r["round"] > 1 and r["agree"] < 9]
    result = dict(family="gemma4_simple_baselines_v1", kind=kind,
        n_actions=len(rows), n_initial=len(initial), n_unanimous=len(unanimous),
        n_stochastic_training_actions=len(selected), prior_logit_sd=None,
        first_round="majority of the other nine", unanimity="STAY",
        free_coefficients=0 if kind == "majority" else 1 if kind == "constant" else 9)
    if kind == "constant":
        result["constant"] = logit_map(len(selected), sum(r["switch"] for r in selected))
    if kind == "markov":
        result["states"] = {str(a): logit_map(
            sum(r["agree"] == a for r in selected),
            sum(r["switch"] for r in selected if r["agree"] == a)) for a in range(9)}
        result["unobserved_state_rule"] = "unidentified, p=1/2 retained as a simulation convention"
    return result


def probabilities(agree, response_round, record):
    a = np.asarray(agree)
    if np.any((a < 0) | (a > 9)) or not np.all(a == a.astype(int)):
        raise ValueError("agree must count the other nine participants")
    if response_round < 1:
        raise ValueError("R0 is assigned, not an agent decision")
    kind = record["kind"]
    if kind == "majority" or response_round == 1:
        return (a <= 4).astype(float)
    if kind == "constant":
        p = np.full(a.shape, record["constant"]["probability"], dtype=float)
    elif kind == "markov":
        p = np.take([record["states"][str(j)]["probability"] for j in range(9)]+[0.], a.astype(int))
    else:
        raise ValueError(kind)
    return np.where(a == 9, 0., p)


def log_loss(probability, action):
    likelihood = probability if action else 1-probability
    return -math.log(likelihood) if likelihood else float("inf")


def simulate(record, support, rollouts, seed):
    if support not in range(1, 10) or rollouts < 1:
        raise ValueError("invalid simulation design")
    rng = np.random.default_rng(seed)
    votes = np.zeros((rollouts, 10), dtype=int)
    votes[:, :support] = 1  # participant zero is the fixed correct source
    history = [votes.copy()]
    unidentified = 0
    for r in range(1, 15):
        total = votes.sum(axis=1, keepdims=True)
        agree = np.where(votes == 1, total, 10-total)-1
        p = probabilities(agree[:, 1:], r, record)
        if record["kind"] == "markov" and r > 1:
            unseen = [a for a in range(9) if not record["states"][str(a)]["identified"]]
            unidentified += int(np.isin(agree[:, 1:], unseen).sum())
        following = votes.copy()
        following[:, 1:] ^= rng.random((rollouts, 9)) < p
        votes = following
        history.append(votes.copy())
    return np.stack(history, axis=1), unidentified
