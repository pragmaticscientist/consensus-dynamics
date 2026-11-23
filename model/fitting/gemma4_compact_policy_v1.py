"""Small, individual-objective policy with a shared replay/simulation state.

Only relative peer counts and the focal's own actions enter this model. Raw
game protocols and previous fitted families are deliberately independent.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

VARIANTS = ("trend", "counts", "both")
PHASES = ("settling", "explore", "follower", "tie", "committed", "locked")


def feature_names(phase, variant="trend"):
    if variant not in VARIANTS:
        raise ValueError(variant)
    names = ["intercept"]
    if phase == "explore":
        names += ["log_elapsed", "elapsed_minus_one_over_four"]
    if phase in ("explore", "committed"):
        if variant != "counts":
            names += ["peer_loss_two_observations"]
        if variant != "trend":
            names += ["opposing_pressure"]
    return tuple(names) if phase != "locked" else ()


class State:
    def __init__(self, size):
        self.committed = np.zeros((size, 10), dtype=bool)
        self.activation = np.full((size, 10), -1, dtype=int)
        self.lock = np.full((size, 10), -1, dtype=int)
        self.past = []

    def take(self, indices):
        result = State(len(indices))
        for name in ("committed", "activation", "lock"):
            setattr(result, name, getattr(self, name)[indices].copy())
        result.past = [v[indices].copy() for v in self.past]
        return result

    def observe(self, votes, response_round):
        total = votes.sum(axis=1, keepdims=True)
        own = np.where(votes == 1, total, 10-total)
        unanimous = (total == 0) | (total == 10)
        self.lock = np.where((self.lock < 0) & unanimous, votes, self.lock)
        phase = np.full(votes.shape, "settling", dtype="U10")
        phase[(own > 5) & (self.activation >= 0)] = "explore"
        phase[own < 5] = "follower"
        phase[own == 5] = "tie"
        phase[self.committed] = "committed"
        phase[self.lock >= 0] = "locked"
        loss = np.zeros(votes.shape, dtype=float)
        if self.past:
            earlier = self.past[0]  # two observations, or one at R2
            old_total = earlier.sum(axis=1, keepdims=True)
            old_side = np.where(votes == 1, old_total, 10-old_total)
            old_peers = old_side-(earlier == votes)
            loss = old_peers-(own-1)  # own switches cannot create peer losses
        elapsed = np.maximum(response_round-self.activation, 1)
        return {"votes": votes.copy(), "round": response_round, "phase": phase,
                "own": own, "peer_loss_two_observations": loss,
                "opposing_pressure": (5-own)/4,
                "log_elapsed": np.log(elapsed),
                "elapsed_minus_one_over_four": (elapsed-1)/4}

    def advance(self, context, next_votes):
        own, votes = context["own"], context["votes"]
        switch = next_votes != votes
        following = ((own > 5) & ~switch) | ((own <= 5) & switch)
        self.activation = np.where((self.activation < 0) & following,
                                   context["round"], self.activation)
        self.committed = ((self.committed & ~switch) | ((own > 5) & switch)
                          | ((own < 5) & ~switch)) & (self.lock < 0)
        self.past = (self.past+[votes.copy()])[-2:]


def matrix(context, phase, variant):
    return np.stack([np.ones(context["votes"].shape) if name == "intercept"
                     else context[name] for name in feature_names(phase, variant)], axis=-1)


def replay(games, variant="trend"):
    rows = []
    for game in games:
        h = np.array([r["votes"] for r in game["payload"]["rounds"]], dtype=int)
        state = State(1)
        for r in range(1, len(h)):
            context = state.observe(h[r-1:r], r)
            for agent in game["focals"]:
                phase = str(context["phase"][0, agent])
                rows.append({"game": game["id"], "replicate": game["replicate"],
                    "support": game["support"], "round": r, "agent": agent,
                    "phase": phase, "switch": int(h[r, agent] != h[r-1, agent]),
                    "features": matrix(context, phase, variant)[0, agent].tolist()
                    if phase != "locked" else [],
                    "locked_prediction": int(h[r-1, agent] != state.lock[0, agent])})
            state.advance(context, h[r:r+1])
    if len({(r["game"], r["agent"], r["round"]) for r in rows}) != len(rows):
        raise ValueError("duplicate observed action")
    return rows


def fit(rows, variant="trend", sample_weights=None):
    """Game-normalized likelihood; identical Gaussian priors to existing fits."""
    counts = Counter(row["game"] for row in rows)
    weights = (np.array([len(rows)/len(counts)/counts[row["game"]] for row in rows])
               if sample_weights is None else np.asarray(sample_weights, dtype=float))
    if weights.shape != (len(rows),) or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("each action requires a finite positive likelihood weight")
    models = {}
    for phase in PHASES[:-1]:
        names = feature_names(phase, variant)
        indices = [i for i, row in enumerate(rows) if row["phase"] == phase]
        if not indices:
            models[phase] = {"names": names, "beta": [0.0]*len(names),
                             "identified": False, "n_actions": 0}
            continue
        x = np.array([rows[i]["features"] for i in indices])
        y = np.array([rows[i]["switch"] for i in indices])
        w = weights[indices]
        sd = np.full(len(names), 2.5); sd[0] = 5
        def objective(beta):
            z = x@beta
            return (float(np.sum(w*(np.logaddexp(0, z)-y*z))+.5*np.sum((beta/sd)**2)),
                    x.T@(w*(expit(z)-y))+beta/sd**2)
        solution = minimize(objective, np.zeros(len(names)), jac=True, method="L-BFGS-B",
                            options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-8})
        gradient = float(np.max(np.abs(objective(solution.x)[1])))
        if gradient > 1e-4:
            raise RuntimeError(f"{phase}: {solution.message}; gradient={gradient}")
        models[phase] = {"names": names, "beta": solution.x.tolist(), "identified": True,
                         "n_actions": len(indices), "max_gradient": gradient}
    return {"family": "gemma4_compact_policy_v1", "variant": variant, "models": models,
            "n_actions": len(rows), "weight_sum": float(weights.sum()),
            "free_coefficients": sum(len(m["beta"]) for m in models.values()),
            "phase_counts": dict(Counter(row["phase"] for row in rows)),
            "lock_conflicts": sum(row["phase"] == "locked" and
                row["switch"] != row["locked_prediction"] for row in rows)}


def probabilities(context, state, record):
    scores = np.zeros(context["votes"].shape)
    for phase in PHASES[:-1]:
        selected = context["phase"] == phase
        scores[selected] = np.einsum("...j,j->...", matrix(context, phase, record["variant"]),
                                     record["models"][phase]["beta"])[selected]
    result = expit(scores)
    locked = context["phase"] == "locked"
    result[locked] = (context["votes"] != state.lock)[locked]
    return result


def predict(rows, record):
    output = []
    for row in rows:
        if row["phase"] == "locked":
            p = float(row["locked_prediction"])
            likelihood = p if row["switch"] else 1-p
            loss = float(-np.log(likelihood)) if likelihood else float("inf")
        else:
            score = float(np.dot(row["features"], record["models"][row["phase"]]["beta"]))
            p = float(expit(score))
            loss = float(np.logaddexp(0, score)-row["switch"]*score)
        output.append({**{k: v for k, v in row.items() if k != "features"},
                       "p_switch": p, "log_loss": loss, "brier": (p-row["switch"])**2})
    return output


def simulate(record, support, rollouts, seed, k_r=0, k_m=0, randomized=False):
    """Source-fixed synchronous rollouts; the homogeneous default is unchanged."""
    if not (1 <= support <= 9 and rollouts >= 1 and k_r >= 0 and k_m >= 0 and k_r+k_m <= 8):
        raise ValueError("invalid support, rollout count or population composition")
    rng = np.random.default_rng(seed)
    votes = np.zeros((rollouts, 10), dtype=int); votes[:, 0] = 1
    if randomized and support > 1:
        choices = np.argsort(rng.random((rollouts, 9)), axis=1)[:, :support-1]
        votes[np.arange(rollouts)[:, None], choices+1] = 1
    else:
        votes[:, :support] = 1
    state = State(rollouts); history = [votes.copy()]; exposure = Counter()
    streams = {"locked": 0, "follower": 1, "tie": 2, "explore": 3,
               "settling": 4, "committed": 5}
    for r in range(1, 15):
        context = state.observe(votes, r); p = probabilities(context, state, record)
        following = votes.copy()
        for agent in range(1+k_r+k_m, 10):
            draws = rng.random((8, rollouts))
            u = np.zeros(rollouts)
            for phase, slot in streams.items():
                selected = context["phase"][:, agent] == phase
                u[selected] = draws[slot, selected]
            following[:, agent] ^= (u < p[:, agent])
            exposure.update(context["phase"][:, agent].tolist())
        for agent in range(1+k_r, 1+k_r+k_m):
            following[:, agent] ^= context["own"][:, agent] <= 5
        for agent in range(1, 1+k_r):
            following[:, agent] ^= rng.random(rollouts) < .5
        state.advance(context, following)
        votes = following; history.append(votes.copy())
    return np.stack(history, axis=1), dict(exposure)
