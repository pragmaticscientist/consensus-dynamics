"""Compact individual policy with one shared initial majority-following probability.

The shared logit ties R1 minority SWITCH to R1 majority STAY. State transitions,
later features, Gaussian priors, random streams and game mechanics are shared
with the historical compact candidate. All reductions retain this distinction.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import expit

from model.fitting import gemma4_compact_policy_v1 as base

VARIANTS = base.VARIANTS
LEGACY_CLOCK_ORIGIN = "first_majority_following_action"
FIRST_ACTION_CLOCK_ORIGIN = "first_action"
REDUCTIONS = ("full", "no_selective_entry", "no_commitment", "no_trends")
MASKS = ("full", "no_entry", "no_persistence", "no_trends")


def phases(condition="full"):
    if condition == "no_selective_entry":
        ordinary = ("pooled", "follower", "tie", "committed")
    elif condition == "no_commitment":
        ordinary = ("settling", "explore", "follower", "tie")
    elif condition in ("full", "no_trends"):
        ordinary = base.PHASES[:-1]
    else:
        raise ValueError(condition)
    return ("initial", *ordinary)


def names(phase, condition="full", variant="trend"):
    features = (("majority_following_sign",) if phase in ("initial", "settling") else
                ("intercept",) if phase == "pooled" else base.feature_names(phase, variant))
    return tuple(n for n in features if condition != "no_trends" or n != "peer_loss_two_observations")


class State(base.State):
    def __init__(self, size, condition="full", *, clock_origin=LEGACY_CLOCK_ORIGIN):
        phases(condition)
        if clock_origin not in (LEGACY_CLOCK_ORIGIN, FIRST_ACTION_CLOCK_ORIGIN):
            raise ValueError(f"unknown clock origin: {clock_origin}")
        super().__init__(size)
        self.condition = condition
        self.clock_origin = clock_origin

    def observe(self, votes, response_round):
        context = super().observe(votes, response_round)
        context["majority_following_sign"] = np.where(context["own"] < 5, 1., -1.)
        if response_round == 1:
            context["phase"][np.isin(context["phase"], ("settling", "follower"))] = "initial"
        if self.condition == "no_selective_entry":
            context["phase"][np.isin(context["phase"], ("settling", "explore"))] = "pooled"
        return context

    def advance(self, context, next_votes):
        super().advance(context, next_votes)
        if self.clock_origin == FIRST_ACTION_CLOCK_ORIGIN:
            # R0 is assigned. The first action starts the clock regardless of
            # whether it follows the majority; later actions never restart it.
            self.activation = np.where(self.activation < 0, context["round"], self.activation)
        if self.condition == "no_commitment":
            self.committed[:] = False


def features(context, phase, condition, variant="trend"):
    return np.stack([np.ones(context["own"].shape) if name == "intercept" else context[name]
                     for name in names(phase, condition, variant)], axis=-1)


def replay(histories, metadata, focals, condition="full", target_rounds=None, variant="trend",
           *, clock_origin=LEGACY_CLOCK_ORIGIN):
    h = np.asarray(histories, dtype=int)
    state = State(len(h), condition, clock_origin=clock_origin)
    rows = []
    for r in range(1, h.shape[1]):
        context = state.observe(h[:, r-1], r)
        selected = range(len(h)) if target_rounds is None else np.flatnonzero(target_rounds == r)
        for i in selected:
            for agent in focals[i]:
                phase = str(context["phase"][i, agent])
                rows.append({**metadata[i], "round": r, "agent": agent, "phase": phase,
                    "switch": int(h[i, r, agent] != h[i, r-1, agent]),
                    "locked_prediction": int(h[i, r-1, agent] != state.lock[i, agent]),
                    "features": [1. if n == "intercept" else float(context[n][i, agent])
                                 for n in names(phase, condition, variant)] if phase != "locked" else []})
        state.advance(context, h[:, r])
    keys = [(r["game"], r.get("checkpoint"), r.get("arm"), r["agent"], r["round"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("routing duplicated an observed action")
    return rows


def mle_status(x, y):
    """Detect separation and rank deficiencies in the unpenalized likelihood."""
    if not len(y):
        return "no_data"
    signed = x * (2*y-1)[:, None]
    fit = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(len(y)),
                  bounds=[(-1., 1.)] * x.shape[1], method="highs")
    if not fit.success:
        raise RuntimeError(fit.message)
    if -fit.fun > 1e-7:
        return "separated"
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return "rank_deficient"
    return "finite"


def fit(rows, condition="full", sample_weights=None, variant="trend"):
    counts = Counter(r["game"] for r in rows)
    w = np.asarray(sample_weights if sample_weights is not None else
        [len(rows)/len(counts)/counts[r["game"]] for r in rows], dtype=float)
    if w.shape != (len(rows),) or np.any(w <= 0) or not np.isfinite(w).all():
        raise ValueError("invalid likelihood weights")
    models = {}
    for phase in phases(condition):
        if phase == "settling":
            continue
        # Before first following, use the same majority-following probability.
        # This only matters after R1 in the no-commitment simulation; all real
        # training agents follow at R1. The alias adds no extra coefficient.
        selected = [i for i, row in enumerate(rows) if row["phase"] == phase or
                    (phase == "initial" and row["phase"] == "settling")]
        feature_names = names(phase, condition, variant)
        beta = np.zeros(len(feature_names))
        gradient = 0.
        if selected:
            x = np.array([rows[i]["features"] for i in selected])
            y = np.array([rows[i]["switch"] for i in selected])
            weights = w[selected]

            def objective(value):
                z = x@value
                return (float(np.sum(weights*(np.logaddexp(0, z)-y*z))),
                        x.T@(weights*(expit(z)-y)))

            solution = minimize(objective, beta, jac=True, method="L-BFGS-B",
                options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-8})
            beta = solution.x
            for _ in range(8):
                value, grad = objective(beta)
                if np.max(np.abs(grad)) < 1e-8:
                    break
                probability = expit(x@beta)
                hessian = x.T@((weights*probability*(1-probability))[:, None]*x)
                step = np.linalg.lstsq(hessian, grad, rcond=None)[0]
                rate = 1.
                while rate > 1e-8:
                    candidate = beta-rate*step
                    if objective(candidate)[0] <= value+1e-12:
                        beta = candidate
                        break
                    rate *= .5
            gradient = float(np.max(np.abs(objective(beta)[1])))
            if gradient > 1e-4:
                raise RuntimeError(f"fit failed: {condition}/{phase}: {gradient}")
        models[phase] = {"names": feature_names, "beta": beta.tolist(),
            "identified": bool(selected), "n_actions": len(selected), "max_gradient": gradient,
            "mle_status": mle_status(x, y) if selected else "no_data"}
    if "settling" in phases(condition):
        models["initial"]["n_actions"] = sum(r["phase"] == "initial" for r in rows)
        models["settling"] = {**models["initial"], "shared_with": "initial",
            "n_actions": sum(r["phase"] == "settling" for r in rows)}
    if sum(m["n_actions"] for m in models.values())+sum(r["phase"] == "locked" for r in rows) != len(rows):
        raise ValueError("routing lost observed actions")
    return {"family": "gemma4_first_decision_policy_v1_unpenalized", "variant": variant, "reduction": condition,
        "models": models, "n_actions": len(rows), "weight_sum": float(w.sum()),
        "free_coefficients": sum(len(m["beta"]) for m in models.values() if not m.get("shared_with")),
        "phase_counts": dict(Counter(r["phase"] for r in rows))}


def probabilities(context, state, record, mask="full"):
    if mask not in MASKS:
        raise ValueError(mask)
    condition = record.get("reduction", "full")
    scores = np.zeros(context["own"].shape)
    for phase in phases(condition):
        selected = context["phase"] == phase
        model = record["models"][phase]
        beta = np.asarray(model["beta"]).copy()
        if mask == "no_trends":
            beta *= np.array([n != "peer_loss_two_observations" for n in model["names"]])
        scores[selected] = np.einsum("...j,j->...", features(context, phase, condition, record["variant"]), beta)[selected]
    p = expit(scores)
    unlocked = context["phase"] != "locked"
    if mask == "no_entry":
        p[unlocked & (context["own"] > 5)] = 0
    if mask == "no_persistence":
        p[unlocked & state.committed & (context["own"] < 5)] = 1
    p[~unlocked] = (context["votes"] != state.lock)[~unlocked]
    return p


def predict(rows, record):
    return base.predict(rows, record)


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
    # Initial minority and later minority use the same stream. Equal logits
    # exactly reproduce historical simulations, including scripted coin paths.
    slots = {"locked": 0, "follower": 1, "tie": 2,
             "explore": 3, "settling": 4, "committed": 5}
    for r in range(1, 15):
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
