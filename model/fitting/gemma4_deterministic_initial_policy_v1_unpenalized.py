"""Eight-parameter compact policy: deterministic first-round majority following.

Only the independent initial-following coefficient is removed. Later observed
histories, coefficients, priors, state updates and random streams are preserved.
Initial ties retain the ordinary tie rule. This is a synthetic-policy change.
"""
from collections import Counter
import copy

import numpy as np
from scipy.special import expit

from model.fitting import gemma4_first_decision_policy_v1_unpenalized as first

VARIANTS = first.VARIANTS
REDUCTIONS = first.REDUCTIONS
MASKS = first.MASKS
State = first.State
phases = first.phases


def names(phase, condition="full", variant="trend"):
    return () if phase in ("initial", "settling") else first.names(phase, condition, variant)


def replay(histories, metadata, focals, condition="full", target_rounds=None, variant="trend",
           *, clock_origin=first.LEGACY_CLOCK_ORIGIN):
    rows = first.replay(histories, metadata, focals, condition, target_rounds, variant,
                        clock_origin=clock_origin)
    for row in rows:
        if row["phase"] in ("initial", "settling"):
            row["deterministic_prediction"] = int(row["features"][0] > 0)
            row["features"] = []
    return rows


def as_deterministic(record):
    if record["family"] != "gemma4_first_decision_policy_v1_unpenalized":
        raise ValueError("expected the saved shared-first-decision family")
    result = copy.deepcopy(record)
    for phase in ("initial", "settling"):
        if phase in result["models"]:
            result["models"][phase].update(names=[], beta=[], identified=True,
                estimated=False, deterministic=True, max_gradient=0.)
    result.update(family="gemma4_deterministic_initial_policy_v1_unpenalized", deterministic_initial=True,
        free_coefficients=sum(len(m["beta"]) for m in result["models"].values() if not m.get("shared_with")))
    return result


def fit(rows, condition="full", sample_weights=None, variant="trend"):
    """Fit remaining coefficients with exactly the original action weights.

    Deterministic observations contribute zero log loss and are retained in
    accounting. A contradictory training action has zero likelihood and fails
    explicitly, rather than being dropped or assigned an artificial logit.
    """
    count = Counter(r["game"] for r in rows)
    weights = np.asarray(sample_weights if sample_weights is not None else
        [len(rows)/len(count)/count[r["game"]] for r in rows], dtype=float)
    if weights.shape != (len(rows),) or np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("invalid likelihood weights")
    deterministic = [i for i, r in enumerate(rows) if r["phase"] in ("initial", "settling")]
    if any(rows[i]["switch"] != rows[i]["deterministic_prediction"] for i in deterministic):
        raise ValueError("training action contradicts deterministic majority following")
    selected = [i for i, r in enumerate(rows) if r["phase"] not in ("initial", "settling")]
    fitted = first.fit([rows[i] for i in selected], condition, weights[selected], variant)
    for phase in ("initial", "settling"):
        if phase in fitted["models"]:
            fitted["models"][phase]["n_actions"] = sum(r["phase"] == phase for r in rows)
    fitted.update(n_actions=len(rows), weight_sum=float(weights.sum()),
                  phase_counts=dict(Counter(r["phase"] for r in rows)))
    return as_deterministic(fitted)


def probabilities(context, state, record, mask="full"):
    if mask not in MASKS:
        raise ValueError(mask)
    condition = record.get("reduction", "full")
    p = np.zeros(context["own"].shape)
    for phase in phases(condition):
        selected = context["phase"] == phase
        if phase in ("initial", "settling"):
            p[selected] = (context["own"] < 5)[selected]
            continue
        model = record["models"][phase]
        beta = np.asarray(model["beta"]).copy()
        if mask == "no_trends":
            beta *= np.array([n != "peer_loss_two_observations" for n in model["names"]])
        scores = np.einsum("...j,j->...", first.features(context, phase, condition, record["variant"]), beta)
        p[selected] = expit(scores[selected])
    unlocked = context["phase"] != "locked"
    if mask == "no_entry":
        p[unlocked & (context["own"] > 5)] = 0
    if mask == "no_persistence":
        p[unlocked & state.committed & (context["own"] < 5)] = 1
    p[~unlocked] = (context["votes"] != state.lock)[~unlocked]
    return p


def predict(rows, record):
    output = []
    for row in rows:
        if row["phase"] not in ("initial", "settling"):
            output.append(first.predict([row], record)[0])
            continue
        p = row["deterministic_prediction"]
        output.append({**{k: v for k, v in row.items() if k != "features"},
            "p_switch": float(p), "log_loss": 0. if p == row["switch"] else float("inf"),
            "brier": float((p-row["switch"])**2)})
    return output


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
    state = State(rollouts, condition,
                  clock_origin=record.get("clock_origin", first.LEGACY_CLOCK_ORIGIN))
    history = [v.copy()]
    exposure = Counter()
    # Retain every historical draw, including at deterministic first decisions,
    # so later focal and scripted-agent random streams remain coupled.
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
