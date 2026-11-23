"""One-clock refits of the paper's deterministic-initial policy.

The inactive coefficient is constrained to zero during estimation. Records keep
the canonical feature order, with that exact zero embedded, so replay, state
updates, interventions, and simulation random streams use the existing engine.
"""
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from model.fitting import gemma4_deterministic_initial_policy_v1_unpenalized as canonical
from model.fitting.gemma4_first_decision_policy_v1_unpenalized import mle_status

CLOCKS = ("full", "log_only", "linear_only")
DROP = {"log_only": "elapsed_minus_one_over_four", "linear_only": "log_elapsed"}


def fit(rows, clock, condition="full"):
    if clock not in CLOCKS:
        raise ValueError(clock)
    record = canonical.fit(rows, condition)
    record["clock_variant"] = clock
    if clock == "full" or "explore" not in record["models"]:
        return record
    model = record["models"]["explore"]
    names = model["names"]
    active = [i for i, name in enumerate(names) if name != DROP[clock]]
    selected = [r for r in rows if r["phase"] == "explore"]
    count = Counter(r["game"] for r in rows)
    weights = np.array([len(rows)/len(count)/count[r["game"]] for r in selected])
    x = np.asarray([r["features"] for r in selected])[:, active]
    y = np.asarray([r["switch"] for r in selected])

    def objective(beta):
        z = x @ beta
        value = np.sum(weights*(np.logaddexp(0, z)-y*z))
        gradient = x.T @ (weights*(expit(z)-y))
        return float(value), gradient

    solution = minimize(objective, np.zeros(len(active)), jac=True, method="L-BFGS-B",
                        options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-8})
    beta = solution.x
    for _ in range(8):
        value, gradient = objective(beta)
        if np.max(np.abs(gradient)) < 1e-8:
            break
        p = expit(x @ beta)
        hessian = x.T @ ((weights*p*(1-p))[:, None]*x)
        step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        rate = 1.
        while rate > 1e-8:
            if objective(beta-rate*step)[0] <= value + 1e-12:
                beta -= rate*step
                break
            rate *= .5
    gradient = float(np.max(np.abs(objective(beta)[1])))
    if gradient > 1e-6:
        raise RuntimeError(f"Constrained fit did not converge: {clock}/{condition}: {gradient}")
    expanded = np.zeros(len(names))
    expanded[active] = beta
    model.update(beta=expanded.tolist(), active_names=[names[i] for i in active],
                 fixed_zero=[DROP[clock]], max_gradient=gradient,
                 negative_log_likelihood=objective(beta)[0], mle_status=mle_status(x,y))
    record.update(family="gemma4_single_clock_policy_v1", free_coefficients=record["free_coefficients"]-1)
    return record
