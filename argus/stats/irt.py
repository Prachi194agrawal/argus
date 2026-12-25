"""Two-parameter logistic IRT over agents x tasks, and the "Argus-Lite" informative subset (tinyBenchmarks-style).

Why this module exists: running 120 tasks on every model is expensive on free tiers. Item response theory says
some tasks tell agents apart much better than others. The 2PL model is

    P(agent i solves task j) = σ(a_j · (θ_i − b_j))

with ability θ_i, difficulty b_j and discrimination a_j. It is fitted by **joint MAP** with weak priors
(θ ~ N(0, 1), b ~ N(0, 1.5²), log a ~ N(0, 0.5²)) and Adam on the full-batch log-likelihood, in NumPy,
deterministically. The response for an (agent, task) cell is the mean success over its trials (a fraction is a
valid Bernoulli likelihood weight).

**Argus-Lite**: greedily pick the tasks with the most Fisher information ``a² P (1 − P)`` summed over an ability
grid, keeping the environment mix proportional. **Validation**: leave one agent out, fit items on the others, pick
the subset, then estimate the held-out agent's ability from the subset only. The Kendall τ between subset-based and
full-suite rankings of held-out agents is reported. With few agents this check is weak, and the report says so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from argus.meta.agreement import kendall_tau_b


@dataclass
class IRTFit:
    agents: list[str]
    tasks: list[str]
    theta: np.ndarray
    a: np.ndarray
    b: np.ndarray
    loglik: float

    def item_params(self) -> dict[str, dict[str, float]]:
        return {
            t: {"a": round(float(self.a[j]), 4), "b": round(float(self.b[j]), 4)}
            for j, t in enumerate(self.tasks)
        }


def _sigmoid(x: Any) -> Any:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def matrix(results: Mapping[str, Mapping[str, Sequence[float]]]) -> tuple[list[str], list[str], Any, Any]:
    """results[agent][task] = trial outcomes -> (agents, tasks, Y in [0,1], mask)."""
    agents = sorted(results)
    tasks = sorted({t for r in results.values() for t in r})
    y = np.zeros((len(agents), len(tasks)))
    mask = np.zeros_like(y)
    for i, ag in enumerate(agents):
        for j, t in enumerate(tasks):
            v = results[ag].get(t)
            if v:
                y[i, j] = float(np.mean(v))
                mask[i, j] = 1.0
    return agents, tasks, y, mask


def fit_2pl(
    y: Any,
    mask: Any,
    *,
    agents: list[str],
    tasks: list[str],
    steps: int = 3000,
    lr: float = 0.05,
    fixed_items: tuple[Any, Any] | None = None,
) -> IRTFit:
    """Joint MAP fit. With ``fixed_items=(a, b)`` only abilities are estimated (used to score new agents)."""
    n, m = y.shape
    theta = np.zeros(n)
    log_a = np.zeros(m) if fixed_items is None else np.log(fixed_items[0])
    b = np.zeros(m) if fixed_items is None else fixed_items[1].copy()
    params = [theta, log_a, b]
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(1, steps + 1):
        a = np.exp(log_a)
        p = _sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
        r = (y - p) * mask
        g_theta = (r * a[None, :]).sum(1) - theta
        g_loga = (r * (theta[:, None] - b[None, :])).sum(0) * a - log_a / 0.25
        g_b = -(r * a[None, :]).sum(0) - b / 2.25
        grads = [g_theta, g_loga, g_b] if fixed_items is None else [g_theta, np.zeros(m), np.zeros(m)]
        for k, (prm, g) in enumerate(zip(params, grads, strict=True)):
            mom[k] = b1 * mom[k] + (1 - b1) * g
            vel[k] = b2 * vel[k] + (1 - b2) * g * g
            prm += lr * (mom[k] / (1 - b1**step)) / (np.sqrt(vel[k] / (1 - b2**step)) + eps)  # ascent
    a = np.exp(log_a)
    p = np.clip(_sigmoid(a[None, :] * (theta[:, None] - b[None, :])), 1e-9, 1 - 1e-9)
    ll = float((mask * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum())
    return IRTFit(agents, tasks, theta, a, b, ll)


def fisher_info(a: Any, b: Any, grid: Any) -> Any:
    p = _sigmoid(a[None, :] * (grid[:, None] - b[None, :]))
    return (a[None, :] ** 2 * p * (1 - p)).sum(0)


def select_subset(
    fit: IRTFit, k: int, *, task_env: Mapping[str, str] | None = None, grid: Sequence[float] | None = None
) -> list[str]:
    """Top-k tasks by Fisher information over an ability grid, keeping the environment mix proportional."""
    g = np.array(grid if grid is not None else np.linspace(-2, 2, 21))
    info = fisher_info(fit.a, fit.b, g)
    order = sorted(range(len(fit.tasks)), key=lambda j: (-info[j], fit.tasks[j]))
    if not task_env:
        return sorted(fit.tasks[j] for j in order[:k])
    envs: dict[str, int] = {}
    for t in fit.tasks:
        envs[task_env.get(t, "?")] = envs.get(task_env.get(t, "?"), 0) + 1
    quota = {e: max(1, round(k * c / len(fit.tasks))) for e, c in envs.items()}
    picked: list[str] = []
    for j in order:
        e = task_env.get(fit.tasks[j], "?")
        if quota.get(e, 0) > 0 and len(picked) < k:
            picked.append(fit.tasks[j])
            quota[e] -= 1
    for j in order:  # fill any rounding gap
        if len(picked) >= k:
            break
        if fit.tasks[j] not in picked:
            picked.append(fit.tasks[j])
    return sorted(picked)


def held_out_validation(
    results: Mapping[str, Mapping[str, Sequence[float]]],
    k: int,
    *,
    task_env: Mapping[str, str] | None = None,
    steps: int = 1500,
) -> dict[str, Any]:
    """Leave-one-agent-out: rank held-out agents by subset-based ability vs by full-suite mean success."""
    agents = sorted(results)
    if len(agents) < 3:
        return {"kendall_tau": None, "n_agents": len(agents), "note": "need >= 3 agents"}
    sub_theta: dict[str, float] = {}
    full_mean: dict[str, float] = {}
    for held in agents:
        train = {a: r for a, r in results.items() if a != held}
        ag, ts, y, mask = matrix(train)
        fit = fit_2pl(y, mask, agents=ag, tasks=ts, steps=steps)
        subset = select_subset(fit, k, task_env=task_env)
        idx = [ts.index(t) for t in subset]
        hy = np.array([[float(np.mean(results[held].get(t) or [0.0])) for t in subset]])
        hm = np.array([[1.0 if results[held].get(t) else 0.0 for t in subset]])
        one = fit_2pl(hy, hm, agents=[held], tasks=subset, steps=steps, fixed_items=(fit.a[idx], fit.b[idx]))
        sub_theta[held] = float(one.theta[0])
        vals = [float(np.mean(v)) for v in results[held].values() if v]
        full_mean[held] = sum(vals) / len(vals) if vals else 0.0
    tau = kendall_tau_b([sub_theta[a] for a in agents], [full_mean[a] for a in agents])
    return {
        "kendall_tau": None if tau is None else round(tau, 4),
        "n_agents": len(agents),
        "k": k,
        "subset_theta": {a: round(v, 4) for a, v in sub_theta.items()},
        "full_mean_success": {a: round(v, 4) for a, v in full_mean.items()},
    }
