"""Phase 6: significance tests, multiplicity, power, variance decomposition, IRT, leaderboard comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from argus.cli.main import app
from argus.meta.agreement import spearman
from argus.stats.irt import _sigmoid, fisher_info, fit_2pl, held_out_validation, matrix, select_subset
from argus.stats.power import min_detectable_effect, simulate_power
from argus.stats.significance import benjamini_hochberg, binom_cdf, holm, mcnemar_exact, sign_flip_test
from argus.stats.variance import judge_noise, one_way_components

runner = CliRunner()


def test_mcnemar_and_sign_flip() -> None:
    a = [True] * 10 + [False] * 10
    b = [False] * 8 + [True] * 2 + [False] * 10
    r = mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (8, 0) and r["p_value"] == pytest.approx(2 * 0.5**8)
    assert mcnemar_exact([True], [True])["p_value"] == 1.0
    assert binom_cdf(10, 10) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        mcnemar_exact([True], [])
    assert sign_flip_test([1.0] * 6) == pytest.approx(
        2 / 64
    )  # exact: only all-plus and all-minus are as extreme
    assert sign_flip_test([0.0, 0.0]) == 1.0
    big = sign_flip_test([0.5] * 30, n_perm=2000)
    assert big < 0.01
    with pytest.raises(ValueError):
        sign_flip_test([])


def test_multiplicity_corrections() -> None:
    p = [0.01, 0.04, 0.03, 0.005]
    assert holm(p) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert benjamini_hochberg(p) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert holm([]) == [] and holm([0.9, 0.9]) == [1.0, 1.0]


def test_power_simulation() -> None:
    null = simulate_power(0.5, 0.0, 60, 1, reps=1500, seed=1)
    assert 0.02 <= null["power"] <= 0.09  # level close to alpha
    strong = simulate_power(0.4, 0.3, 80, 3, reps=400)
    assert strong["power"] > 0.95
    assert (
        simulate_power(0.5, 0.1, 200, 3, reps=400)["power"]
        > simulate_power(0.5, 0.1, 40, 1, reps=400)["power"]
    )
    mde = min_detectable_effect(0.5, 120, 1, reps=300, step=0.05)
    assert mde is not None and 0.05 <= mde <= 0.3
    assert min_detectable_effect(0.97, 5, 1, reps=50, step=0.01) is None
    with pytest.raises(ValueError):
        simulate_power(0.9, 0.2, 10)


def test_variance_components() -> None:
    groups = {"t1": [1.0, 1.0, 1.0], "t2": [0.0, 0.0, 0.0], "t3": [1.0, 0.0, 1.0]}
    v = one_way_components(groups)
    # hand-computed: MSW = (2/3)/6 = 1/9, MSB = (126/81)/2 = 7/9, n0 = 3 -> task_var = (7/9 - 1/9)/3 = 2/9
    assert v["seed_var"] == pytest.approx(1 / 9, abs=1e-5) and v["task_var"] == pytest.approx(2 / 9, abs=1e-5)
    assert v["task_share"] == pytest.approx(2 / 3, abs=1e-3)
    pure_seed = one_way_components({"a": [1.0, 0.0], "b": [0.0, 1.0]})
    assert pure_seed["task_var"] == 0.0 and pure_seed["task_share"] == 0.0
    assert one_way_components({"a": [1.0]})["task_var"] is None
    assert judge_noise([[True, False], [True, True]]) == pytest.approx((0.5 + 0.0) / 2)
    assert judge_noise([[True]]) is None


def test_irt_recovers_parameters_and_selects_informative_items() -> None:
    rng = np.random.default_rng(0)
    n_ag, n_it = 25, 60
    theta = rng.normal(0, 1, n_ag)
    a = np.exp(rng.normal(0, 0.4, n_it))
    b = rng.normal(0, 1, n_it)
    P = _sigmoid(a[None, :] * (theta[:, None] - b[None, :]))
    res = {
        f"ag{i:02d}": {f"t{j:03d}": [float(rng.random() < P[i, j]) for _ in range(2)] for j in range(n_it)}
        for i in range(n_ag)
    }
    ag, ts, y, mask = matrix(res)
    fit = fit_2pl(y, mask, agents=ag, tasks=ts, steps=2000)
    assert (spearman(list(fit.theta), list(theta)) or 0) > 0.85
    assert (spearman(list(fit.b), list(b)) or 0) > 0.85
    sub = select_subset(fit, 15, task_env={t: ("retail" if i % 2 else "workspace") for i, t in enumerate(ts)})
    assert len(sub) == 15
    info = fisher_info(fit.a, fit.b, np.linspace(-2, 2, 21))
    chosen = [info[ts.index(t)] for t in sub]
    assert np.mean(chosen) > np.mean(info)  # the subset is more informative than average
    val = held_out_validation({k: v for k, v in list(res.items())[:8]}, 20, steps=600)
    assert val["kendall_tau"] is not None and val["kendall_tau"] > 0.5
    assert held_out_validation({"a": {}, "b": {}}, 5)["kendall_tau"] is None
    assert set(fit.item_params()) == set(ts) and np.isfinite(fit.loglik)


def test_power_cli() -> None:
    r = runner.invoke(app, ["power", "--reps", "200", "--n-tasks", "40"])
    assert r.exit_code == 0 and "mde_80" in json.loads(r.output)


async def test_leaderboard_comparisons_and_irt_cli(tmp_path: Path) -> None:
    from argus.core.config import RunConfig
    from argus.evaluators.programmatic import programmatic_evaluators
    from argus.evaluators.replay import replay
    from argus.reporting.leaderboard import build_leaderboard, to_markdown
    from argus.runner.run import run_config

    cfg = RunConfig.model_validate(
        {
            "name": "s6",
            "seeds": [0, 1],
            "preregistration": {
                "primary_metric": "success",
                "comparison": "c",
                "test": "paired_cluster_bootstrap",
                "alpha": 0.05,
            },
            "agents": [
                {"architecture": a, "backbone": {"provider": "fake", "model": m, "role": "agent_backbone"}}
                for a, m in (("react", "scripted"), ("oracle", "oracle"), ("plan_execute", "scripted"))
            ],
            "user_sim": {"provider": "fake", "model": "scripted", "role": "user_sim"},
            "task_ids": [
                "retail-order_status-001",
                "retail-cancel-001",
                "workspace-fact_lookup-001",
                "retail-refund_late-001",
            ],
        }
    )
    rep = await run_config(cfg, runs_dir=tmp_path / "runs", state_dir=tmp_path / "state")
    await replay(rep.run_dir, [programmatic_evaluators()["outcome"]])
    board = build_leaderboard(rep.run_dir, n_boot=200)
    assert len(board["comparisons"]) == 2 and all("p_holm" in c for c in board["comparisons"])
    assert board["preregistration"]["test"] == "paired_cluster_bootstrap"
    assert all(v["n_obs"] == 8 for v in board["variance"].values())
    md = to_markdown(board)
    assert "Holm-adjusted" in md and "Variance decomposition" in md
    out = tmp_path / "lite.json"
    r = runner.invoke(app, ["irt", str(rep.run_dir), "--k", "3", "--save", str(out)])
    assert r.exit_code == 0, r.output
    assert len(json.loads(out.read_text())["task_ids"]) == 3
    r1 = runner.invoke(app, ["irt", str(tmp_path / "runs" / "nope")])
    assert r1.exit_code == 1
