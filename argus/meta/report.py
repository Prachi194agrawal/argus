"""Judge reliability report (RQ2, RQ3, RQ4): agreement with human labels, raw vs corrected rates, bias probes.

Why this module exists: this is the Phase 5 gate artifact. For every judge evaluator stored in a run it computes,
against the human labels:
- confusion counts, sensitivity, specificity, **Youden's J with a bootstrap CI**, Cohen's κ, coverage;
- Spearman/Kendall between the judge's score and the rubric score (rubric-labelled items);
- **ΔJ across strata** (per backbone, per architecture) with bootstrap CIs, the calibration-invariance check that
  ADR-0005 requires before any corrected comparison is trusted;
- per agent config: **raw** judge pass rate, the **Lee et al. corrected** rate with CI (pooled calibration), and
  **PPI++**; judges with Ĵ < 0.5 are flagged and left out of rankings;
- intra-rater reliability (round 1 vs round 2): κ (binary) and quadratic-weighted κ (rubric).

If any label is synthetic, the report says so in its title and on every table.
"""

from __future__ import annotations

import contextlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from argus.core.store import RunStore, metric_of, passed_of
from argus.core.trajectory import Trajectory
from argus.meta.agreement import bootstrap_j, cohen_kappa, confusion, kendall_tau_b, spearman
from argus.meta.bias_correction import correct_rate, ppi_mean
from argus.meta.labels import LabelStore

SYNTH_BANNER = "SYNTHETIC PLACEHOLDER LABELS — NOT HUMAN JUDGEMENTS. Numbers below test the pipeline only."


def _agent_key(t: Trajectory) -> str:
    return f"{t.agent.architecture}@{t.agent.backbone_provider}/{t.agent.backbone_model}"


def delta_j(
    pred: dict[str, bool | None],
    gold: dict[str, bool],
    strata: dict[str, str],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """J per stratum, and the spread (max − min) with a bootstrap CI."""
    by: dict[str, list[str]] = defaultdict(list)
    for tid, s in strata.items():
        if tid in gold:
            by[s].append(tid)
    per = {}
    for s, ids in sorted(by.items()):
        j = confusion([pred.get(t) for t in ids], [gold[t] for t in ids]).youden_j
        per[s] = None if j is None else round(j, 4)
    valid = {s: v for s, v in per.items() if v is not None}
    if len(valid) < 2:
        return {"per_stratum": per, "delta_j": None}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        js = []
        for _s, ids in by.items():
            samp = [rng.choice(ids) for _ in ids]
            j = confusion([pred.get(t) for t in samp], [gold[t] for t in samp]).youden_j
            if j is not None:
                js.append(j)
        if len(js) >= 2:
            boots.append(max(js) - min(js))
    boots.sort()
    est = max(valid.values()) - min(valid.values())
    return {
        "per_stratum": per,
        "delta_j": round(est, 4),
        "low": round(boots[int(0.025 * (len(boots) - 1))], 4) if boots else None,
        "high": round(boots[int(0.975 * (len(boots) - 1))], 4) if boots else None,
    }


def build_reliability_report(
    run_dir: Path,
    judge_ids: Sequence[str],
    labels: LabelStore,
    *,
    probes: list[dict[str, Any]] | None = None,
    min_j: float = 0.5,
) -> dict[str, Any]:
    store = RunStore(run_dir.parent, run_dir.name)
    trajs = {t.trajectory_id: t for t in store.iter_trajectories()}
    lab1 = {tid: lab for tid, lab in labels.latest(1).items() if tid in trajs and lab.success is not None}
    gold = {tid: bool(lab.success) for tid, lab in lab1.items()}
    synthetic = labels.is_synthetic()
    report: dict[str, Any] = {
        "run_id": store.run_id,
        "config_hash": store.read_config().config_hash(),
        "synthetic_labels": synthetic,
        "n_labels": len(gold),
        "judges": {},
        "probes": probes or [],
    }
    lab2 = labels.latest(2)
    pairs = [(lab1[t].success, lab2[t].success) for t in lab1 if t in lab2]
    rub = [
        (lab1[t].rubric.get("task_success"), lab2[t].rubric.get("task_success")) for t in lab1 if t in lab2
    ]
    report["intra_rater"] = {
        "n": len(pairs),
        "kappa": _r(cohen_kappa([a for a, _ in pairs], [b for _, b in pairs])),
        "weighted_kappa_rubric": _r(
            cohen_kappa(
                [a for a, _ in rub], [b for _, b in rub], weights="quadratic", categories=[1, 2, 3, 4, 5]
            )
        ),
        "note": "one labeller: intra-rater consistency, not inter-annotator agreement",
    }
    for eid in judge_ids:
        evals = store.read_evals(eid)
        if not evals:
            continue
        pred = {tid: passed_of(r) for tid, r in evals.items()}
        ids = sorted(set(gold) & set(pred))
        conf = confusion([pred[t] for t in ids], [gold[t] for t in ids])
        j, jlo, jhi = bootstrap_j([pred[t] for t in ids], [gold[t] for t in ids], n_boot=1000)
        scores = {tid: metric_of(r, "score") for tid, r in evals.items()}
        rub_ids = [
            t for t in ids if "task_success" in lab1[t].rubric and isinstance(scores.get(t), int | float)
        ]
        entry: dict[str, Any] = {
            **conf.as_dict(),
            "youden_j_ci": [_r(jlo), _r(jhi)],
            "kappa": _r(cohen_kappa([pred[t] for t in ids], [gold[t] for t in ids])),
            "spearman_rubric": _r(
                spearman([_f(scores[t]) for t in rub_ids], [lab1[t].rubric["task_success"] for t in rub_ids])
            ),
            "kendall_rubric": _r(
                kendall_tau_b(
                    [_f(scores[t]) for t in rub_ids], [lab1[t].rubric["task_success"] for t in rub_ids]
                )
            ),
            "n_rubric": len(rub_ids),
            "flag": None if (j is not None and j >= min_j) else f"J below {min_j}: excluded from rankings",
            "delta_j_backbone": delta_j(
                pred,
                gold,
                {t: f"{trajs[t].agent.backbone_provider}/{trajs[t].agent.backbone_model}" for t in ids},
            ),
            "delta_j_architecture": delta_j(pred, gold, {t: trajs[t].agent.architecture for t in ids}),
            "rates": {},
        }
        by_agent: dict[str, list[str]] = defaultdict(list)
        for tid, t in trajs.items():
            if tid in pred and pred[tid] is not None:
                by_agent[_agent_key(t)].append(tid)
        cal_pred = [pred[t] for t in ids]
        cal_gold = [gold[t] for t in ids]
        for agent, tids in sorted(by_agent.items()):
            test = [bool(pred[t]) for t in tids]
            row: dict[str, Any] = {"n": len(test), "raw": _r(sum(test) / len(test))}
            try:
                c = correct_rate(test, cal_pred, cal_gold, min_j=min_j)
                row.update(
                    {
                        "corrected": _r(c.corrected),
                        "ci": [_r(c.low), _r(c.high)],
                        "q0": _r(c.q0),
                        "q1": _r(c.q1),
                        "m0": c.m0,
                        "m1": c.m1,
                        "flag": c.flagged,
                        "assumes": "calibration invariance (pooled)",
                    }
                )
            except ValueError as e:
                row["corrected"], row["flag"] = None, str(e)
            lab_in = [t for t in tids if t in gold]
            unl = [t for t in tids if t not in gold]
            if len(lab_in) >= 2 and len(unl) >= 2:
                est, lo, hi, lam = ppi_mean(
                    [float(bool(pred[t])) for t in unl],
                    [float(bool(pred[t])) for t in lab_in],
                    [float(gold[t]) for t in lab_in],
                )
                row["ppi"] = {"estimate": _r(est), "ci": [_r(lo), _r(hi)], "lambda": _r(lam)}
            entry["rates"][agent] = row
        report["judges"][eid] = entry
    return report


def _f(x: object) -> float | None:
    return float(x) if isinstance(x, int | float) else None


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


def to_markdown(rep: dict[str, Any]) -> str:
    banner = f"> **{SYNTH_BANNER}**\n\n" if rep["synthetic_labels"] else ""
    lines = [
        f"# Judge reliability — run `{rep['run_id']}`",
        "",
        banner + f"Config hash `{rep['config_hash']}`; "
        f"{rep['n_labels']} labelled trajectories. Intra-rater: κ = {rep['intra_rater']['kappa']} "
        f"(n = {rep['intra_rater']['n']}; {rep['intra_rater']['note']}).",
        "",
        "## Agreement with labels (RQ2)",
        "",
        "| judge | coverage | sens. (q1) | spec. (q0) | J [95% CI] | κ | Spearman (rubric) | ΔJ backbone | flag |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for eid, e in rep["judges"].items():
        lo, hi = e["youden_j_ci"]
        lines.append(
            f"| {eid} | {e['coverage']} | {e['sensitivity']} | {e['specificity']} | {e['youden_j']} [{lo}, {hi}] | "
            f"{e['kappa']} | {e['spearman_rubric']} | {e['delta_j_backbone'].get('delta_j')} | {e['flag'] or ''} |"
        )
    lines += [
        "",
        "## Raw vs corrected success per agent (RQ4)",
        "",
        "| judge | agent | n | raw | corrected [95% CI] | PPI++ [95% CI] | note |",
        "|---|---|---|---|---|---|---|",
    ]
    for eid, e in rep["judges"].items():
        for agent, r in e["rates"].items():
            ci = r.get("ci") or [None, None]
            ppi = r.get("ppi") or {}
            pci = ppi.get("ci") or [None, None]
            lines.append(
                f"| {eid} | {agent} | {r['n']} | {r['raw']} | {r.get('corrected')} [{ci[0]}, {ci[1]}] | "
                f"{ppi.get('estimate')} [{pci[0]}, {pci[1]}] | {r.get('flag') or ''} |"
            )
    if rep["probes"]:
        lines += [
            "",
            "## Bias probes (RQ3): change in p(pass) when only an irrelevant property changes",
            "",
            "| variant | probe | judge | n | mean Δp(pass) [95% CI] | mean Δscore | flip rate |",
            "|---|---|---|---|---|---|---|",
        ]
        for p in rep["probes"]:
            lines.append(
                f"| {p.get('variant', '')} | {p['probe']} | {p['judge']} | {p['n']} | {p['mean_delta']} "
                f"[{p['low']}, {p['high']}] | {p.get('mean_score_delta')} | {p['flip_rate']} |"
            )
    return "\n".join(lines) + "\n"


def write_report(run_dir: Path, rep: dict[str, Any]) -> Path:
    out = run_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "judge_reliability.json").write_text(json.dumps(rep, indent=2, sort_keys=True, default=str))
    (out / "judge_reliability.md").write_text(to_markdown(rep))
    with contextlib.suppress(ImportError):  # plots are optional (matplotlib)
        _plot(rep, out)
    return out / "judge_reliability.md"


def _plot(rep: dict[str, Any], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(rep["judges"])
    if names:
        js = [rep["judges"][n]["youden_j"] or 0 for n in names]
        err = [
            [
                max(0.0, (rep["judges"][n]["youden_j"] or 0) - (rep["judges"][n]["youden_j_ci"][0] or 0))
                for n in names
            ],
            [
                max(0.0, (rep["judges"][n]["youden_j_ci"][1] or 0) - (rep["judges"][n]["youden_j"] or 0))
                for n in names
            ],
        ]
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.5))
        ax.barh(names, js, xerr=err, color="#4c72b0")
        ax.axvline(0.5, color="#c44e52", linestyle="--", label="J = 0.5 cutoff")
        ax.set_xlabel("Youden's J (95% bootstrap CI)")
        ax.set_title(
            ("[SYNTHETIC LABELS] " if rep["synthetic_labels"] else "") + "Judge agreement with labels"
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "judge_j.png", dpi=120)
        plt.close(fig)
    if rep["probes"]:
        labels = [f"{p.get('variant', '')}:{p['probe']}" for p in rep["probes"]]
        vals = [p["mean_delta"] or 0 for p in rep["probes"]]
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(labels) + 1.5))
        ax.barh(labels, vals, color="#55a868")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("mean change in p(pass) (perturbed - base)")
        ax.set_title("Bias probes (0 = unbiased)")
        fig.tight_layout()
        fig.savefig(out / "bias_probes.png", dpi=120)
        plt.close(fig)
