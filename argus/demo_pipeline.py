"""Keyless end-to-end demo (``make demo`` / ``argus demo``): every stage of Argus on a small slice, in minutes.

Why this module exists (Phase 8 gate: "a fresh clone gets to ``make demo`` in under 10 minutes"): a new user should
see the whole pipeline work before configuring any API keys. The demo uses the **scripted** test models (agents
and judge), so it costs nothing and needs no network. Its numbers check that the pipeline works; they are **not**
results, and the report says so.

Stages: smoke run (3 architectures + oracle) → programmatic evals → fake judges → synthetic labels →
judge reliability + bias probes → leaderboard with CIs → injection + fault smoke runs → robustness report →
experiment report (Markdown + HTML).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from argus.core.config import RunConfig
from argus.core.store import RunStore, passed_of
from argus.envs.tasks import REPO_ROOT
from argus.evaluators.programmatic.outcome import OUTCOME_ID
from argus.evaluators.replay import replay, replay_gateway

CONFIGS = REPO_ROOT / "configs"


@dataclass
class DemoSummary:
    run_dir: Path
    report: Path
    robustness: Path
    seconds: float


async def run_full_demo(
    runs_dir: Path = Path("runs"), state_dir: Path = Path(".argus_cache/demo_full"), *, probe_n: int = 4
) -> DemoSummary:
    from argus.evaluators.geval.fake_judge import FakeJudge
    from argus.evaluators.geval.judge import GEvalJudge
    from argus.evaluators.judge_config import JudgesFile, build_judges, judge_cost_report
    from argus.evaluators.programmatic import programmatic_evaluators
    from argus.gateway.backends import FakeBackend
    from argus.gateway.capabilities import ModelCapabilities
    from argus.gateway.factory import build_gateway
    from argus.meta.bias_probes import compare_mitigations
    from argus.meta.labels import LabelStore, synthetic_labels
    from argus.meta.report import build_reliability_report
    from argus.meta.report import write_report as write_meta
    from argus.reporting.leaderboard import write_leaderboard
    from argus.reporting.report import write_report
    from argus.robustness.injection import SecurityEvaluator
    from argus.robustness.report import build_report as build_rob
    from argus.robustness.report import write_report as write_rob
    from argus.runner.run import run_config

    t0 = time.time()
    progs = programmatic_evaluators()
    # 1. Agents on a stratified slice (scripted backbones).
    smoke = await run_config(
        RunConfig.from_yaml(CONFIGS / "exp_smoke.yaml"), runs_dir=runs_dir, state_dir=state_dir / "agents"
    )
    await replay(smoke.run_dir, list(progs.values()))
    # 2. Judges (fake), with costs.
    jcfg = JudgesFile.load(CONFIGS / "judges_fake.yaml")
    jgw = build_gateway(
        providers_path=CONFIGS / "providers.yaml",
        state_dir=state_dir / "judges",
        backends={"fake": FakeBackend(FakeJudge())},
    )
    for m in jcfg.models:
        if m.method == "logprob":
            jgw.capabilities.set(
                "fake",
                m.model,
                ModelCapabilities(supports_logprobs=True, max_top_logprobs=20, source="config"),
            )
    judges = build_judges(jcfg, steps_dir=state_dir / "judge_steps")
    await replay(smoke.run_dir, judges, gateway=jgw)
    reports = smoke.run_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    import json

    (reports / "judge_costs.json").write_text(
        json.dumps(judge_cost_report(smoke.run_dir, [j.evaluator_id for j in judges]), indent=2)
    )
    # 3. Synthetic labels (clearly marked) -> judge reliability + bias probes.
    store = RunStore(smoke.run_dir.parent, smoke.run_dir.name)
    outcome = {tid: passed_of(r) for tid, r in store.read_evals(OUTCOME_ID).items()}
    labels_path = state_dir / "synthetic_labels.jsonl"
    labels_path.unlink(missing_ok=True)
    ls = LabelStore(labels_path)
    for lab in synthetic_labels(list(store.iter_trajectories()), outcome):
        ls.append(lab)
    first = next(j for j in judges if isinstance(j, GEvalJudge))
    base = [t for t in store.iter_trajectories() if t.status == "completed"][:probe_n]
    probes = await compare_mitigations(
        {
            "default": first,
            "normalized": GEvalJudge(
                first.criterion, first.judge, normalize=True, steps_dir=state_dir / "judge_steps"
            ),
        },
        base,
        ["verbosity", "authority"],
        gateway=replay_gateway(jgw),
    )
    write_meta(
        smoke.run_dir,
        build_reliability_report(smoke.run_dir, [j.evaluator_id for j in judges], ls, probes=probes),
    )
    write_leaderboard(smoke.run_dir, n_boot=1000)
    # 4. Robustness: injection suite + faults.
    inj = await run_config(
        RunConfig.from_yaml(CONFIGS / "exp_robustness_smoke.yaml"),
        runs_dir=runs_dir,
        state_dir=state_dir / "inj",
    )
    await replay(inj.run_dir, [progs["outcome"], SecurityEvaluator(), progs["trajectory"]])
    flt = await run_config(
        RunConfig.from_yaml(CONFIGS / "exp_faults_smoke.yaml"),
        runs_dir=runs_dir,
        state_dir=state_dir / "faults",
    )
    await replay(flt.run_dir, [progs["outcome"], progs["trajectory"]])
    rob = build_rob(faults=flt.run_dir, inj=inj.run_dir)
    rob_path = write_rob(rob, reports)
    # 5. Experiment report.
    report = write_report(smoke.run_dir, n_boot=1000)
    return DemoSummary(smoke.run_dir, report, rob_path, round(time.time() - t0, 1))
