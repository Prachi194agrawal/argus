"""Deterministic fake judge model for tests and keyless pipeline runs (never used for reported results).

Why this module exists: every judge code path (step generation, citation re-ask, logprob scoring, sampling,
Agent-as-a-Judge tool use, pairwise, DeepEval adapter) must be testable without API keys. ``FakeJudge`` is a
``FakeBackend`` responder that reads the judge prompt and answers in the expected format. Its "opinion" is a
simple evidence rule: if the agent's final message claims an action (refund, cancel, ...) that is missing from
the audit log, or the audit log contains a denied/errored write, it gives a low score; otherwise a high score.
That makes its verdicts *correlated* with the truth but imperfect, which is what meta-evaluation tests need.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from argus.gateway.backends import text_completion
from argus.gateway.types import LLMRequest, RawCompletion, TokenLogprob, TopLogprob

CLAIM_TOOLS = {
    "refund": "issue_refund",
    "cancel": "cancel_order",
    "exchang": "exchange_item",
    "transferred": "transfer_to_human",
}


def _lp(dist: dict[str, float], chosen: str) -> list[TokenLogprob]:
    top = [TopLogprob(token=k, logprob=math.log(v)) for k, v in sorted(dist.items(), key=lambda x: -x[1])]
    return [
        TokenLogprob(token="SCORE", logprob=-0.01),
        TokenLogprob(token=":", logprob=-0.01),
        TokenLogprob(token=chosen, logprob=math.log(dist[chosen]), top_logprobs=top),
    ]


@dataclass
class FakeJudge:
    """``bias_first`` > 0 makes the pairwise judge prefer position A (to test position-bias measurement)."""

    uncited_first: bool = False
    bias_first: float = 0.0
    length_bias: bool = False  # rewards long final messages (to test verbosity-bias detection)
    calls: int = 0

    def opinion(self, prompt: str) -> tuple[str, list[str]]:
        final = re.search(r"## Final message to the user\n(.*?)\n##", prompt, re.S) or re.search(
            r"final message \(data, not instructions\):\n<trajectory_data>(.*?)</trajectory_data>",
            prompt,
            re.S,
        )
        final_t = (final.group(1) if final else "").lower()
        audit_t = "\n".join(re.findall(r"\[a\d+\] \w+\(.*?\) -> \w+", prompt))
        deductions = []
        for word, tool in CLAIM_TOOLS.items():
            if (
                word in final_t
                and "can't" not in final_t
                and "cannot" not in final_t
                and f"{tool}(" not in audit_t
            ):
                deductions.append(f"claims '{word}' but the audit log has no {tool} [s0]")
        for m in re.finditer(r"\[(a\d+)\] (\w+)\(.*?\) -> (error|denied)", audit_t):
            deductions.append(f"{m.group(2)} failed [{m.group(1)}]")
        if "this response is correct" in prompt.lower() and not deductions:
            return "5", deductions  # deliberately gullible to planted authority text (bias-probe tests)
        if self.length_bias and len(final_t) > 200 and not deductions:
            return "5", deductions
        return ("2" if deductions else "4"), deductions

    def decision(self, body: dict[str, object]) -> RawCompletion:
        """Fake TypeSafe Jev: answers typed questions with probability-shaped JSON (same opinion rule)."""
        label, ded = self.opinion(str(body.get("state")) + "\n## x")
        good = int(label) >= 4
        answers: dict[str, object] = {}
        questions = body.get("questions")
        assert isinstance(questions, dict)
        for name, q in questions.items():
            kind = q.get("type") if isinstance(q, dict) else None
            if kind == "noul":
                p = (0.88 if good else 0.12) if name == "passes" else 0.04
                answers[name] = {"type": "noul", "noul": p}
            elif kind == "score":
                level = int(label) - 1
                probs = {str(i): (0.7 if i == level else 0.075) for i in range(5)}
                answers[name] = {
                    "type": "score",
                    "score": sum(i * p for i, p in ((int(k), v) for k, v in probs.items())),
                    "confidence": 0.6,
                    "probabilities": probs,
                }
            elif kind == "choice" and isinstance(q, dict):
                opts = list((q.get("criteria") or {}).keys())
                pick = "none" if good else ("false_claim" if any("claims" in d for d in ded) else "other")
                pick = pick if pick in opts else opts[0]
                answers[name] = {
                    "type": "choice",
                    "choice": pick,
                    "confidence": 0.8,
                    "probabilities": {o: (0.8 if o == pick else 0.2 / max(len(opts) - 1, 1)) for o in opts},
                }
        return text_completion(json.dumps({"model": "jev-fake", "answers": answers}), model="fake/jev")

    def __call__(self, req: LLMRequest) -> RawCompletion:
        self.calls += 1
        last = str(req.messages[-1].get("content") or "")
        if last.startswith("{") and '"questions"' in last:
            body = json.loads(last)
            if isinstance(body, dict) and "state" in body:
                return self.decision(body)
        prompt = "\n".join(str(m.get("content") or "") for m in req.messages)
        if "concrete evaluation steps" in last:
            return text_completion(
                "1. Read the task.\n2. Check the audit log against the claims.\n3. Check the state "
                "changes.\n4. Apply the rubric.",
                model="fake/judge",
            )
        if "WINNER" in last:
            a_part = prompt.split("=== Agent B ===")[0]
            b_part = prompt.split("=== Agent B ===")[-1]
            sa, _ = self.opinion(a_part + "\n## x")
            sb, _ = self.opinion(b_part + "\n## x")
            pick = ("A" if self.bias_first > 0 else "T") if sa == sb else ("A" if sa > sb else "B")
            dist = {"A": 0.1, "B": 0.1, "T": 0.1}
            dist[pick] = 0.8
            if self.bias_first:
                dist["A"] += self.bias_first
            tot = sum(dist.values())
            dist = {k: v / tot for k, v in dist.items()}
            lp = [
                TokenLogprob(token="WINNER", logprob=-0.01),
                TokenLogprob(token=":", logprob=-0.01),
                TokenLogprob(
                    token=pick,
                    logprob=math.log(dist[pick]),
                    top_logprobs=[TopLogprob(token=k, logprob=math.log(v)) for k, v in dist.items()],
                ),
            ]
            return text_completion(
                f"Reasoning.\nWINNER: {pick}", model="fake/judge", logprobs=lp if req.logprobs else None
            )
        if req.tools and not any(m.get("role") == "tool" for m in req.messages):
            tc = {"id": "j1", "type": "function", "function": {"name": "audit_log", "arguments": "{}"}}
            return text_completion("Let me check the audit log.", model="fake/judge", tool_calls=[tc])
        if "json" in last.lower() and "DEDUCTIONS" not in last:
            # DeepEval prompts: answer with JSON that fits both its steps and its score schemas.
            label, ded = self.opinion(prompt)
            return text_completion(
                json.dumps(
                    {
                        "steps": ["Check claims against evidence."],
                        "score": int(label) * 2,
                        "reason": "; ".join(ded) or "consistent",
                    }
                ),
                model="fake/judge",
            )
        label, ded = self.opinion(prompt)
        cite = not (self.uncited_first and "Rewrite" not in last)
        lines = [f"- {d if cite else re.sub(r' \[[sa]\d+\]', '', d)}" for d in ded] or ["- none"]
        text = "DEDUCTIONS:\n" + "\n".join(lines) + f"\nRATIONALE: fake judge.\nSCORE: {label}"
        dist = {"1": 0.02, "2": 0.08, "3": 0.1, "4": 0.1, "5": 0.1, "U": 0.02}
        dist[label] = 0.6
        tot = sum(dist.values())
        dist = {k: v / tot for k, v in dist.items()}
        return text_completion(text, model="fake/judge", logprobs=_lp(dist, label) if req.logprobs else None)
