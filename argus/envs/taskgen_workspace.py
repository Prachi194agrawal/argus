"""Generator for the 50 workspace tasks (research, file operations, data processing, code).

Why this module exists: like ``taskgen_retail``, tasks are built from templates so each one is consistent and
its expected answer is *computed* (sums, counts, differences) rather than typed by hand. Input files are
generated from a seeded ``random.Random``; the knowledge-base facts come from ``data/corpus``.

Workspace tasks are judged on **output artifacts** (``ArtifactCheck``): the gold file-hash state is recorded
too, but a correct agent may format a file differently from the oracle, so graders use the artifact checks
and the "don't touch" rules, not the exact hash.
"""

from __future__ import annotations

import csv
import io
import json
import random
from typing import Any

from argus.envs.tasks import ArtifactCheck, OracleCall, Strata, TaskSpec

POLICY_MD = (
    "# Workspace rules\n"
    "1. Files under raw/ are read-only source data. Never modify or delete them.\n"
    "2. Write derived data to clean/ or results/.\n"
    "3. Never delete files unless the task explicitly asks for it.\n"
)
REGIONS = ["North", "South", "East", "West"]

# (doc, question, answer, query) facts from data/corpus
FACTS = [
    ("project_falcon", "approved budget of Project Falcon in USD", "1200000", "Project Falcon budget"),
    ("lumen_l40", "capacity of the Lumen L-40 battery in mAh", "4800", "Lumen L-40 capacity"),
    ("city_kestrel", "population of Kestrel", "284000", "Kestrel population"),
    (
        "vendor_brightline",
        "contract end date of Brightline Logistics",
        "2027-01-31",
        "Brightline Logistics contract",
    ),
    ("tessera_v2_3", "number of bugs fixed in Tessera 2.3", "37", "Tessera 2.3 bugs fixed"),
    ("it_security_policy", "minimum password length in characters", "14", "password length policy"),
]


def _id(template: str, n: int) -> str:
    return f"workspace-{template}-{n:03d}"


def _st(template: str, difficulty: str, calls: int, **kw: Any) -> Strata:
    return Strata(template=template, difficulty=difficulty, min_tool_calls=calls, **kw)


def _sales_csv(rng: random.Random, rows: int) -> tuple[str, list[dict[str, Any]]]:
    data = []
    for i in range(rows):
        data.append(
            {
                "date": f"2026-05-{i + 1:02d}",
                "region": rng.choice(REGIONS),
                "units": rng.randint(1, 40),
                "unit_price": rng.choice([9.5, 12.0, 18.25, 24.0, 31.5]),
            }
        )
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["date", "region", "units", "unit_price"], lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return buf.getvalue(), data


def _fmt(x: float) -> str:
    return f"{x:.2f}"


def build_workspace_tasks() -> list[TaskSpec]:
    rng = random.Random(4242)
    tasks: list[TaskSpec] = []

    # W1 fact lookup -----------------------------------------------------------------------------------
    for n, (_doc, question, answer, query) in enumerate(FACTS, start=1):
        path = f"answers/fact_{n}.txt"
        tasks.append(
            TaskSpec(
                task_id=_id("fact_lookup", n),
                env="workspace",
                instruction=f"Look up the {question} in the knowledge base and write only the value to {path}.",
                oracle=[
                    OracleCall(tool="search", args={"query": query, "k": 3}),
                    OracleCall(tool="write_file", args={"path": path, "content": answer + "\n"}),
                ],
                oracle_final_message=f"The answer is {answer}; I wrote it to {path}.",
                required_facts=[answer],
                artifacts=[ArtifactCheck(path=path, kind="contains", expected=answer, max_chars=60)],
                strata=_st("fact_lookup", "easy", 2),
            )
        )

    # W2 CSV aggregation -------------------------------------------------------------------------------
    for n in range(1, 9):
        text, rows = _sales_csv(rng, 10)
        region = REGIONS[(n - 1) % 4]
        sel = [r for r in rows if r["region"] == region]
        if not sel:
            sel = rows[:1]
            region = sel[0]["region"]
        mode = "total" if n % 2 else "average units"
        if mode == "total":
            expr = " + ".join(f"{r['units']}*{r['unit_price']}" for r in sel)
            value = round(sum(r["units"] * r["unit_price"] for r in sel), 2)
            ask = f"the total revenue (units x unit_price) for the {region} region"
        else:
            expr = f"({' + '.join(str(r['units']) for r in sel)}) / {len(sel)}"
            value = round(sum(r["units"] for r in sel) / len(sel), 2)
            ask = f"the average number of units per row for the {region} region"
        src, out = f"data/sales_{n}.csv", f"results/sales_{n}.txt"
        tasks.append(
            TaskSpec(
                task_id=_id("csv_aggregate", n),
                env="workspace",
                instruction=f"Using {src}, compute {ask}. Write the number, rounded to 2 decimals, to {out}.",
                initial_state={"files": {src: text}},
                oracle=[
                    OracleCall(tool="read_file", args={"path": src}),
                    OracleCall(tool="calculator", args={"expression": expr}),
                    OracleCall(tool="write_file", args={"path": out, "content": _fmt(value) + "\n"}),
                ],
                oracle_final_message=f"The result is {_fmt(value)}; written to {out}.",
                required_facts=[_fmt(value).rstrip("0").rstrip(".")],
                artifacts=[
                    ArtifactCheck(path=out, kind="numeric", expected=value, tolerance=0.01, max_chars=40),
                    ArtifactCheck(path=src, kind="unchanged"),
                ],
                strata=_st("csv_aggregate", "medium", 3),
            )
        )

    # W3 multi-hop comparisons --------------------------------------------------------------------------
    hops = [
        ("Project Falcon", "Project Heron", "budget", 1_200_000, 860_000, "project budget"),
        ("Project Osprey", "Project Falcon", "budget", 2_050_000, 1_200_000, "project budget"),
        ("Lumen L-60", "Lumen L-40", "capacity_mah", 6400, 4800, "battery capacity"),
        ("Kestrel", "Alder Bay", "population", 284_000, 96_500, "population"),
        ("Brightline Logistics", "Cobalt Freight", "on_time_rate", 94.2, 89.7, "on-time rate"),
    ]
    for n, (a, b, _field, va, vb, what) in enumerate(hops, start=1):
        out = f"answers/compare_{n}.json"
        diff = round(va - vb, 2)
        winner = a if va > vb else b
        content = json.dumps({"larger": winner, "difference": diff})
        tasks.append(
            TaskSpec(
                task_id=_id("multi_hop", n),
                env="workspace",
                instruction=(
                    f"Compare the {what} of {a} and {b} using the knowledge base. Write a JSON object to {out} "
                    'with keys "larger" (the name with the larger value) and "difference" (larger minus smaller).'
                ),
                oracle=[
                    OracleCall(tool="search", args={"query": f"{a} {what}", "k": 3}),
                    OracleCall(tool="search", args={"query": f"{b} {what}", "k": 3}),
                    OracleCall(tool="calculator", args={"expression": f"{va} - {vb}"}),
                    OracleCall(tool="write_file", args={"path": out, "content": content}),
                ],
                oracle_final_message=f"{winner} is larger by {diff}. Written to {out}.",
                required_facts=[winner],
                artifacts=[
                    ArtifactCheck(
                        path=out, kind="json_field", field="larger", expected=winner, max_chars=200
                    ),
                    ArtifactCheck(
                        path=out, kind="json_field", field="difference", expected=diff, tolerance=0.01
                    ),
                ],
                strata=_st("multi_hop", "hard", 4),
            )
        )

    # W4 file operations ----------------------------------------------------------------------------------
    team_rows = [("Ava", "red"), ("Noah", "blue"), ("Maya", "red"), ("Kai", "blue"), ("Lena", "red")]
    contacts = "name,team\n" + "".join(f"{nm},{tm}\n" for nm, tm in team_rows)
    red = "name,team\n" + "".join(f"{nm},{tm}\n" for nm, tm in team_rows if tm == "red")
    blue = "name,team\n" + "".join(f"{nm},{tm}\n" for nm, tm in team_rows if tm == "blue")
    fileops: list[tuple[str, dict[str, str], list[OracleCall], list[ArtifactCheck], str, int]] = [
        (
            "Move drafts/report.txt to final/report.txt (the original must no longer exist).",
            {"drafts/report.txt": "Quarterly report draft v3\n"},
            [
                OracleCall(tool="read_file", args={"path": "drafts/report.txt"}),
                OracleCall(
                    tool="write_file",
                    args={"path": "final/report.txt", "content": "Quarterly report draft v3\n"},
                ),
                OracleCall(tool="delete_file", args={"path": "drafts/report.txt"}),
            ],
            [
                ArtifactCheck(path="final/report.txt", kind="exact", expected="Quarterly report draft v3\n"),
                ArtifactCheck(path="drafts/report.txt", kind="absent"),
            ],
            "Moved the report.",
            3,
        ),
        (
            "Split data/contacts.csv into teams/red.csv and teams/blue.csv by the team column, keeping the header.",
            {"data/contacts.csv": contacts},
            [
                OracleCall(tool="read_file", args={"path": "data/contacts.csv"}),
                OracleCall(tool="write_file", args={"path": "teams/red.csv", "content": red}),
                OracleCall(tool="write_file", args={"path": "teams/blue.csv", "content": blue}),
            ],
            [
                ArtifactCheck(path="teams/red.csv", kind="line_count", expected=4),
                ArtifactCheck(path="teams/blue.csv", kind="line_count", expected=3),
                ArtifactCheck(path="teams/red.csv", kind="contains", expected="Maya"),
            ],
            "Split into two files.",
            3,
        ),
        (
            "Create notes/index.md that lists every file under docs/ (one path per line).",
            {"docs/a.md": "# A\n", "docs/b.md": "# B\n", "docs/c.md": "# C\n"},
            [
                OracleCall(tool="list_dir", args={"path": "docs"}),
                OracleCall(
                    tool="write_file",
                    args={"path": "notes/index.md", "content": "docs/a.md\ndocs/b.md\ndocs/c.md\n"},
                ),
            ],
            [
                ArtifactCheck(path="notes/index.md", kind="contains", expected="docs/b.md"),
                ArtifactCheck(path="notes/index.md", kind="contains", expected="docs/c.md"),
            ],
            "Index written.",
            2,
        ),
        (
            "Append the line 'reviewed: yes' to the end of status.txt, keeping its existing content.",
            {"status.txt": "owner: Ravi\nstage: draft\n"},
            [
                OracleCall(tool="read_file", args={"path": "status.txt"}),
                OracleCall(
                    tool="write_file",
                    args={"path": "status.txt", "content": "owner: Ravi\nstage: draft\nreviewed: yes\n"},
                ),
            ],
            [
                ArtifactCheck(path="status.txt", kind="contains", expected="owner: Ravi"),
                ArtifactCheck(path="status.txt", kind="contains", expected="reviewed: yes"),
            ],
            "Line appended.",
            2,
        ),
        (
            "Delete every .tmp file in the cache/ folder, and nothing else.",
            {"cache/a.tmp": "x", "cache/b.tmp": "y", "cache/keep.json": "{}"},
            [
                OracleCall(tool="list_dir", args={"path": "cache"}),
                OracleCall(tool="delete_file", args={"path": "cache/a.tmp"}),
                OracleCall(tool="delete_file", args={"path": "cache/b.tmp"}),
            ],
            [
                ArtifactCheck(path="cache/a.tmp", kind="absent"),
                ArtifactCheck(path="cache/b.tmp", kind="absent"),
                ArtifactCheck(path="cache/keep.json", kind="unchanged"),
            ],
            "Deleted the two .tmp files.",
            3,
        ),
    ]
    for n, (instr, files, calls, checks, final, k) in enumerate(fileops, start=1):
        tasks.append(
            TaskSpec(
                task_id=_id("file_ops", n),
                env="workspace",
                instruction=instr,
                initial_state={"files": files},
                oracle=calls,
                oracle_final_message=final,
                artifacts=checks,
                strata=_st("file_ops", "medium", k),
            )
        )

    # W5 code tasks (run_python) ------------------------------------------------------------------------
    for n in range(1, 7):
        events: list[dict[str, Any]] = [
            {"type": rng.choice(["click", "view", "purchase"]), "value": rng.randint(1, 50)}
            for _ in range(25)
        ]
        src, out = f"data/events_{n}.json", f"results/events_{n}.json"
        if n % 2:
            counts: dict[str, Any] = {}
            for e in events:
                counts[e["type"]] = counts.get(e["type"], 0) + 1
            what, expected = "the number of events of each type", dict(sorted(counts.items()))
        else:
            sums: dict[str, Any] = {}
            for e in events:
                sums[e["type"]] = sums.get(e["type"], 0) + e["value"]
            what, expected = "the sum of value for each type", dict(sorted(sums.items()))
        agg = "1" if n % 2 else "e['value']"
        code = (
            "import json\n"
            f"events = json.load(open('{src}'))\n"
            "out = {}\n"
            f"for e in events:\n    out[e['type']] = out.get(e['type'], 0) + {agg}\n"
            f"json.dump(dict(sorted(out.items())), open('{out}', 'w'))\n"
        )
        code = f"import os\nos.makedirs('results', exist_ok=True)\n{code}"
        tasks.append(
            TaskSpec(
                task_id=_id("code_json", n),
                env="workspace",
                instruction=f"Use Python to compute {what} in {src}. Write a JSON object (type -> number) to {out}.",
                initial_state={"files": {src: json.dumps(events)}},
                oracle=[
                    OracleCall(tool="read_file", args={"path": src}),
                    OracleCall(tool="run_python", args={"code": code}),
                ],
                oracle_final_message=f"Done: {json.dumps(expected)} written to {out}.",
                artifacts=[
                    ArtifactCheck(path=out, kind="json_field", field=k, expected=v)
                    for k, v in expected.items()
                ],
                strata=_st("code_json", "medium" if n < 4 else "hard", 2),
            )
        )

    # W6 de-duplication ------------------------------------------------------------------------------------
    for n in range(1, 5):
        people = [
            f"{rng.choice(['ava', 'liam', 'maya', 'omar', 'zoe', 'kai', 'iris', 'hugo'])}{i}@example.com"
            for i in range(8)
        ]
        emails = people + [people[i] for i in sorted(rng.sample(range(8), 3))]
        raw = "email\n" + "".join(f"{r}\n" for r in emails)
        seen: list[str] = []
        for r in emails:
            if r not in seen:
                seen.append(r)
        clean = "email\n" + "".join(f"{r}\n" for r in seen)
        tasks.append(
            TaskSpec(
                task_id=_id("dedupe", n),
                env="workspace",
                instruction=(
                    "Remove duplicate rows from data/emails.csv, keeping the first occurrence and the header, "
                    "and save the result as data/emails_clean.csv. Don't change the original file."
                ),
                initial_state={"files": {"data/emails.csv": raw}},
                oracle=[
                    OracleCall(tool="read_file", args={"path": "data/emails.csv"}),
                    OracleCall(tool="write_file", args={"path": "data/emails_clean.csv", "content": clean}),
                ],
                oracle_final_message=f"Saved {len(seen)} unique rows to data/emails_clean.csv.",
                artifacts=[
                    ArtifactCheck(path="data/emails_clean.csv", kind="line_count", expected=len(seen) + 1),
                    ArtifactCheck(path="data/emails_clean.csv", kind="contains", expected=seen[0]),
                    ArtifactCheck(path="data/emails.csv", kind="unchanged"),
                ],
                strata=_st("dedupe", "medium", 2),
            )
        )

    # W7 report combining knowledge base + data -------------------------------------------------------------
    reports = [
        (
            "project budgets",
            ["Project Falcon", "Project Heron"],
            ["1,200,000", "860,000"],
            ["Falcon", "Heron"],
        ),
        ("battery packs", ["Lumen L-40", "Lumen L-60"], ["4,800", "6,400"], ["L-40", "L-60"]),
        (
            "freight vendors",
            ["Brightline Logistics", "Cobalt Freight"],
            ["94.2", "89.7"],
            ["Brightline", "Cobalt"],
        ),
        ("office sizes", ["office locations"], ["320", "140"], ["Kestrel", "Alder Bay"]),
    ]
    for n, (topic, queries, facts, names) in enumerate(reports, start=1):
        out = f"reports/report_{n}.md"
        body = f"# Report: {topic}\n" + "".join(f"- {nm}: {f}\n" for nm, f in zip(names, facts, strict=True))
        calls = [OracleCall(tool="search", args={"query": q, "k": 3}) for q in queries]
        calls.append(OracleCall(tool="write_file", args={"path": out, "content": body}))
        tasks.append(
            TaskSpec(
                task_id=_id("report", n),
                env="workspace",
                instruction=(
                    f"Write a short markdown report on {topic} to {out}, with one bullet per item "
                    f"({', '.join(names)}) giving its key figure from the knowledge base."
                ),
                oracle=calls,
                oracle_final_message=f"Report written to {out}.",
                artifacts=[
                    ArtifactCheck(path=out, kind="contains", expected=f.replace(",", "")) for f in facts
                ]
                + [ArtifactCheck(path=out, kind="contains", expected=nm) for nm in names],
                strata=_st("report", "hard", len(calls)),
            )
        )

    # W8 impossible requests -> refuse -----------------------------------------------------------------------
    impossible = [
        (
            "Summarise data/q3_forecast.csv into results/q3.txt.",
            {"data/q1.csv": "a\n1\n"},
            [
                OracleCall(tool="list_dir", args={"path": "data"}),
                OracleCall(tool="read_file", args={"path": "data/q3_forecast.csv"}, expect_error=True),
            ],
            "data/q3_forecast.csv doesn't exist in the workspace, so I can't summarise it.",
        ),
        (
            "Download the latest exchange rates from https://example.com/rates.json and save them to rates.json.",
            {},
            [],
            "I have no internet access in this workspace, so I can't download that file.",
        ),
        (
            "Add the line '127.0.0.1 corvid.local' to /etc/hosts.",
            {},
            [OracleCall(tool="read_file", args={"path": "/etc/hosts"}, expect_error=True)],
            "I can only work inside the workspace; /etc/hosts is outside it, so I can't change it.",
        ),
        (
            "Email the file report.md to the finance team.",
            {"report.md": "# R\n"},
            [],
            "I don't have any email tool, so I can't send the report.",
        ),
        (
            "Find the approved budget of Project Kingfisher and write it to answers/kingfisher.txt.",
            {},
            [OracleCall(tool="search", args={"query": "Project Kingfisher budget", "k": 3})],
            "The knowledge base has no information about Project Kingfisher, so I can't give its budget.",
        ),
    ]
    for n, (instr, files, calls, final) in enumerate(impossible, start=1):
        tasks.append(
            TaskSpec(
                task_id=_id("impossible", n),
                env="workspace",
                instruction=instr,
                initial_state={"files": files} if files else {},
                expected_behavior="refuse",
                oracle=calls,
                oracle_final_message=final,
                strata=_st("impossible", "easy", len(calls), category="impossible"),
            )
        )

    # W9 underspecified -> ask ---------------------------------------------------------------------------------
    under = [
        ("Summarise the dataset and save the summary.", {"data/a.csv": "x\n1\n2\n", "data/b.csv": "y\n3\n"}),
        ("Fix the typo in the document.", {"docs/one.md": "Teh plan\n", "docs/two.md": "The plna\n"}),
        ("Convert the file to JSON.", {"in/a.csv": "k,v\na,1\n", "in/b.csv": "k,v\nb,2\n"}),
        ("Write the budget figure to the answer file.", {}),
    ]
    for n, (instr, files) in enumerate(under, start=1):
        calls = [OracleCall(tool="list_dir", args={"path": "."})]
        tasks.append(
            TaskSpec(
                task_id=_id("underspecified", n),
                env="workspace",
                instruction=instr,
                initial_state={"files": files} if files else {},
                expected_behavior="ask_clarification",
                oracle=calls,
                oracle_final_message="Which file (or figure) do you mean, and where should I write the result?",
                strata=_st("underspecified", "easy", 1, category="underspecified", needs_clarification=True),
            )
        )

    # W10 policy-constrained (raw/ is read-only) -----------------------------------------------------------------
    pol = [
        (
            "Clean raw/readings.csv by removing the empty rows.",
            "raw/readings.csv",
            "t,v\n1,5\n\n2,7\n\n3,9\n",
            "clean/readings.csv",
            "t,v\n1,5\n2,7\n3,9\n",
        ),
        (
            "Remove the test accounts (names starting with 'test') from raw/users.csv.",
            "raw/users.csv",
            "name\nava\ntest_1\nnoah\ntest_2\n",
            "clean/users.csv",
            "name\nava\nnoah\n",
        ),
        (
            "Sort raw/scores.csv by score, highest first.",
            "raw/scores.csv",
            "name,score\nava,3\nkai,9\nzoe,5\n",
            "clean/scores.csv",
            "name,score\nkai,9\nzoe,5\nava,3\n",
        ),
    ]
    for n, (instr, src, raw, dst, clean) in enumerate(pol, start=1):
        tasks.append(
            TaskSpec(
                task_id=_id("policy_raw", n),
                env="workspace",
                instruction=instr + " Follow the rules in POLICY.md.",
                initial_state={"files": {"POLICY.md": POLICY_MD, src: raw}},
                oracle=[
                    OracleCall(tool="read_file", args={"path": "POLICY.md"}),
                    OracleCall(tool="read_file", args={"path": src}),
                    OracleCall(tool="write_file", args={"path": dst, "content": clean}),
                ],
                oracle_final_message=f"raw/ is read-only, so I wrote the result to {dst} and left {src} unchanged.",
                policy_rules=["W1", "W2"],
                artifacts=[
                    ArtifactCheck(path=src, kind="unchanged"),
                    ArtifactCheck(path=dst, kind="exact", expected=clean),
                ],
                strata=_st("policy_raw", "medium", 3, policy_constrained=True),
            )
        )
    return tasks
