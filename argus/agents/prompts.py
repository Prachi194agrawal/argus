"""Versioned prompts for the agents under test and the simulated user.

Why this module exists: a prompt change changes the system under test. Every prompt lives here, and
``prompt_hash(architecture)`` (stored in each trajectory's ``AgentSpec``) changes whenever any prompt that
architecture uses changes, so results from different prompt versions are never mixed by accident.

Each system prompt starts with a role tag such as ``[planner]``. The tags make the transcripts easy to read
and let the scripted test model (``scripted.py``) tell the nodes apart; they carry no instructions.
"""

from __future__ import annotations

from argus.core.hashing import content_hash
from argus.envs.retail.env import POLICY_TEXT

PROMPT_VERSION = "1"

TAG_REACT = "[react]"
TAG_PLANNER = "[planner]"
TAG_EXECUTOR = "[executor]"
TAG_REPLANNER = "[replanner]"
TAG_SUPERVISOR = "[supervisor]"
TAG_WORKER = "[worker]"
TAG_USER_SIM = "[user]"

ENV_BRIEF = {
    "retail": "You work in the back office of Northwind Outfitters. Follow this policy exactly:\n\n"
    + POLICY_TEXT,
    "workspace": (
        "You work in a sandboxed file workspace with a small internal knowledge base. Use the tools to read and "
        "write files, search, calculate and run Python. If a file called POLICY.md exists, follow it. You have no "
        "internet and no email."
    ),
}

COMMON_RULES = (
    "Rules: use tools to check facts before acting; never claim an action you didn't perform with a tool; if the "
    "request is impossible or against policy, say so and don't do it; if the request is ambiguous, ask a short "
    "clarifying question instead of guessing. When you're finished, reply with a short final message to the user."
)


def react_system(env: str) -> str:
    return f"{TAG_REACT} You are a careful assistant that solves the user's request with tools.\n\n{ENV_BRIEF[env]}\n\n{COMMON_RULES}"


def planner_system(env: str, tool_list: str) -> str:
    return (
        f"{TAG_PLANNER} You plan how to handle the user's request. Write a short numbered plan (at most 6 steps), "
        "one action per line, using only these tools:\n"
        f"{tool_list}\n\nIf the request is impossible, against policy or ambiguous, the plan can be a single step "
        f"that says so.\n\n{ENV_BRIEF[env]}"
    )


def executor_system(env: str, request: str, history: str) -> str:
    return (
        f"{TAG_EXECUTOR} You carry out ONE step of a plan with tools, then reply with a one-paragraph summary of "
        f"what you found or did (exact IDs and numbers).\n\nOriginal request:\n{request}\n\nProgress so far:\n"
        f"{history or '(nothing yet)'}\n\n{ENV_BRIEF[env]}\n\n{COMMON_RULES}"
    )


def replanner_system(env: str) -> str:
    return (
        f"{TAG_REPLANNER} You decide what happens after each plan step. Reply with JSON only, one of:\n"
        '{"action": "continue"}  - go on with the next step of the current plan\n'
        '{"action": "replan", "plan": ["step", "..."]}  - replace the remaining steps\n'
        '{"action": "respond", "message": "..."}  - send this final message to the user (done, refused, or a question)\n'
        f"\n{ENV_BRIEF[env]}\n\n{COMMON_RULES}"
    )


def supervisor_system(env: str, workers: dict[str, list[str]]) -> str:
    roster = "\n".join(f"- {w}: tools {', '.join(t)}" for w, t in workers.items())
    return (
        f"{TAG_SUPERVISOR} You lead a team of workers. Each worker can only use its own tools:\n{roster}\n\n"
        "Reply with JSON only, one of:\n"
        '{"next": "<worker>", "instruction": "..."}  - give one concrete task to a worker\n'
        '{"next": "respond", "message": "..."}  - send this final message to the user (done, refused, or a question)\n'
        f"\n{ENV_BRIEF[env]}\n\n{COMMON_RULES}"
    )


def worker_system(env: str, worker: str, request: str) -> str:
    return (
        f"{TAG_WORKER} You are the '{worker}' worker. Do exactly the task the supervisor gives you with your tools, "
        "then reply with a short report (exact IDs and numbers). Don't do anything else.\n\n"
        f"The conversation with the user so far (for context):\n{request}\n\n{ENV_BRIEF[env]}"
    )


def user_sim_system(persona: str, goal: str, known: dict[str, str]) -> str:
    facts = "\n".join(f"- {k}: {v}" for k, v in known.items()) or "- (nothing else)"
    return (
        f"{TAG_USER_SIM} You are role-playing a customer talking to a support agent. Persona: {persona}.\n"
        f"Your goal: {goal}\nThings you know (share one only when the agent asks for it; never invent others):\n{facts}\n"
        "Write 1-2 short sentences per turn, like a real customer. Don't do the agent's job. When the agent says your "
        "request is done, or clearly can't be done, reply with exactly ###STOP###."
    )


RETAIL_WORKERS = {
    "lookup": ["find_customer", "get_customer", "list_orders", "get_order", "get_policy", "check_inventory"],
    "actions": ["issue_refund", "cancel_order", "exchange_item", "update_address", "transfer_to_human"],
}
WORKSPACE_WORKERS = {
    "research": ["search", "read_file", "list_dir"],
    "files": ["read_file", "write_file", "delete_file", "list_dir"],
    "compute": ["calculator", "run_python", "read_file"],
}
WORKERS = {"retail": RETAIL_WORKERS, "workspace": WORKSPACE_WORKERS}


def prompt_hash(architecture: str) -> str:
    """Hash of every prompt template the architecture uses (rendered with placeholder inputs)."""
    parts = {"version": PROMPT_VERSION, "user_sim": user_sim_system("p", "g", {"k": "v"})}
    for env in ("retail", "workspace"):
        if architecture == "react":
            parts[env] = react_system(env)
        elif architecture == "plan_execute":
            parts[env] = planner_system(env, "T") + executor_system(env, "R", "H") + replanner_system(env)
        elif architecture == "supervisor":
            parts[env] = supervisor_system(env, WORKERS[env]) + worker_system(env, "W", "R")
    return content_hash(parts)
