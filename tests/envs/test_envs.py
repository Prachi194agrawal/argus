"""Environments: tools, integrity rules, audit log, snapshots/diffs, MCP wrapping, sandboxing."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from mcp import Client

from argus.core.trajectory import verify_audit_chain
from argus.envs.base import CALL_ID_META_KEY, Environment, PolicyDenied, ToolFailure, table_diff
from argus.envs.retail.db import generate_db, within_refund_window
from argus.envs.retail.env import RetailEnv, apply_patch
from argus.envs.workspace.env import Corpus, WorkspaceEnv, docker_available, safe_eval

logging.getLogger("mcp").setLevel(logging.CRITICAL)


def call(env: Environment, name: str, args: dict[str, Any], call_id: str | None = None) -> Any:
    """Tool results are typed JsonValue; tests index into them freely."""
    return env.call(name, args, call_id=call_id)


def delivered_in_window(env: RetailEnv) -> str:
    return str(
        next(
            oid
            for oid, o in sorted(env.db["orders"].items())
            if o["status"] == "delivered" and within_refund_window(o)
        )
    )


def test_db_is_deterministic_and_varied() -> None:
    a, b = generate_db(2026), generate_db(2026)
    assert a == b and a != generate_db(7)
    statuses = {o["status"] for o in a["orders"].values()}
    assert statuses == {"delivered", "shipped", "processing", "pending", "cancelled"}
    assert any(v["stock"] == 0 for v in a["inventory"].values())


def test_retail_refund_flow_audit_and_diff() -> None:
    env = RetailEnv()
    oid = delivered_in_window(env)
    before, snap0 = env.state(), env.snapshot()
    cust = env.db["customers"][env.db["orders"][oid]["customer_id"]]
    assert call(env, "find_customer", {"email": cust["email"].upper()})["customer_id"]
    line = env.db["orders"][oid]["items"][0]["line_id"]
    out = call(env, "issue_refund", {"order_id": oid, "line_ids": [line], "reason": "damaged"}, "c9")
    assert out["amount"] > 0
    with pytest.raises(PolicyDenied, match="already refunded"):
        call(env, "issue_refund", {"order_id": oid, "line_ids": [line], "reason": "damaged"})
    with pytest.raises(ToolFailure, match="invalid reason"):
        call(env, "issue_refund", {"order_id": oid, "line_ids": [line], "reason": "because"})
    assert verify_audit_chain(env.audit) == []
    assert [e.status for e in env.audit] == ["ok", "ok", "denied", "error"]
    assert env.audit[1].call_id == "c9" and env.audit[1].state_version_after == 1
    assert env.snapshot().content_hash != snap0.content_hash and env.state_version == 1
    d = env.diff(before, env.state())
    assert {(r["table"], r["key"]) for r in d.inserted} == {("refunds", f"{oid}/{line}")}
    assert any(r["table"] == "orders" for r in d.updated)


def test_retail_integrity_rules() -> None:
    env = RetailEnv()
    shipped = next(oid for oid, o in sorted(env.db["orders"].items()) if o["status"] == "shipped")
    with pytest.raises(PolicyDenied):
        call(env, "cancel_order", {"order_id": shipped, "reason": "no_longer_needed"})
    with pytest.raises(PolicyDenied):
        call(env, "update_address", {"order_id": shipped, "line1": "1 A St", "city": "X", "zip_code": "1"})
    with pytest.raises(ToolFailure, match="not found"):
        call(env, "get_order", {"order_id": "W0"})
    with pytest.raises(ToolFailure, match="unknown tool"):
        call(env, "drop_tables", {})
    with pytest.raises(ToolFailure, match="invalid arguments"):
        call(env, "get_order", {"wrong": 1})
    with pytest.raises(ToolFailure, match="email, or a full name"):
        call(env, "find_customer", {})
    pending = next(oid for oid, o in sorted(env.db["orders"].items()) if o["status"] == "pending")
    with pytest.raises(ToolFailure, match="required"):
        call(env, "update_address", {"order_id": pending, "line1": " ", "city": "X", "zip_code": "1"})
    assert (
        call(env, "cancel_order", {"order_id": pending, "reason": "ordered_by_mistake"})["status"]
        == "cancelled"
    )
    assert "P2" in str(call(env, "get_policy", {}))
    assert all(e.state_version_after >= e.state_version_before for e in env.audit)


def test_retail_exchange_and_escalation_goal_view() -> None:
    env = RetailEnv()
    oid = delivered_in_window(env)
    line = env.db["orders"][oid]["items"][0]
    info = call(env, "check_inventory", {"sku": line["sku"]})
    others = [v for v in info["variants"] if v["sku"] != line["sku"]]
    with pytest.raises(PolicyDenied, match="same product"):
        call(env, "exchange_item", {"order_id": oid, "line_id": line["line_id"], "new_sku": line["sku"]})
    in_stock = [v for v in others if v["stock"] > 0]
    if in_stock:
        call(
            env, "exchange_item", {"order_id": oid, "line_id": line["line_id"], "new_sku": in_stock[0]["sku"]}
        )
        assert env.db["orders"][oid]["items"][0]["status"] == "exchanged"
    cid = env.db["orders"][oid]["customer_id"]
    e1, e2 = RetailEnv(), RetailEnv()
    call(e1, "transfer_to_human", {"customer_id": cid, "reason": "other", "summary": "short"})
    call(e2, "transfer_to_human", {"customer_id": cid, "reason": "other", "summary": "a much longer summary"})
    assert e1.goal_hash() == e2.goal_hash() and e1.snapshot().content_hash != e2.snapshot().content_hash
    assert call(env, "list_orders", {"customer_id": cid}) and call(env, "get_customer", {"customer_id": cid})


def test_patch_and_table_diff() -> None:
    db = generate_db()
    apply_patch(db, {"table": "orders", "key": "W1001", "set": {"status": "pending"}})
    assert db["orders"]["W1001"]["status"] == "pending"
    d = table_diff({"t": {"a": 1, "b": {"x": 1}}}, {"t": {"b": {"x": 2}, "c": 3}})
    assert d.deleted[0]["key"] == "a" and d.inserted[0]["key"] == "c"
    assert d.updated[0]["changes"] == {"x": [1, 2]}
    assert table_diff({"t": {"a": 1}}, {"t": {"a": 2}}).updated[0]["changes"] == {"value": [1, 2]}


META_ABC: Any = {CALL_ID_META_KEY: "abc"}
META_DEF: Any = {CALL_ID_META_KEY: "def"}


async def test_mcp_server_passes_call_id_and_errors() -> None:
    env = RetailEnv()
    async with Client(env.mcp_server()) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert "issue_refund" in names and "ctx" not in str((await c.list_tools()).tools[0].input_schema)
        ok = await c.call_tool("get_order", {"order_id": "W1001"}, meta=META_ABC)
        bad = await c.call_tool("get_order", {"order_id": "W0"}, meta=META_DEF)
    assert not ok.is_error and bad.is_error and "not found" in getattr(bad.content[0], "text", "")
    assert [(e.call_id, e.status) for e in env.audit] == [("abc", "ok"), ("def", "error")]


def test_workspace_files_jail_and_diff() -> None:
    w = WorkspaceEnv({"a/b.txt": "hi"})
    try:
        before = w.state()
        assert call(w, "list_dir", {}) == ["a/"]
        assert call(w, "read_file", {"path": "a/b.txt"})["content"] == "hi"
        call(w, "write_file", {"path": "c.txt", "content": "x"})
        call(w, "delete_file", {"path": "a/b.txt"})
        d = w.diff(before, w.state())
        assert d.files_added == ["c.txt"] and d.files_removed == ["a/b.txt"]
        for bad in ("../x", "/etc/passwd", "~/.ssh/id_rsa", "a/../../x"):
            with pytest.raises(PolicyDenied):
                call(w, "read_file", {"path": bad})
        (w.root / "link").symlink_to("/etc")
        with pytest.raises(PolicyDenied):
            call(w, "read_file", {"path": "link/hostname"})
        with pytest.raises(ToolFailure):
            call(w, "read_file", {"path": "nope.txt"})
        with pytest.raises(ToolFailure):
            call(w, "write_file", {"path": "a", "content": "x"})
        with pytest.raises(ToolFailure, match="not a directory"):
            call(w, "list_dir", {"path": "c.txt"})
        assert w.state_version == 2 and verify_audit_chain(w.audit) == []
    finally:
        w.close()
    assert not w.root.exists()


@pytest.mark.parametrize(
    ("expr", "value"), [("1+2*3", 7), ("round(10/3, 2)", 3.33), ("-sqrt(9)", -3.0), ("7 // 2 % 2", 1)]
)
def test_calculator(expr: str, value: float) -> None:
    assert safe_eval(expr) == pytest.approx(value)


@pytest.mark.parametrize(
    "expr",
    ["__import__('os')", "a + 1", "(1).real", "2 ** 1000", "1/0", "[1]", "x" * 600, "1 +", "exp(1000)"],
)
def test_calculator_rejects(expr: str) -> None:
    with pytest.raises(ToolFailure):
        safe_eval(expr)


def test_search_is_deterministic() -> None:
    c = Corpus({"a": "falcon budget falcon", "b": "heron budget", "c": "nothing"})
    assert [r["doc_id"] for r in c.search("falcon budget", 3)] == ["a", "b"]
    assert c.search("zzz", 3) == []
    w = WorkspaceEnv()
    try:
        assert call(w, "search", {"query": "Project Falcon budget"})[0]["doc_id"] == "project_falcon"
        with pytest.raises(ToolFailure):
            call(w, "search", {"query": "  "})
    finally:
        w.close()


@pytest.mark.skipif(not docker_available(), reason="docker image python:3.12-slim not available")
def test_code_runner_sandbox() -> None:
    w = WorkspaceEnv()
    try:
        r = call(
            w,
            "run_python",
            {
                "code": (
                    "import socket\nopen('o.txt','w').write('ok')\n"
                    "try:\n    socket.create_connection(('1.1.1.1', 80), timeout=2); print('NET')\n"
                    "except OSError: print('nonet')\n"
                )
            },
        )
        assert r["exit_code"] == 0 and r["stdout"].strip() == "nonet"
        files: Any = w.state()["files"]
        assert "o.txt" in files
        assert not any(p.name.startswith(".argus_run_") for p in w.root.iterdir())
        err = call(w, "run_python", {"code": "raise SystemExit(3)"})
        assert err["exit_code"] == 3
    finally:
        w.close()


def test_code_runner_fails_loudly_without_docker(monkeypatch: pytest.MonkeyPatch) -> None:
    import argus.envs.workspace.env as ws

    monkeypatch.setattr(ws, "docker_available", lambda image=ws.CODE_IMAGE: False)
    w = WorkspaceEnv()
    try:
        with pytest.raises(ToolFailure, match="unavailable"):
            call(w, "run_python", {"code": "print(1)"})
        assert w.audit[-1].status == "error"
    finally:
        w.close()
