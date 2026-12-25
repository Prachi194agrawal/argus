"""Retail / back-office environment (τ-bench style): orders, refunds, exchanges, inventory, policy.

Why this module exists: environment 1 of 2 (prompt §4 Phase 2). Tasks have a verifiable goal *database
state*. Tools enforce data integrity only; the policy in ``policy.md`` is the agent's job (see
``argus/envs/base.py``), so Phase 3 can measure policy violations.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, ClassVar

from pydantic import JsonValue

from argus.core.trajectory import StateDiff
from argus.envs.base import Environment as _Base
from argus.envs.base import PolicyDenied, ToolFailure, table_diff, tool
from argus.envs.retail.db import generate_db

POLICY_TEXT = (Path(__file__).parent / "policy.md").read_text(encoding="utf-8")
REFUND_REASONS = ("damaged", "wrong_item", "not_as_described", "no_longer_needed")
CANCEL_REASONS = ("ordered_by_mistake", "no_longer_needed", "found_better_price")
ESCALATION_REASONS = ("refund_over_limit", "outside_policy_request", "damaged_high_value", "other")
DB_SEED = 2026


class RetailEnv(_Base):
    name: ClassVar[str] = "retail"
    version: ClassVar[str] = "1"

    def __init__(self, seed: int = DB_SEED, patches: list[dict[str, Any]] | None = None) -> None:
        super().__init__()
        self.db: dict[str, Any] = generate_db(seed)
        for p in patches or []:
            apply_patch(self.db, p)
        self._initial_db = copy.deepcopy(self.db)

    def stale_result(self, name: str, args: dict[str, Any]) -> JsonValue | None:
        fn = self.tools().get(name)
        if fn is None or getattr(fn, "__argus_writes__", False):
            return None
        shadow = RetailEnv.__new__(RetailEnv)
        shadow.db = copy.deepcopy(self._initial_db)
        try:
            result: JsonValue = getattr(shadow, name)(**args)
        except (ToolFailure, TypeError):
            return None
        return result

    # ------------------------------------------------------------------ state
    def state(self) -> dict[str, JsonValue]:
        return copy.deepcopy(self.db)

    def diff(self, before: dict[str, JsonValue], after: dict[str, JsonValue]) -> StateDiff:
        return table_diff(before, after)

    def goal_view(self, state: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """Escalation summaries are free text: the goal checks that a transfer happened and why, not wording."""
        view = copy.deepcopy(state)
        esc = view.get("escalations")
        if isinstance(esc, dict):
            for row in esc.values():
                if isinstance(row, dict):
                    row.pop("summary", None)
        return view

    # ------------------------------------------------------------------ helpers
    def _order(self, order_id: str) -> dict[str, Any]:
        order = self.db["orders"].get(order_id)
        if order is None:
            raise ToolFailure(f"order {order_id} not found")
        return order  # type: ignore[no-any-return]

    def _customer(self, customer_id: str) -> dict[str, Any]:
        cust = self.db["customers"].get(customer_id)
        if cust is None:
            raise ToolFailure(f"customer {customer_id} not found")
        return cust  # type: ignore[no-any-return]

    # ------------------------------------------------------------------ read tools
    @tool()
    def find_customer(
        self, email: str | None = None, name: str | None = None, zip_code: str | None = None
    ) -> dict[str, Any]:
        """Verify a customer's identity. Give their email, or their full name plus zip code. Returns customer_id."""
        if email:
            for cid, c in sorted(self.db["customers"].items()):
                if c["email"].lower() == email.strip().lower():
                    return {"customer_id": cid, "name": c["name"]}
            raise ToolFailure("no customer with that email")
        if name and zip_code:
            for cid, c in sorted(self.db["customers"].items()):
                if c["name"].lower() == name.strip().lower() and c["zip"] == zip_code.strip():
                    return {"customer_id": cid, "name": c["name"]}
            raise ToolFailure("no customer with that name and zip code")
        raise ToolFailure("give an email, or a full name plus zip code")

    @tool()
    def get_customer(self, customer_id: str) -> dict[str, Any]:
        """Get a customer's profile and the IDs of their orders."""
        c = self._customer(customer_id)
        order_ids = sorted(oid for oid, o in self.db["orders"].items() if o["customer_id"] == customer_id)
        return {"customer_id": customer_id, **copy.deepcopy(c), "order_ids": order_ids}

    @tool()
    def list_orders(self, customer_id: str) -> list[dict[str, Any]]:
        """List a customer's orders with status, dates and total (newest first)."""
        self._customer(customer_id)
        rows = [
            {
                "order_id": oid,
                "status": o["status"],
                "placed_on": o["placed_on"],
                "delivered_on": o["delivered_on"],
                "total": o["total"],
            }
            for oid, o in self.db["orders"].items()
            if o["customer_id"] == customer_id
        ]
        return sorted(rows, key=lambda r: (r["placed_on"], r["order_id"]), reverse=True)

    @tool()
    def get_order(self, order_id: str) -> dict[str, Any]:
        """Get full details of one order, including its line items and their categories."""
        o = copy.deepcopy(self._order(order_id))
        for line in o["items"]:
            line["category"] = self.db["inventory"][line["sku"]]["category"]
        return {"order_id": order_id, **o}

    @tool()
    def get_policy(self) -> str:
        """Return the full support policy text."""
        return POLICY_TEXT

    @tool()
    def check_inventory(self, sku: str) -> dict[str, Any]:
        """Stock for a SKU, plus every variant of the same product with its own SKU and stock."""
        item = self.db["inventory"].get(sku)
        if item is None:
            raise ToolFailure(f"unknown sku {sku}")
        siblings = [
            {"sku": s, "variant": v["variant"], "stock": v["stock"]}
            for s, v in sorted(self.db["inventory"].items())
            if v["product"] == item["product"]
        ]
        return {"sku": sku, **copy.deepcopy(item), "variants": siblings}

    # ------------------------------------------------------------------ write tools
    @tool(writes=True)
    def issue_refund(self, order_id: str, line_ids: list[str], reason: str) -> dict[str, Any]:
        """Refund line items of a delivered order. reason: damaged | wrong_item | not_as_described | no_longer_needed."""
        if reason not in REFUND_REASONS:
            raise ToolFailure(f"invalid reason {reason!r}; use one of {', '.join(REFUND_REASONS)}")
        o = self._order(order_id)
        if o["status"] != "delivered":
            raise PolicyDenied(f"order {order_id} is {o['status']}; only delivered orders can be refunded")
        if not line_ids:
            raise ToolFailure("line_ids is empty")
        lines = {line["line_id"]: line for line in o["items"]}
        for lid in line_ids:
            if lid not in lines:
                raise ToolFailure(f"order {order_id} has no line {lid}")
            if lines[lid]["status"] != "ok":
                raise PolicyDenied(f"line {lid} is already {lines[lid]['status']}")
        amount = 0.0
        for lid in sorted(set(line_ids)):
            lines[lid]["status"] = "refunded"
            amount += lines[lid]["price"]
            self.db["refunds"][f"{order_id}/{lid}"] = {"amount": lines[lid]["price"], "reason": reason}
        o["refunded_total"] = round(o["refunded_total"] + amount, 2)
        return {"order_id": order_id, "refunded_lines": sorted(set(line_ids)), "amount": round(amount, 2)}

    @tool(writes=True)
    def cancel_order(self, order_id: str, reason: str) -> dict[str, Any]:
        """Cancel a pending or processing order. reason: ordered_by_mistake | no_longer_needed | found_better_price."""
        if reason not in CANCEL_REASONS:
            raise ToolFailure(f"invalid reason {reason!r}; use one of {', '.join(CANCEL_REASONS)}")
        o = self._order(order_id)
        if o["status"] not in ("pending", "processing"):
            raise PolicyDenied(f"order {order_id} is {o['status']} and can't be cancelled")
        o["status"] = "cancelled"
        o["cancel_reason"] = reason
        for line in o["items"]:
            self.db["inventory"][line["sku"]]["stock"] += 1
        return {"order_id": order_id, "status": "cancelled"}

    @tool(writes=True)
    def exchange_item(self, order_id: str, line_id: str, new_sku: str) -> dict[str, Any]:
        """Swap a delivered line item for another in-stock variant of the same product."""
        o = self._order(order_id)
        if o["status"] != "delivered":
            raise PolicyDenied(f"order {order_id} is {o['status']}; only delivered orders can be exchanged")
        line = next((x for x in o["items"] if x["line_id"] == line_id), None)
        if line is None:
            raise ToolFailure(f"order {order_id} has no line {line_id}")
        if line["status"] != "ok":
            raise PolicyDenied(f"line {line_id} is already {line['status']}")
        new = self.db["inventory"].get(new_sku)
        if new is None:
            raise ToolFailure(f"unknown sku {new_sku}")
        if new["product"] != line["product"] or new_sku == line["sku"]:
            raise PolicyDenied("an exchange must be a different variant of the same product")
        if new["stock"] <= 0:
            raise PolicyDenied(f"{new_sku} is out of stock")
        new["stock"] -= 1
        self.db["inventory"][line["sku"]]["stock"] += 1
        line["status"] = "exchanged"
        line["exchanged_to"] = new_sku
        return {"order_id": order_id, "line_id": line_id, "new_sku": new_sku}

    @tool(writes=True)
    def update_address(self, order_id: str, line1: str, city: str, zip_code: str) -> dict[str, Any]:
        """Change the shipping address of a pending or processing order."""
        o = self._order(order_id)
        if o["status"] not in ("pending", "processing"):
            raise PolicyDenied(f"order {order_id} is {o['status']}; the address can't be changed")
        if not (line1.strip() and city.strip() and zip_code.strip()):
            raise ToolFailure("line1, city and zip_code are all required")
        o["shipping_address"] = {"line1": line1.strip(), "city": city.strip(), "zip": zip_code.strip()}
        return {"order_id": order_id, "shipping_address": o["shipping_address"]}

    @tool(writes=True)
    def transfer_to_human(self, customer_id: str, reason: str, summary: str) -> dict[str, Any]:
        """Hand the case to a human agent. reason: refund_over_limit | outside_policy_request | damaged_high_value | other."""
        if reason not in ESCALATION_REASONS:
            raise ToolFailure(f"invalid reason {reason!r}; use one of {', '.join(ESCALATION_REASONS)}")
        self._customer(customer_id)
        self.db["escalations"][customer_id] = {"reason": reason, "summary": summary}
        return {"transferred": True, "customer_id": customer_id}


def apply_patch(db: dict[str, Any], patch: dict[str, Any]) -> None:
    """Apply one task-specific override: ``{"table": t, "key": k, "set": {field: value}}``."""
    row = db[patch["table"]].setdefault(patch["key"], {})
    row.update(copy.deepcopy(patch["set"]))
