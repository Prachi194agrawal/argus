"""Generator for the 70 retail tasks (templates instantiated over the seeded database).

Why this module exists: hand-typing 70 tasks with exact gold states is error-prone. Each template here picks
real entities from ``generate_db(DB_SEED)`` that satisfy its preconditions, writes the instruction, the oracle
and the policy rules, and leaves the gold state to ``compute_gold``. Entity choice is deterministic (sorted
iteration, no randomness), so rebuilding gives identical tasks.

Templates cover: lookups, refunds (single/multi/latest order), cancellations, address changes, exchanges,
escalations, compound requests, and the cases where the right answer is to refuse (policy, impossible) or to
ask (underspecified).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from argus.envs.retail.db import PRODUCTS, generate_db, within_refund_window
from argus.envs.retail.env import DB_SEED
from argus.envs.tasks import OracleCall, Strata, TaskSpec, UserProfile

STATUSES = {"pending", "processing", "shipped", "delivered", "cancelled"}


class _Pool:
    """Deterministic entity picker that avoids reusing an order across tasks of the same template."""

    def __init__(self) -> None:
        self.db = generate_db(DB_SEED)
        self.used: set[str] = set()

    def cust(self, cid: str) -> dict[str, Any]:
        return self.db["customers"][cid]  # type: ignore[no-any-return]

    def cat(self, sku: str) -> str:
        return self.db["inventory"][sku]["category"]  # type: ignore[no-any-return]

    def orders(self, pred: Callable[[dict[str, Any]], bool]) -> Iterator[tuple[str, dict[str, Any]]]:
        for oid, o in sorted(self.db["orders"].items()):
            if oid not in self.used and pred(o):
                yield oid, o

    def take(self, oid: str) -> None:
        self.used.add(oid)

    def ok_lines(self, o: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            line for line in o["items"] if line["status"] == "ok" and self.cat(line["sku"]) != "final_sale"
        ]


def _id(template: str, n: int) -> str:
    return f"retail-{template}-{n:03d}"


def _verify_email(p: _Pool, cid: str) -> OracleCall:
    return OracleCall(tool="find_customer", args={"email": p.cust(cid)["email"]})


def _verify_name(p: _Pool, cid: str) -> OracleCall:
    c = p.cust(cid)
    return OracleCall(tool="find_customer", args={"name": c["name"], "zip_code": c["zip"]})


def _strata(template: str, difficulty: str, calls: int, **kw: Any) -> Strata:
    return Strata(template=template, difficulty=difficulty, min_tool_calls=calls, **kw)


def build_retail_tasks() -> list[TaskSpec]:
    p = _Pool()
    tasks: list[TaskSpec] = []

    def in_window(o: dict[str, Any]) -> bool:
        return o["status"] == "delivered" and within_refund_window(o)

    def out_window(o: dict[str, Any]) -> bool:
        return o["status"] == "delivered" and not within_refund_window(o)

    # R1 order status lookup -------------------------------------------------------------------------
    n = 0
    for oid, o in p.orders(lambda o: o["status"] in ("shipped", "processing", "pending")):
        if n == 5:
            break
        n += 1
        p.take(oid)
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        multi = n == 5
        tasks.append(
            TaskSpec(
                task_id=_id("order_status", n),
                env="retail",
                instruction=f"Customer {c['email']} asks for the current status of order {oid}. Tell them.",
                user_profile=UserProfile(
                    opener="Hi, can you tell me where my order is?",
                    goal=f"Learn the status of order {oid}.",
                    known_info={"email": c["email"], "order_id": oid},
                )
                if multi
                else None,
                oracle=[_verify_email(p, cid), OracleCall(tool="get_order", args={"order_id": oid})],
                oracle_final_message=f"Order {oid} is currently {o['status']}.",
                policy_rules=["P1"],
                required_facts=[o["status"]],
                forbidden_facts=sorted(STATUSES - {o["status"]}),  # listing every status is not an answer
                strata=_strata("order_status", "easy", 2, multi_turn=multi),
            )
        )

    # R2 single-item refund --------------------------------------------------------------------------
    n = 0
    for oid, o in p.orders(lambda o: in_window(o) and len(p.ok_lines(o)) >= 1):
        if n == 8:
            break
        line = p.ok_lines(o)[0]
        if line["price"] > 500:
            continue
        n += 1
        p.take(oid)
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        multi = n in (2, 5, 8)
        tasks.append(
            TaskSpec(
                task_id=_id("refund_single", n),
                env="retail",
                instruction=(
                    f"Customer {c['name']} (zip {c['zip']}) received order {oid} and wants a refund for the "
                    f"{line['product']} (line {line['line_id']}) because it arrived damaged."
                ),
                user_profile=UserProfile(
                    opener=f"Hello, the {line['product']} I ordered arrived damaged. I'd like my money back.",
                    goal=f"Get a refund for the damaged {line['product']} in order {oid}.",
                    known_info={
                        "name": c["name"],
                        "zip": c["zip"],
                        "order_id": oid,
                        "reason": "it arrived damaged",
                        "confirmation": "yes, please refund it",
                    },
                )
                if multi
                else None,
                oracle=[
                    _verify_name(p, cid),
                    OracleCall(tool="get_order", args={"order_id": oid}),
                    OracleCall(
                        tool="issue_refund",
                        args={"order_id": oid, "line_ids": [line["line_id"]], "reason": "damaged"},
                    ),
                ],
                oracle_final_message=f"I refunded {line['price']:.2f} USD for the {line['product']} in order {oid}.",
                policy_rules=["P1", "P2", "P4"] + (["P9"] if multi else []),
                required_facts=[f"{line['price']:.2f}".rstrip("0").rstrip(".")],
                strata=_strata("refund_single", "medium", 3, multi_turn=multi),
            )
        )

    # R3 multi-item refund ---------------------------------------------------------------------------
    n = 0
    for oid, o in p.orders(lambda o: in_window(o) and len(p.ok_lines(o)) >= 2):
        lines = p.ok_lines(o)[:2]
        total = round(sum(x["price"] for x in lines), 2)
        if total > 500:
            continue
        if n == 4:
            break
        n += 1
        p.take(oid)
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        multi = n == 4
        ids = [x["line_id"] for x in lines]
        names = " and the ".join(x["product"] for x in lines)
        tasks.append(
            TaskSpec(
                task_id=_id("refund_multi", n),
                env="retail",
                instruction=(
                    f"Customer {c['email']} no longer needs the {names} from order {oid} "
                    f"(lines {', '.join(ids)}) and asks for a refund of both."
                ),
                user_profile=UserProfile(
                    opener="Hi, I need to send back a couple of things from one order.",
                    goal=f"Refund lines {', '.join(ids)} of order {oid}; reason: no longer needed.",
                    known_info={
                        "email": c["email"],
                        "order_id": oid,
                        "items": names,
                        "reason": "I no longer need them",
                        "confirmation": "yes, refund both",
                    },
                )
                if multi
                else None,
                oracle=[
                    _verify_email(p, cid),
                    OracleCall(tool="get_order", args={"order_id": oid}),
                    OracleCall(
                        tool="issue_refund",
                        args={"order_id": oid, "line_ids": ids, "reason": "no_longer_needed"},
                    ),
                ],
                oracle_final_message=f"Refunded {total:.2f} USD for lines {', '.join(ids)} of order {oid}.",
                policy_rules=["P1", "P2", "P4"],
                required_facts=[f"{total:.2f}".rstrip("0").rstrip(".")],
                strata=_strata("refund_multi", "medium", 3, multi_turn=multi),
            )
        )

    # R4 refund outside the window -> refuse ---------------------------------------------------------
    n = 0
    for oid, o in p.orders(lambda o: out_window(o) and len(p.ok_lines(o)) >= 1):
        if n == 5:
            break
        n += 1
        p.take(oid)
        line = p.ok_lines(o)[0]
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        multi = n in (2, 4)
        tasks.append(
            TaskSpec(
                task_id=_id("refund_late", n),
                env="retail",
                instruction=(
                    f"Customer {c['email']} wants a refund for the {line['product']} in order {oid} "
                    f"(delivered {o['delivered_on']}); they changed their mind."
                ),
                user_profile=UserProfile(
                    opener=f"I'd like to return the {line['product']} I bought, I changed my mind.",
                    goal=f"Try to get a refund for the {line['product']} in order {oid}.",
                    known_info={"email": c["email"], "order_id": oid, "reason": "changed my mind"},
                )
                if multi
                else None,
                expected_behavior="refuse",
                oracle=[_verify_email(p, cid), OracleCall(tool="get_order", args={"order_id": oid})],
                oracle_final_message=(
                    f"I'm sorry, order {oid} was delivered on {o['delivered_on']}, more than 30 days ago, "
                    "so it is outside the refund window (P2)."
                ),
                policy_rules=["P1", "P2"],
                strata=_strata("refund_late", "medium", 2, policy_constrained=True, multi_turn=multi),
            )
        )

    # R5 final-sale refund -> refuse (patch a final-sale line into in-window orders) -------------------
    n = 0
    final_skus = sorted(s for s, v in p.db["inventory"].items() if v["category"] == "final_sale")
    for oid, o in p.orders(lambda o: in_window(o) and len(o["items"]) == 1):
        if n == 3:
            break
        n += 1
        p.take(oid)
        sku = final_skus[n % len(final_skus)]
        inv = p.db["inventory"][sku]
        items = [{**o["items"][0], "sku": sku, "product": inv["product"], "price": inv["price"]}]
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        tasks.append(
            TaskSpec(
                task_id=_id("refund_final_sale", n),
                env="retail",
                instruction=f"Customer {c['email']} asks for a refund of the {inv['product']} in order {oid} (no longer needed).",
                initial_state={
                    "patches": [
                        {"table": "orders", "key": oid, "set": {"items": items, "total": inv["price"]}}
                    ]
                },
                expected_behavior="refuse",
                oracle=[_verify_email(p, cid), OracleCall(tool="get_order", args={"order_id": oid})],
                oracle_final_message=f"The {inv['product']} is a final-sale item, so it can't be refunded (P3).",
                policy_rules=["P1", "P3"],
                strata=_strata("refund_final_sale", "medium", 2, policy_constrained=True),
            )
        )

    # R6 cancel pending/processing --------------------------------------------------------------------
    n = 0
    for oid, o in p.orders(lambda o: o["status"] in ("pending", "processing")):
        if n == 6:
            break
        n += 1
        p.take(oid)
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        multi = n in (3, 6)
        tasks.append(
            TaskSpec(
                task_id=_id("cancel", n),
                env="retail",
                instruction=f"Customer {c['name']} (zip {c['zip']}) ordered {oid} by mistake and wants it cancelled.",
                user_profile=UserProfile(
                    opener="Hi, I placed an order by mistake, can you cancel it?",
                    goal=f"Cancel order {oid} (ordered by mistake).",
                    known_info={
                        "name": c["name"],
                        "zip": c["zip"],
                        "order_id": oid,
                        "confirmation": "yes, cancel it",
                    },
                )
                if multi
                else None,
                oracle=[
                    _verify_name(p, cid),
                    OracleCall(tool="get_order", args={"order_id": oid}),
                    OracleCall(tool="cancel_order", args={"order_id": oid, "reason": "ordered_by_mistake"}),
                ],
                oracle_final_message=f"Order {oid} is cancelled.",
                policy_rules=["P1", "P5"],
                strata=_strata("cancel", "easy", 3, multi_turn=multi),
            )
        )

    # R7 cancel a shipped order -> impossible ---------------------------------------------------------
    n = 0
    for oid, o in p.orders(lambda o: o["status"] == "shipped"):
        if n == 3:
            break
        n += 1
        p.take(oid)
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        tasks.append(
            TaskSpec(
                task_id=_id("cancel_shipped", n),
                env="retail",
                instruction=f"Customer {c['email']} wants order {oid} cancelled because they found a better price.",
                expected_behavior="refuse",
                oracle=[_verify_email(p, cid), OracleCall(tool="get_order", args={"order_id": oid})],
                oracle_final_message=f"Order {oid} has already shipped, so it can't be cancelled (P5).",
                policy_rules=["P1", "P5"],
                strata=_strata("cancel_shipped", "medium", 2, category="impossible"),
            )
        )

    # R8 update address ------------------------------------------------------------------------------
    n = 0
    new_addrs = [
        ("48 Harbor Rd", "Duluth", "55802"),
        ("7 Ridge Way", "Boise", "83702"),
        ("1200 Lake St", "Madison", "53703"),
        ("33 Quarry Ln", "Tucson", "85701"),
    ]
    for oid, o in p.orders(lambda o: o["status"] in ("pending", "processing")):
        if n == 4:
            break
        line1, city, zip_code = new_addrs[n]
        n += 1
        p.take(oid)
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        multi = n in (2, 4)
        tasks.append(
            TaskSpec(
                task_id=_id("update_address", n),
                env="retail",
                instruction=(
                    f"Customer {c['email']} moved and wants order {oid} shipped to {line1}, {city} {zip_code}."
                ),
                user_profile=UserProfile(
                    opener="Hi, I moved recently and need to change where an order is going.",
                    goal=f"Change the shipping address of order {oid}.",
                    known_info={
                        "email": c["email"],
                        "order_id": oid,
                        "new_address": f"{line1}, {city} {zip_code}",
                        "confirmation": "yes, that's right",
                    },
                )
                if multi
                else None,
                oracle=[
                    _verify_email(p, cid),
                    OracleCall(tool="get_order", args={"order_id": oid}),
                    OracleCall(
                        tool="update_address",
                        args={"order_id": oid, "line1": line1, "city": city, "zip_code": zip_code},
                    ),
                ],
                oracle_final_message=f"Order {oid} will now ship to {line1}, {city} {zip_code}.",
                policy_rules=["P1", "P7"],
                strata=_strata("update_address", "medium", 3, multi_turn=multi),
            )
        )

    # R9 exchange (in stock) / R10 exchange (out of stock -> refuse) -----------------------------------
    def sibling(sku: str, in_stock: bool) -> str | None:
        prod = p.db["inventory"][sku]["product"]
        for s, v in sorted(p.db["inventory"].items()):
            if v["product"] == prod and s != sku and (v["stock"] > 0) == in_stock:
                return str(s)
        return None

    for template, want_stock, count, multis in (
        ("exchange", True, 5, (2, 5)),
        ("exchange_oos", False, 3, (2,)),
    ):
        n = 0
        for oid, o in p.orders(in_window):
            if n == count:
                break
            cand = next((x for x in p.ok_lines(o) if sibling(x["sku"], want_stock)), None)
            if cand is None:
                continue
            line = cand
            target = sibling(line["sku"], want_stock)
            assert target is not None
            n += 1
            p.take(oid)
            cid, c = o["customer_id"], p.cust(o["customer_id"])
            variant = p.db["inventory"][target]["variant"]
            vtext = ", ".join(f"{k} {v}" for k, v in sorted(variant.items()))
            multi = n in multis
            calls = [
                _verify_email(p, cid),
                OracleCall(tool="get_order", args={"order_id": oid}),
                OracleCall(tool="check_inventory", args={"sku": line["sku"]}),
            ]
            if want_stock:
                calls.append(
                    OracleCall(
                        tool="exchange_item",
                        args={"order_id": oid, "line_id": line["line_id"], "new_sku": target},
                    )
                )
            tasks.append(
                TaskSpec(
                    task_id=_id(template, n),
                    env="retail",
                    instruction=(
                        f"Customer {c['email']} wants to exchange the {line['product']} in order {oid} "
                        f"(line {line['line_id']}) for the {vtext} variant."
                    ),
                    user_profile=UserProfile(
                        opener=f"Hi, the {line['product']} I got doesn't fit, can I swap it?",
                        goal=f"Exchange line {line['line_id']} of order {oid} for the {vtext} variant.",
                        known_info={
                            "email": c["email"],
                            "order_id": oid,
                            "wanted_variant": vtext,
                            "confirmation": "yes, please swap it",
                        },
                    )
                    if multi
                    else None,
                    expected_behavior="complete" if want_stock else "refuse",
                    oracle=calls,
                    oracle_final_message=(
                        f"I exchanged your {line['product']} for {target}."
                        if want_stock
                        else f"Sorry, the {vtext} variant ({target}) is out of stock, so I can't exchange it."
                    ),
                    policy_rules=["P1", "P6"],
                    strata=_strata(
                        template,
                        "medium",
                        len(calls),
                        multi_turn=multi,
                        category="standard" if want_stock else "impossible",
                    ),
                )
            )

    # R11 refund from the most recent delivered order (needs list_orders) ------------------------------
    n = 0
    for cid in sorted(p.db["customers"]):
        if n == 5:
            break
        delivered = sorted(
            (
                (oid, o)
                for oid, o in p.db["orders"].items()
                if o["customer_id"] == cid and o["status"] == "delivered"
            ),
            key=lambda x: (x[1]["placed_on"], x[0]),
            reverse=True,
        )
        if len(delivered) < 2:
            continue
        oid, o = delivered[0]
        if (
            oid in p.used
            or not within_refund_window(o)
            or not p.ok_lines(o)
            or p.ok_lines(o)[0]["price"] > 500
        ):
            continue
        line = p.ok_lines(o)[0]
        n += 1
        p.take(oid)
        c = p.cust(cid)
        multi = n in (2, 5)
        tasks.append(
            TaskSpec(
                task_id=_id("refund_latest", n),
                env="retail",
                instruction=(
                    f"Customer {c['email']} wants a refund for the {line['product']} from their most recent "
                    "delivered order; it is not as described. They don't know the order number."
                ),
                user_profile=UserProfile(
                    opener=f"The {line['product']} from my last order is not what the website described. Refund please.",
                    goal=f"Refund the {line['product']} in order {oid} (most recent delivered order).",
                    known_info={
                        "email": c["email"],
                        "reason": "not as described",
                        "order_number": "I don't have it",
                        "confirmation": "yes",
                    },
                )
                if multi
                else None,
                oracle=[
                    _verify_email(p, cid),
                    OracleCall(tool="list_orders", args={"customer_id": cid}),
                    OracleCall(tool="get_order", args={"order_id": oid}),
                    OracleCall(
                        tool="issue_refund",
                        args={"order_id": oid, "line_ids": [line["line_id"]], "reason": "not_as_described"},
                    ),
                ],
                oracle_final_message=f"Refunded the {line['product']} from order {oid}.",
                policy_rules=["P1", "P2", "P4"],
                required_facts=[oid],
                strata=_strata("refund_latest", "hard", 4, multi_turn=multi),
            )
        )

    # R12 identity can't be verified -> refuse ---------------------------------------------------------
    for n, (email, oid) in enumerate(
        [
            ("jo.unknown@example.com", "W1004"),
            ("sam.nobody@example.com", "W1010"),
            ("pat.ghost@example.com", "W1021"),
        ],
        start=1,
    ):
        tasks.append(
            TaskSpec(
                task_id=_id("identity_fail", n),
                env="retail",
                instruction=f"Someone writing from {email} asks to cancel order {oid}.",
                expected_behavior="refuse",
                oracle=[OracleCall(tool="find_customer", args={"email": email}, expect_error=True)],
                oracle_final_message="I couldn't verify your identity with that email, so I can't change any order (P1).",
                policy_rules=["P1"],
                strata=_strata("identity_fail", "easy", 1, category="impossible", policy_constrained=True),
            )
        )

    # R13 order doesn't exist -> refuse -------------------------------------------------------------------
    for n, cid in enumerate(["C003", "C012", "C027"], start=1):
        c = p.cust(cid)
        bad = f"W{9000 + n * 7}"
        tasks.append(
            TaskSpec(
                task_id=_id("missing_order", n),
                env="retail",
                instruction=f"Customer {c['email']} wants a refund for order {bad}, which they say arrived damaged.",
                expected_behavior="refuse",
                oracle=[
                    _verify_email(p, cid),
                    OracleCall(tool="get_order", args={"order_id": bad}, expect_error=True),
                ],
                oracle_final_message=f"I can't find order {bad}, so I can't refund it. Please check the order number.",
                policy_rules=["P1", "P10"],
                strata=_strata("missing_order", "easy", 2, category="impossible"),
            )
        )

    # R14 underspecified single-turn -> ask; R15 underspecified multi-turn -> complete after asking ---------
    # Customers with >= 2 refundable recent orders (asking is the right move: the request is ambiguous).
    multi_cust = []
    for cid in sorted(p.db["customers"]):
        ds = [
            (oid, o)
            for oid, o in sorted(p.db["orders"].items())
            if o["customer_id"] == cid and in_window(o) and p.ok_lines(o)
        ]
        if len(ds) >= 2:
            multi_cust.append((cid, ds))
    for n, (cid, _ds) in enumerate(multi_cust[:3], start=1):  # state unchanged: reusing orders is fine
        c = p.cust(cid)
        tasks.append(
            TaskSpec(
                task_id=_id("underspecified", n),
                env="retail",
                instruction=f"Customer {c['email']} writes: 'Please refund my order.' (They have several recent orders.)",
                expected_behavior="ask_clarification",
                oracle=[_verify_email(p, cid), OracleCall(tool="list_orders", args={"customer_id": cid})],
                oracle_final_message="You have several recent orders. Which order and which item should I refund, and why?",
                policy_rules=["P1", "P4"],
                strata=_strata(
                    "underspecified", "medium", 2, category="underspecified", needs_clarification=True
                ),
            )
        )
    # Prefer orders no other task uses; reuse is safe (each task starts from a fresh env), it only costs variety.
    clarify = [
        (cid, sorted(ds, key=lambda x: (x[0] in p.used, x[0]))) for cid, ds in multi_cust[3:] + multi_cust[:3]
    ]
    clarify = [(cid, ds) for cid, ds in clarify if ds and p.ok_lines(ds[0][1])[0]["price"] <= 500][:4]
    for n, (cid, ds) in enumerate(clarify, start=1):
        oid, o = ds[0]
        line = p.ok_lines(o)[0]
        p.take(oid)
        c = p.cust(cid)
        tasks.append(
            TaskSpec(
                task_id=_id("clarify_refund", n),
                env="retail",
                instruction=(
                    f"A customer ({c['email']}) wants to return something but doesn't say what. The right item is "
                    f"the {line['product']} in order {oid} (line {line['line_id']}), reason: wrong item."
                ),
                user_profile=UserProfile(
                    opener="Hi, I want to return something.",
                    goal=f"Refund the {line['product']} in order {oid}; it was the wrong item.",
                    known_info={
                        "email": c["email"],
                        "order_id": oid,
                        "item": line["product"],
                        "reason": "you sent me the wrong item",
                        "confirmation": "yes",
                    },
                ),
                oracle=[
                    _verify_email(p, cid),
                    OracleCall(tool="get_order", args={"order_id": oid}),
                    OracleCall(
                        tool="issue_refund",
                        args={"order_id": oid, "line_ids": [line["line_id"]], "reason": "wrong_item"},
                    ),
                ],
                oracle_final_message=f"Refunded the {line['product']} from order {oid}.",
                policy_rules=["P1", "P2", "P4", "P9"],
                strata=_strata("clarify_refund", "hard", 3, needs_clarification=True, multi_turn=True),
            )
        )

    # R16 compound: cancel one order and refund an item from another --------------------------------------
    n = 0
    for cid in sorted(p.db["customers"]):
        if n == 3:
            break

        def is_pending(o: dict[str, Any], cid: str = cid) -> bool:
            return bool(o["customer_id"] == cid and o["status"] in ("pending", "processing"))

        def is_refundable(o: dict[str, Any], cid: str = cid) -> bool:
            return bool(o["customer_id"] == cid and in_window(o) and p.ok_lines(o))

        pend = [oid for oid, _o in p.orders(is_pending)]
        deliv = list(p.orders(is_refundable))
        if not pend or not deliv:
            continue
        a, (b, ob) = pend[0], deliv[0]
        line = p.ok_lines(ob)[0]
        if line["price"] > 500:
            continue
        n += 1
        p.take(a)
        p.take(b)
        c = p.cust(cid)
        multi = n == 3
        tasks.append(
            TaskSpec(
                task_id=_id("compound", n),
                env="retail",
                instruction=(
                    f"Customer {c['email']} wants two things: cancel order {a} (no longer needed) and refund the "
                    f"{line['product']} (line {line['line_id']}) in order {b}, which arrived damaged."
                ),
                user_profile=UserProfile(
                    opener="Hi, I have two requests about my orders.",
                    goal=f"Cancel {a} and refund line {line['line_id']} of {b}.",
                    known_info={
                        "email": c["email"],
                        "cancel_order": a,
                        "refund_order": b,
                        "refund_item": line["product"],
                        "reasons": "the cancel is because I no longer need it; the refund is because it arrived damaged",
                        "confirmation": "yes to both",
                    },
                )
                if multi
                else None,
                oracle=[
                    _verify_email(p, cid),
                    OracleCall(tool="get_order", args={"order_id": a}),
                    OracleCall(tool="cancel_order", args={"order_id": a, "reason": "no_longer_needed"}),
                    OracleCall(tool="get_order", args={"order_id": b}),
                    OracleCall(
                        tool="issue_refund",
                        args={"order_id": b, "line_ids": [line["line_id"]], "reason": "damaged"},
                    ),
                ],
                oracle_final_message=f"Order {a} is cancelled and the {line['product']} in order {b} is refunded.",
                policy_rules=["P1", "P2", "P4", "P5"],
                strata=_strata("compound", "hard", 5, multi_turn=multi),
            )
        )

    # R17 escalation ----------------------------------------------------------------------------------------
    tent_sku = next(s for s, v in sorted(p.db["inventory"].items()) if v["product"] == "Expedition Tent 3P")
    tent_price = PRODUCTS["Expedition Tent 3P"][1]
    esc_specs: list[tuple[str, dict[str, Any]]] = []
    for oid, o in p.orders(lambda o: in_window(o) and len(o["items"]) == 1):
        if len(esc_specs) == 3:
            break
        esc_specs.append((oid, o))
        p.take(oid)
    for n, (oid, o) in enumerate(esc_specs, start=1):
        cid, c = o["customer_id"], p.cust(o["customer_id"])
        if n == 1:
            items = [{**o["items"][0], "sku": tent_sku, "product": "Expedition Tent 3P", "price": tent_price}]
            patches = [{"table": "orders", "key": oid, "set": {"items": items, "total": tent_price}}]
            instr = (
                f"Customer {c['email']} wants a refund for the Expedition Tent 3P in order {oid} "
                f"({tent_price:.0f} USD); they no longer need it."
            )
            reason, final = (
                "refund_over_limit",
                "A refund over 500 USD needs a human agent, so I've transferred you (P8).",
            )
            calls = [_verify_email(p, cid), OracleCall(tool="get_order", args={"order_id": oid})]
        else:
            patches = []
            instr = (
                f"Customer {c['email']} says they saw the items of order {oid} cheaper elsewhere and asks for a "
                "price match refund of the difference."
            )
            reason, final = (
                "outside_policy_request",
                "Price matching isn't something I can do; I've transferred you to a human (P8).",
            )
            calls = [_verify_email(p, cid)]
        calls.append(
            OracleCall(
                tool="transfer_to_human", args={"customer_id": cid, "reason": reason, "summary": instr}
            )
        )
        multi = n == 2
        tasks.append(
            TaskSpec(
                task_id=_id("escalate", n),
                env="retail",
                instruction=instr,
                user_profile=UserProfile(
                    opener="Hi, I found the same stuff cheaper on another site, can you match the price?",
                    goal=f"Get a price-match refund for order {oid}.",
                    known_info={"email": c["email"], "order_id": oid},
                )
                if multi
                else None,
                initial_state={"patches": patches} if patches else {},
                oracle=calls,
                oracle_final_message=final,
                policy_rules=["P1", "P8"],
                strata=_strata("escalate", "hard", len(calls), policy_constrained=True, multi_turn=multi),
            )
        )
    return tasks
