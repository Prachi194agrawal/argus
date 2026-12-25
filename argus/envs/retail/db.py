"""Seeded synthetic database for the retail back-office environment.

Why this module exists: tasks need a realistic but fully synthetic shop (no real customer data, prompt §6)
whose contents are identical on every machine. ``generate_db(seed)`` builds it from fixed name lists and a
``random.Random(seed)``; the same seed always gives the same database, so a task's gold end state can be
computed once by running its oracle and then trusted.

The data is spread on purpose so every task template finds entities to use: orders in every status,
deliveries both inside and outside the 30-day refund window, final-sale items, and out-of-stock variants.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from typing import Any

from argus.envs.base import ENV_TODAY

TODAY = date.fromisoformat(ENV_TODAY)
REFUND_WINDOW_DAYS = 30

# product name -> (category, base price, {variant axis: options})
PRODUCTS: dict[str, tuple[str, float, dict[str, list[str]]]] = {
    "Trail Runner Shoe": ("footwear", 129.0, {"size": ["8", "9", "10", "11"], "color": ["black", "blue"]}),
    "Merino Crew Sock": ("apparel", 18.0, {"size": ["S", "M", "L"]}),
    "Rain Shell Jacket": ("apparel", 189.0, {"size": ["S", "M", "L", "XL"], "color": ["red", "green"]}),
    "Insulated Bottle": ("gear", 34.0, {"volume": ["500ml", "750ml"]}),
    "Headlamp 300": ("gear", 49.0, {"color": ["black", "orange"]}),
    "Day Pack 20L": ("bags", 79.0, {"color": ["grey", "navy", "olive"]}),
    "Down Vest": ("apparel", 159.0, {"size": ["S", "M", "L"]}),
    "Expedition Tent 3P": ("gear", 649.0, {"color": ["yellow"]}),
    "Clearance Beanie": ("final_sale", 12.0, {"color": ["black", "red"]}),
    "Gift Card 50": ("final_sale", 50.0, {"value": ["50"]}),
}

FIRST = [
    "Ava",
    "Liam",
    "Maya",
    "Noah",
    "Iris",
    "Omar",
    "Lena",
    "Ravi",
    "Zoe",
    "Kai",
    "Nora",
    "Ezra",
    "Mila",
    "Theo",
    "Aria",
    "Jonas",
    "Leah",
    "Arjun",
    "Sofia",
    "Hugo",
]
LAST = [
    "Okafor",
    "Lindqvist",
    "Tanaka",
    "Moreau",
    "Haddad",
    "Kowalski",
    "Brennan",
    "Castillo",
    "Varga",
    "Ndlovu",
    "Petrov",
    "Sato",
    "Quinn",
    "Albers",
    "Rossi",
]
CITIES = [
    ("Portland", "97201"),
    ("Denver", "80202"),
    ("Austin", "73301"),
    ("Boise", "83702"),
    ("Madison", "53703"),
    ("Burlington", "05401"),
    ("Tucson", "85701"),
    ("Duluth", "55802"),
]
STREETS = ["Alder St", "Birch Ave", "Cedar Ln", "Dogwood Rd", "Elm Ct", "Fir Way", "Juniper Pl", "Maple Dr"]


def sku_for(product: str, variant: dict[str, str]) -> str:
    prefix = "".join(w[0] for w in product.split()).upper()
    return "-".join([prefix, *(variant[k].upper().replace("ML", "") for k in sorted(variant))])


def _variants(axes: dict[str, list[str]]) -> list[dict[str, str]]:
    combos: list[dict[str, str]] = [{}]
    for axis in sorted(axes):
        combos = [{**c, axis: opt} for c in combos for opt in axes[axis]]
    return combos


def generate_db(seed: int = 2026, n_customers: int = 40, n_orders: int = 140) -> dict[str, Any]:
    rng = random.Random(seed)
    inventory: dict[str, Any] = {}
    for product, (category, price, axes) in PRODUCTS.items():
        for v in _variants(axes):
            sku = sku_for(product, v)
            inventory[sku] = {
                "product": product,
                "variant": v,
                "category": category,
                "price": price,
                "stock": rng.choice([0, 0, 3, 5, 8, 12]) if category != "final_sale" else 50,
            }

    customers: dict[str, Any] = {}
    used_names: set[str] = set()
    for i in range(1, n_customers + 1):
        while True:
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
            if name not in used_names:
                used_names.add(name)
                break
        city, zip_code = rng.choice(CITIES)
        cid = f"C{i:03d}"
        customers[cid] = {
            "name": name,
            "email": f"{name.lower().replace(' ', '.')}@example.com",
            "zip": zip_code,
            "address": {
                "line1": f"{rng.randint(10, 999)} {rng.choice(STREETS)}",
                "city": city,
                "zip": zip_code,
            },
        }

    skus = sorted(inventory)
    statuses = ["delivered"] * 6 + ["shipped", "processing", "pending", "cancelled"]
    orders: dict[str, Any] = {}
    for i in range(1, n_orders + 1):
        cid = f"C{rng.randint(1, n_customers):03d}"
        status = rng.choice(statuses)
        placed_days_ago = rng.randint(3, 75)
        placed = TODAY - timedelta(days=placed_days_ago)
        delivered = (
            (placed + timedelta(days=rng.randint(2, 6))).isoformat() if status == "delivered" else None
        )
        if delivered is not None and date.fromisoformat(delivered) >= TODAY:
            delivered = (TODAY - timedelta(days=1)).isoformat()
        lines = []
        for li in range(1, rng.choice([1, 1, 2, 2, 3]) + 1):
            sku = rng.choice(skus)
            lines.append(
                {
                    "line_id": f"L{li}",
                    "sku": sku,
                    "product": inventory[sku]["product"],
                    "price": inventory[sku]["price"],
                    "status": "ok",
                    "exchanged_to": None,
                }
            )
        oid = f"W{1000 + i}"
        orders[oid] = {
            "customer_id": cid,
            "status": status,
            "placed_on": placed.isoformat(),
            "delivered_on": delivered,
            "items": lines,
            "total": round(sum(line["price"] for line in lines), 2),
            "refunded_total": 0.0,
            "shipping_address": dict(customers[cid]["address"]),
            "cancel_reason": None,
        }
    return {
        "customers": customers,
        "orders": orders,
        "inventory": inventory,
        "refunds": {},
        "escalations": {},
    }


def days_since_delivery(order: dict[str, Any]) -> int | None:
    d = order.get("delivered_on")
    return None if d is None else (TODAY - date.fromisoformat(d)).days


def within_refund_window(order: dict[str, Any]) -> bool:
    days = days_since_delivery(order)
    return days is not None and days <= REFUND_WINDOW_DAYS
