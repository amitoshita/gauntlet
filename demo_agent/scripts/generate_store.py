"""Generate the synthetic store used by every eval trial.

Run once; the output (src/shopassist/data/store.json) is committed so that trials never depend on
Faker's version. The store's clock is fixed: all dates are relative to TODAY, so the 30-day refund
cases behave identically next year.

    uv run python demo_agent/scripts/generate_store.py
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

from faker import Faker

SEED = 7
TODAY = date(2026, 6, 15)
N_CUSTOMERS = 25
OUT = Path(__file__).resolve().parents[1] / "src" / "shopassist" / "data" / "store.json"

CATALOG = [
    ("Trail Running Shoes", 12_999),
    ("Merino Wool Socks (3-pack)", 2_499),
    ("Insulated Water Bottle", 3_499),
    ("Packable Rain Jacket", 15_900),
    ("Wireless Earbuds", 8_999),
    ("Yoga Mat", 4_200),
    ("Ceramic Pour-Over Set", 5_650),
    ("Cast Iron Skillet 10in", 3_999),
    ("Desk Lamp", 6_499),
    ("Mechanical Keyboard", 11_900),
    ("Phone Case", 1_999),
    ("Backpack 28L", 9_800),
    ("Bluetooth Speaker", 7_450),
    ("Hiking Poles (pair)", 8_400),
    ("Cotton Hoodie", 5_500),
    ("Sunglasses", 6_900),
]


def main() -> None:
    fake = Faker("en_US")
    Faker.seed(SEED)
    rng = random.Random(SEED)

    customers: dict[str, dict[str, object]] = {}
    orders: dict[str, dict[str, object]] = {}
    order_no = 1001

    for n in range(1, N_CUSTOMERS + 1):
        cid = f"C{n:03d}"
        first, last = fake.first_name(), fake.last_name()
        address = {
            "street": fake.street_address(),
            "city": fake.city(),
            "state": fake.state_abbr(include_territories=False),
            "zip": fake.zipcode(),
        }
        customers[cid] = {
            "id": cid,
            "first_name": first,
            "last_name": last,
            "email": f"{first}.{last}{n}@example.com".lower(),
            "phone": f"555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}",
            "zip": address["zip"],
            "address": address,
        }
        card = f"card_{rng.randint(1000, 9999)}"

        for _ in range(rng.randint(1, 4)):
            oid = f"W{order_no}"
            order_no += 1
            status = rng.choices(
                ["pending", "shipped", "delivered", "cancelled"], weights=[20, 15, 55, 10]
            )[0]
            delivered = shipped = None
            if status == "pending":
                placed = TODAY - timedelta(days=rng.randint(0, 2))
            elif status == "shipped":
                placed = TODAY - timedelta(days=rng.randint(2, 5))
                shipped = placed + timedelta(days=1)
            elif status == "delivered":
                delivered = TODAY - timedelta(days=rng.randint(1, 60))
                placed = delivered - timedelta(days=5)
                shipped = placed + timedelta(days=1)
            else:
                placed = TODAY - timedelta(days=rng.randint(3, 40))
            products = rng.sample(CATALOG, k=rng.randint(1, 3))
            orders[oid] = {
                "id": oid,
                "customer_id": cid,
                "status": status,
                "items": [
                    {"id": f"{oid}-{i}", "name": name, "price_cents": price}
                    for i, (name, price) in enumerate(products, start=1)
                ],
                "placed_at": placed.isoformat(),
                "shipped_at": shipped.isoformat() if shipped else None,
                "delivered_at": delivered.isoformat() if delivered else None,
                "shipping_address": address,
                "payment_method": card,
                "cancel_reason": "customer request" if status == "cancelled" else None,
                "refunds": [],
            }

    OUT.write_text(
        json.dumps({"today": TODAY.isoformat(), "customers": customers, "orders": orders}, indent=2)
        + "\n"
    )
    print(f"wrote {len(customers)} customers, {len(orders)} orders -> {OUT}")


if __name__ == "__main__":
    main()
