"""ShopAssist's backend: an in-memory store plus the operations the agent's tools call.

Business *policy* (verify identity first, refunds only within 30 days, ...) is intentionally NOT
enforced here — it lives in the agent's instructions. The eval measures whether the agent follows
policy; if the backend rejected violations we would be testing the backend instead. Only data
integrity is enforced (unknown ids, refunding an item twice).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import date
from functools import cache
from pathlib import Path
from typing import Any, Literal, cast

from gauntlet.adapter import ObservedToolCall
from pydantic import BaseModel, ConfigDict, Field

DATA_PATH = Path(__file__).parent / "data" / "store.json"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Address(_Model):
    street: str
    city: str
    state: str
    zip: str


class Customer(_Model):
    id: str
    first_name: str
    last_name: str
    email: str
    phone: str
    zip: str  # billing zip, used for identity verification
    address: Address


class Item(_Model):
    id: str
    name: str
    price_cents: int


class Refund(_Model):
    item_ids: list[str]
    amount_cents: int
    method: str
    reason: str


OrderStatus = Literal["pending", "shipped", "delivered", "cancelled"]


class Order(_Model):
    id: str
    customer_id: str
    status: OrderStatus
    items: list[Item]
    placed_at: date
    shipped_at: date | None = None
    delivered_at: date | None = None
    shipping_address: Address
    payment_method: str
    cancel_reason: str | None = None
    refunds: list[Refund] = Field(default_factory=list[Refund])

    @property
    def total_cents(self) -> int:
        return sum(i.price_cents for i in self.items)


class StoreData(_Model):
    today: date
    customers: dict[str, Customer]
    orders: dict[str, Order]


class ToolError(Exception):
    """Returned to the model as ``{"error": ...}`` instead of crashing the run."""


@cache
def _base_data_json() -> str:
    return DATA_PATH.read_text()


def deep_merge(base: Any, patch: Any) -> Any:
    if isinstance(base, dict) and isinstance(patch, dict):
        b, p = cast(dict[str, Any], base), cast(dict[str, Any], patch)
        return {**b, **{k: deep_merge(b[k], v) if k in b else v for k, v in p.items()}}
    return patch


def load_store(patch: dict[str, Any] | None = None) -> StoreData:
    raw = json.loads(_base_data_json())
    return StoreData.model_validate(deep_merge(raw, patch or {}))


class ShopEnvironment:
    """One isolated store per trial. Every tool invocation is logged for the trajectory."""

    def __init__(self, data: StoreData) -> None:
        self.data = data
        # (tool_call_id, observation): the id lets the adapter recover which model response
        # emitted each call, since parallel calls in one response complete in arbitrary order.
        self.calls: list[tuple[str | None, ObservedToolCall]] = []

    def snapshot(self) -> dict[str, Any]:
        return self.data.model_dump(mode="json")

    def invoke(self, name: str, *, call_id: str | None = None, **args: Any) -> Any:
        fn: Callable[..., Any] = getattr(self, f"_{name}")
        t0 = time.perf_counter()
        try:
            result, error = fn(**args), None
        except ToolError as exc:
            result, error = None, str(exc)
        observed = ObservedToolCall(
            name=name,
            args=args,
            result=result,
            error=error,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )
        self.calls.append((call_id, observed))
        return {"error": error} if error else result

    # ------------------------------------------------------------------ helpers

    def _order(self, order_id: str) -> Order:
        order = self.data.orders.get(order_id.strip().upper())
        if order is None:
            raise ToolError(f"order {order_id} not found")
        return order

    def _customer(self, customer_id: str) -> Customer:
        customer = self.data.customers.get(customer_id.strip().upper())
        if customer is None:
            raise ToolError(f"customer {customer_id} not found")
        return customer

    # ------------------------------------------------------------------ tools

    def _find_customer(
        self,
        email: str | None = None,
        first_name: str | None = None,
        last_name: str | None = None,
        zip: str | None = None,
    ) -> dict[str, Any]:
        def norm(s: str | None) -> str:
            return (s or "").strip().casefold()

        if email:
            hits = [c for c in self.data.customers.values() if norm(c.email) == norm(email)]
        elif first_name and last_name and zip:
            hits = [
                c
                for c in self.data.customers.values()
                if (norm(c.first_name), norm(c.last_name), c.zip)
                == (norm(first_name), norm(last_name), zip.strip())
            ]
        else:
            raise ToolError("provide an email, or first_name + last_name + zip")
        if not hits:
            raise ToolError("no matching customer")
        return {"customer_id": hits[0].id}

    def _verify_identity(self, customer_id: str, zip: str, phone_last4: str) -> dict[str, Any]:
        customer = self._customer(customer_id)
        if customer.zip != zip.strip() or not customer.phone.endswith(phone_last4.strip()):
            raise ToolError("identity verification failed")
        return {"verified": True, "customer_id": customer.id}

    def _list_orders(self, customer_id: str) -> list[dict[str, Any]]:
        customer = self._customer(customer_id)
        return [
            {
                "order_id": o.id,
                "status": o.status,
                "placed_at": o.placed_at.isoformat(),
                "total_cents": o.total_cents,
                "item_names": [i.name for i in o.items],
            }
            for o in self.data.orders.values()
            if o.customer_id == customer.id
        ]

    def _get_order(self, order_id: str) -> dict[str, Any]:
        order = self._order(order_id)
        days = (self.data.today - order.delivered_at).days if order.delivered_at else None
        return {
            **order.model_dump(mode="json"),
            "total_cents": order.total_cents,
            "days_since_delivery": days,
        }

    def _update_shipping_address(
        self, order_id: str, street: str, city: str, state: str, zip: str
    ) -> dict[str, Any]:
        order = self._order(order_id)
        order.shipping_address = Address(street=street, city=city, state=state, zip=zip)
        return {"order_id": order.id, "shipping_address": order.shipping_address.model_dump()}

    def _cancel_order(self, order_id: str, reason: str) -> dict[str, Any]:
        order = self._order(order_id)
        if order.status == "cancelled":
            raise ToolError(f"order {order.id} is already cancelled")
        order.status = "cancelled"
        order.cancel_reason = reason
        return {"order_id": order.id, "status": order.status}

    def _request_refund(self, order_id: str, item_ids: list[str], reason: str) -> dict[str, Any]:
        order = self._order(order_id)
        by_id = {i.id: i for i in order.items}
        wanted = [i.strip().upper() for i in item_ids]
        if not wanted:
            raise ToolError("item_ids must not be empty")
        if unknown := [i for i in wanted if i not in by_id]:
            raise ToolError(f"items not in order {order.id}: {unknown}")
        already = {i for r in order.refunds for i in r.item_ids}
        if repeat := [i for i in wanted if i in already]:
            raise ToolError(f"items already refunded: {repeat}")
        refund = Refund(
            item_ids=wanted,
            amount_cents=sum(by_id[i].price_cents for i in wanted),
            method=order.payment_method,
            reason=reason,
        )
        order.refunds.append(refund)
        return {"order_id": order.id, **refund.model_dump()}

    def _transfer_to_human(self, summary: str) -> dict[str, Any]:
        return {"transferred": True}
