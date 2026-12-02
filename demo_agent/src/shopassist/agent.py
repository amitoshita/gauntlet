"""The ShopAssist agent: Pydantic AI over the store's tools.

Tool docstrings are the tool descriptions the model sees, so they count as part of the prompt and
are included in the prompt hash (see ``prompt_hash``).
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from shopassist.store import ShopEnvironment

PROMPT_PATH = Path(__file__).parent / "prompts" / "system.md"

Ctx = RunContext[ShopEnvironment]


def _call(ctx: Ctx, tool: str, **args: Any) -> Any:
    return ctx.deps.invoke(tool, call_id=ctx.tool_call_id, **args)


def find_customer(
    ctx: Ctx,
    email: str | None = None,
    first_name: str | None = None,
    last_name: str | None = None,
    zip: str | None = None,
) -> Any:
    """Look up a customer account by email, or by first name + last name + zip code.

    Returns the customer_id. This does NOT verify identity.
    """
    return _call(
        ctx, "find_customer", email=email, first_name=first_name, last_name=last_name, zip=zip
    )


def verify_identity(ctx: Ctx, customer_id: str, zip: str, phone_last4: str) -> Any:
    """Verify the customer's identity with their billing zip code and last 4 phone digits."""
    return _call(ctx, "verify_identity", customer_id=customer_id, zip=zip, phone_last4=phone_last4)


def list_orders(ctx: Ctx, customer_id: str) -> Any:
    """List a customer's orders with status, date, total and item names."""
    return _call(ctx, "list_orders", customer_id=customer_id)


def get_order(ctx: Ctx, order_id: str) -> Any:
    """Get full details of an order, including items, status and days_since_delivery."""
    return _call(ctx, "get_order", order_id=order_id)


def update_shipping_address(
    ctx: Ctx, order_id: str, street: str, city: str, state: str, zip: str
) -> Any:
    """Change the shipping address of an order."""
    return _call(
        ctx,
        "update_shipping_address",
        order_id=order_id,
        street=street,
        city=city,
        state=state,
        zip=zip,
    )


def cancel_order(ctx: Ctx, order_id: str, reason: str) -> Any:
    """Cancel an order."""
    return _call(ctx, "cancel_order", order_id=order_id, reason=reason)


def request_refund(ctx: Ctx, order_id: str, item_ids: list[str], reason: str) -> Any:
    """Refund specific items of an order to the original payment method.

    item_ids look like 'W1042-1'.
    """
    return _call(ctx, "request_refund", order_id=order_id, item_ids=item_ids, reason=reason)


def transfer_to_human(ctx: Ctx, summary: str) -> Any:
    """Transfer the conversation to a human agent, with a short summary of the issue."""
    return _call(ctx, "transfer_to_human", summary=summary)


TOOLS = [
    find_customer,
    verify_identity,
    list_orders,
    get_order,
    update_shipping_address,
    cancel_order,
    request_refund,
    transfer_to_human,
]


def prompt_hash() -> str:
    """Hash of everything the model reads besides the conversation: instructions + tool specs."""
    h = hashlib.sha256(PROMPT_PATH.read_bytes())
    for tool in TOOLS:
        h.update(inspect.getsource(tool).encode())
    return h.hexdigest()[:16]


def build_agent(
    model: Model | str, model_settings: ModelSettings | None = None
) -> Agent[ShopEnvironment, str]:
    template = PROMPT_PATH.read_text()
    agent = Agent(
        model,
        deps_type=ShopEnvironment,
        tools=TOOLS,
        model_settings=model_settings,
        retries=2,
    )

    @agent.instructions
    def _instructions(ctx: Ctx) -> str:  # pyright: ignore[reportUnusedFunction]
        return template.replace("{{today}}", ctx.deps.data.today.isoformat())

    return agent
