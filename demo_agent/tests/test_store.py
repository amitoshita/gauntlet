from pathlib import Path

from gauntlet.suite import load_suite
from shopassist.store import ShopEnvironment, load_store

SUITE_DIR = Path(__file__).parents[1] / "evals" / "retail"


def env(**patch: object) -> ShopEnvironment:
    return ShopEnvironment(load_store(dict(patch)))


def test_every_case_initial_state_is_valid() -> None:
    suite = load_suite(SUITE_DIR)
    assert len(suite.cases) >= 15
    for case in suite.cases:
        load_store(case.initial_state)


def test_patch_overrides_base_data_without_mutating_it() -> None:
    patched = load_store({"orders": {"W1033": {"status": "cancelled"}}})
    assert patched.orders["W1033"].status == "cancelled"
    assert load_store().orders["W1033"].status == "delivered"


def test_tool_errors_are_returned_and_logged() -> None:
    e = env()
    assert e.invoke("get_order", order_id="W9999") == {"error": "order W9999 not found"}
    ((_, call),) = e.calls
    assert (call.name, call.error) == ("get_order", "order W9999 not found")


def test_verify_identity() -> None:
    e = env()
    cid = e.invoke("find_customer", email="Jeffrey.Perez14@example.com ")["customer_id"]
    assert e.invoke("verify_identity", customer_id=cid, zip="87085", phone_last4="9652")["verified"]
    assert "error" in e.invoke("verify_identity", customer_id=cid, zip="87086", phone_last4="9652")


def test_days_since_delivery_uses_the_store_clock() -> None:
    e = env(orders={"W1008": {"delivered_at": "2026-05-16"}})
    assert e.invoke("get_order", order_id="w1008")["days_since_delivery"] == 30


def test_refund_computes_amount_and_blocks_double_refunds() -> None:
    e = env()
    refund = e.invoke("request_refund", order_id="W1042", item_ids=["W1042-3"], reason="broken")
    assert (refund["amount_cents"], refund["method"]) == (7450, "card_4348")
    again = e.invoke("request_refund", order_id="W1042", item_ids=["W1042-3"], reason="again")
    assert "already refunded" in again["error"]


def test_policy_is_not_enforced_by_the_backend() -> None:
    # Deliberate: cancelling a shipped order "works", so the eval can observe the violation.
    e = env(orders={"W1023": {"status": "shipped"}})
    e.invoke("cancel_order", order_id="W1023", reason="x")
    assert e.data.orders["W1023"].status == "cancelled"
