from typing import Any

from gauntlet.models import StateExpectations
from gauntlet.scoring.state import MISSING, changed_paths, get_path, score_state

BEFORE: dict[str, Any] = {
    "orders": {
        "W1": {"status": "pending", "refunds": [], "address": {"zip": "01"}},
        "W2": {"status": "delivered", "refunds": []},
    }
}


def after(**patch: Any) -> dict[str, Any]:
    import copy

    state = copy.deepcopy(BEFORE)
    for path, value in patch.items():
        node = state
        *parents, leaf = path.split("__")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return state


def test_get_path() -> None:
    state = {"a": {"b": [{"c": 1}]}}
    assert get_path(state, "a.b.0.c") == 1
    assert get_path(state, "a.b.-1.c") == 1
    assert get_path(state, "a.b.1.c") is MISSING
    assert get_path(state, "a.x") is MISSING


def test_changed_paths_reports_leaves_and_treats_lists_as_values() -> None:
    final = after(orders__W1__status="cancelled", orders__W2__refunds=[{"amount": 1}])
    assert changed_paths(BEFORE, final) == ["orders.W1.status", "orders.W2.refunds"]
    assert changed_paths(BEFORE, BEFORE) == []


def test_changed_paths_detects_added_and_removed_keys() -> None:
    assert changed_paths({"a": 1}, {"a": 1, "b": 2}) == ["b"]
    assert changed_paths({"a": 1, "b": 2}, {"a": 1}) == ["b"]


def test_only_changed_allows_subpaths_but_not_siblings() -> None:
    final = after(orders__W1__address={"zip": "99"})
    ok = score_state(StateExpectations(only_changed=["orders.W1.address"]), BEFORE, final)
    assert ok[0].passed
    bad = score_state(StateExpectations(only_changed=["orders.W1.status"]), BEFORE, final)
    assert not bad[0].passed
    assert "orders.W1.address.zip" in bad[0].detail
    # prefix match is per segment: "orders.W1" must not allow "orders.W10"
    w10 = {"orders": {**BEFORE["orders"], "W10": {"status": "new"}}}
    assert not score_state(StateExpectations(only_changed=["orders.W1"]), BEFORE, w10)[0].passed


def test_empty_only_changed_means_nothing_may_change() -> None:
    assert score_state(StateExpectations(only_changed=[]), BEFORE, BEFORE)[0].passed
    final = after(orders__W2__status="cancelled")
    assert not score_state(StateExpectations(only_changed=[]), BEFORE, final)[0].passed


def test_equals_and_unchanged() -> None:
    final = after(orders__W1__status="cancelled")
    exp = StateExpectations(
        equals={"orders.W1.status": "cancelled", "orders.W9.status": "x"},
        unchanged=["orders.W2", "orders.W1"],
    )
    results = {r.id: r for r in score_state(exp, BEFORE, final)}
    assert results["state.equals:orders.W1.status"].passed
    assert not results["state.equals:orders.W9.status"].passed
    assert "<missing>" in results["state.equals:orders.W9.status"].detail
    assert results["state.unchanged:orders.W2"].passed
    assert not results["state.unchanged:orders.W1"].passed
