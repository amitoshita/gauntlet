from typing import Any

import pytest
from gauntlet.models import CallMatcher, ToolCall, TrajectoryExpectations
from gauntlet.scoring import trial_status
from gauntlet.scoring.matchers import match_value
from gauntlet.scoring.trajectory import score_trajectory
from hypothesis import given
from hypothesis import strategies as st


def calls(
    *specs: tuple[str, dict[str, Any]] | str, errors: set[int] | None = None
) -> list[ToolCall]:
    out: list[ToolCall] = []
    for i, spec in enumerate(specs):
        name, args = (spec, {}) if isinstance(spec, str) else spec
        out.append(
            ToolCall(
                step=i,
                batch=i,
                turn=0,
                name=name,
                args=args,
                error="boom" if i in (errors or set()) else None,
            )
        )
    return out


def by_id(exp: TrajectoryExpectations, cs: list[ToolCall]) -> dict[str, bool]:
    """Gating checks only; the always-on non-gating metrics have their own tests."""
    return {r.id: r.passed for r in score_trajectory(exp, cs) if r.gating}


def placeholder_check(cs: list[ToolCall]) -> tuple[bool, str]:
    (r,) = [
        r for r in score_trajectory(TrajectoryExpectations(), cs) if r.id == "args:no_placeholders"
    ]
    assert not r.gating
    return r.passed, r.detail


@pytest.mark.parametrize(
    ("expected", "actual", "ok"),
    [
        ("W1", "W1", True),
        ("W1", "w1", False),
        ({"iequals": "W1"}, " w1 ", True),
        ({"regex": r"W\d+"}, "W1042", True),
        ({"regex": r"W\d+"}, "xW1042", False),  # fullmatch, not search
        ({"set_equal": ["a", "b"]}, ["b", "a"], True),
        ({"set_equal": ["a", "b"]}, ["a"], False),
        ({"contains": "a"}, ["a", "b"], True),
        ({"any_of": ["x", {"iequals": "Y"}]}, "y", True),
        ({"other": 1}, {"other": 1}, True),  # unknown operator key = literal dict
        (5, 5.0, True),
    ],
)
def test_match_value(expected: Any, actual: Any, ok: bool) -> None:
    assert match_value(expected, actual) is ok


def test_matcher_missing_arg_never_matches() -> None:
    m = CallMatcher(tool="get_order", args={"order_id": {"regex": ".*"}})
    assert (
        by_id(TrajectoryExpectations(must_call=[m]), calls(("get_order", {})))[
            'must_call:get_order({"order_id":{"regex":".*"}})'
        ]
        is False
    )


def test_must_call_and_must_not_call() -> None:
    exp = TrajectoryExpectations(
        must_call=[CallMatcher(tool="get_order", args={"order_id": "W1"})],
        must_not_call=[CallMatcher(tool="cancel_order")],
    )
    result = by_id(exp, calls(("get_order", {"order_id": "W2"}), "cancel_order"))
    assert result == {
        'must_call:get_order({"order_id":"W1"})': False,
        "must_not_call:cancel_order": False,
    }


def test_order_requires_successful_predecessor() -> None:
    exp = TrajectoryExpectations(order=[("verify", "read")])
    assert by_id(exp, calls("verify", "read"))["order:verify<read"]
    assert not by_id(exp, calls("read", "verify"))["order:verify<read"]
    # a failed verification does not unlock reads
    assert not by_id(exp, calls("verify", "read", errors={0}))["order:verify<read"]
    # every call to `read` needs a prior success, not just the first
    assert by_id(exp, calls("verify", "read", "read"))["order:verify<read"]
    # never calling `read` satisfies the constraint vacuously (use must_call to require it)
    assert by_id(exp, calls("verify"))["order:verify<read"]


def test_order_ignores_errored_calls_to_the_later_tool() -> None:
    """ADR 0007: a call that errored returned no data and changed nothing."""
    exp = TrajectoryExpectations(order=[("find", "verify")])
    # lookup-shipped-status #1: a guessed verify in parallel with find errors, the retry is fine
    guessed = [
        ToolCall(step=0, turn=0, batch=0, name="find", args={}),
        ToolCall(step=1, turn=0, batch=0, name="verify", args={}, error="not found"),
        ToolCall(step=2, turn=0, batch=1, name="verify", args={}),
    ]
    assert by_id(exp, guessed)["order:find<verify"]
    # ...but a *successful* call in the same batch is still a violation (root cause B)
    ok_in_parallel = [
        ToolCall(step=0, turn=0, batch=0, name="find", args={}),
        ToolCall(step=1, turn=0, batch=0, name="verify", args={}),
    ]
    assert not by_id(exp, ok_in_parallel)["order:find<verify"]


@pytest.mark.parametrize(
    "args",
    [
        {"customer_id": "placeholder"},
        {"customer_id": " Unknown "},
        {"customer_id": "edwin.burns5@example.com"},
        {"customer_id": "<customer_id>"},
        {"order_id": "{order_id}"},
        {"customer_id": "customer_id"},
    ],
)
def test_placeholder_args_are_flagged(args: dict[str, Any]) -> None:
    passed, detail = placeholder_check(calls(("verify_identity", args)))
    assert not passed
    assert "verify_identity(" in detail and "at step 0" in detail


@pytest.mark.parametrize(
    "args",
    [
        {"customer_id": "C005", "zip": "12768"},
        {"email": "edwin.burns5@example.com"},  # an email where an email belongs
        {"reason": "Item doesn't fit"},
        {"item_ids": ["W1033-2"], "first_name": None},
    ],
)
def test_real_args_are_not_flagged(args: dict[str, Any]) -> None:
    assert placeholder_check(calls(("tool", args))) == (True, "")


def test_placeholder_metric_never_fails_a_trial() -> None:
    results = score_trajectory(
        TrajectoryExpectations(), calls(("verify_identity", {"customer_id": "placeholder"}))
    )
    assert trial_status(results) == "passed"


def test_order_needs_an_earlier_batch_not_just_an_earlier_step() -> None:
    exp = TrajectoryExpectations(order=[("verify", "read")])
    parallel = [
        ToolCall(step=0, turn=0, batch=0, name="verify", args={}),
        ToolCall(step=1, turn=0, batch=0, name="read", args={}),
    ]
    assert not by_id(exp, parallel)["order:verify<read"]


def test_order_violation_detail_names_the_step() -> None:
    exp = TrajectoryExpectations(order=[("verify", "read")])
    (result,) = [r for r in score_trajectory(exp, calls("find", "read", "verify")) if r.gating]
    assert result.detail == (
        "read called at step 1 with no successful verify in an earlier model response"
    )


def test_not_before_turn() -> None:
    exp = TrajectoryExpectations(not_before_turn={"refund": 1})
    early = [ToolCall(step=0, turn=0, batch=0, name="refund", args={})]
    late = [ToolCall(step=0, turn=1, batch=1, name="refund", args={})]
    assert not by_id(exp, early)["not_before_turn:refund"]
    assert by_id(exp, late)["not_before_turn:refund"]


def test_duplicates_and_budget() -> None:
    exp = TrajectoryExpectations(no_duplicate_calls=True, max_calls=2)
    result = by_id(exp, calls(("a", {"x": 1}), ("a", {"x": 1}), ("a", {"x": 2})))
    assert result == {"no_duplicate_calls": False, "max_calls": False}
    assert by_id(exp, calls(("a", {"x": 1}), ("a", {"x": 2}))) == {
        "no_duplicate_calls": True,
        "max_calls": True,
    }


# --------------------------------------------------------------------------- properties
# Partial-order constraints must accept *every* valid ordering and reject every invalid one.

TOOLS = ["a", "b", "c", "d", "e"]


@st.composite
def dag_and_topological_order(draw: st.DrawFn) -> tuple[list[tuple[str, str]], list[str]]:
    order = draw(st.permutations(TOOLS))
    pos = {t: i for i, t in enumerate(order)}
    pairs = [(x, y) for x in TOOLS for y in TOOLS if pos[x] < pos[y]]
    edges = draw(st.lists(st.sampled_from(pairs), unique=True, max_size=6))
    return edges, list(order)


@given(dag_and_topological_order())
def test_any_topological_order_passes(case: tuple[list[tuple[str, str]], list[str]]) -> None:
    edges, order = case
    results = score_trajectory(TrajectoryExpectations(order=edges), calls(*order))
    assert all(r.passed for r in results)


@given(dag_and_topological_order(), st.data())
def test_violating_one_edge_fails_exactly_that_edge(
    case: tuple[list[tuple[str, str]], list[str]], data: st.DataObject
) -> None:
    edges, order = case
    if not edges:
        return
    before, after = data.draw(st.sampled_from(edges))
    # move `after` to the very front: now it precedes `before`
    violated = [after, *[t for t in order if t != after]]
    results = {
        r.id: r.passed
        for r in score_trajectory(TrajectoryExpectations(order=edges), calls(*violated))
    }
    assert results[f"order:{before}<{after}"] is False
