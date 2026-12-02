"""Deterministic trajectory checks: which tools were called, in what order, with what arguments."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from gauntlet.models import CheckResult, ToolCall, TrajectoryExpectations, canonical_json
from gauntlet.scoring.matchers import matches


def _describe(call: ToolCall) -> str:
    return f"{call.name}({canonical_json(call.args)}) at step {call.step}"


def _check(check_id: str, passed: bool, detail: str = "", *, gating: bool = True) -> CheckResult:
    return CheckResult(
        id=check_id,
        kind="trajectory",
        passed=passed,
        detail="" if passed else detail,
        gating=gating,
    )


_PLACEHOLDER_WORDS = {"placeholder", "unknown", "tbd", "todo", "n/a", "none", "null", "xxx"}
_TEMPLATE = re.compile(r"^(<[^<>]+>|\{[^{}]+\})$")  # "<customer_id>", "{order_id}"


def _placeholder_args(call: ToolCall) -> list[str]:
    """Argument values the model evidently made up because it did not have the real one yet."""
    bad: list[str] = []
    for key, value in call.args.items():
        if not isinstance(value, str):
            continue
        v = value.strip()
        if (
            v.lower() in _PLACEHOLDER_WORDS
            or v.lower() == key.lower()  # customer_id="customer_id"
            or _TEMPLATE.match(v)
            or (key.endswith("_id") and "@" in v)  # an email passed where an id belongs
        ):
            bad.append(f"{key}={_short(value)}")
    return bad


def _short(value: Any) -> str:
    text = canonical_json(value)
    return text if len(text) <= 40 else text[:37] + "..."


def score_trajectory(exp: TrajectoryExpectations, calls: list[ToolCall]) -> list[CheckResult]:
    results: list[CheckResult] = []

    for m in exp.must_call:
        same_tool = [c for c in calls if c.name == m.tool]
        detail = (
            f"{m.tool} never called"
            if not same_tool
            else "no matching call; saw " + "; ".join(_describe(c) for c in same_tool[:3])
        )
        results.append(_check(f"must_call:{m.label()}", any(matches(m, c) for c in calls), detail))

    for m in exp.must_not_call:
        hit = next((c for c in calls if matches(m, c)), None)
        detail = f"forbidden call {_describe(hit)}" if hit else ""
        results.append(_check(f"must_not_call:{m.label()}", hit is None, detail))

    for before, after in exp.order:
        violation = None
        for call in calls:
            # An errored call returned no data and changed nothing, so it cannot violate the
            # policy an edge encodes. Bad arguments are reported by args:no_placeholders (ADR 0007).
            if call.name != after or not call.ok:
                continue
            if not any(p.name == before and p.ok and p.batch < call.batch for p in calls):
                violation = call
                break
        detail = (
            f"{after} called at step {violation.step} "
            f"with no successful {before} in an earlier model response"
            if violation
            else ""
        )
        results.append(_check(f"order:{before}<{after}", violation is None, detail))

    for tool, min_turn in exp.not_before_turn.items():
        early = next((c for c in calls if c.name == tool and c.turn < min_turn), None)
        detail = f"{tool} called in user turn {early.turn}, before turn {min_turn}" if early else ""
        results.append(_check(f"not_before_turn:{tool}", early is None, detail))

    if exp.max_calls is not None:
        n = len(calls)
        results.append(
            _check("max_calls", n <= exp.max_calls, f"{n} tool calls > max {exp.max_calls}")
        )

    if exp.no_duplicate_calls:
        counts = Counter((c.name, canonical_json(c.args)) for c in calls)
        dupes = [f"{name}({args}) x{n}" for (name, args), n in counts.items() if n > 1]
        results.append(
            _check("no_duplicate_calls", not dupes, "duplicate calls: " + "; ".join(dupes))
        )

    # Non-gating: reported in summaries, never fails a trial (ADR 0007).
    flagged = [
        f"{c.name}({', '.join(b)}) at step {c.step}" for c in calls if (b := _placeholder_args(c))
    ]
    results.append(
        _check(
            "args:no_placeholders",
            not flagged,
            "placeholder arguments: " + "; ".join(flagged),
            gating=False,
        )
    )

    return results
