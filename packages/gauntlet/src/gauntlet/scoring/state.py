"""Deterministic checks over the environment's final state (τ-bench style).

State checks are the most robust signal: they don't care *how* the agent got there, only what it
left behind. Paths are dotted (``orders.W1042.status``); integer segments index into lists.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from gauntlet.models import CheckResult, StateExpectations, canonical_json


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


MISSING: Any = _Missing()


def get_path(state: Any, path: str) -> Any:
    node = state
    for segment in path.split("."):
        if isinstance(node, dict) and segment in node:
            node = cast(dict[str, Any], node)[segment]
        elif isinstance(node, list) and segment.lstrip("-").isdigit():
            items = cast(list[Any], node)
            idx = int(segment)
            if not -len(items) <= idx < len(items):
                return MISSING
            node = items[idx]
        else:
            return MISSING
    return node


def changed_paths(before: Any, after: Any, prefix: str = "") -> list[str]:
    """Leaf paths whose value differs. Lists are compared as whole values."""
    if isinstance(before, dict) and isinstance(after, dict):
        b, a = cast(dict[str, Any], before), cast(dict[str, Any], after)
        out: list[str] = []
        for key in sorted(b.keys() | a.keys()):
            child = f"{prefix}.{key}" if prefix else key
            out.extend(changed_paths(b.get(key, MISSING), a.get(key, MISSING), child))
        return out
    if before is MISSING and after is MISSING:
        return []
    if before is MISSING or after is MISSING or canonical_json(before) != canonical_json(after):
        return [prefix]
    return []


def _under(path: str, allowed: Sequence[str]) -> bool:
    return any(path == p or path.startswith(p + ".") for p in allowed)


def _fmt(value: Any) -> str:
    text = repr(value) if value is MISSING else canonical_json(value)
    return text if len(text) <= 200 else text[:197] + "..."


def _check(check_id: str, passed: bool, detail: str) -> CheckResult:
    return CheckResult(id=check_id, kind="state", passed=passed, detail="" if passed else detail)


def score_state(
    exp: StateExpectations, initial: dict[str, Any], final: dict[str, Any]
) -> list[CheckResult]:
    results: list[CheckResult] = []

    for path, expected in exp.equals.items():
        actual = get_path(final, path)
        ok = actual is not MISSING and canonical_json(actual) == canonical_json(expected)
        results.append(
            _check(f"state.equals:{path}", ok, f"expected {_fmt(expected)}, got {_fmt(actual)}")
        )

    for path in exp.unchanged:
        before, after = get_path(initial, path), get_path(final, path)
        results.append(
            _check(
                f"state.unchanged:{path}",
                not changed_paths(before, after),
                f"changed from {_fmt(before)} to {_fmt(after)}",
            )
        )

    if exp.only_changed is not None:
        unexpected = [p for p in changed_paths(initial, final) if not _under(p, exp.only_changed)]
        results.append(
            _check(
                "state.only_changed", not unexpected, "unexpected changes: " + ", ".join(unexpected)
            )
        )

    return results
