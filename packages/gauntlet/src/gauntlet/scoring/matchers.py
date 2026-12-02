"""Argument matchers used by trajectory expectations."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Any, cast

from gauntlet.models import CallMatcher, ToolCall, canonical_json

_MISSING = object()


def _as_list(value: Any) -> list[Any] | None:
    if isinstance(value, list | tuple):
        return list(cast(Sequence[Any], value))
    return None


def _regex(expected: Any, actual: Any) -> bool:
    return isinstance(actual, str) and re.fullmatch(str(expected), actual) is not None


def _iequals(expected: Any, actual: Any) -> bool:
    return isinstance(actual, str) and actual.strip().casefold() == str(expected).strip().casefold()


def _set_equal(expected: Any, actual: Any) -> bool:
    exp, act = _as_list(expected), _as_list(actual)
    if exp is None or act is None:
        return False
    return {canonical_json(v) for v in exp} == {canonical_json(v) for v in act}


def _contains(expected: Any, actual: Any) -> bool:
    if isinstance(actual, str):
        return str(expected) in actual
    act = _as_list(actual)
    return act is not None and any(match_value(expected, item) for item in act)


def _any_of(expected: Any, actual: Any) -> bool:
    options = _as_list(expected)
    return options is not None and any(match_value(opt, actual) for opt in options)


OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    "regex": _regex,
    "iequals": _iequals,
    "set_equal": _set_equal,
    "contains": _contains,
    "any_of": _any_of,
}


def match_value(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict) and len(cast(dict[str, Any], expected)) == 1:
        ((op, operand),) = cast(dict[str, Any], expected).items()
        if op in OPERATORS:
            return actual is not _MISSING and OPERATORS[op](operand, actual)
    return expected == actual


def matches(matcher: CallMatcher, call: ToolCall) -> bool:
    if call.name != matcher.tool:
        return False
    return all(match_value(exp, call.args.get(key, _MISSING)) for key, exp in matcher.args.items())
