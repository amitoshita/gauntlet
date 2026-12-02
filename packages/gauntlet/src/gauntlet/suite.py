"""Load a suite from disk.

Layout::

    <suite_dir>/suite.yaml      # name + optional `defaults` merged into every case
    <suite_dir>/cases/*.yaml    # each file holds a list of cases

Defaults merge recursively: dicts merge, lists concatenate (defaults first, de-duplicated),
scalars from the case win. Suite-wide policy rules (e.g. "verify identity before reading orders")
therefore live in one place, and a change to them changes every case hash.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import yaml

from gauntlet.models import Suite, TestCase, canonical_json


class SuiteError(ValueError):
    pass


def merge_defaults(defaults: Any, case: Any) -> Any:
    if isinstance(defaults, dict) and isinstance(case, dict):
        d = cast(dict[str, Any], defaults)
        c = cast(dict[str, Any], case)
        merged = dict(d)
        for key, value in c.items():
            merged[key] = merge_defaults(d[key], value) if key in d else value
        return merged
    if isinstance(defaults, list) and isinstance(case, list):
        out: list[Any] = []
        seen: set[str] = set()
        for item in [*cast(list[Any], defaults), *cast(list[Any], case)]:
            key = canonical_json(item)
            if key not in seen:
                seen.add(key)
                out.append(item)
        return out
    return case


def load_suite(suite_dir: Path | str) -> Suite:
    suite_dir = Path(suite_dir)
    meta_path = suite_dir / "suite.yaml"
    if not meta_path.exists():
        raise SuiteError(f"{meta_path} not found")
    meta = cast(dict[str, Any], yaml.safe_load(meta_path.read_text()) or {})
    defaults: Any = meta.get("defaults", {})

    cases: list[TestCase] = []
    for path in sorted((suite_dir / "cases").glob("*.yaml")):
        raw: Any = yaml.safe_load(path.read_text()) or []
        if not isinstance(raw, list):
            raise SuiteError(f"{path}: expected a list of cases")
        for item in cast(list[dict[str, Any]], raw):
            try:
                cases.append(TestCase.model_validate(merge_defaults(defaults, item)))
            except ValueError as exc:
                raise SuiteError(f"{path}: case {item.get('id', '?')}: {exc}") from exc

    ids = [c.id for c in cases]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise SuiteError(f"duplicate case ids: {dupes}")
    if not cases:
        raise SuiteError(f"no cases found under {suite_dir / 'cases'}")
    return Suite(name=str(meta.get("name", suite_dir.name)), cases=cases)
