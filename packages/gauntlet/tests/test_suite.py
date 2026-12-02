from pathlib import Path

import pytest
from gauntlet.suite import SuiteError, load_suite, merge_defaults


def test_merge_defaults() -> None:
    defaults = {"expectations": {"trajectory": {"order": [["a", "b"]], "max_calls": 8}}}
    case = {
        "id": "x",
        "expectations": {"trajectory": {"order": [["a", "b"], ["b", "c"]], "max_calls": 3}},
    }
    merged = merge_defaults(defaults, case)
    assert merged["expectations"]["trajectory"] == {
        "order": [["a", "b"], ["b", "c"]],
        "max_calls": 3,
    }
    assert merged["id"] == "x"


def write_suite(root: Path, cases_yaml: str, defaults: str = "") -> Path:
    (root / "cases").mkdir(parents=True)
    (root / "suite.yaml").write_text(f"name: demo\n{defaults}")
    (root / "cases" / "a.yaml").write_text(cases_yaml)
    return root


def test_load_suite_applies_defaults_and_hashes(tmp_path: Path) -> None:
    root = write_suite(
        tmp_path,
        "- id: c1\n  user_script: [hi]\n",
        "defaults:\n  expectations:\n    trajectory:\n      max_calls: 4\n",
    )
    suite = load_suite(root)
    assert suite.cases[0].expectations.trajectory.max_calls == 4
    h1 = suite.content_hash
    (root / "suite.yaml").write_text(
        "name: demo\ndefaults:\n  expectations:\n    trajectory:\n      max_calls: 5\n"
    )
    assert load_suite(root).content_hash != h1  # changing a shared rule changes the suite hash


def test_duplicate_ids_rejected(tmp_path: Path) -> None:
    root = write_suite(tmp_path, "- {id: c1, user_script: [hi]}\n- {id: c1, user_script: [yo]}\n")
    with pytest.raises(SuiteError, match="duplicate"):
        load_suite(root)


def test_unknown_fields_rejected(tmp_path: Path) -> None:
    root = write_suite(tmp_path, "- {id: c1, user_script: [hi], expectation: {}}\n")
    with pytest.raises(SuiteError, match="c1"):
        load_suite(root)
