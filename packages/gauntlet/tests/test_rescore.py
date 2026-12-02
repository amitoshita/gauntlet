"""Re-scoring frozen trajectories: no agent, so these tests build bundles by hand."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from gauntlet import bundle
from gauntlet.cli import app
from gauntlet.models import (
    AgentConfig,
    Expectations,
    RunManifest,
    Suite,
    TestCase,
    ToolCall,
    Trajectory,
    TrajectoryExpectations,
    TrialRecord,
)
from gauntlet.rescore import CheckFlip, RescoreError, rescore
from gauntlet.runner import run_totals
from gauntlet.scoring import score_trial, trial_status
from typer.testing import CliRunner

NOW = datetime(2026, 6, 15, tzinfo=UTC)
AGENT = AgentConfig(name="fake", model="fake", prompt_hash="p1")


def case(**trajectory: object) -> TestCase:
    return TestCase(
        id="c",
        user_script=["hi"],
        expectations=Expectations(trajectory=TrajectoryExpectations.model_validate(trajectory)),
    )


def trial(c: TestCase, idx: int, tools: list[str], *, errored: bool = False) -> TrialRecord:
    if errored:
        return TrialRecord(
            run_id="r1", case_id=c.id, case_hash=c.content_hash, idx=idx,
            status="errored", error="TransientError: 429", started_at=NOW,
        )  # fmt: skip
    traj = Trajectory(
        tool_calls=[ToolCall(step=i, turn=0, batch=i, name=n, args={}) for i, n in enumerate(tools)]
    )
    checks = score_trial(c.expectations, traj, {}, {})
    return TrialRecord(
        run_id="r1", case_id=c.id, case_hash=c.content_hash, idx=idx,
        status=trial_status(checks), checks=checks, trajectory=traj,
        initial_state={}, final_state={}, started_at=NOW,
    )  # fmt: skip


def manifest(c: TestCase, trials: list[TrialRecord]) -> RunManifest:
    suite = Suite(name="s", cases=[c])
    return RunManifest(
        run_id="r1", suite_name="s", suite_hash=suite.content_hash,
        case_hashes={c.id: c.content_hash}, agent=AGENT, agent_config_id=AGENT.id,
        trials_per_case=len(trials), status="completed", started_at=NOW,
        totals=run_totals(trials),
    )  # fmt: skip


def test_unchanged_suite_reproduces_every_result() -> None:
    c = case(must_call=["a"])
    trials = [trial(c, 0, ["a"]), trial(c, 1, ["b"]), trial(c, 2, [], errored=True)]

    result = rescore(manifest(c, trials), trials, Suite(name="s", cases=[c]))

    assert result.diffs == []
    assert result.changed_cases == []
    assert [t.status for t in result.trials] == ["passed", "failed", "errored"]
    assert result.manifest.totals.model_dump() == run_totals(trials).model_dump()


def test_changed_expectations_flip_trials_and_are_reported() -> None:
    old = case(must_call=["a"])
    trials = [trial(old, 0, ["a", "b"]), trial(old, 1, ["a"])]
    new = case(must_call=["a"], must_not_call=["b"])

    result = rescore(manifest(old, trials), trials, Suite(name="s", cases=[new]))

    assert result.changed_cases == ["c"]
    assert len(result.diffs) == 1
    d = result.diffs[0]
    assert (d.idx, d.before, d.after) == (0, "passed", "failed")
    assert d.flips == [CheckFlip("must_not_call:b", None, False)]
    new_check = {c.id: c.passed for c in result.trials[1].checks}["must_not_call:b"]
    assert new_check  # added and passing, so trial 1 is not in the diff
    assert result.trials[0].case_hash == new.content_hash
    origin = result.manifest.rescored_from
    assert origin is not None and origin.source_run_id == "r1"
    assert result.manifest.run_id != "r1"


def test_errored_trials_are_carried_over_untouched() -> None:
    c = case(must_call=["a"])
    trials = [trial(c, 0, [], errored=True)]

    result = rescore(manifest(c, trials), trials, Suite(name="s", cases=[case(must_call=["z"])]))

    assert result.trials[0].status == "errored"
    assert result.trials[0].error == "TransientError: 429"
    assert result.diffs == []


def test_cases_missing_from_suite_are_an_error() -> None:
    c = case()
    trials = [trial(c, 0, [])]
    other = TestCase(id="other", user_script=["hi"])
    with pytest.raises(RescoreError, match=r"\['c'\]"):
        rescore(manifest(c, trials), trials, Suite(name="s", cases=[other]))


def write_bundle(root: Path, c: TestCase, trials: list[TrialRecord]) -> Path:
    src = root / "run"
    bundle.write_manifest(src, manifest(c, trials))
    for t in trials:
        bundle.append_trial(src, t)
    return src


def write_suite(root: Path, case_yaml: str) -> Path:
    (root / "suite" / "cases").mkdir(parents=True)
    (root / "suite" / "suite.yaml").write_text("name: s\n")
    (root / "suite" / "cases" / "c.yaml").write_text(case_yaml)
    return root / "suite"


def test_cli_writes_new_bundle_and_leaves_source_untouched(tmp_path: Path) -> None:
    c = case(must_call=["a"])
    src = write_bundle(tmp_path, c, [trial(c, 0, ["a", "b"])])
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    suite = write_suite(
        tmp_path,
        "- id: c\n  user_script: [hi]\n"
        "  expectations: {trajectory: {must_call: [a], must_not_call: [b]}}\n",
    )

    result = CliRunner().invoke(app, ["rescore", str(src), str(suite)])

    assert result.exit_code == 0, result.output
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before
    out = tmp_path / "run-rescored"
    assert [t.status for t in bundle.read_trials(out)] == ["failed"]
    assert bundle.read_manifest(out).rescored_from is not None
    assert "1 trials changed" in result.output
    assert "pass 1/1 -> 0/1" in result.output


def test_cli_refuses_to_overwrite(tmp_path: Path) -> None:
    c = case()
    src = write_bundle(tmp_path, c, [trial(c, 0, [])])
    suite = write_suite(tmp_path, "- id: c\n  user_script: [hi]\n")
    runner = CliRunner()

    same = runner.invoke(app, ["rescore", str(src), str(suite), "--out", str(src)])
    assert same.exit_code != 0

    assert runner.invoke(app, ["rescore", str(src), str(suite)]).exit_code == 0
    again = runner.invoke(app, ["rescore", str(src), str(suite)])
    assert again.exit_code != 0
