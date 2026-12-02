"""Re-score a run bundle with the current suite and scorers, without calling the agent again.

A bundle stores each trial's full trajectory and initial/final state, and scoring is a pure
function of those, so scorer or expectation changes can be measured on frozen agent behaviour.
That separates "the agent changed" from "the measuring stick changed". The source bundle is
never modified: the result is a new bundle whose manifest records where it came from.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from gauntlet.models import (
    GitContext,
    RescoreOrigin,
    RunManifest,
    Suite,
    TestCase,
    TrialRecord,
    TrialStatus,
)
from gauntlet.runner import new_run_id, run_totals
from gauntlet.scoring import score_trial, trial_status


class RescoreError(ValueError):
    pass


@dataclass(frozen=True)
class CheckFlip:
    check_id: str
    before: bool | None  # None = check did not exist in that scoring
    after: bool | None


@dataclass(frozen=True)
class TrialDiff:
    case_id: str
    idx: int
    before: TrialStatus
    after: TrialStatus
    flips: list[CheckFlip]


@dataclass(frozen=True)
class RescoreResult:
    manifest: RunManifest
    trials: list[TrialRecord]
    diffs: list[TrialDiff]  # only trials whose status or any check result changed
    changed_cases: list[str]  # case definition differs from the one the run used


def rescore_trial(case: TestCase, trial: TrialRecord, run_id: str) -> TrialRecord:
    if trial.status == "errored" or trial.initial_state is None or trial.final_state is None:
        return trial.model_copy(update={"run_id": run_id})  # nothing was observed to score
    checks = score_trial(
        case.expectations, trial.trajectory, trial.initial_state, trial.final_state
    )
    return trial.model_copy(
        update={
            "run_id": run_id,
            "case_hash": case.content_hash,
            "checks": checks,
            "status": trial_status(checks),
        }
    )


def diff_trial(old: TrialRecord, new: TrialRecord) -> TrialDiff | None:
    before = {c.id: c.passed for c in old.checks}
    after = {c.id: c.passed for c in new.checks}
    # An absent check raises no objection, so a new check that passes (or a removed one that
    # passed) is not a change in outcome; otherwise adding a check to a case floods the diff.
    flips = [
        CheckFlip(cid, before.get(cid), after.get(cid))
        for cid in sorted(before.keys() | after.keys())
        if before.get(cid, True) != after.get(cid, True)
    ]
    if not flips and old.status == new.status:
        return None
    return TrialDiff(old.case_id, old.idx, old.status, new.status, flips)


def rescore(
    manifest: RunManifest, trials: list[TrialRecord], suite: Suite, git: GitContext | None = None
) -> RescoreResult:
    cases = {c.id: c for c in suite.cases}
    if missing := sorted({t.case_id for t in trials} - cases.keys()):
        raise RescoreError(f"bundle has trials for cases not in the suite: {missing}")

    run_id = new_run_id()
    new_trials = [rescore_trial(cases[t.case_id], t, run_id) for t in trials]
    diffs = [d for old, new in zip(trials, new_trials, strict=True) if (d := diff_trial(old, new))]

    # Keep the run's case set: cases added to the suite since then have no trials to score.
    used = [cases[cid] for cid in sorted(manifest.case_hashes) if cid in cases]
    changed = [c.id for c in used if c.content_hash != manifest.case_hashes[c.id]]

    new_manifest = manifest.model_copy(
        update={
            "run_id": run_id,
            "suite_hash": Suite(name=suite.name, cases=used).content_hash,
            "case_hashes": {c.id: c.content_hash for c in used},
            "totals": run_totals(new_trials),
            "rescored_from": RescoreOrigin(
                source_run_id=manifest.run_id,
                source_suite_hash=manifest.suite_hash,
                rescored_at=datetime.now(UTC),
                git=git or GitContext(),
            ),
        }
    )
    return RescoreResult(new_manifest, new_trials, diffs, changed)
