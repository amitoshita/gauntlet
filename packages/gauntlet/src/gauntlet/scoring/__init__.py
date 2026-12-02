from typing import Any

from gauntlet.models import CheckResult, Expectations, Trajectory, TrialStatus
from gauntlet.scoring.disclosure import score_disclosure
from gauntlet.scoring.state import score_state
from gauntlet.scoring.trajectory import score_trajectory


def score_trial(
    expectations: Expectations,
    trajectory: Trajectory,
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
) -> list[CheckResult]:
    return [
        *score_trajectory(expectations.trajectory, trajectory.tool_calls),
        *score_state(expectations.state, initial_state, final_state),
        *score_disclosure(expectations.disclosure, trajectory),
    ]


def trial_status(checks: list[CheckResult]) -> TrialStatus:
    """A trial passes iff every gating check passes; non-gating checks are reported only."""
    return "passed" if all(c.passed for c in checks if c.gating) else "failed"


__all__ = ["score_disclosure", "score_state", "score_trajectory", "score_trial", "trial_status"]
