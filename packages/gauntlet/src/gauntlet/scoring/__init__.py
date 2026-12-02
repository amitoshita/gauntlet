from typing import Any

from gauntlet.models import CheckResult, Expectations, Trajectory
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
    ]


__all__ = ["score_state", "score_trajectory", "score_trial"]
