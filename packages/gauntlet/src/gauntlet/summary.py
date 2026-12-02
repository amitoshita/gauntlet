"""Per-case summary of a single run (comparison between runs arrives with the stats engine)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from statistics import median

from gauntlet.models import TrialRecord


@dataclass
class CaseSummary:
    case_id: str
    passed: int = 0
    failed: int = 0
    errored: int = 0
    cost_usd: float = 0.0
    latencies_ms: list[float] = field(default_factory=list[float])
    failing_checks: Counter[str] = field(default_factory=Counter[str])
    # Non-gating checks that flagged a trial: reported, but never part of the pass rate.
    warnings: Counter[str] = field(default_factory=Counter[str])

    @property
    def scored(self) -> int:
        """Trials that count toward the pass rate. Errored trials are excluded, not failed."""
        return self.passed + self.failed

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.scored if self.scored else None

    @property
    def median_latency_ms(self) -> float | None:
        return median(self.latencies_ms) if self.latencies_ms else None


def summarize(trials: list[TrialRecord]) -> list[CaseSummary]:
    by_case: dict[str, CaseSummary] = {}
    for t in trials:
        s = by_case.setdefault(t.case_id, CaseSummary(t.case_id))
        if t.status == "errored":
            s.errored += 1
            continue
        s.passed += t.status == "passed"
        s.failed += t.status == "failed"
        s.cost_usd += t.cost_usd
        s.latencies_ms.append(t.latency_ms)
        s.failing_checks.update(c.id for c in t.checks if c.gating and not c.passed)
        s.warnings.update(c.id for c in t.checks if not c.gating and not c.passed)
    return sorted(
        by_case.values(), key=lambda s: (s.pass_rate is None, s.pass_rate or 0, s.case_id)
    )


def warning_counts(trials: list[TrialRecord]) -> Counter[str]:
    """Scored trials flagged by each non-gating check, whether the trial passed or failed."""
    return Counter(
        c.id
        for t in trials
        if t.status != "errored"
        for c in t.checks
        if not c.gating and not c.passed
    )


def failure_signatures(trials: list[TrialRecord]) -> Counter[str]:
    """Deterministic first-pass failure grouping: how many failed trials hit each check."""
    return Counter(
        c.id for t in trials if t.status == "failed" for c in t.checks if c.gating and not c.passed
    )
