"""Runner behaviour against a fake agent: no network, fully deterministic."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from gauntlet import bundle
from gauntlet.adapter import ObservedToolCall, TransientError, TurnResult
from gauntlet.models import AgentConfig, LLMCall, Suite, TestCase
from gauntlet.runner import RunConflictError, RunOptions, run_suite

FAST = {"backoff_base_s": 0.0, "trial_timeout_s": 5.0}

# behaviour(case_id, attempt_no) -> "ok" | "bad" | "transient" | "crash" | "hang"
Behaviour = Callable[[str, int], str]


class FakeSession:
    def __init__(self, adapter: FakeAdapter, mode: str) -> None:
        self.adapter, self.mode = adapter, mode
        self.state: dict[str, Any] = {"done": False}

    async def send(self, user_message: str) -> TurnResult:
        self.adapter.active += 1
        self.adapter.peak = max(self.adapter.peak, self.adapter.active)
        try:
            await asyncio.sleep(0.005)
            if self.mode == "transient":
                raise TransientError("429 rate limited")
            if self.mode == "crash":
                raise RuntimeError("adapter bug")
            if self.mode == "hang":
                await asyncio.sleep(60)
            tool = "do_it" if self.mode == "ok" else "wrong_tool"
            self.state["done"] = self.mode == "ok"
            return TurnResult(
                reply="done",
                tool_calls=[ObservedToolCall(name=tool, args={})],
                llm_calls=[LLMCall(role="agent", model="fake", cost_usd=self.adapter.cost)],
            )
        finally:
            self.adapter.active -= 1

    def snapshot_state(self) -> dict[str, Any]:
        return dict(self.state)

    async def aclose(self) -> None:
        return None


class FakeAdapter:
    def __init__(self, behaviour: Behaviour | None = None, cost: float = 0.01) -> None:
        self.behaviour: Behaviour = behaviour or (lambda case_id, attempt: "ok")
        self.cost = cost
        self.attempts: Counter[str] = Counter()
        self.active = self.peak = 0

    @property
    def config(self) -> AgentConfig:
        return AgentConfig(name="fake", model="fake", prompt_hash="p1")

    async def new_session(self, initial_state: dict[str, Any]) -> FakeSession:
        case_id = initial_state["case"]
        self.attempts[case_id] += 1
        return FakeSession(self, self.behaviour(case_id, self.attempts[case_id]))


def make_suite(n: int = 3) -> Suite:
    return Suite(
        name="fake",
        cases=[
            TestCase.model_validate(
                {
                    "id": f"c{i}",
                    "initial_state": {"case": f"c{i}"},
                    "user_script": ["go"],
                    "expectations": {
                        "trajectory": {"must_call": ["do_it"]},
                        "state": {"equals": {"done": True}},
                    },
                }
            )
            for i in range(n)
        ],
    )


async def test_runs_every_case_n_times_and_writes_bundle(tmp_path: Path) -> None:
    manifest = await run_suite(make_suite(3), FakeAdapter(), tmp_path, RunOptions(trials=4, **FAST))
    trials = bundle.read_trials(tmp_path)
    assert len(trials) == 12
    assert {(t.case_id, t.idx) for t in trials} == {
        (f"c{i}", j) for i in range(3) for j in range(4)
    }
    assert manifest.status == "completed"
    assert manifest.totals.passed == 12
    assert manifest.totals.cost_usd == pytest.approx(0.12)
    assert bundle.read_manifest(tmp_path) == manifest


async def test_wrong_behaviour_is_failed_not_errored(tmp_path: Path) -> None:
    adapter = FakeAdapter(lambda c, a: "bad" if c == "c1" else "ok")
    await run_suite(make_suite(2), adapter, tmp_path, RunOptions(trials=2, **FAST))
    statuses = {(t.case_id, t.status) for t in bundle.read_trials(tmp_path)}
    assert statuses == {("c0", "passed"), ("c1", "failed")}
    failed = next(t for t in bundle.read_trials(tmp_path) if t.case_id == "c1")
    assert {c.id for c in failed.checks if not c.passed} == {"must_call:do_it", "state.equals:done"}


async def test_transient_errors_are_retried(tmp_path: Path) -> None:
    adapter = FakeAdapter(lambda c, attempt: "transient" if attempt <= 2 else "ok")
    await run_suite(make_suite(1), adapter, tmp_path, RunOptions(trials=1, max_attempts=3, **FAST))
    (trial,) = bundle.read_trials(tmp_path)
    assert trial.status == "passed"
    assert trial.attempts == 3


async def test_persistent_infra_errors_are_errored_and_excluded(tmp_path: Path) -> None:
    adapter = FakeAdapter(lambda c, a: "transient")
    manifest = await run_suite(
        make_suite(1), adapter, tmp_path, RunOptions(trials=2, max_attempts=2, **FAST)
    )
    assert manifest.totals.errored == 2
    assert manifest.totals.failed == 0
    assert all("429" in (t.error or "") for t in bundle.read_trials(tmp_path))


async def test_adapter_bugs_are_errored_without_retry(tmp_path: Path) -> None:
    adapter = FakeAdapter(lambda c, a: "crash")
    await run_suite(make_suite(1), adapter, tmp_path, RunOptions(trials=1, max_attempts=3, **FAST))
    (trial,) = bundle.read_trials(tmp_path)
    assert trial.status == "errored"
    assert trial.attempts == 1
    assert trial.error == "RuntimeError: adapter bug"


async def test_trial_timeout_counts_as_transient(tmp_path: Path) -> None:
    adapter = FakeAdapter(lambda c, attempt: "hang" if attempt == 1 else "ok")
    opts = RunOptions(trials=1, backoff_base_s=0.0, trial_timeout_s=0.05)
    await run_suite(make_suite(1), adapter, tmp_path, opts)
    (trial,) = bundle.read_trials(tmp_path)
    assert (trial.status, trial.attempts) == ("passed", 2)


async def test_concurrency_limit(tmp_path: Path) -> None:
    adapter = FakeAdapter()
    await run_suite(make_suite(5), adapter, tmp_path, RunOptions(trials=4, concurrency=3, **FAST))
    assert adapter.peak == 3


async def test_budget_stops_new_trials(tmp_path: Path) -> None:
    adapter = FakeAdapter(cost=1.0)
    manifest = await run_suite(
        make_suite(5),
        adapter,
        tmp_path,
        RunOptions(trials=4, concurrency=1, budget_usd=3.0, **FAST),
    )
    assert manifest.status == "aborted_budget"
    trials = bundle.read_trials(tmp_path)
    assert len(trials) == 3
    # trial-major scheduling: the first round covers distinct cases, not c0 three times
    assert len({t.case_id for t in trials}) == 3


async def test_resume_skips_finished_trials_and_reruns_errored(tmp_path: Path) -> None:
    suite = make_suite(2)
    first = FakeAdapter(lambda c, a: "transient" if c == "c1" else "ok")
    await run_suite(suite, first, tmp_path, RunOptions(trials=2, max_attempts=1, **FAST))

    second = FakeAdapter()
    manifest = await run_suite(suite, second, tmp_path, RunOptions(trials=2, **FAST), resume=True)
    assert second.attempts == {"c1": 2}  # only the errored trials ran again
    assert manifest.totals.passed == 4
    assert manifest.totals.errored == 0


async def test_resume_after_crash_with_torn_line(tmp_path: Path) -> None:
    suite = make_suite(2)
    opts = RunOptions(trials=2, concurrency=1, budget_usd=0.02, **FAST)
    await run_suite(suite, FakeAdapter(), tmp_path, opts)  # stops after 2 of 4 trials
    with (tmp_path / bundle.TRIALS).open("a") as f:
        f.write('{"run_id": "trunc')  # simulated crash mid-write
    manifest = await run_suite(
        suite, FakeAdapter(), tmp_path, RunOptions(trials=2, **FAST), resume=True
    )
    assert manifest.totals.trials == 4
    assert manifest.status == "completed"
    lines = (tmp_path / bundle.TRIALS).read_text().splitlines()
    assert len(lines) == 4 and all(line.startswith('{"run_id":"') for line in lines)


async def test_resume_refuses_changed_suite_or_agent(tmp_path: Path) -> None:
    await run_suite(make_suite(2), FakeAdapter(), tmp_path, RunOptions(trials=1, **FAST))
    with pytest.raises(RunConflictError, match="suite changed"):
        await run_suite(make_suite(3), FakeAdapter(), tmp_path, RunOptions(trials=1), resume=True)
    with pytest.raises(RunConflictError, match="--trials 1"):
        await run_suite(make_suite(2), FakeAdapter(), tmp_path, RunOptions(trials=3), resume=True)
    with pytest.raises(RunConflictError, match="already holds a run"):
        await run_suite(make_suite(2), FakeAdapter(), tmp_path, RunOptions(trials=1))
