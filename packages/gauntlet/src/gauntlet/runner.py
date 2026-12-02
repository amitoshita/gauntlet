"""Execute a suite: every case N times, concurrently, with retries, a budget and checkpointing.

Deliberately in-process asyncio (see docs/adr/0004): a run is a few thousand LLM calls and the
bottleneck is provider rate limits, not compute. Durability comes from the append-only bundle —
``resume=True`` skips every trial already recorded as passed or failed.
"""

from __future__ import annotations

import asyncio
import random
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gauntlet import bundle
from gauntlet.adapter import AgentAdapter, TransientError
from gauntlet.models import (
    GitContext,
    Message,
    RunManifest,
    RunTotals,
    Suite,
    TestCase,
    ToolCall,
    Trajectory,
    TrialRecord,
)
from gauntlet.scoring import score_trial


@dataclass(frozen=True)
class RunOptions:
    trials: int = 5
    concurrency: int = 4
    max_attempts: int = 3
    trial_timeout_s: float = 180.0
    budget_usd: float | None = None
    backoff_base_s: float = 2.0
    backoff_max_s: float = 60.0


class RunConflictError(ValueError):
    """Resuming a bundle produced by a different suite or agent config."""


ProgressFn = Callable[[TrialRecord], None]


def new_run_id() -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}"


async def _execute_trial(
    adapter: AgentAdapter, case: TestCase
) -> tuple[Trajectory, dict[str, Any], dict[str, Any]]:
    session = await adapter.new_session(case.initial_state)
    try:
        initial = session.snapshot_state()
        traj = Trajectory()
        step = batch_offset = 0
        for turn, user_message in enumerate(case.user_script):
            traj.messages.append(Message(role="user", content=user_message))
            result = await session.send(user_message)
            batches = [
                i if obs.batch is None else obs.batch for i, obs in enumerate(result.tool_calls)
            ]
            for obs, batch in zip(result.tool_calls, batches, strict=True):
                traj.tool_calls.append(
                    ToolCall(
                        step=step,
                        turn=turn,
                        batch=batch_offset + batch,
                        name=obs.name,
                        args=obs.args,
                        result=obs.result,
                        error=obs.error,
                        latency_ms=obs.latency_ms,
                    )
                )
                step += 1
            batch_offset += max(batches, default=-1) + 1
            traj.llm_calls.extend(result.llm_calls)
            traj.messages.append(Message(role="assistant", content=result.reply))
        return traj, initial, session.snapshot_state()
    finally:
        await session.aclose()


async def run_trial(
    adapter: AgentAdapter, case: TestCase, idx: int, run_id: str, options: RunOptions
) -> TrialRecord:
    started_at = datetime.now(UTC)
    t0 = time.perf_counter()
    last_error = ""
    attempt = 0
    for attempt in range(1, options.max_attempts + 1):
        try:
            async with asyncio.timeout(options.trial_timeout_s):
                traj, initial, final = await _execute_trial(adapter, case)
        except (TransientError, TimeoutError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt == options.max_attempts:
                break
            retry_after = exc.retry_after if isinstance(exc, TransientError) else None
            delay = retry_after or options.backoff_base_s * 2 ** (attempt - 1)
            await asyncio.sleep(min(delay, options.backoff_max_s) * random.uniform(0.8, 1.2))
            continue
        except Exception as exc:  # agent/harness bug: surface it, but never count it as a failure
            last_error = f"{type(exc).__name__}: {exc}"
            break

        checks = score_trial(case.expectations, traj, initial, final)
        passed = all(c.passed for c in checks if c.gating)
        return TrialRecord(
            run_id=run_id,
            case_id=case.id,
            case_hash=case.content_hash,
            idx=idx,
            status="passed" if passed else "failed",
            attempts=attempt,
            checks=checks,
            trajectory=traj,
            initial_state=initial,
            final_state=final,
            latency_ms=(time.perf_counter() - t0) * 1000,
            started_at=started_at,
        )

    return TrialRecord(
        run_id=run_id,
        case_id=case.id,
        case_hash=case.content_hash,
        idx=idx,
        status="errored",
        attempts=attempt,
        error=last_error,
        latency_ms=(time.perf_counter() - t0) * 1000,
        started_at=started_at,
    )


def _totals(trials: list[TrialRecord]) -> RunTotals:
    return RunTotals(
        trials=len(trials),
        passed=sum(t.status == "passed" for t in trials),
        failed=sum(t.status == "failed" for t in trials),
        errored=sum(t.status == "errored" for t in trials),
        cost_usd=round(sum(t.cost_usd for t in trials), 6),
        unpriced_llm_calls=sum(c.cost_usd is None for t in trials for c in t.trajectory.llm_calls),
    )


def _open_manifest(
    suite: Suite,
    adapter: AgentAdapter,
    out_dir: Path,
    options: RunOptions,
    resume: bool,
    git: GitContext,
) -> RunManifest:
    if resume and (out_dir / bundle.MANIFEST).exists():
        manifest = bundle.read_manifest(out_dir)
        if manifest.suite_hash != suite.content_hash:
            raise RunConflictError("suite changed since this run started; start a new run")
        if manifest.agent_config_id != adapter.config.id:
            raise RunConflictError("agent config changed since this run started; start a new run")
        if manifest.trials_per_case != options.trials:
            raise RunConflictError(
                f"run was started with --trials {manifest.trials_per_case}, not {options.trials}"
            )
        bundle.truncate_torn_tail(out_dir)
        return manifest.model_copy(update={"status": "running", "finished_at": None})

    if (out_dir / bundle.TRIALS).exists():
        raise RunConflictError(f"{out_dir} already holds a run; pass resume=True or a new dir")
    return RunManifest(
        run_id=new_run_id(),
        suite_name=suite.name,
        suite_hash=suite.content_hash,
        case_hashes={c.id: c.content_hash for c in suite.cases},
        agent=adapter.config,
        agent_config_id=adapter.config.id,
        trials_per_case=options.trials,
        git=git,
        started_at=datetime.now(UTC),
        budget_usd=options.budget_usd,
    )


async def run_suite(
    suite: Suite,
    adapter: AgentAdapter,
    out_dir: Path,
    options: RunOptions | None = None,
    *,
    resume: bool = False,
    git: GitContext | None = None,
    on_trial: ProgressFn | None = None,
) -> RunManifest:
    options = options or RunOptions()
    manifest = _open_manifest(suite, adapter, out_dir, options, resume, git or GitContext())
    bundle.write_manifest(out_dir, manifest)

    done = {(t.case_id, t.idx): t for t in bundle.read_trials(out_dir) if t.status != "errored"}
    # Trial-major order: if the budget runs out mid-run, every case still has similar coverage.
    pending = [
        (case, idx)
        for idx in range(options.trials)
        for case in suite.cases
        if (case.id, idx) not in done
    ]

    spent = sum(t.cost_usd for t in done.values())
    budget_hit = False
    sem = asyncio.Semaphore(options.concurrency)
    write_lock = asyncio.Lock()

    async def worker(case: TestCase, idx: int) -> None:
        nonlocal spent, budget_hit
        async with sem:
            # In-flight trials may finish after the cap is reached, so overshoot is bounded by
            # `concurrency` trials. A pre-flight estimate (later milestone) tightens this.
            if options.budget_usd is not None and spent >= options.budget_usd:
                budget_hit = True
                return
            trial = await run_trial(adapter, case, idx, manifest.run_id, options)
            async with write_lock:
                spent += trial.cost_usd
                bundle.append_trial(out_dir, trial)
            if on_trial:
                on_trial(trial)

    try:
        async with asyncio.TaskGroup() as tg:
            for case, idx in pending:
                tg.create_task(worker(case, idx))
    except BaseException:
        manifest = manifest.model_copy(
            update={
                "status": "failed",
                "finished_at": datetime.now(UTC),
                "totals": _totals(bundle.read_trials(out_dir)),
            }
        )
        bundle.write_manifest(out_dir, manifest)
        raise

    manifest = manifest.model_copy(
        update={
            "status": "aborted_budget" if budget_hit else "completed",
            "finished_at": datetime.now(UTC),
            "totals": _totals(bundle.read_trials(out_dir)),
        }
    )
    bundle.write_manifest(out_dir, manifest)
    return manifest
