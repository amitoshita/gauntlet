"""Command-line entry point: ``gauntlet run``, ``gauntlet rescore`` and ``gauntlet show``."""

from __future__ import annotations

import asyncio
import importlib
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from gauntlet import bundle
from gauntlet.adapter import AgentAdapter
from gauntlet.models import GitContext, Suite, TrialRecord
from gauntlet.rescore import RescoreError
from gauntlet.rescore import rescore as rescore_bundle
from gauntlet.runner import RunConflictError, RunOptions, run_suite
from gauntlet.suite import SuiteError, load_suite
from gauntlet.summary import failure_signatures, summarize, warning_counts

app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()


@app.callback()
def _load_env() -> None:
    """Load ``./.env`` before any command runs. Variables already set in the shell win."""
    load_dotenv(Path.cwd() / ".env", override=False)


def _load_adapter(spec: str) -> AgentAdapter:
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise typer.BadParameter("expected 'module:factory', e.g. shopassist.adapter:make_adapter")
    sys.path.insert(0, str(Path.cwd()))
    factory: Any = getattr(importlib.import_module(module_name), attr)
    return factory()


def _git_context() -> GitContext:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return GitContext(
        sha=sha,
        dirty=None if status is None else bool(status),
        branch=git("rev-parse", "--abbrev-ref", "HEAD"),
    )


def _filter(suite: Suite, cases: list[str], tags: list[str]) -> Suite:
    if not cases and not tags:
        return suite
    picked = [c for c in suite.cases if c.id in cases or set(tags) & set(c.tags)]
    if unknown := set(cases) - {c.id for c in suite.cases}:
        raise typer.BadParameter(f"unknown case ids: {sorted(unknown)}")
    if not picked:
        raise typer.BadParameter("filters matched no cases")
    return Suite(name=suite.name, cases=picked)


def _fmt_rate(passed: int, scored: int) -> str:
    return f"{passed}/{scored}" if scored else "-"


def _print_summary(trials: list[TrialRecord]) -> None:
    table = Table(title="Per-case results", show_lines=False)
    for col in ("case", "pass", "errored", "median latency", "cost", "top failing check"):
        table.add_column(col)
    for s in summarize(trials):
        rate = s.pass_rate
        style = "green" if rate == 1 else "red" if rate is not None and rate < 0.5 else "yellow"
        top = s.failing_checks.most_common(1)
        lat = s.median_latency_ms
        table.add_row(
            s.case_id,
            f"[{style}]{_fmt_rate(s.passed, s.scored)}[/]",
            str(s.errored or ""),
            f"{lat / 1000:.1f}s" if lat is not None else "-",
            f"${s.cost_usd:.4f}",
            f"{top[0][0]} (x{top[0][1]})" if top else "",
        )
    console.print(table)

    sigs = failure_signatures(trials)
    if sigs:
        console.print("\n[bold]Failure signatures[/] (failed trials per check)")
        for check_id, n in sigs.most_common(10):
            console.print(f"  {n:>3}  {check_id}")

    warnings = warning_counts(trials)
    if warnings:
        scored = sum(t.status != "errored" for t in trials)
        console.print("\n[bold]Non-gating metrics[/] (trials flagged; do not affect pass/fail)")
        for check_id, n in warnings.most_common():
            console.print(f"  {n:>3}/{scored}  {check_id}")


@app.command()
def run(
    suite_dir: Annotated[Path, typer.Argument(help="Directory containing suite.yaml")],
    agent: Annotated[str, typer.Option(help="Adapter factory, 'module:function'")],
    trials: Annotated[int, typer.Option(min=1, help="Trials per case")] = 5,
    concurrency: Annotated[int, typer.Option(min=1)] = 4,
    out: Annotated[Path | None, typer.Option(help="Bundle directory")] = None,
    budget: Annotated[float | None, typer.Option(help="Stop starting trials past this USD")] = None,
    resume: Annotated[bool, typer.Option(help="Continue an interrupted run in --out")] = False,
    case: Annotated[list[str] | None, typer.Option(help="Only these case ids")] = None,
    tag: Annotated[list[str] | None, typer.Option(help="Only cases with these tags")] = None,
) -> None:
    """Run every case in a suite N times and write a run bundle."""
    try:
        suite = _filter(load_suite(suite_dir), case or [], tag or [])
    except SuiteError as exc:
        raise typer.BadParameter(str(exc)) from exc
    if resume and out is None:
        raise typer.BadParameter("--resume requires --out")
    out = out or Path("runs") / f"{suite.name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    adapter = _load_adapter(agent)

    total = len(suite.cases) * trials
    console.print(
        f"[bold]{suite.name}[/]: {len(suite.cases)} cases x {trials} trials "
        f"| agent {adapter.config.name} ({adapter.config.model}) -> {out}"
    )
    done = 0

    def progress(t: TrialRecord) -> None:
        nonlocal done
        done += 1
        mark = {"passed": "[green]pass[/]", "failed": "[red]FAIL[/]", "errored": "[yellow]ERR [/]"}
        console.print(
            f"  [{done:>3}/{total}] {mark[t.status]} {t.case_id} #{t.idx}"
            + (f"  [dim]{t.error}[/]" if t.error else "")
        )

    try:
        manifest = asyncio.run(
            run_suite(
                suite,
                adapter,
                out,
                RunOptions(trials=trials, concurrency=concurrency, budget_usd=budget),
                resume=resume,
                git=_git_context(),
                on_trial=progress,
            )
        )
    except RunConflictError as exc:
        raise typer.BadParameter(str(exc)) from exc

    _print_summary(bundle.read_trials(out))
    t = manifest.totals
    scored = t.passed + t.failed
    console.print(
        f"\n[bold]{manifest.status}[/] | pass {_fmt_rate(t.passed, scored)}"
        f" | errored {t.errored} | cost ${t.cost_usd:.4f}"
        + (f" ({t.unpriced_llm_calls} unpriced calls)" if t.unpriced_llm_calls else "")
        + f"\nbundle: {out}"
    )


@app.command()
def rescore(
    bundle_dir: Annotated[Path, typer.Argument(help="Run bundle to re-score (left untouched)")],
    suite_dir: Annotated[Path, typer.Argument(help="Directory containing suite.yaml")],
    out: Annotated[Path | None, typer.Option(help="New bundle directory")] = None,
) -> None:
    """Re-score a bundle with the current suite and scorers. No agent calls are made."""
    out = out or bundle_dir.with_name(f"{bundle_dir.name}-rescored")
    if out.resolve() == bundle_dir.resolve():
        raise typer.BadParameter("--out must differ from the source bundle")
    if (out / bundle.TRIALS).exists():
        raise typer.BadParameter(f"{out} already holds a run; pass a new --out")
    try:
        suite = load_suite(suite_dir)
        result = rescore_bundle(
            bundle.read_manifest(bundle_dir), bundle.read_trials(bundle_dir), suite, _git_context()
        )
    except (SuiteError, RescoreError, bundle.BundleError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    bundle.write_manifest(out, result.manifest)
    for t in result.trials:
        bundle.append_trial(out, t)

    if result.changed_cases:
        console.print(f"[bold]Case definitions changed since the run:[/] {result.changed_cases}")
    status_flips = sum(d.before != d.after for d in result.diffs)
    console.print(
        f"\n[bold]{len(result.diffs)} trials changed[/] "
        f"({status_flips} pass/fail flips, {len(result.diffs) - status_flips} check-only)"
    )
    mark = {True: "[green]pass[/]", False: "[red]fail[/]", None: "[dim]-[/]"}
    for d in result.diffs:
        console.print(f"  {d.case_id} #{d.idx}: {d.before} -> {d.after}")
        for f in d.flips:
            console.print(f"      {mark[f.before]} -> {mark[f.after]}  {f.check_id}")

    old = bundle.read_manifest(bundle_dir).totals
    new = result.manifest.totals
    console.print(
        f"\npass {_fmt_rate(old.passed, old.passed + old.failed)} -> "
        f"{_fmt_rate(new.passed, new.passed + new.failed)} | no agent calls made"
        f"\nbundle: {out}"
    )


@app.command()
def show(
    bundle_dir: Annotated[Path, typer.Argument(help="Run bundle directory")],
    case: Annotated[str | None, typer.Option(help="Print every trial of one case")] = None,
) -> None:
    """Summarize a run bundle, or print the trajectories of one case."""
    manifest = bundle.read_manifest(bundle_dir)
    trials = bundle.read_trials(bundle_dir)
    console.print(
        f"[bold]{manifest.run_id}[/] {manifest.suite_name} | {manifest.agent.model} "
        f"| prompt {manifest.agent.prompt_hash} | {manifest.status}"
        + (f" | rescored from {o.source_run_id}" if (o := manifest.rescored_from) else "")
    )
    if case is None:
        _print_summary(trials)
        return
    for t in (t for t in trials if t.case_id == case):
        console.rule(f"{t.case_id} #{t.idx} — {t.status}")
        if t.error:
            console.print(f"[yellow]{t.error}[/]")
        calls = iter(t.trajectory.tool_calls)
        pending = next(calls, None)
        for turn, msg in enumerate(m for m in t.trajectory.messages):
            console.print(f"[bold]{msg.role}:[/] {msg.content}")
            if msg.role == "user":
                while pending is not None and pending.turn == turn // 2:
                    status = "[red]error[/]" if pending.error else "ok"
                    console.print(f"   [cyan]-> {pending.name}[/]({pending.args}) {status}")
                    pending = next(calls, None)
        for c in t.checks:
            if not c.passed:
                console.print(f"  [red]x {c.id}[/] {c.detail}")


if __name__ == "__main__":
    app()
