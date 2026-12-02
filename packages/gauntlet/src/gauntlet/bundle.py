"""Run bundles: the portable, append-only source of truth for a run.

    <dir>/manifest.json   # RunManifest, rewritten on status changes
    <dir>/trials.jsonl    # one TrialRecord per line, appended as trials finish

Appending per trial makes runs resumable after a crash. A trial may appear more than once (an
errored trial retried on resume); readers keep the last record for each (case_id, idx).
"""

from __future__ import annotations

import os
from pathlib import Path

from gauntlet.models import BUNDLE_SCHEMA_VERSION, RunManifest, TrialRecord

MANIFEST = "manifest.json"
TRIALS = "trials.jsonl"


class BundleError(ValueError):
    pass


def write_manifest(bundle_dir: Path, manifest: RunManifest) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tmp = bundle_dir / f"{MANIFEST}.tmp"
    tmp.write_text(manifest.model_dump_json(indent=2))
    os.replace(tmp, bundle_dir / MANIFEST)  # atomic: a crash never leaves a half-written manifest


def append_trial(bundle_dir: Path, trial: TrialRecord) -> None:
    with (bundle_dir / TRIALS).open("a") as f:
        f.write(trial.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def truncate_torn_tail(bundle_dir: Path) -> None:
    """Drop a partial last line left by a crash, so the next append starts on a clean line."""
    path = bundle_dir / TRIALS
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def read_manifest(bundle_dir: Path) -> RunManifest:
    path = bundle_dir / MANIFEST
    if not path.exists():
        raise BundleError(f"{path} not found")
    manifest = RunManifest.model_validate_json(path.read_text())
    if manifest.schema_version != BUNDLE_SCHEMA_VERSION:
        raise BundleError(
            f"bundle schema v{manifest.schema_version}, "
            f"this gauntlet reads v{BUNDLE_SCHEMA_VERSION}"
        )
    return manifest


def read_trials(bundle_dir: Path) -> list[TrialRecord]:
    path = bundle_dir / TRIALS
    if not path.exists():
        return []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    latest: dict[tuple[str, int], TrialRecord] = {}
    for n, line in enumerate(lines, start=1):
        try:
            trial = TrialRecord.model_validate_json(line)
        except ValueError as exc:
            if n == len(lines):
                break  # torn final line from a crash mid-write; that trial simply reruns
            raise BundleError(f"{path}:{n}: corrupt trial record") from exc
        latest[(trial.case_id, trial.idx)] = trial
    return sorted(latest.values(), key=lambda t: (t.case_id, t.idx))
