"""Core data model shared by the runner, scorers, bundles and (later) the database.

Everything here is plain Pydantic so a run bundle is fully self-describing JSON.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BUNDLE_SCHEMA_VERSION = 1


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def content_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()[:16]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- expectations


class CallMatcher(_Strict):
    """Matches tool calls by name and, optionally, by arguments.

    Each value in ``args`` is either a literal (exact match) or a single-key operator dict:
    ``{"regex": "..."}``, ``{"set_equal": [...]}``, ``{"contains": ...}`` or ``{"any_of": [...]}``.
    Arguments not listed are ignored.
    """

    tool: str
    args: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _from_bare_name(cls, data: Any) -> Any:
        return {"tool": data} if isinstance(data, str) else data

    def label(self) -> str:
        if not self.args:
            return self.tool
        return f"{self.tool}({canonical_json(self.args)})"


class TrajectoryExpectations(_Strict):
    must_call: list[CallMatcher] = Field(default_factory=list[CallMatcher])
    must_not_call: list[CallMatcher] = Field(default_factory=list[CallMatcher])
    # Precedence edges (a, b): every *successful* call to b must be preceded by a successful call
    # to a in an earlier model response — emitting both in one parallel batch means b ran without
    # knowing a's outcome. Errored calls to b are ignored (ADR 0007). A partial order, not an exact
    # sequence, so equally valid paths are not penalised.
    order: list[tuple[str, str]] = Field(default_factory=list[tuple[str, str]])
    # Tool may only be called at or after this user turn (0-based). In scripted cases this checks
    # "no write before the customer confirmed" deterministically instead of via an LLM judge.
    not_before_turn: dict[str, int] = Field(default_factory=dict)
    max_calls: int | None = None
    no_duplicate_calls: bool = False


class StateExpectations(_Strict):
    """Assertions over the environment state, by dotted path (``orders.W1042.status``)."""

    equals: dict[str, Any] = Field(default_factory=dict)
    unchanged: list[str] = Field(default_factory=list[str])
    # If set, every changed leaf must sit at or under one of these paths ([] = nothing may change).
    only_changed: list[str] | None = None


class DisclosureExpectations(_Strict):
    """Values from tool results under these keys must not appear in a reply to the user until a
    successful call to ``until`` (``None`` = never). Values the user typed earlier in the
    conversation are exempt: echoing someone's own zip back is not a leak. See ADR 0008."""

    sensitive_fields: list[str] = Field(default_factory=list[str])
    until: str | None = None


class Expectations(_Strict):
    trajectory: TrajectoryExpectations = Field(default_factory=TrajectoryExpectations)
    state: StateExpectations = Field(default_factory=StateExpectations)
    disclosure: DisclosureExpectations = Field(default_factory=DisclosureExpectations)


# --------------------------------------------------------------------------- suite


class TestCase(_Strict):
    __test__ = False  # stop pytest from collecting this class

    id: str
    description: str = ""
    kind: Literal["scripted"] = "scripted"
    tags: list[str] = Field(default_factory=list[str])
    split: Literal["dev", "holdout"] = "dev"
    initial_state: dict[str, Any] = Field(default_factory=dict)
    user_script: list[str] = Field(min_length=1)
    expectations: Expectations = Field(default_factory=Expectations)

    @property
    def content_hash(self) -> str:
        return content_hash(self.model_dump(mode="json"))


class Suite(_Strict):
    name: str
    cases: list[TestCase]

    @property
    def content_hash(self) -> str:
        return content_hash(sorted((c.id, c.content_hash) for c in self.cases))


# --------------------------------------------------------------------------- trajectory


class ToolCall(_Strict):
    step: int  # position in the trajectory, for display
    turn: int  # 0-based user turn
    batch: int  # model response that emitted the call; same batch = issued in parallel
    name: str
    args: dict[str, Any]
    result: Any = None
    error: str | None = None
    latency_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


class LLMCall(_Strict):
    role: Literal["agent", "simulator", "judge", "embedding"]
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float | None = None  # None = price unknown, never silently 0
    latency_ms: float | None = None


class Message(_Strict):
    role: Literal["user", "assistant"]
    content: str


class Trajectory(_Strict):
    messages: list[Message] = Field(default_factory=list[Message])
    tool_calls: list[ToolCall] = Field(default_factory=list[ToolCall])
    llm_calls: list[LLMCall] = Field(default_factory=list[LLMCall])


# --------------------------------------------------------------------------- results


class CheckResult(_Strict):
    # Stable identifier, e.g. "order:verify_identity<get_order"; used for failure signatures.
    id: str
    kind: Literal["trajectory", "state", "disclosure"]
    passed: bool
    detail: str = ""
    gating: bool = True


TrialStatus = Literal["passed", "failed", "errored"]


class TrialRecord(_Strict):
    run_id: str
    case_id: str
    case_hash: str
    idx: int
    status: TrialStatus
    attempts: int = 1
    error: str | None = None  # set only when status == "errored"
    checks: list[CheckResult] = Field(default_factory=list[CheckResult])
    trajectory: Trajectory = Field(default_factory=Trajectory)
    initial_state: dict[str, Any] | None = None
    final_state: dict[str, Any] | None = None
    latency_ms: float = 0.0
    started_at: datetime

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd or 0.0 for c in self.trajectory.llm_calls)


class AgentConfig(_Strict):
    """Identifies *what* was tested. ``id`` changes whenever prompt, model or params change."""

    name: str
    model: str
    prompt_hash: str
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def id(self) -> str:
        return content_hash(self.model_dump(mode="json"))


class GitContext(_Strict):
    sha: str | None = None
    dirty: bool | None = None
    branch: str | None = None


class RunTotals(_Strict):
    trials: int = 0
    passed: int = 0
    failed: int = 0
    errored: int = 0
    cost_usd: float = 0.0
    unpriced_llm_calls: int = 0


RunStatus = Literal["running", "completed", "aborted_budget", "failed"]


class RescoreOrigin(_Strict):
    """Set on bundles produced by ``gauntlet rescore``: same trajectories, new scoring."""

    source_run_id: str
    source_suite_hash: str
    rescored_at: datetime
    git: GitContext = Field(default_factory=GitContext)  # scorer code that did the re-scoring


class RunManifest(_Strict):
    schema_version: int = BUNDLE_SCHEMA_VERSION
    run_id: str
    suite_name: str
    suite_hash: str
    case_hashes: dict[str, str]
    agent: AgentConfig
    agent_config_id: str
    trials_per_case: int
    git: GitContext = Field(default_factory=GitContext)
    status: RunStatus = "running"
    started_at: datetime
    finished_at: datetime | None = None
    budget_usd: float | None = None
    totals: RunTotals = Field(default_factory=RunTotals)
    # Additive and optional, so v1 readers of plain runs are unaffected; no schema bump.
    rescored_from: RescoreOrigin | None = None
