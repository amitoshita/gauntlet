"""The boundary between Gauntlet and the agent under test.

Gauntlet never imports an agent framework. An adapter wraps any agent (Python callable, HTTP
service, ...) and reports what happened in each turn. The adapter owns the environment the agent's
tools act on, so it is also responsible for resetting and snapshotting that state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from gauntlet.models import AgentConfig, LLMCall


class TransientError(Exception):
    """Infrastructure failure (rate limit, timeout, provider 5xx).

    The runner retries the whole trial and, if it keeps failing, records it as ``errored`` — never
    as ``failed``. Otherwise a provider outage would show up as an agent regression.
    """

    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class ObservedToolCall:
    name: str
    args: dict[str, Any]
    result: Any = None
    error: str | None = None
    latency_ms: float = 0.0
    # Index (within the turn) of the model response that emitted this call. Calls sharing a batch
    # were issued together, without seeing each other's results. None = assume one call per batch.
    batch: int | None = None


@dataclass
class TurnResult:
    reply: str
    tool_calls: list[ObservedToolCall] = field(default_factory=list[ObservedToolCall])
    llm_calls: list[LLMCall] = field(default_factory=list[LLMCall])


class AgentSession(Protocol):
    async def send(self, user_message: str) -> TurnResult: ...

    def snapshot_state(self) -> dict[str, Any]: ...

    async def aclose(self) -> None: ...


class AgentAdapter(Protocol):
    @property
    def config(self) -> AgentConfig: ...

    async def new_session(self, initial_state: dict[str, Any]) -> AgentSession:
        """Start a conversation against a fresh environment built from ``initial_state``."""
        ...
