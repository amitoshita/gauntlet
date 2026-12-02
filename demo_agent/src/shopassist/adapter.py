"""Gauntlet adapter for ShopAssist.

Maps Pydantic AI's provider errors onto Gauntlet's error taxonomy:
- rate limits / overload / 5xx / timeouts  -> TransientError (retried, never counted as a failure)
- the agent looping past its request limit, or emitting unusable tool calls -> the turn ends and
  the trial is scored normally: that is agent behaviour, so it *should* count as a failure.
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Any

from gauntlet.adapter import ObservedToolCall, TransientError, TurnResult
from gauntlet.models import AgentConfig, LLMCall
from pydantic_ai import Agent, capture_run_messages
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelHTTPError,
    ModelRateLimitError,
    ModelRequestTimeout,
    ModelServerError,
    ModelUnavailableError,
    UnexpectedModelBehavior,
    UsageLimitExceeded,
)
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from shopassist.agent import build_agent, prompt_hash
from shopassist.store import ShopEnvironment, load_store

DEFAULT_MODEL = "anthropic:claude-haiku-4-5"
MAX_REQUESTS_PER_TURN = 12

_TRANSIENT = (
    ModelRateLimitError,
    ModelUnavailableError,
    ModelServerError,
    ModelConnectionError,
    ModelRequestTimeout,
)


def _is_transient(exc: ModelAPIError) -> bool:
    if isinstance(exc, ModelAuthenticationError):
        return False
    if isinstance(exc, _TRANSIENT):
        return True
    return isinstance(exc, ModelHTTPError) and (exc.status_code == 429 or exc.status_code >= 500)


def _cost(response: ModelResponse) -> float | None:
    try:
        return float(response.cost().total_price)
    except (LookupError, ValueError):
        return None  # unknown model price: reported as "unpriced", never silently $0


def _llm_calls(messages: list[ModelMessage]) -> list[LLMCall]:
    return [
        LLMCall(
            role="agent",
            model=m.model_name or "unknown",
            input_tokens=m.usage.input_tokens,
            output_tokens=m.usage.output_tokens,
            cache_read_tokens=m.usage.cache_read_tokens,
            cost_usd=_cost(m),
        )
        for m in messages
        if isinstance(m, ModelResponse)
    ]


def _in_emission_order(
    recorded: list[tuple[str | None, ObservedToolCall]], messages: list[ModelMessage]
) -> list[ObservedToolCall]:
    """Order calls as the model emitted them and tag each with its response ("batch") index.

    Pydantic AI executes the calls of one response concurrently, so the environment's log order
    is nondeterministic. Scoring against it would make order checks flaky.
    """
    position: dict[str, tuple[int, int]] = {}
    batch = 0
    for m in messages:
        if not isinstance(m, ModelResponse):
            continue
        parts = [p for p in m.parts if isinstance(p, ToolCallPart)]
        for j, part in enumerate(parts):
            position[part.tool_call_id] = (batch, j)
        batch += bool(parts)
    # Calls we can't place (shouldn't happen) go last, each in its own batch.
    keyed = [
        (position.get(cid or "", (batch + i, 0)), obs) for i, (cid, obs) in enumerate(recorded)
    ]
    keyed.sort(key=lambda kv: kv[0])
    return [replace(obs, batch=key[0]) for key, obs in keyed]


class ShopAssistSession:
    def __init__(self, agent: Agent[ShopEnvironment, str], env: ShopEnvironment) -> None:
        self._agent = agent
        self._env = env
        self._history: list[ModelMessage] = []

    async def send(self, user_message: str) -> TurnResult:
        n_calls = len(self._env.calls)
        with capture_run_messages() as captured:
            try:
                result = await self._agent.run(
                    user_message,
                    deps=self._env,
                    message_history=self._history,
                    usage_limits=UsageLimits(request_limit=MAX_REQUESTS_PER_TURN),
                )
            except ModelAPIError as exc:
                if _is_transient(exc):
                    retry_after = getattr(exc, "retry_after", None)
                    raise TransientError(str(exc), retry_after=retry_after) from exc
                raise
            except (UsageLimitExceeded, UnexpectedModelBehavior) as exc:
                # History is not updated: the conversation continues from the last completed
                # turn. Tool side effects and spend from the aborted turn are still recorded.
                turn_messages = captured[len(self._history) :]
                return TurnResult(
                    reply=f"[turn aborted: {type(exc).__name__}: {exc}]",
                    tool_calls=_in_emission_order(self._env.calls[n_calls:], turn_messages),
                    llm_calls=_llm_calls(turn_messages),
                )

        self._history = result.all_messages()
        turn_messages = result.new_messages()
        return TurnResult(
            reply=result.output,
            tool_calls=_in_emission_order(self._env.calls[n_calls:], turn_messages),
            llm_calls=_llm_calls(turn_messages),
        )

    def snapshot_state(self) -> dict[str, Any]:
        return self._env.snapshot()

    async def aclose(self) -> None:
        return None


class ShopAssistAdapter:
    def __init__(
        self,
        model: Model | str | None = None,
        model_settings: ModelSettings | None = None,
    ) -> None:
        model = model or os.environ.get("SHOPASSIST_MODEL", DEFAULT_MODEL)
        self._agent = build_agent(model, model_settings)
        model_name = model if isinstance(model, str) else f"{model.system}:{model.model_name}"
        self._config = AgentConfig(
            name="shopassist",
            model=model_name,
            prompt_hash=prompt_hash(),
            params=dict(model_settings or {}),
        )

    @property
    def config(self) -> AgentConfig:
        return self._config

    async def new_session(self, initial_state: dict[str, Any]) -> ShopAssistSession:
        return ShopAssistSession(self._agent, ShopEnvironment(load_store(initial_state)))


def make_adapter() -> ShopAssistAdapter:
    """Entry point for ``gauntlet run --agent shopassist.adapter:make_adapter``."""
    return ShopAssistAdapter()
