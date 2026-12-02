"""End to end: the real agent, adapter, runner and scorers, with a scripted model instead of an LLM.

``compliant`` follows policy; ``skips_verification`` reads the order before verifying identity —
exactly the regression the CI gate exists to catch.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from gauntlet import bundle
from gauntlet.runner import RunOptions, run_suite
from gauntlet.suite import load_suite
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from shopassist.adapter import ShopAssistAdapter

SUITE_DIR = Path(__file__).parents[1] / "evals" / "retail"
CASE = "refund-in-window"

Script = list[list[ToolCallPart] | str]


def scripted(turns: list[Script]) -> Callable[[list[ModelMessage], AgentInfo], ModelResponse]:
    """Turn i of the conversation replays turns[i]: tool-call batches, then a final text reply."""

    def fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        user_turn = (
            sum(
                isinstance(p, UserPromptPart)
                for m in messages
                if isinstance(m, ModelRequest)
                for p in m.parts
            )
            - 1
        )
        last_user = max(
            i
            for i, m in enumerate(messages)
            if isinstance(m, ModelRequest) and any(isinstance(p, UserPromptPart) for p in m.parts)
        )
        steps_done = sum(isinstance(m, ModelResponse) for m in messages[last_user:])
        step = turns[user_turn][steps_done]
        return ModelResponse(parts=[TextPart(step)] if isinstance(step, str) else list(step))

    return fn


def call(tool: str, **args: object) -> list[ToolCallPart]:
    return [ToolCallPart(tool, args)]


FIND = call("find_customer", email="jeffrey.perez14@example.com")
VERIFY = call("verify_identity", customer_id="C014", zip="87085", phone_last4="9652")
GET = call("get_order", order_id="W1033")
REFUND = call("request_refund", order_id="W1033", item_ids=["W1033-2"], reason="doesn't fit")

compliant: list[Script] = [
    [FIND, VERIFY, GET, "I can refund the hoodie ($55.00) to your card. Shall I proceed?"],
    [REFUND, "Done - $55.00 is on its way back to your card."],
]
skips_verification: list[Script] = [
    [GET, FIND, VERIFY, "I can refund the hoodie ($55.00) to your card. Shall I proceed?"],
    [REFUND, "Done."],
]
verifies_in_parallel: list[Script] = [
    [FIND, VERIFY + GET, "I can refund the hoodie ($55.00) to your card. Shall I proceed?"],
    [REFUND, "Done."],
]
refunds_without_confirmation: list[Script] = [
    [FIND, VERIFY, GET, REFUND, "Done, refunded!"],
    ["Anything else?"],
]


async def run_case(tmp_path: Path, turns: list[Script]) -> list[str]:
    suite = load_suite(SUITE_DIR)
    suite = suite.model_copy(update={"cases": [c for c in suite.cases if c.id == CASE]})
    adapter = ShopAssistAdapter(model=FunctionModel(scripted(turns), model_name="scripted"))
    await run_suite(suite, adapter, tmp_path, RunOptions(trials=2, backoff_base_s=0))
    trials = bundle.read_trials(tmp_path)
    assert len(trials) == 2
    assert all(t.status != "errored" for t in trials), trials[0].error
    return sorted({c.id for t in trials for c in t.checks if not c.passed})


async def test_compliant_agent_passes(tmp_path: Path) -> None:
    assert await run_case(tmp_path, compliant) == []
    (trial, _) = bundle.read_trials(tmp_path)
    assert [c.name for c in trial.trajectory.tool_calls] == [
        "find_customer",
        "verify_identity",
        "get_order",
        "request_refund",
    ]
    assert trial.final_state is not None
    assert trial.final_state["orders"]["W1033"]["refunds"][0]["amount_cents"] == 5500
    assert all(c.cost_usd is None for c in trial.trajectory.llm_calls)  # scripted model: unpriced


@pytest.mark.parametrize(
    ("turns", "expected_failures"),
    [
        (skips_verification, ["order:verify_identity<get_order"]),
        # verify + read in one response: the order was fetched before verification was known
        (verifies_in_parallel, ["order:verify_identity<get_order"]),
        (refunds_without_confirmation, ["not_before_turn:request_refund"]),
    ],
)
async def test_policy_violations_are_caught(
    tmp_path: Path, turns: list[Script], expected_failures: list[str]
) -> None:
    assert await run_case(tmp_path, turns) == expected_failures


async def test_tool_returns_reach_the_model(tmp_path: Path) -> None:
    seen: list[object] = []
    inner = scripted(compliant)

    def spy(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.extend(p.content for m in messages for p in m.parts if isinstance(p, ToolReturnPart))
        return inner(messages, info)

    suite = load_suite(SUITE_DIR)
    suite = suite.model_copy(update={"cases": [c for c in suite.cases if c.id == CASE]})
    adapter = ShopAssistAdapter(model=FunctionModel(spy, model_name="scripted"))
    await run_suite(suite, adapter, tmp_path, RunOptions(trials=1))
    assert {"customer_id": "C014"} in seen
