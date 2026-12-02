# ADR 0005: Framework-agnostic adapter boundary; Pydantic AI for the demo agent

**Status:** Accepted

## Decision
- Gauntlet never imports an agent framework. An `AgentAdapter` creates sessions against a fresh
  environment, reports each turn's tool calls (with emitting-response batch), LLM usage and cost,
  and snapshots state.
- Adapters translate provider failures into `TransientError`. An agent looping past its request
  limit is *agent behaviour*, so the turn ends and the trial is scored normally.
- The demo agent (ShopAssist) uses **Pydantic AI**: typed tools, provider-agnostic, small, and
  `FunctionModel` makes end-to-end tests deterministic and free.

## Alternatives
- **LangGraph** — graph abstractions are overkill for a linear tool loop.
- **OpenAI Agents SDK** — leans toward OpenAI.
- **Plain tool loop** — fully transparent, a close second. Planned as a second adapter to prove
  the boundary is framework-agnostic.
