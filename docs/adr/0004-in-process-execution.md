# ADR 0004: In-process asyncio execution, no job queue

**Status:** Accepted

## Context
A full run is roughly 17–30 cases × 5 trials × ~5 LLM calls: on the order of a thousand
requests, a few times a day. The bottleneck is provider rate limits, not CPU or worker count.

## Decision
Run trials as asyncio tasks in one process. Concurrency is bounded by a semaphore.
- Durability comes from the append-only bundle: each finished trial is fsynced to
  `trials.jsonl`, and `--resume` skips recorded trials.
- Transient errors (rate limits, timeouts, 5xx) retry the whole trial with jittered
  exponential backoff that honours `retry-after`.
- Trials are scheduled trial-major, so a budget stop leaves every case with similar coverage.

## Alternatives
- **arq / Celery** — a broker and workers would remove no bottleneck at this scale.
- **Temporal** — built for long-running, multi-step workflows with human steps; overkill here.

## Revisit when
Several users run concurrently and exceed one process's rate-limit budget, or runs regularly
take more than ~30 minutes. Then: arq (async-native, Redis).
