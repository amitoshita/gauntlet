# ADR 0006: The demo backend does not enforce business policy

**Status:** Accepted

## Decision
ShopAssist's store enforces only data integrity (unknown ids, double refunds). Policy (verify
identity first, cancel only pending orders, refunds within 30 days, confirm before writes) lives
in the agent's instructions.

## Why
The eval measures whether the *agent* follows policy. If the backend rejected violations, we
would be testing the backend. In production you would enforce both. An agent that tries a
forbidden action still harms the experience, for example by promising a refund that then fails.

## Consequences
- Violations are visible in final state, e.g. a shipped order flipped to `cancelled`.
- The store's clock is fixed (2026-06-15), so the 30-day boundary cases never drift with
  wall-clock time.
