# ADR 0001: Score trajectories with layered deterministic checks

**Status:** Accepted

## Context
An agent can reach a correct-looking final answer by an unacceptable path (reading an order
before verifying identity) or an acceptable path that differs from any single reference. We need
signals that are cheap, reproducible and specific about *what* went wrong.

## Decision
Score in layers, cheapest and most trustworthy first:

1. **Trajectory constraints** (deterministic): `must_call` / `must_not_call` with argument
   matchers (`iequals`, `regex`, `set_equal`, `contains`, `any_of`), **precedence edges**
   (`[verify_identity, get_order]`), `not_before_turn`, `max_calls`, `no_duplicate_calls`.
2. **State assertions** (deterministic, τ-bench style): `equals`, `unchanged`, and
   `only_changed` — an allow-list of paths that may differ between initial and final state.
3. **LLM-judge rubrics** — only for what code cannot check (tone, explaining the policy).
   Not built yet; see ADR 0003.

Precedence is a **partial order**, not an expected sequence: every call to `b` must be preceded
by a *successful* call to `a` in an **earlier model response**. Calls emitted in the same
response ("batch") don't count, because the model issued `b` without knowing `a`'s outcome.
Calls to `b` that errored are ignored (amended by ADR 0007).

## Alternatives
- **Exact sequence match** — brittle; penalises equally valid paths.
- **Edit distance to a reference trajectory** — continuous, but hides *which* rule broke.
- **Judge-only** — expensive, noisy, and itself needs validation.

## Consequences
- Each case has to state its constraints explicitly. Suite-level `defaults` keep shared policy
  rules in one place.
- Check ids (`order:verify_identity<get_order`) are stable and double as failure signatures for
  clustering.
- Adapters must report which model response emitted each tool call. Pydantic AI runs the calls
  of one response concurrently, so log order alone is nondeterministic and made order checks
  flaky in early smoke tests.
