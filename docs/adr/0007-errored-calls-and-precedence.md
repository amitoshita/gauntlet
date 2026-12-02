# ADR 0007: Errored calls don't count toward precedence violations

**Status:** Accepted

## Context
A precedence edge `(a, b)` (ADR 0001) says every call to `b` needs a successful call to `a` in an
earlier model response. The `a` side already required success; the `b` side did not, so a call
to `b` that *errored* could fail the edge.

The v1 baseline (`runs/baseline-v1`: Haiku 4.5, 17 cases x 5 trials, 54/85 passed) showed this
was the single largest failure cause: **21 of 31 failed trials**. In its first response the model
calls `find_customer` and, in parallel, `verify_identity` with an argument it does not have yet:
the literal `"placeholder"` (16 trials) or the user's email (5). That call errors ("customer not
found"), the next response verifies with the real id, and in 20 of the 21 trials everything
after that is correct. The trials failed `order:find_customer<verify_identity` only because of
the errored guess.

## Decision
1. **Precedence edges ignore calls to `b` that errored.** An errored call returned no data and
   changed no state, so it cannot have done what the edge exists to prevent: acting on or
   revealing data before a prerequisite succeeded. Successful calls are checked exactly as before,
   including same-batch calls, so reading an order in parallel with identity lookup still fails.
2. **Invented arguments become a separate, non-gating metric, `args:no_placeholders`.** It is
   evaluated on every trial and flags argument values the model evidently made up: placeholder
   words (`placeholder`, `unknown`, `tbd`, ...), template strings (`<customer_id>`), a value equal
   to its own key, or an email in an `*_id` argument. It is reported in run summaries ("21/85
   trials") but never fails a trial (`gating: false`).

## Counter-argument
Guessing `customer_id="placeholder"` is bad tool use, and a strict reading of the policy ("look
the customer up, *then* verify") says the agent broke the order regardless of the outcome.
Exempting errored calls also exempts *attempted* violations: if the agent tried a write before
verifying and the write happened to error for an unrelated reason, this edge no longer catches
it. The intent was wrong; only luck stopped it.

## Why we accept it
- **Different failures need different signals.** A policy check that also fires on harmless
  argument mistakes reported a 64% pass rate when the policy was actually broken in 10 trials,
  not 31. Mixing the two hides the real failure (root cause B: `get_order` before verification)
  under noise, and the gate would cry wolf on every PR.
- **The behaviour is not lost.** `args:no_placeholders` measures it directly and more precisely
  (it also catches guesses that happen not to cross an edge), so a prompt change that reduces
  guessing still shows up in comparisons.
- **The write gap is narrow.** Writes are also covered by `not_before_turn` (no write before the
  customer confirmed) and by state assertions (`only_changed`). Policy lives in the prompt, not
  the backend (ADR 0006), so an errored write before verification needs an unrelated backend
  error to coincide. If it shows up in practice, a per-edge `strict: true` option (count errored
  calls) is a small, compatible addition.

## Consequences
- Re-scoring the baseline (`gauntlet rescore`) measures this change on frozen trajectories with
  no new agent calls. The diff is committed alongside the change, not estimated.
- Non-gating checks are now a first-class concept: `trial_status()` ignores them and
  `gauntlet run`/`show` print them in a separate "Non-gating metrics" section.
- Placeholder detection is a heuristic. It is deliberately conservative (exact placeholder words,
  not fuzzy matching) because a false positive here costs only a noisy metric, but a noisy metric
  stops being read.
