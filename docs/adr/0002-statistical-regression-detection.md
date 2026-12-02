# ADR 0002: Declare regressions only with statistical evidence

**Status:** Proposed (implementation: week 2)

## Context
LLM agents are non-deterministic. The same case can pass 4/5 times. Comparing single runs
mistakes noise for regressions, and the reverse.

## Decision
- Run each case N times (default 5). The trial is the unit of observation; trials with
  `errored` status (infrastructure failures) are excluded, never counted as failures.
- **Suite level (primary gate):** paired cluster bootstrap. Resample cases, then trials within
  each case, for baseline and candidate; 95% CI on the mean per-case pass-rate delta.
- **Case level:** two-sided Fisher exact test per case with Benjamini–Hochberg FDR (q = 0.1).
- **Gate:** fail if the suite CI is entirely below 0 *and* the drop is ≥ 3 pp, or if any case is
  significant after FDR. Report the minimum detectable effect, so "not significant" is never
  read as "no regression".
- Validate the method with A/A comparisons and injected regressions, by resampling a large
  trial pool.

## Alternatives
- **McNemar** — needs paired outcomes; trial i of baseline and trial i of candidate are not pairs.
- **Bayesian hierarchical (beta-binomial) model** — arguably the best fit; harder to explain in a
  PR comment. Candidate for later.
- **Threshold on raw pass-rate delta** — what this project exists to replace.

## Consequences
At N=5, per-case tests only detect collapses (5/5 → 0/5, p ≈ 0.008). Moderate degradation is
caught at suite level. Both limits are reported in the output.
