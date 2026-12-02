# ADR 0003: Calibrate LLM judges against human labels before letting them gate

**Status:** Proposed (implementation: week 4)

## Decision
- Binary verdicts per rubric with structured output (`evidence`, `reasoning`, `verdict`).
- ~100–150 human-labelled trials, labelled blind to the judge's verdict.
- Per rubric: Cohen's kappa (with bootstrap CI), TPR and TNR. Only rubrics with kappa ≥ 0.6
  can gate; the rest are reported only.
- Calibration is tied to the judge config hash, so changing the judge prompt or model
  invalidates it.
- Re-label a subset later to measure intra-rater agreement, which is the ceiling a judge can
  reach.
