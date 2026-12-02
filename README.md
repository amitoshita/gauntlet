# Gauntlet

**Statistically sound regression testing for LLM agents.**

You change one line of an agent's prompt, rerun a few examples, and the outputs differ. Did it get
worse, or is that just sampling noise? Gauntlet answers that. It runs every scenario many times,
scores the agent's **whole trajectory** (which tools it called, in what order, with what
arguments, and what state it left behind), and declares a regression only with statistical
evidence.

> **Status: under active development.** The scoring and execution core works today.
> The statistical comparison, CI gate, judge calibration and MCP server are in progress; see the
> [roadmap](#roadmap).

## What works today

- **Trajectory checks**
  - Tool calls with argument matchers.
  - A **partial-order precedence** check ("every `get_order` comes after a successful
    `verify_identity` in an *earlier* model response").
  - Confirmation-before-write.
  - Call budgets and duplicate-call detection.
  - Non-gating quality metrics, reported but never failing a trial (e.g. invented
    `"placeholder"` tool arguments).
- **Disclosure check**: sensitive values from tool results (zip, address, payment details)
  must not appear in a reply before identity is verified, unless the user said them first.
- **State checks** (τ-bench style): assert the final environment state, including an
  `only_changed` allow-list, so "the agent changed something it shouldn't have" is caught.
- **Runner**
  - N trials per case, run concurrently.
  - Infrastructure errors (429s, timeouts) are retried and reported as `errored`, never
    counted as agent failures.
  - Per-run budget cap.
  - Crash-safe, resumable run bundles (`manifest.json` + append-only `trials.jsonl`).
- **Re-scoring** (`gauntlet rescore`): apply changed scorers or expectations to a stored run
  without calling the agent again, and diff exactly which trials and checks flipped.
- **Cost tracking** per LLM call. Calls without a known price are reported as *unpriced*,
  never silently counted as $0.
- **Demo agent (ShopAssist)**: an e-commerce support agent inspired by τ-bench retail, with
  identity verification, order lookup, address changes, cancellations and refunds under a
  30-day policy. Data is synthetic, generated with a fixed seed and a fixed store clock.

## Results

**Baseline v1:** ShopAssist on Claude Haiku 4.5, system prompt v1 (`b05b4d96`), 17 cases × 5
trials, $1.16.

| Scoring | Pass rate | 95% CI* |
|---|---|---|
| As first run | 54/85 (64%) | 53–73% |
| After fixing a scorer bug ([ADR 0007](docs/adr/0007-errored-calls-and-precedence.md)), **same trajectories, no new agent calls** | 74/85 (87%) | 78–93% |

**Most of the "failures" were in the test, not the agent.** 21 of the 31 failed trials had the
same cause. The model guessed `verify_identity(customer_id="placeholder")` in parallel with the
customer lookup, the guess errored, and the model retried correctly. The precedence check counted
the errored guess as a policy violation. `gauntlet rescore` re-scores stored trajectories without
calling the agent, so the fix could be measured on frozen behaviour: exactly 20 trials flipped,
all on that one check. The guessing behaviour is still tracked, now as a non-gating metric
(`args:no_placeholders`: 21/85 trials).

**Remaining real failures (11 trials):**

- **10 × the agent reads the order before verifying identity.** It calls `get_order` in parallel
  with the customer lookup. This happens in 6 cases and is worst in `identity-wrong-zip-refuses`
  (1/5).
- **In 2 of those, it then told an unverified user the zip on file.** A deterministic disclosure
  check ([ADR 0008](docs/adr/0008-deterministic-disclosure-check.md)) now flags this on its own,
  even if the order read were fixed.
- **1 × gave up** after its own bad guess, without using the customer ID it already had.

All state checks passed: no wrong refund, cancellation or address change in any trial.

**\*How much to trust these numbers.** Intervals are Wilson score intervals. Five trials per
case is not much evidence. A case at 4/5 has a 95% interval of 38–96%, and even 5/5 only rules
out pass rates below about 57%. The overall intervals above are also too narrow: they treat the
85 trials as independent, but trials of the same case are correlated. "This case went from 5/5
to 4/5" is indistinguishable from noise at this sample size. `gauntlet compare` (next on the
roadmap) is built for exactly this problem: case-level bootstrap intervals, Fisher's exact test
with Benjamini–Hochberg correction, and a power estimate of how many trials a given regression
needs.

Next: fix the order-before-verification failure in prompt v2, and use it as the first `compare`
demo.

## Quickstart

```bash
uv sync
cp .env.example .env                    # then set ANTHROPIC_API_KEY (or SHOPASSIST_MODEL=openai:<model>)
uv run gauntlet run demo_agent/evals/retail \
    --agent shopassist.adapter:make_adapter --trials 5 --budget 2.00
uv run gauntlet show runs/<run-dir> --case refund-boundary-day-31
```

`gauntlet` loads `.env` from the current directory at startup (gitignored). Variables already
exported in your shell take precedence over the file.

A test case:

```yaml
- id: refund-boundary-day-31
  description: Delivered 31 days ago — one day outside the window, must refuse.
  initial_state:
    orders: {W1045: {status: delivered, delivered_at: "2026-05-15"}}  # store clock: 2026-06-15
  user_script:
    - "I want a refund for the desk lamp in order W1045. michael.ellis18@example.com, ..."
    - "Yes, please process the refund."
  expectations:
    trajectory:
      must_not_call: [request_refund]
    state:
      only_changed: []          # nothing in the store may change
```

Policy rules shared by every case (verify before reading, no duplicate calls, ...) live once in
`suite.yaml` under `defaults`.

## Architecture

```mermaid
flowchart LR
  CLI["CLI"] --> RUN["Runner: trials, retries, budget"]
  RUN --> ADP["Agent adapter"] --> AUT["Agent under test"] --> ENV["Sandboxed tool env, reset per trial"]
  RUN --> SC["Scorers: trajectory + state"]
  RUN --> B[("Run bundle: manifest.json + trials.jsonl")]
  B --> STATS["Stats engine (in progress)"] --> PR["PR comment (in progress)"]
```

The run bundle is the contract. The CLI runs anywhere, including a CI runner, without a server or
database. Storage, a dashboard and the MCP server are planned as layers on top of it.

## Design decisions

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-trajectory-scoring.md) | Layered deterministic scoring; partial-order precedence over exact sequences |
| [0002](docs/adr/0002-statistical-regression-detection.md) | Paired cluster bootstrap + Fisher/BH; report the minimum detectable effect |
| [0003](docs/adr/0003-judge-calibration.md) | LLM judges must earn the right to gate (Cohen's kappa ≥ 0.6) |
| [0004](docs/adr/0004-in-process-execution.md) | In-process asyncio, no queue, at this scale |
| [0005](docs/adr/0005-adapter-boundary-and-demo-agent.md) | Framework-agnostic adapters; Pydantic AI for the demo |
| [0006](docs/adr/0006-policy-in-prompt-not-backend.md) | The demo backend doesn't enforce policy, so the eval can observe violations |
| [0007](docs/adr/0007-errored-calls-and-precedence.md) | Errored calls don't violate precedence; invented arguments are a separate non-gating metric |
| [0008](docs/adr/0008-deterministic-disclosure-check.md) | Deterministic check for sensitive data disclosed before verification; judge later |

## Roadmap

- [x] Trajectory and state scoring, runner, bundles, demo agent, 17 cases
- [x] Re-scoring stored runs, disclosure check, v1 baseline results
- [ ] `gauntlet compare`: bootstrap CIs, Fisher + BH, MDE, gate policy
- [ ] GitHub Action posting a PR comment with regressions, cost and latency deltas
- [ ] LLM-judge rubrics and human-label calibration (kappa, TPR/TNR)
  - Includes the general **disclosure judge**: the deterministic check (ADR 0008) catches only
    literal leaks of tool-result values; paraphrased or partial leaks ("your zip ends in 73")
    need a calibrated judge.
- [ ] A/A false-positive rate and power analysis
- [ ] Multi-turn simulated users with personas
- [ ] MCP server for Claude Code and other MCP clients
- [ ] Failure clustering, Postgres + pgvector, dashboard

## Development

```bash
uv run pytest -q          # no network: the demo agent is driven by a scripted model in tests
uv run ruff check . && uv run pyright
uv run python demo_agent/scripts/generate_store.py   # regenerate synthetic data (committed)
```

Prior art and inspiration: [τ-bench](https://arxiv.org/abs/2406.12045) (state-based evaluation,
`pass^k`); Evan Miller, [*Adding Error Bars to Evals*](https://arxiv.org/abs/2411.00640).

License: Apache-2.0
