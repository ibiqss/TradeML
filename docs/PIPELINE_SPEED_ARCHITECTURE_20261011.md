# Pipeline speed architecture — 2026-10-11

Status: APPROVED by the maintainer (2026-10-11), executed in the order below.
Progress: phases 0-4 implemented 2026-10-11 (phase 0 committed 844c75fa); phase 5 in progress.
Every phase is a pure speed/architecture change unless it says "protocol":
results of existing registrations must stay byte-identical, proven by an
old-vs-new digest comparison on real registered inputs before commit.

## Why

A TREND_BREADTH_LIQ control roster (2010 cases) was projected at ~11 h, the
gate pass at ~20 min without controls, the portfolio test at ~6 min. Root
causes found (see commit history of this date):

| Cause | Where | Effect |
|---|---|---|
| pandas deep-copies `DataFrame.attrs` on every derived object; per-cell reads on frames carrying `rule_lifecycle_inputs` | controls sampling/counting loops | >80 min per random control |
| per-bar string round-trips | `evaluate_program` entry times, lifecycle receipt parsing | ~50% of a control case |
| every validation step recomputes the same deterministic result in a new process | report → independent → gates → portfolio | oracle ran 3–4× per chain |
| immutable inputs re-validated / re-serialized per engine run | 5m stop tables, `economic_input_hash` | tens of seconds per run |
| full engine replay per random null case, then again in gates | controls v2 | 2000 backtrader runs |

Phase 0 (done 2026-10-11, commit "Make controls/gates fast"): the hot spots
above, seeded control audit in gates, `tools/frozen_worktree.py`, snapshot
refresh fixes. Real-data equivalence: 6/6 control cases identical digests.

## Phase 1 — Controls v3 (protocol, new registrations only)

`registered_rule_controls_v3`, selected at `rule-lock-controls` time; v2 stays
for existing registrations.

* **Random null (decision): sequential engine-faithful test.** Same v2
  random-setup null (same eligible OOS owner bars and counts, full engine:
  stops, maker fills, funding, wallet caps), run in preregistered batches of
  B = 30 cases in run-index order. After each batch, with k = runs whose final
  equity >= baseline out of n: stop PASS if the one-sided Clopper-Pearson
  (confidence 1 - 0.025/K for K = 34 preregistered looks, Bonferroni) upper bound of k/n is < 0.10, stop FAIL if the lower bound is > 0.10, else
  continue up to n_max = 1000 (then the v2 p90 rule decides). A clearly good or
  clearly bad candidate stops after 30-90 engine runs (zero exceedances: PASS at 90); only candidates near
  the threshold pay for more. Gates verify the stopping rule exactly: every
  case below the stop index completed, none above it claimed, and no earlier
  batch boundary would already have stopped.
  (Rejected alternative: a numpy trade-relocation null - 5m stop, maker and
  checkpoint path effects make it only approximate.)
* **Drawdown/terminal risk (reported under the `monte_carlo` gate name, but a RISK bootstrap of the realized return stream, not a price-path robustness test):** stationary bootstrap (mean block 7 days)
  of the baseline daily MTM wallet returns over the OOS window, 10 000 paths:
  p95 max DD and p05 terminal equity vs the registered limits. Runs for the
  5m stop model too (v2 synthetic-price MC is CAPABILITY_REQUIRED there).
* **Unchanged full-engine cases:** baseline, forward, timing 1/4/12/24,
  stress S1–S4.
* **Gates:** recompute the bootstrap (seconds), the stopping decision, and the
  seeded audit sample of engine cases (all non-random + 50 random).

Acceptance: stopping-rule unit tests (PASS/FAIL/continue boundaries, n_max
fallback equals the v2 p90 rule), gates reject a roster stopped early/late or
with a skipped index, bootstrap determinism by seed, tampered outcome rejected. Then TREND_BREADTH_LIQ is
re-registered as v2 (identical program, new code, controls v3) — approved.

## Phase 2 — Automatic frozen-code dispatch

`rule-chain`/governed actions compare the registration's code pins with the
working tree. On mismatch they run the action from
`tools/frozen_worktree.py` (tag recorded at registration; copies, never
links), then `sync` the evidence back. Registrations record `source_tag`.
Acceptance: an edited main tree can still execute/report/gate an older
registration end to end; conflict on both-sides edits aborts.

## Phase 3 — Content-addressed evidence cache

`research/execution/evidence_cache.py`: `cached(kind, key_material, fn)`
stores canonical JSON results under
`analysis/research_protocol/cache/<kind>/<sha256>.json`. Key = function id +
SHA-256 of every pinned code file it imports + every input byte hash +
canonical arguments. Consumers: raw replay, oracle comparison, gate
measurements, lifecycle reference, control cases. Validators always
re-authenticate keys and recompute a seeded sample (default 1 in 20, every
first use per process); any mismatch deletes nothing, fails loudly and marks
the cache entry contradicted. Cache entries are evidence-adjacent, not
evidence: reports keep citing their own artifacts.
Acceptance: chain run twice → second run reuses; tampered entry detected;
results identical to uncached.

## Phase 4 — Immutable engine metadata (narrowed, done)

Moving `signal_origins`/`signal_policies`/`rule_lifecycle_inputs` out of
`DataFrame.attrs` would touch 12+ modules including the runtime observer and
the archived `engine_frames` format. The trap itself is the deep copy pandas
makes of attrs on every derived frame, so instead:

* `rule_lifecycle_inputs` is a recursively immutable `_FrozenDict`/`_FrozenList`
  (`research/strategies/rule_program.py: freeze/thaw`): a deep copy returns the
  same object (O(1)), in-place tampering raises `TypeError`, JSON and therefore
  every hash are byte-identical to plain dicts, pickling round-trips.
* `signal_policies` joins `signal_origins`/`signal_scheduling` as a
  `_ShallowCopyDict`; archives restored by `deserialize_engine_frames` get the
  same types.

Tamper tests now replace the attr with an altered `freeze(thaw(...))` copy and
also assert that in-place mutation is refused.

## Phase 5 — numpy engine kernel, backtrader as oracle

An event-driven numpy kernel for the registered v8 lifecycle subset (next-open
entries with latency, shared wallet sizing, 5m mark stops, horizons,
checkpoints/continuation/signal exits, funding cash, portfolio caps, loss
pause). Unsupported features → explicit CAPABILITY_REQUIRED fallback to the
backtrader engine. Gates compare kernel vs backtrader ledger/wallet for the
selected run (the existing engine becomes the oracle, like the scalar rule
oracle). Acceptance: identical trades/cash/funding/wallet on every fixture and
all registered runs; differential fuzz on random programs.

## Order and rules

1 → 2 → 3 → 4 → 5. No strategy research in between (maintainer rule). Each
phase: tests (`-n 4`), old-vs-new digest equality on real inputs, commit.
Background data refresh (`data/snapshots/refresh_20261011`, 2022-01 →) keeps
running throughout.
