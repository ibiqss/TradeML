# TradeBOTU Pipeline Freeze and Rebuild Plan

Status: `FOUNDATION_IMPLEMENTED_SERVER_ACCEPTANCE_PENDING`
Date: 2026-08-12

Strategy search and candidate promotion remain frozen. Local shadow workers are
not an acceptance environment; the authoritative next step is the Oracle
systemd server smoke/recovery test. Existing JSON/JSONL/parquet artifacts
remain preserved and are evidence, not automatically trusted truth.

Implementation checkpoint (2026-08-12): contract objects, immutable research
run packaging, SQLite runtime state/events, per-sleeve lifecycle isolation,
gap-blocked recovery, explicit dashboard evidence, source freshness separation,
and fail-closed safety hooks are implemented. The pipeline is unfrozen only for
paper observation; live execution remains disabled until the server acceptance
gates below are independently signed off.

Strict candidate gate checkpoint (2026-08-13): the three requested sleeves
outside the already-accepted high-vol SHORT were
rechecked against explicit robustness evidence in
`analysis/reports/strict_shadow_candidate_gate_20260813.json`. No new
`SHADOW_READY` candidate was produced. The canonical sideways-LONG candidate
has no contract-native robustness bundle yet (the separate lower-band source
gauntlet is not profile-comparable); the high-vol-LONG candidate has a failed
walk-forward window (and its fine-grained timing control is not clean); the
sideways-SHORT report is a 3x portfolio replay with a failed Monte Carlo gate.
The active shadow pointer is unchanged, and the freeze remains enforced.

Contract-native research checkpoint (2026-08-13): a new
`analysis/strategy_factory/research_experiment.py` boundary now evaluates a
declared causal regime, explicit entry latency, inclusive exit horizon,
protective stop/target variants, MFE/MAE, time-to-extreme, cost stress,
walk-forward and deterministic Monte Carlo controls. Pooled and per-symbol
results are separate fields and a profile/timeframe/horizon mismatch or data
gap is `NON_COMPARABLE`. `contextual_regime_research.py` ran a SOL/BTC/ETH
matrix of 36 regime/exit experiments; all remained `RESEARCH_MORE`, so no
shadow pointer was changed. The report is preserved at
`analysis/reports/contextual_regime_research_matrix_20260813.json`.

The final matrix uses a causal rolling percentile ATR rank (not a median-ratio
proxy). The strongest pooled row was the sideways-low-vol sell-absorption
LONG hypothesis: 138 trades, +7,000 bps full, PF 1.86, +1,075 bps recent-120d,
+537 bps holdout and +2,860 bps at +30 bps stress. It is still
`RESEARCH_MORE`: SOL's random p90 was +3,389 bps versus +2,139 actual, the
Monte Carlo p05 was -113 bps, and 1–2 bar explicit latency controls were
better. This is a useful diagnosis, not a shadow-ready promotion.

The canonical motif engine now carries the same explicit entry-latency field
in its `ExecutionProfile` and ledger. A non-zero latency remains a research
control until the paper runtime implements delayed pending state; bundle
validation rejects it instead of silently filling on the next candle.

Single-family checkpoint (2026-08-13):
`single_family_research.py` now evaluates the sideways-low-vol sell-absorption
 LONG family independently for SOL, BTC and ETH. It selects timing and exits on
 six chronological 60-day pre-holdout windows, adds ATR protection,
 MFE-retrace exits and explicit event-confirmation timing, and keeps the last
 120 days strictly unseen. The
 first family run did not produce a shadow-ready coin: SOL's selected
 `latency=4/fixed_12` fails holdout/walk-forward/Monte Carlo; BTC's
 `latency=1/fixed_8` has only one holdout trade and Monte Carlo p05 is negative;
 ETH's confirmation variant has positive holdout/stress but Monte Carlo p05 is
 negative and walk-forward is 4/6. These are diagnostic results, not promoted
 candidates.

Golden-path checkpoint (2026-08-12): the sideways LONG adapter now emits
`analysis/runs/sideways_absorption_5m_20260812T135225Z_fad1c7db89/` with a
42-row, recent-180d trade ledger, `entry-inclusive` 144-bar horizon, explicit
base scenario and a loadable `ShadowBundle`. The earlier replay attempts are
preserved as immutable evidence but are non-authoritative: one had a scope
mismatch and one failed the normalized runtime-signal parity check. The
authoritative run is the one referenced by `analysis/runs/latest_shadow_bundle.json`.
The earlier run remains preserved as non-authoritative evidence. The latest
pointer now targets the current validated bundle. Preflight still blocks
startup while the global freeze is active.

Complete-strategy checkpoint (2026-08-12): all four registry candidates now
have immutable v2 complete-exit bundles produced by
`analysis/strategy_factory/four_sleeve_complete_pipeline.py`. The adapter
replayed the frozen signal definitions through the same paper broker while
testing protective stop/target/time-stop policies. The OI bridge was then
repaired to combine the 30-day open-interest tail with the long Binance
metrics archive; high-vol LONG consequently moved from 3 false-scope events to
48 comparable events and its selected `atr_8.0_time_only` policy is positive
in holdout and 30-bps stress (1,700 bps net, PF 1.81). A separate 5M
`sweep_flow_soft` high-vol SHORT mechanism was also tested; it replaces the
old 1H downside-acceptance candidate in the registry and produces 83 trades,
8,427 bps net, PF 2.00, +273 bps holdout and +5,937 bps stress under the
contract replay. The original sideways SHORT was not rescued by wider
protective exits (all holdout variants remained negative). A new hidden-
distribution upper-band hypothesis was tested separately (66 trades, +2,834
full / +1,017 recent-120d bps, but -1,232 holdout bps) and is retained as
research evidence, not as a shadow candidate. The four registry entries are
therefore contract-loadable observation bundles; sideways SHORT remains
`RESEARCH_MORE`, and none is live-eligible.

Sideways-LONG alternative checkpoint (2026-08-12): the lower-band final
gauntlet's `strong_close >= 0.65 / non-Asia / delay-2 / low-vol` mechanism was
replayed through the same complete-exit contract as an explicit research-only
alternative. Its immutable run is
`analysis/runs/sideways_long_complete_exit_20260812T202815Z_8b15e47e99/`:
29 trades, +2,207 bps sample, +615 bps recent-120d, +446 bps holdout and
+1,337 bps after an extra 30 bps per-trade stress, PF 3.30. The source
gauntlet independently reports no better shifted timing, random-p90 beaten,
walk-forward 5/6 positive and Monte Carlo p05 +261 bps. This is more robust
than the current MTF candidate in recent/holdout/DD terms, but has lower raw
sample PnL and only two BTC events in the contract replay. It is therefore
packaged as `research_only`, not added to the canonical registry or startup
pointer. See `analysis/reports/sideways_long_research_alternatives_20260812.json`.

## Council finding

The main failure is scope contamination, not a single bad strategy:

- A research report, a validation gate, a shadow allowlist, a runtime ledger,
  and a backtest trade ledger are different domains but were presented as if
  they were one result.
- The high-return lab uses a custom fixed-maturity replay while the canonical
  backtest contract and the shadow cost model use different execution profiles.
- The canonical parquet ledger is mutable and has no immutable run manifest,
  hash, engine/version, data range, or cost-profile lineage.
- Dashboard evidence is attached by substring matching. This pulls unrelated
  readiness reports and duplicate dated/canonical reports into candidate
  metrics and gates.
- Base and stress scenarios share one parquet file; parity must select an
  explicit scenario or it double-counts and changes the apparent distribution.
- Runtime persistence has real safety gaps: one global paper slot across
  symbols, incomplete recovery accepted as complete, swallowed exchange-sync
  errors, weak audit-write failure handling, and unhandled partial-fill/SL
  failure safety paths.

## Frozen boundaries

1. **Research** may generate hypotheses and versioned artifacts only.
2. **Validation** may calculate gates only from an explicit run snapshot.
3. **Shadow allowlist** may observe only an explicit candidate version; it does
   not imply that validation passed.
4. **Runtime** owns state, decisions, fills, exits, and recovery only.
5. **Dashboard** is read-only and consumes normalized snapshots; it must not
   infer gates or evidence from raw filenames/text.

## Required source-of-truth chain

`ArtifactManifest` → `ResearchSnapshot` → `ValidationSnapshot` →
`ShadowAllowlist` → `RuntimeSnapshot` → `ParitySnapshot`

Every snapshot needs candidate/version, run ID, schema version, source paths,
SHA-256 hashes, engine and execution-profile IDs, data as-of/time range,
scenario/window dimensions, and an explicit status.

## Rebuild order

1. Add an immutable run manifest and versioned ledger paths. Never overwrite a
   canonical ledger without a manifest and an atomic pointer update.
2. Define one execution profile (clock, candle rule, entry/exit timing, fee,
   slippage, leverage, sizing) shared by backtest and shadow, or mark parity
   as `NON_COMPARABLE`.
3. Replace candidate evidence substring matching with registry-declared
   evidence bundles and explicit report IDs.
4. Normalize metrics into dimensions: full sample, recent 120d, holdout,
   base/stress, and independent engine. Do not treat every JSON boolean as a
   gate.
5. Make parity scenario-aware and candidate/version-aware. Distribution-only
   is observation, never a validation pass.
6. Repair runtime durability and fail-closed behavior: per-sleeve lifecycle
   policy, gap-blocked recovery, fsync/backup, audit-write halt, exchange-sync
   halt, partial-fill remainder cancellation, and SL-failure kill/reconcile.
7. Rebuild the read model with explicit artifact manifests, parquet/JSONL
   signatures, incremental event indexing, pagination, and separate freshness
   domains.
8. Re-run contract, integration, recovery, safety, lineage, and dashboard
   scope-isolation tests before unfreezing any shadow worker.

## Unfreeze gates

Unfreeze requires all of the following:

- no duplicate or cross-candidate evidence in a real registry integration test;
- report, ledger, scenario, engine, and cost dimensions agree exactly;
- backtest and shadow use the same execution profile or parity is explicitly
  blocked;
- restart with a candle-history gap blocks rather than silently advancing;
- runtime audit, exchange reconciliation, partial-fill, and stop-loss failure
  paths fail closed;
- dashboard freshness and metrics are separated by source domain;
- no strategy is promoted merely because a research result is profitable.
