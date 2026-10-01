# Three-reference shadow contract — 2026-09-08

Status: IMPLEMENTATION_IN_PROGRESS. This document is not a research acceptance
report, a bundle or observation permission. Live execution remains blocked.
No server activation is authorized by this document.

## Identity and clocks

| Reference | Signal / entry | Exit |
| --- | --- | --- |
| LONG_FROZEN_CORE_69K | Closed hourly candle N; entry N+5 open, latency=4 | H48; declared BTC/SOL extension to H96 evaluated at H48 only |
| SHORT_CAUSAL_RANKER_SIDEWAYS_H96 | Closed hourly candle N; entry N+1 open | H96 |
| SHORT_CAUSAL_RANKER_TRANSITION_H96 | Closed hourly candle N; entry N+1 open | H96 |

All timestamps carry UTC timezone. Candle timestamps denote bar **open**;
features become available at the bar close. H is inclusive of the entry bar:
exit_index = entry_index + H - 1. A historical close fill is not an executable
next-open fill; these scenarios must retain different IDs and ledgers.

These references do not rename or replace the historical five catalog identities.
In particular the two SHORT references are not the legacy H72 feature guard,
high-vol sweep-flow or upper-flow strategy.

New registry deployments declare a `deployment_contract` with
`schema_version=shadow_roster_v1`, `live_execution_enabled=false`, and an exact
`candidate_ids` list. Missing, duplicate or substituted members fail validation.
This removes the implicit four-sleeve requirement for versioned deployments;
unversioned legacy registries retain their existing four-sleeve validation.
An empty research reset is not permission to run an empty deployment.

## Entry implementation

`live_trading/core/entry_schedule.py` defines `closed_bar_delayed_entry_v1`.
Nonzero latency requires that exact marker in bundle strategy parameters.
The paper broker persists the due timestamp when creating pending state.
Restart does not reset the delay. No early fill, no duplicate same-bar fill,
and no silently filling the next available candle after a missing due candle.
Such a missing candle requires recovery before proceeding.
Entry events retain planned and actual candle timestamps.

The broker also persists next-open horizon exit decisions. Synthetic tests run
the same clock paths in Backtrader's event loop and the paper broker. This is
not full historical feature or portfolio parity.

## Frozen SHORT model contract

`live_trading/core/frozen_model.py` verifies declared bytes before loading a
trusted, locally generated model. The enclosing bundle must pin the metadata
SHA-256. Metadata pins the model artifact SHA-256 and contains:

- schema_version=`frozen_ranker_v1`, candidate_id, candidate_version, symbol
- feature_schema_hash, ordered feature_columns, frozen training_medians
- fit_cutoff, max_training_label_available_at, inference_start, model_purpose
- model_available_at for production exports (not a historical model timestamp)
- threshold, threshold_source=`purged_training_only`, sklearn_version
- live_execution_enabled=false

Training label availability must precede the fit cutoff. Inference must not
precede the cutoff or inference_start. Purged models receive a new version;
they cannot silently inherit the historical full-sample result of legacy fits.
An already inspected evaluation interval is never relabeled untouched holdout.

Inference performs no fitting, median learning or threshold recalibration.
Feature order, artifact identity and library version mismatch fail closed.
Model loading is for trusted registered local artifacts only: a matching hash
is integrity evidence, not permission to deserialize untrusted pickle files.

The exact adapters now live in `live_trading/strategies/three_reference.py`.
The `three_reference_shadow` SignalEngine bridge loads declared bundles and
never falls back to a legacy sleeve. Missing versioned feature-frame contracts
and inference errors raise a blocking error instead of becoming neutral signals.
The actual streaming feature builder still needs to supply and validate that
contract: the bridge existing is not proof that production input is ready.

## LONG state implementation and remaining acceptance

The H48 extension thresholds must come from the declared frozen recipe, not be
refitted on runtime observations. Missing checkpoint context blocks comparison;
it is not equivalent to a false extension condition.

The rolling loss pause uses only realized outcomes: two losses in 48 hours cause
a 48-hour pause. Legacy opportunity reservations (including skipped setups) and
accepted-position lifecycle scheduling are distinct experiment variants. Do not
silently switch between them or use hypothetical future outcomes for live pause.
Persist checkpoint, extension choice, loss window and reservation state together
with lifecycle events. Recovery must reproduce decisions from archived inputs.

`reference_exit.py` and `reference_pause.py` implement these checkpoint and
realized-loss rules. Bundle extension maps resolve per symbol before pending
state is stored; SHORT/ETH extensions are rejected. SQLite is the authoritative
paper state; a candle's events, lifecycle, checkpoint and state commit atomically.
JSON is an export. An export failure after commit must not repeat a signal.
Cross-symbol shared-wallet batching and end-to-end streaming replay remain open.

## Economics and scope

Raw signal observation, risk-sized execution and portfolio results are separate.
No new leverage, stop distance, wallet risk or optimization choice is selected by
this contract. A raw 1x diagnostic must not be presented as leveraged acceptance.
Fees, slippage, funding, close/next-open exit and replay scenario must be explicit
in each actual bundle. Existing protective policies are not silently overridden.

## Outstanding acceptance work

1. Wire and verify exact3 streaming feature generation, source freshness,
   per-symbol policies and candidate-version lifecycle ownership.
2. Complete shared-wallet admission integration and execution acceptance;
   no separate wallet per strategy, no hourly horizon increment on every 5m bar.
3. New 5m stop research/selection is deferred by user. Do not invent a selected
   stop profile or discard existing protections. Complete risk/S0-S4 evidence, real
   model-refit walk-forward and 10,000 synchronized-block portfolio bootstrap.
4. Replay all three adapters with candle, decision and lifecycle reconciliation,
   including gaps, restart, duplicates, missing context and right-censored trades.
5. Validate governed evidence; produce three hash-verified observation bundles
   only after contract and safety pass. Scientific caveats remain visible.
6. Stage on the existing server without changing SSH identity; import/preflight
   and recovery tests must pass before a separate shadow activation step.

## Verification recorded 2026-09-08

- Combined clock, checkpoint, pause, frozen-model, SQLite transaction, synthetic
  bundle lineage, roster, governance/pipeline, bridge and deployment tests:
  **141 passed**. Backtrader issued 666 upstream `utcnow` deprecation warnings.
- Subsequent exact-router/bridge/deployment/adapter regression: **44 passed**
  (overlaps the previous suite; do not add counts as unique tests).
- Broken archived bundle fixtures replaced by self-contained synthetic manifests;
  production hash validation was not relaxed.
- Install-only failure rollback tested to never start/restart/enable services.
- Separate activation manifest defaults disabled and pins exact deployment and
  bundle hashes; checked in both CLI and systemd pre-start locally.

Registered preparation: `analysis/reports/three_reference_runtime_prepare_20260908_v1/`.
All three report contracts validated; all scientific/economic checks remain
NOT_VALIDATED. Raw data scope is 2024-08-22 09:00 UTC through 2026-08-22 09:00 UTC.
Training/evaluation split is 2026-01-15 09:00 UTC; evaluation is previously seen,
not untouched. Purged historical and production SHORT models are separate files.
The run reported no source drift. Later code edits are not covered by that run's
source hash and require new registered acceptance evidence.

| Evaluation diagnostic | Trades | Net bps | PF |
| --- | ---: | ---: | ---: |
| LONG_FROZEN_CORE_69K | 86 | 17,351.33 | 4.40 |
| SHORT_CAUSAL_RANKER_SIDEWAYS_H96 | 29 | 4,308.33 | 2.62 |
| SHORT_CAUSAL_RANKER_TRANSITION_H96 | 37 | 9,450.57 | 3.54 |

These are next-open, fixed-notional, unlevered diagnostics with a fixed 20 bps
round-trip deduction and no funding. They are NOT risk-sized wallet growth,
not the 730-day full-sample totals, and not selected economic profiles.
No new CSV was produced. JSON, Markdown and Parquet evidence was generated.

Server verified: 129.159.25.138:48222, existing ubuntu identity/key and
strict pinned host fingerprint. Current release remains `foundation-20260908f`;
all five services remain disabled/inactive. The separate v3 staging release is
installed at `/opt/tradebot/releases/three-reference-staging-20260908v3`, using
the isolated v1 staging venv; current and original venv were not replaced.
Six production SHORT models and LONG equations passed a 512-bar/symbol synthetic
warmup check, including batch/row inference equality and missing-OI blocking.
Peak RSS was 205.21 MiB. This is not a real collector/full runtime test.
Telegram-only env is root:root 0600; getMe verified, no message sent.
No SSH settings, keys or server resources were changed. No shadow was started.

Latest combined regression: **177 passed**, 666 Backtrader deprecation warnings.
Scheduled open exits precede open entries; later intrabar/close outcomes cannot
finance earlier admission. Existing stop gap fill is adverse-open plus one
slippage application; SHORT MFE/MAE uses linear entry notional. Funding is included
in closed-wallet net PnL. Reference lifecycle keys bind candidate/version.
Local follow-up source joining and aggregate deduplication tests passed but those
two later modules are not contained in the immutable v3 package.
Full economic acceptance, collector/recovery integration, shared risk admission,
three governed bundles and final full runtime verification remain incomplete.

### Latest receipt: v4

The superseding staging release is `three-reference-staging-20260908v4`.
It includes source joins, aggTrade duplicate/sequence checks and collector status
propagation. Source completeness is not fabricated; no production collector is
declared ready by those tests. Combined local suite: **200 passed**, 666 upstream
warnings. Remote synthetic warmup/model check: peak RSS **204.84 MiB**.
All five services were checked again: disabled/inactive. Foundation remains
current. Exact hashes and remaining blockers:
`analysis/reports/three-reference-staging-20260908v4/verification.json`.
