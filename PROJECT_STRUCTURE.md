# TradeBOTU project structure

This repository has two different kinds of state and they must not be mixed:

1. **Source code and contracts** — Python modules, execution profiles, schemas,
   and tests. These are reviewed and versioned like code.
2. **Research/runtime artifacts** — reports, immutable research runs, paper
   ledgers, replay snapshots, and dashboard indexes. These are evidence and
   operational state, not importable source code.

The current workspace contains older artifacts created before the pipeline
freeze. Their paths are intentionally preserved for compatibility. New work
must use the layout below; a legacy file is only migrated after it has an
explicit manifest and a verified reference map.

## Canonical layout

```text
research/                 canonical implementation separated from historical labs
  features/               pure in-memory hourly/context/regime builders
                          price_regime: native-clock fixed regime tags, no alpha search
  strategies/             generic bounded raw-rule interpreter;
                          preserved LONG/SHORT reference implementations
  execution/              captured inputs, adapters and typed decision traces
                          shared funded multi-symbol wallet + observed-event broker
  validation/             independent raw oracles and immutable gate successors

analysis/
  strategy_factory/       governance/CLI facade, stable engine, compatibility imports,
                          and legacy diagnostic labs (not the raw signal core)
  research_protocol/
    plans/               preregistration plan/profile/blueprint inputs
    registrations/       immutable v2 experiment registrations
    trial_receipts_v2/    durable claims/outcomes/seals
    trial_results_v2/     receipt-bound execution, decisions and ledger
    reports_v2/           sealed reports and evidence-linked summaries
    *_replays_v2/         selected-trial gate execution evidence
    rule_forward_feedback/ content-recomputed immutable shadow feedback
  runs/<run_id>/          downstream immutable ResearchRun/packaging manifest
  reports/                read-only exports and legacy reports
  *.py, *.md              shared analysis contracts and feature/backtest code

config/                   checked-in runtime policy and freeze/approval state
data/
  historical/             canonical OHLCV candles
  futures_context/        OI, funding and futures context snapshots
  microstructure*/        order-flow/order-book inputs
  stream_archive/         append-only live stream inputs

live_trading/             runtime implementation (never research output)
  rule_worker.py          generic admitted-bundle observation loop, no order API
dashboard_web/            read-only dashboard and normalized read model
logs/
  runtime/<runtime_id>/   runtime SQLite/events/state/replay snapshots
  *.log, *.jsonl          legacy exports; do not use as new source of truth
deploy/                   preflight, start/stop and operational scripts
scripts/                  small operator utilities (no strategy logic)
tools/                    maintenance and legacy operator/research scripts;
                          not every historical tool is read-only or authoritative
work/verification/        local requests/test logs, not authoritative evidence
tests/                    contract, integration and safety tests
docs/                     architecture, operations and research documentation
archive/                  frozen historical material; never imported at runtime
```

Generated/cache boundary:

- `analysis/generated/` is disposable lab output and is git-ignored;
- Python/pytest caches are disposable and are never part of a report or
  runtime source of truth;
- superseded report backups live under the dated `archive/` directories;
- the root should contain policy/docs only (apart from the local `.env`).

## Source-of-truth rules

- A v2 result is registration → durable receipt → native trial result → sealed
  `reports_v2` report under `analysis/research_protocol/`. The downstream
  `ResearchRun` in `analysis/runs/` binds that report; it is not a competing
  experiment/claim store. `analysis/reports/` is the readable/legacy surface.
- A shadow runtime is identified by `runtime_id` and stores durable state in
  `logs/runtime/<runtime_id>/`. JSONL and replay files are exports/recovery
  evidence, not an invitation to create a second state model.
- `config/pipeline_freeze.json` is the current research/shadow safety switch.
  Live approval remains separate and real orders stay disabled while frozen.
- `dashboard_web/` may read artifacts, but must not run research, promote a
  candidate, deploy a bundle, or open an order.
- Nothing under `analysis/strategy_factory/` may write an active/live strategy
  file. A run must pass through the contract/orchestrator before a shadow
  bundle can exist.

## Migration policy for the existing tree

The raw input adapters, registered input reader, decision trace and rolling
SHORT generator now live under `research/`. Their old Python import modules
are tiny compatibility facades referring to the **same module objects**;
there is no duplicate executor or acceptance system. Feature/rule functions
were extracted without changing equations, while the preserved historical
labs remain diagnostic. A new authoritative run must preregister the new
implementation paths and hashes. Historical registrations, receipts, seals,
reports and their paths are not edited to make a refactor appear compatible.

The remaining legacy labs and immutable evidence have not been bulk-moved.
Their pinned references require a separate verified archive/migration manifest;
source separation alone is not a claim that the entire repository is tidy.

Historical report exports are kept as **legacy evidence** under the dated
`archive/legacy_reports_20260815/` directory. Only the small indexed report
surface and explicitly required compatibility artifacts remain in
`analysis/reports/`; the archive manifest records every moved path. New
cleanup must resolve every pinned reference before any move. Never run older
broad archive/reset utilities against current v2 plans, registrations,
receipts, selected-trial evidence or runtime state. They are not a generic
“make Git clean” command. `tools/verify_layout.py --git` reports role-separated
changes and source fingerprints without staging, deleting or moving anything.

Run the layout check from the repository root:

```bash
python tools/verify_layout.py
python tools/verify_layout.py --git --json
```

For the human-facing report surface use `analysis/reports/INDEX.md`; for test
execution use `tests/TEST_MATRIX.md` and `scripts/run_test_matrix.ps1`.

Candidate-independent rule capability:

- `research/strategies/rule_program.py`: bounded pure raw-rule interpreter.
- `research/features/market_context.py`: registered v7/program-v2 observation /
  receipt-time joins; explicit missing/stale/gap blocking, no I/O or acceptance.
- `research/execution/context_inputs.py`: immutable context tables and actual
  collector SQLite authentication; SELF is resolved only against traded scope.
- `data/decision_schedule.py`: shared observed-receipt entry clock.
- `research/execution/rule_execution.py`: captured raw inputs -> existing funded
  Backtrader -> full decision/suppression/ledger trace.
- `analysis/strategy_factory/rule_plan.py`: maintained binding/preflight helpers;
  registration/claims/acceptance remain in `research_governance`.
- `research/validation/rule_reference.py`, `rule_evidence.py`: separate oracle,
  content-recomputed selected-result evidence and immutable report successors.
- `research/validation/rule_controls.py`: durable preregistered counterfactual
  control roster, raw-recomputed calendar MC, diagnostic JSON/Markdown.
- `research/validation/rule_gates.py`: exact content-recomputed measurements,
  selected-result/claim provenance and batch successors at the central validator.
- `research/execution/rule_release.py`: a new registered financial profile and
  complete operational policies; no old hash/identity/profile conversion.
- `data/candle_observation_store.py`: durable final-candle receipt snapshots and
  append-only corrections; historical unknown clocks stay unknown.
- `live_trading/core/rule_observer.py`: common-engine funded conformance replay,
  durable facts/trade IDs and correction invalidation; never exchange orders.
- `live_trading/strategies/declarative.py`: verified shared-rule inference, not
  automatic economic/runtime approval. See `docs/DECLARATIVE_PIPELINE.md` for
  unsupported capabilities and factual/conditional financial admission limits.
- V2 financial profiles preregister cross-symbol concurrency and aggregate
  stop-risk limits. One net position per symbol; independently approved
  programs are not silently combined into one accepted portfolio.
