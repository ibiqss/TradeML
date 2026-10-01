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
analysis/
  strategy_factory/       research code, ideas, blueprints and adapters
  research_protocol/
    plans/               preregistration plan/profile/blueprint inputs
    registrations/       immutable v2 experiment registrations
    trial_receipts_v2/    durable claims/outcomes/seals
    trial_results_v2/     receipt-bound execution, decisions and ledger
    reports_v2/           sealed reports and evidence-linked summaries
    *_replays_v2/         selected-trial gate execution evidence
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
dashboard_web/            read-only dashboard and normalized read model
logs/
  runtime/<runtime_id>/   runtime SQLite/events/state/replay snapshots
  *.log, *.jsonl          legacy exports; do not use as new source of truth
deploy/                   preflight, start/stop and operational scripts
scripts/                  small operator utilities (no strategy logic)
tools/                    read-only maintenance, inventory and migration checks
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
