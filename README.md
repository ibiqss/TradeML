# TradeBOTU

Current candidate state (2026-10-04): **zero active candidates**. The previous
LONG and two SHORT candidates have been [retired into archive](archive/strategy_retirement_20261002/README.md).
Local new-shadow signals and live orders are disabled. Historical trials,
data, shared execution/validation code and tests are preserved; no server
change or new mechanism search was performed by this archival operation.

## Research governance — current entry point

**Current authoritative historical execution:** use a preregistered v2 plan
and `analysis.strategy_factory.research_governance execute`. The registered
runner claims the trial before loading market inputs or fitting a model. Do
not manually `claim` first and then `execute` the same trial: a prior claim is
recovered/accounted for, never silently executed twice.

The [mechanism-only lane](docs/MECHANISM_AGENT_HANDOFF.md) is historical v1;
unsupported new proposals stop with `CAPABILITY_REQUIRED`. Legacy labs and
`tools/run_registered_acceptance.py` are not alternative v2 execution paths.
No strategy search, risk-profile change, shadow admission or deployment is
implied by this maintenance work.

Read [the mandatory research protocol](docs/RESEARCH_PROTOCOL.md) before strategy work.
The [2026-09-05 audit](analysis/reports/backtest_audit_20260905/README.md) invalidated the
previous five-strategy acceptance; archived profits and PASS labels are not current approval.
New authoritative research requires a registered plan, evidence-bound JSON report and
Markdown summary. [Templates](analysis/strategy_factory/templates/) are deliberately
incomplete until filled. Legacy labs have not all been migrated; the shadow packaging
boundary rejects unregistered outputs.

```bash
python -m analysis.strategy_factory.research_governance register path/to/plan.json
python -m analysis.strategy_factory.research_governance execute path/to/execute_request.json
python -m analysis.strategy_factory.registered_trial_reporting path/to/execute_request.json
python -m analysis.strategy_factory.research_governance validate path/to/report.json
```

`execute_request.json` contains exactly `registration: {path, sha256}` and
`trial_id`. Use the registration returned by `register`, never a filename
guess or a previous candidate's report. Terminal reporting seals a complete
terminal roster and validates the immutable report; it does not rerun trials
or turn unfinished research checks into PASS. Scientific gates and shadow
permission are separate. See [the retired raw-trio evidence pointer](analysis/reports/three_reference_raw_migration_20261001_diag13.md)
and [the workflow contract](docs/research/README.md).

Binance Futures research and shadow-observation workspace for SOL/ETH/BTC.
The maintained candidate-independent rule capability uses **1h raw OHLCV** and
[registered broad market context](docs/MARKET_CONTEXT_V7.md) (program v2 / adapter v7),
observed receipt clocks and the shared funded execution engine. New v2
financial profiles support a preregistered concurrent-position cap across
symbols, with one net position per symbol and one common wallet. Historical
5m/legacy bundles are not proof of generic 5m admission.

Start with [the current rule runbook](docs/RULE_PIPELINE_RUNBOOK.md) and
[the exact capability contract](docs/DECLARATIVE_PIPELINE.md). Common or
coin-specific mechanisms are allowed; every coin need not have both a LONG
and SHORT strategy. Coin, direction, regime and parameter selection count as
research choices. A registered `tradebotu_rule_portfolio_v1` can compose
different raw programs and directions with common entry/exit and financial
policies. Same-symbol conflicts use locked component priority, one net
position, and retain every component decision. This is a new joint candidate;
old individual PASS labels are not joint approval. Same-symbol hedging and
different component clocks/exits remain unsupported.
No strategy search, risk allocation, server activation or live order was
performed by this capability extension.

The old GA/combo and 15M workbench paths are archived. Active strategy research
starts with a complete blueprint: market mechanism, setup, trigger,
confirmation, invalidation, exit, risk, and validation gates must be explicit
before any backtest work.

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env

# Validate core data/feature/backtest contracts
python -m pytest tests/test_feature_layer.py tests/test_historical_data_storage.py tests/test_backtest_realism.py -q -p no:cacheprovider

# Inspect the current 1H blueprint workbench (research-only)
python analysis/strategy_factory/workbench_1h.py --symbol SOL --save analysis/reports/strategy_workbench_1h_report.json
```

## Strategy Lifecycle

```text
analysis/strategy_factory/ideas/
  -> analysis/strategy_factory/blueprints/<idea>.json
  -> registered research_plan_v2 + executable StrategyIdentity
  -> research_governance execute (durable claim, raw decisions, shared engine)
  -> registered_trial_reporting (all outcomes, seal, report validation)
  -> content-validated scientific gates
  -> research_orchestrator packaging only if every shadow gate passes
```

- Ideas are not executable strategies.
- Incomplete blueprints are blocked with `BACKTEST_BLOCKED_INCOMPLETE_BLUEPRINT`.
- The workbench is an optional research-only diagnostic, not an alternate
  authoritative runner. It creates no live config, approved strategy, or candidate.

## Active Research Core

```text
data/update_historical.py
data/historical_loader.py
data/historical_schema.py
analysis/feature_layer.py
analysis/optimized_backtest.py
analysis/scoring.py
analysis/backtest_data_audit.py
analysis/evidence_ledger.py
```

Useful commands:

```bash
python data/update_historical.py --symbol SOL --timeframe 1h --dry-run --format parquet
python analysis/backtest_data_audit.py --symbol SOL --data-only --save analysis/historical_data_trust_report.json
python analysis/strategy_factory/workbench_1h.py --symbol SOL --save analysis/reports/strategy_workbench_1h_report.json --ledger
python -m pytest tests/test_feature_layer.py tests/test_historical_data_storage.py tests/test_backtest_realism.py tests/test_backtest_data_audit.py tests/test_evidence_ledger.py tests/test_strategy_blueprint.py tests/test_pipeline_contracts.py tests/test_pipeline_migration.py -q -p no:cacheprovider
```

## Archived Research

Failed strategy/probe research is archived under:

```text
archive/strategy_rebuild_20260508/failed_research/
```

That archive contains decision-stack, range scalping, upper-trap, range-box,
falsification experiments, and the retired 15M rejection probe. None of it is
loaded by the runtime.

## Important Paths

```text
analysis/strategy_factory/ideas/
analysis/strategy_factory/blueprints/
analysis/reports/strategy_workbench_1h_report.json
archive/strategy_rebuild_20260508/failed_research/ARCHIVE_MANIFEST.md
data/historical/
```

The two remaining 15M rejection artifacts are preserved separately under
[`archive/research_legacy_15m_20260815/`](archive/research_legacy_15m_20260815/)
with hashes and their original paths.

## Research → Shadow layout

The repository now has an explicit separation between source code, immutable
research runs, runtime evidence and read-only dashboard data. Start with
[`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) and run the read-only layout
check before a migration:

```bash
python tools/verify_layout.py
python tools/verify_layout.py --git --json
```

Authoritative v2 plans, registrations, receipts, trial results and reports
belong under `analysis/research_protocol/`. Downstream `ResearchRun` manifests
and packaging artifacts belong under `analysis/runs/<run_id>/`.
`analysis/reports/` is a human index/legacy export area, not a second acceptance
store. Runtime state belongs under `logs/runtime/<runtime_id>/`.

The layout check separates evidence, data, source and scratch; `--git` also
reports untracked source and its hashes without staging, deleting or moving
anything. A dirty tree is not made reproducible by hiding source in `.gitignore`.

For the current readable report list use
[`analysis/reports/INDEX.md`](analysis/reports/INDEX.md). For repeatable tests
use [`tests/TEST_MATRIX.md`](tests/TEST_MATRIX.md) and
`scripts/run_test_matrix.ps1`; generated caches are intentionally disabled by
that wrapper.
