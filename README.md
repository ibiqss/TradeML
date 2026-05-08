# TradeBOTU

Binance Futures SOL/USDT 15m research workspace.

The old GA/combo strategy discovery path has been archived. Active strategy
research now starts with a strategy blueprint: market mechanism, setup, trigger,
confirmation, invalidation, exit, risk, and validation gates must be explicit
before any backtest work.

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env

# Validate core data/feature/backtest contracts
python -m pytest tests/test_feature_layer.py tests/test_historical_data_storage.py tests/test_backtest_realism.py -q -p no:cacheprovider

# Inspect research-only 15m strategy blueprints
python analysis/strategy_factory/workbench_15m.py --symbol SOL --save analysis/reports/strategy_workbench_15m_report.json
```

## Strategy Lifecycle

```text
analysis/strategy_factory/ideas/
  -> analysis/strategy_factory/blueprints/<idea>.json
  -> analysis/strategy_factory/workbench_15m.py
  -> validation metrics only after the blueprint is complete
```

- Ideas are not executable strategies.
- Incomplete blueprints are blocked with `BACKTEST_BLOCKED_INCOMPLETE_BLUEPRINT`.
- The workbench is research-only: no live config, approved strategy, or strategy candidate is generated.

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
python data/update_historical.py --symbol SOL --timeframe 15m --dry-run --format parquet
python analysis/backtest_data_audit.py --symbol SOL --data-only --save analysis/historical_data_trust_report.json
python analysis/strategy_factory/workbench_15m.py --symbol SOL --save analysis/reports/strategy_workbench_15m_report.json --ledger
python -m pytest tests/test_feature_layer.py tests/test_historical_data_storage.py tests/test_backtest_realism.py tests/test_backtest_data_audit.py tests/test_evidence_ledger.py tests/test_strategy_blueprint.py tests/test_strategy_workbench_15m.py -q -p no:cacheprovider
```

## Archived Research

Failed strategy/probe research is archived under:

```text
archive/strategy_rebuild_20260508/failed_research/
```

That archive contains decision-stack, range scalping, upper-trap, range-box, and falsification experiments that did not produce a tradable 15m strategy.

## Important Paths

```text
analysis/strategy_factory/ideas/
analysis/strategy_factory/blueprints/
analysis/reports/strategy_workbench_15m_report.json
archive/strategy_rebuild_20260508/failed_research/ARCHIVE_MANIFEST.md
data/historical/
```
