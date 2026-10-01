# Analysis layout

`analysis/` contains shared feature/backtest contracts plus the research
artifact stores. It is deliberately not a single flat output directory.

- `strategy_factory/` — research modules, ideas, blueprints and orchestrator
- `runs/<run_id>/` — immutable run manifests and artifacts
- `reports/` — read-only exports and legacy evidence (path compatibility)
- root modules — shared data, feature, backtest, scoring and contract code

Do not add a new ad-hoc `*_report.json` beside a module. Add it to a run via
the orchestrator and export a copy to `reports/` only when a human-facing
report is needed.

For the current readable report set, start at
[`reports/INDEX.md`](reports/INDEX.md). Generated backups belong in the dated
archive, not beside the active report.
