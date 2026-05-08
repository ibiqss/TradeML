# Strategy Stack Archive - 2026-04-29

This archive quarantines the old strategy/discovery stack before a clean rebuild.

Kept active in the workspace:
- Historical data loading and schema code.
- Canonical feature/context layers.
- Data audit and evidence helpers.
- The standalone optimized backtest engine and its strategy-agnostic indicator helper.
- Data/feature-focused tests.

Archived here:
- Legacy `ml/` discovery pipeline, combo building, parameter optimization, and walk-forward scripts.
- Old strategy artifacts under `strategies/` and `strategy/`.
- Live strategy adapters under `live_trading/strategies/` plus the old strategy builder.
- Failed research labs, probe labs, playbook labs, scorecards, and their reports.
- Promotion/graduation scripts tied to the old candidate/approved/live strategy flow.
- Tests that only validated the archived strategy stack.

Reason:
- Recent falsification work showed S4/S4B and related probes are regime-only clues, not entry-timing alpha.
- The old architecture repeatedly produced either too many weak trades or too few statistically useless trades.
- The next strategy layer should be rebuilt from data/features upward instead of patching the old pipeline.

Restore policy:
- Do not import from this archive in new production code.
- Copy back individual utilities only after review and only if they fit the new strategy architecture.
- Treat archived reports as evidence, not as active strategy inputs.
