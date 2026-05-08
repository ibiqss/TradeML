# SOL Graduation Operating Model

This project now treats `SOL` as the single research and graduation market.

## Milestones

### M1 - Graduation v1 stabilized
- runtime decision ledger
- shadow divergence stats
- expectancy-aware screening
- nested-style walk-forward parameter drift

### M2 - Artifact hygiene
- generated run artifacts stay under `analysis/pipeline_runs/`
- runtime artifacts stay under `logs/runtime/`
- optimized snapshots and temp files are ignored by git

### M3 - Promotion gates
- `deploy_gate_report.json`
- `validation_report.json`
- `graduation_report.json`
- `shadow_report.json`
- `parity_report.json`

Promotion should use `scripts/promote_strategy.py` and should not bypass live artifacts except during explicit bootstrap.

### M4 - Deterministic replay
- `analysis/replay_decision_ledger.py`
- `analysis/replay_runtime_session.py`
- replay snapshots under `logs/runtime/replay_snapshots/`

### M5 - SOL-only cadence

1. Discover candidates
   - `python ml/strategy_pipeline.py --symbol SOL --trials 200`
2. Validate best candidate
   - `python ml/validate_strategy.py --input analysis/strategy_candidate.json --symbol SOL --save`
3. Run shadow/dry-run period and collect runtime artifacts
   - `logs/runtime/decision_ledger.jsonl`
   - `logs/runtime/trade_history.json`
4. Finalize live graduation artifacts
   - `python scripts/finalize_graduation.py analysis/strategy_candidate.json --runtime-dir logs/runtime`
5. Replay runtime decisions
   - `python analysis/replay_runtime_session.py --runtime-dir logs/runtime --save`
6. Promote only after reports are green
   - `python scripts/promote_strategy.py analysis/strategy_candidate.json`

## Source of Truth

- Active pointer: `strategies/active/active.json`
- Approved strategies: `strategies/approved/*.json`
- Candidate: `analysis/strategy_candidate.json`
- Pipeline runs: `analysis/pipeline_runs/<run_id>/`
- Runtime evidence: `logs/runtime/`

## Exit Criteria Before Adding ETH

- repeated SOL graduation cycles succeed without manual patching
- shadow and replay reports converge reliably
- promotion path is artifact-complete and enforced
- live-vs-backtest drift is explainable and measured
