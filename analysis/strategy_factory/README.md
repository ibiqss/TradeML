# Strategy factory layout

The directional strategy surface was reset on 2026-08-25. The previous
registry, candidate runs and directional blueprints are preserved under
`archive/strategy_restart_20260825/` and cannot be loaded by the runtime. The
active registry is intentionally empty until a new contract-native research
run produces an explicit bundle.

- `ideas/` — free-form notes (not executable)
- `blueprints/` — complete, testable strategy blueprints; only the preserved
  non-directional carry blueprint remains during the reset
- `labs/` — new exploratory research modules
- `adapters/` — boundary code that emits the common pipeline contracts
- root modules — legacy/research entry points kept for compatibility

The canonical regime contract is `regime_contract_v2` in
`regime_contract.py`. Research and runtime both use normalized `ATR(14)/close`
ranked over 240 bars, causal features, and a three-bar stable-label debounce.
The authoritative coverage report is
`analysis/reports/regime_contract_audit_20260825_v1.json`. `raw_regime_id` is
diagnostic; only stable `regime_id` is eligible for a future signal. The
transition state is first-class, and no regime label is itself a strategy pass.

The active crypto registry has no execution bundles during the reset. A module
that mentions or resamples 15M is exploratory historical research only; it is
not an active timeframe and must not be used to build a runtime bundle without
a new versioned research run.

No module in this directory may write live configuration, an active strategy,
or runtime state directly.

## Contract-native research

`research_experiment.py` is the common replay boundary for new research. It
requires a declared `ExecutionProfile`, a named causal regime, an explicit
entry latency and an exit profile. Its report separates pooled and per-symbol
results and records full/recent-120d/holdout/stress windows, MFE/MAE and exit
reasons. A missing candle, profile mismatch or ambiguous timing returns
`NON_COMPARABLE`; it is never silently repaired.

`contextual_regime_research.py` runs the existing SOL/BTC/ETH microstructure
hypotheses through that boundary. The command is research-only and writes an
immutable report; it cannot create a shadow pointer or live configuration:

```bash
python analysis/strategy_factory/contextual_regime_research.py --symbols SOL BTC ETH
```

The report is an input to validation/orchestration, not a promotion decision.
The orchestrator accepts this report with `--native-report`; it verifies the
embedded profile hash before a bundle can be written. A failed/non-comparable
report is therefore rejected at the shadow boundary rather than being
silently reinterpreted as a different backtest.

The reset entry point is `research_direction.json`. A new candidate must start
from a complete blueprint and a fresh `ResearchRun`; it may not resurrect an
archived registry row or overwrite a previous canonical ledger.

For family-by-family work, `single_family_research.py` evaluates one mechanism
per symbol. Timing, fixed exits, ATR protection and MFE-retrace exits are
searched independently. Event-confirmation timing can convert a delayed
reaction into a new causal signal candle; two pre-holdout windows select the
variant and the last 120 days remain unseen. It is intentionally not a
three-coin pooled
optimizer:

```bash
python analysis/strategy_factory/single_family_research.py --symbols SOL BTC ETH
```
