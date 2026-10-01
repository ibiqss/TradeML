# Research execution risk profiles

These files define wallet-risk execution overlays; they do not alter the
unlevered research result and they never promote a strategy to live trading.

`shadow_10x_risk5.json` is the provisional upper-bound incubation scenario:

- maximum exchange leverage: 10x;
- maximum tested wallet risk budget: 5% of entry equity per trade;
- notional is sized from the causal protective-stop distance plus cost buffer;
- provisional guardrail only: it does not choose a candidate's stop/target/exit;
- 85% wallet-utilization cap and 10% account drawdown halt;
- missing, inverted, or over-wide stops block a fill;
- live execution is always disabled.

Neither 5% risk nor 10x leverage is selected yet. The economic optimization
lab searches risk from 0.5% to 5% and leverage from 1x to 10x after each
candidate has a causal stop/exit. Selection is Pareto-based on net wallet
growth, drawdown, ruin/margin safety, and cost drag; a full-sample maximum is
not sufficient.

Use `analysis/strategy_factory/build_10x_risk5_profiles.py` to produce the
read-only readiness report for the frozen strategy surface. Until every
candidate has a causal stop/exit contract, the report intentionally stays
`CONFIGURED_BUT_STOP_CALIBRATION_REQUIRED`.

Cost, funding and order-type research:

- `analysis/strategy_factory/economic_optimization_lab.py`
- `analysis/strategy_factory/maker_entry_execution_lab.py`
- `analysis/strategy_factory/optimization_profiles/five_strategy_economic_lab_v1.json`
