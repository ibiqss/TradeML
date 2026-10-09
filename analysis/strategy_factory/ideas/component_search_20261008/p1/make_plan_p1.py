"""Write the P1 registration inputs and the bound, control-locked research_plan_v2.

Does not register or run anything. Usage (project root, project venv):
    python analysis/strategy_factory/ideas/component_search_20261008/p1/make_plan_p1.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from analysis.strategy_factory import research_governance as gov  # noqa: E402
from analysis.strategy_factory.rule_plan import bind_rule_plan, lock_rule_controls, preflight  # noqa: E402
from research.validation.portfolio_hypothesis import DECISION_RULE  # noqa: E402

HERE = Path(__file__).resolve().parent
REL = HERE.relative_to(ROOT).as_posix()
SNAP = "data/snapshots/refresh_20261008"
EXPERIMENT = "p1_component_portfolio_20261009_v1"
SYMBOLS = ["BTC", "ETH", "SOL"]
SCOPE_START, SCOPE_END = "2023-09-01T00:00:00Z", "2026-10-08T17:00:00Z"
SIGNAL_END = "2026-09-26T00:00:00Z"
SEEN_START, SEEN_END = "2023-12-08T00:00:00Z", "2026-09-21T17:00:00Z"


def write(name, value):
    path = HERE / name
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dict(path=f"{REL}/{name}", sha256=gov.file_hash(path))


def ref(path, **extra):
    return dict(path=path, sha256=gov.file_hash(ROOT / path), **extra)


profile = dict(
    schema_version="fixed_margin_mark_stop_cash_funding_v2", initial_equity_usdt=10000., margin_per_trade_usdt=1000., leverage=5.,
    stop_fraction=.02, fee_bps_per_side=5., slippage_bps_per_side=5., cost_reserve_usdt=10.,
    max_total_drawdown_pct=30., max_daily_drawdown_pct=10., max_weekly_drawdown_pct=15.,
    max_gross_exposure_pct=100., max_margin_pct=100., max_maintenance_utilization_pct=100., max_funding_debit_pct=10.,
    exchange_rules_mode="continuous_quantity_diagnostic_only", stop_fill_model="mark_cross_first_5m_close_diagnostic_v1",
    symbol_priority=list(SYMBOLS), portfolio_start=None, max_positions=3, max_positions_per_symbol=1, max_open_stop_risk_pct=10.)

blueprint = dict(
    market_mechanism="C1: slow information diffusion and trend-following flows make the 30-day return direction persist in BTC/ETH/SOL perpetuals. "
                     "C2: forced selling after a 3-sigma hourly drop on 3x volume pays a short-lived liquidity premium (LONG only).",
    setup="C1: sign of the 720h return on a 4h decision grid. C2: 1h body <= -3 x prior 720h sigma of 1h returns.",
    trigger="C1: |720h return| beyond 0.5 x sigma_1h x sqrt(720) in the signal direction. C2: volume / prior 720h median volume >= 3.",
    confirmation="Both: a finite positive 24h volatility estimate (sigma_1h x sqrt(24)) for risk sizing.",
    invalidation="C1: closed-bar sign flip of the 720h return exits at the next open. C2: none beyond stop/time.",
    exit_model="C1: 72h base, continuation by 72h while the closed entry signal holds, cap 288h. C2: 24h fixed.",
    risk_model="Volatility stops (C1 3x, C2 2x the 24h vol, 1%..15%), risk per trade 0.5% (C1) / 0.25% (C2) of equity; "
               "component budgets C1 60% gross / 3% open stop risk, C2 30% / 1%; wallet net exposure <= 60%; 5m mark stop model.",
    validation_gates="One preregistered pooled daily-MTM portfolio t-test (M=1, alpha 0.05) over the evaluation; forward F6 early stop and "
                     "F12 decision by the pinned forward protocol; the 16 registered gates are reported separately and admit nothing.",
    components=dict(C1_LONG="program_c1_long.json", C1_SHORT="program_c1_short.json", C2_LONG="program_c2_long.json"),
    portfolio_hypothesis=dict(schema_version="portfolio_daily_mtm_hypothesis_v1", alpha=.05, min_days=180, decision_rule=DECISION_RULE,
        periods=[dict(period_id="evaluation_seen", start="2023-12-08T00:00:00+00:00", end="2026-09-21T00:00:00+00:00", previously_seen=True),
                 dict(period_id="evaluation_unseen_tail", start="2026-09-21T00:00:00+00:00", end="2026-10-08T00:00:00+00:00", previously_seen=False)]))

baseline = dict(schema_version="p1_baseline_v1", baseline="flat_cash", net_return_bps=0,
                note="No prior P1 identity exists; the comparison baseline is staying flat in USDT. Random/timing controls are locked separately.")

forward = dict(schema_version="preregistered_forward_lockbox_v1", source_experiment_id=EXPERIMENT,
               start_rule="first_full_utc_day_after_source_registration",
               data_policy="Same Binance sources as refresh_20261008 (1h/5m OHLCV, 1h/5m mark, funding), downloaded after each checkpoint window; "
                           "the identical program/profile/code bytes; no parameter, symbol or rule change.",
               checkpoints=[dict(checkpoint_id="F6", days=182, role="early_stop",
                                 rule="Reject early if F6 net MTM return < 0 and the S2 (2x fee/slippage) stress net < 0; otherwise continue. No support from F6 alone."),
                            dict(checkpoint_id="F12", days=365, role="decision",
                                 rule="Support requires evaluation pooled t >= 1.645 AND F12 net MTM return >= 0 AND S2 stress evaluation net > 0.")])

proposal = dict(schema_version="p1_proposal_v1", plan_document=ref(f"{REL}/../PLAN.md"),
                decisions=["register now; evaluation is previously seen, the clean evidence is forward",
                           "two forward looks: F6 early stop only, F12 decision", "keep C2 at half risk",
                           "no pre-2022 data (user, 2026-10-09)", "power-limited registration acknowledged (M=1, one trial)"])


def main():
    profile_ref = write("economic_profile_p1_v2.json", profile)
    blueprint_ref = write("blueprint_p1.json", blueprint)
    baseline_ref = write("baseline_p1.json", baseline)
    forward_ref = write("forward_protocol_p1.json", forward)
    proposal_ref = write("proposal_p1.json", proposal)
    program_ref = ref(f"{REL}/portfolio_p1.json")
    calibration_ref = ref(f"{REL}/calibration_discovery_mtm_daily.json")
    inputs = []
    for s in SYMBOLS:
        inputs += [ref(f"{SNAP}/historical/{s}USDT_1h.parquet", role="data", input_kind="ohlcv_1h", symbol=s),
                   ref(f"{SNAP}/historical/{s}USDT_5m.parquet", role="data", input_kind="ohlcv_5m", symbol=s),
                   ref(f"{SNAP}/futures_context/{s}USDT_mark_price_1h.parquet", role="data", input_kind="mark_price_1h", symbol=s),
                   ref(f"{SNAP}/futures_context/{s}USDT_mark_price_5m.parquet", role="data", input_kind="mark_price_5m", symbol=s),
                   ref(f"{SNAP}/derived/{s}USDT_funding_mark_filled.parquet", role="context", input_kind="funding", symbol=s)]
    inputs += [dict(calibration_ref, role="context"), ref(f"{SNAP}/derived/funding_mark_fill_provenance.json", role="catalog"),
               dict(forward_ref, role="catalog"), dict(proposal_ref, role="catalog")]
    plan = dict(
        schema_version="research_plan_v2", experiment_id=EXPERIMENT, candidate_id="P1_COMPONENT_PORTFOLIO", candidate_version="p1_v1_20261009",
        candidate_family="P1_COMPONENT_PORTFOLIO",
        question="Is the daily net MTM return of the fixed three-component BTC/ETH/SOL wallet (C1 trend LONG/SHORT, C2 shock rebound LONG) above zero?",
        hypothesis="Fixed a priori parameters; one pooled one-sided daily MTM t-test over the evaluation (M=1). Components are attribution only.",
        falsification="Not supported if the pooled evaluation t < 1.645, or F12 forward net < 0, or the F6 early-stop rule fires, or 2x cost stress is not positive. "
                      "No parameter change after looking; a new hypothesis is a new registration and these periods count as seen.",
        change_scope=["mechanism"], baseline=baseline_ref, blueprint=blueprint_ref, inputs=inputs,
        scope=dict(start=SCOPE_START, end=SCOPE_END, symbols=list(SYMBOLS), regimes=["ALL"], timeframe="1h"),
        split=dict(train_end="2023-11-19T00:00:00Z", evaluation_start="2023-12-04T00:00:00Z", holdout_start="2025-11-05T00:00:00Z",
                   purge_bars=290, embargo_bars=48, holdout_previously_seen=True),
        execution=dict(profile_id="p1_v2_10k_5m_stop_diagnostic_v1", fee_model="5bps_per_side", slippage_model="5bps_per_side_adverse_5m_stop", portfolio_initial_equity_usd=10000,
                       monte_carlo_max_drawdown_p95_bps=1500, return_basis="unlevered_fixed_notional_bps", stress_additional_cost_bps=30,
                       wallet_return_basis="funded_cash_and_mark_equity_usdt", walk_forward_min_net_bps=0,
                       study_window=dict(schema_version="closed_lifecycle_study_v1", signal_end=SIGNAL_END)),
        input_time_policy=dict(naive_timezone="UTC"),
        research_feasibility=dict(method="portfolio_daily_sharpe_power_v1", calibration_artifact=calibration_ref, prior_haircut=.5,
                                  alpha=.05, power=.8, max_hypotheses=1, power_limited_acknowledged=True),
        selection=dict(metric="train_score", score_formula="sum_net_bps", direction="max", objective="maximize_train_score",
                       tie_breaker="lexicographic_trial_id", threshold_source="train_only", max_trials=1),
        seed=20261009,
        evaluated_periods=[dict(period_id="unseen_head", start=SCOPE_START, end=SEEN_START, previously_seen=False),
                           dict(period_id="seen_by_previous_registrations", start=SEEN_START, end=SEEN_END, previously_seen=True),
                           dict(period_id="unseen_tail", start=SEEN_END, end=SCOPE_END, previously_seen=False)],
        prior_exposure_note="New P1 identity. Parameters fixed from economic priors plus the 2021-01..2023-08 OHLCV exploration "
                            "(41 hypotheses; analysis/strategy_factory/ideas/component_search_20261008/README.md) and a P1 discovery-window "
                            "diagnostic (realised daily Sharpe ~1.86, MTM 1.83). 2023-12-08..2026-09-21 was used by 669 earlier registrations of "
                            "other mechanisms and is NOT untouched. A 2023-09..2023-11 train-window software smoke run was inspected. "
                            "The power plan is acknowledged as underpowered (M=1, one trial).")
    bound = bind_rule_plan(plan, ROOT, program_ref, profile_ref)
    locked = lock_rule_controls(bound, ROOT, random_runs=1000, monte_carlo_runs=1000)
    out = HERE / "research_plan_p1_v1.json"
    out.write_text(json.dumps(locked, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    checked = preflight(locked, ROOT)
    print(json.dumps(dict(plan=out.relative_to(ROOT).as_posix(), sha256=gov.file_hash(out), preflight=checked), indent=2, default=str))


if __name__ == "__main__":
    main()
