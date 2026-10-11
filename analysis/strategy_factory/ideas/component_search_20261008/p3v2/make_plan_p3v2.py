"""Write the P2 registration inputs and the bound, control-locked research_plan_v2.

Two stages, never registers or claims:
    python .../p3/make_plan_p3.py draft        # plan without the power record (for the calibration run)
    python .../p3/make_plan_p3.py calibrate    # diagnostic engine run on seen data -> calibration file
    python .../p3/make_plan_p3.py final        # final plan with the power record, then preflight
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from analysis.strategy_factory import research_governance as gov  # noqa: E402
from analysis.strategy_factory.rule_plan import bind_rule_plan, lock_rule_controls, preflight  # noqa: E402
from research.validation.portfolio_hypothesis import ALPHA_RULE  # noqa: E402

REL = HERE.relative_to(ROOT).as_posix()
P1 = f"{HERE.parent.relative_to(ROOT).as_posix()}/p1"
SNAP = "data/snapshots/refresh_20261008"
EXPERIMENT = "trend_breadth_liq_portfolio_20261011_v2"
# v2 = v1 re-registered unchanged (same portfolio_p3.json program, data, scope, split, profile) on the
# 2026-10-11 pipeline code with controls v3 (maintainer-approved): v1 controls were locked to code whose
# 1000-case roster cannot run in practical time. Only the control protocol and new catalog files differ.
P3 = f"{HERE.parent.relative_to(ROOT).as_posix()}/p3"
SYMBOLS = ["BTC", "ETH", "SOL"]
SCOPE_START, SCOPE_END = "2023-09-01T00:00:00Z", "2026-10-08T17:00:00Z"
SIGNAL_END = "2026-09-26T00:00:00Z"
TAIL_START, TAIL_END = "2026-09-21T00:00:00+00:00", "2026-10-08T00:00:00+00:00"
CALIBRATION = "calibration_seen_alpha_residual_daily.json"


def write(name, value):
    path = HERE / name
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dict(path=f"{REL}/{name}", sha256=gov.file_hash(path))


def ref(path, **extra):
    return dict(path=path, sha256=gov.file_hash(ROOT / path), **extra)


blueprint = dict(
    market_mechanism="LIQ_REBOUND_LONG: when price and open interest fall together beyond 1 sigma over 24h, levered longs were forced out; "
                     "the selling pressure is exhausted and price rebounds (LONG only). TREND_BREADTH: 30-day trend timing on both sides (P1 C1 rules) taken ONLY when BTC, ETH and SOL 30-day returns all agree with the trade direction (market-wide trend regime; an isolated coin trend is treated as noise).",
    setup="LIQ_REBOUND_LONG: 24h return / 720h std of 24h returns <= -1. TREND_BREADTH: sign of the 720h return on a 4h grid AND the same sign for all three coins.",
    trigger="LIQ_REBOUND_LONG: z-score of the 24h open-interest change over 720h <= -1 (metrics_5m, create_time + 5m). TREND: |720h return| beyond 0.5 x sigma_1h x sqrt(720).",
    confirmation="A finite positive 24h volatility estimate for sizing; open interest must be known at the decision.",
    invalidation="TREND: closed-bar sign flip exits next open. LIQ_REBOUND_LONG: none beyond stop/time.",
    exit_model="LIQ_REBOUND_LONG: 72h fixed. TREND: 72h base, 72h continuation while the entry signal holds, cap 288h.",
    risk_model="Volatility stops (LIQ_REBOUND_LONG 3x, TREND 3x the 24h vol, 1%..15%), 0.5% equity risk per trade; budgets LIQ_REBOUND_LONG 30% gross / 1.5% stop risk, "
               "TREND 60% / 3%; wallet net exposure <= 60%; 5m mark stop model; priority LIQ_REBOUND_LONG > TREND_BREADTH_LONG > TREND_BREADTH_SHORT.",
    validation_gates="Beta-adjusted M=1 test: one-sided t of the daily MTM alpha vs the equal-weight BTC/ETH/SOL market. Every in-scope "
                     "period is previously seen (P1 and the 2026-10-09 screens), so the decision is made on the pinned forward lockbox "
                     "(F6 early stop, F12 decision); the in-registration window is the 17-day seen tail, descriptive.",
    components=dict(LIQ_REBOUND_LONG="program_liq_rebound_long.json", TREND_BREADTH_LONG="program_trend_breadth_long.json", TREND_BREADTH_SHORT="program_trend_breadth_short.json"),
    portfolio_hypothesis=dict(schema_version="portfolio_daily_mtm_hypothesis_v1", alpha=.05, min_days=10, decision_rule=ALPHA_RULE,
                              periods=[dict(period_id="seen_tail", start=TAIL_START, end=TAIL_END, previously_seen=True)]))

forward = dict(schema_version="preregistered_forward_lockbox_v1", source_experiment_id=EXPERIMENT,
               start_rule="first_full_utc_day_after_source_registration",
               data_policy="Same Binance sources as refresh_20261008 (1h/5m OHLCV, 1h/5m mark, funding, metrics_5m), downloaded after each "
                           "checkpoint window; identical program/profile/code bytes; no parameter, symbol or rule change.",
               checkpoints=[dict(checkpoint_id="F6", days=182, role="early_stop",
                                 rule="Reject early if the F6 beta-adjusted alpha t < 0 and the S2 (2x fee/slippage) stress net < 0; otherwise continue."),
                            dict(checkpoint_id="F12", days=365, role="decision",
                                 rule="Support requires the F12 beta-adjusted daily MTM alpha t >= 1.645 (one-sided, alpha 0.05) and S2 stress net > 0.")])

proposal = dict(schema_version="trend_breadth_liq_proposal_v1", sources=["analysis/strategy_factory/ideas/mechanism_screen_20261009/README.md",
                                                           "analysis/strategy_factory/ideas/component_search_20261008/PLAN.md"],
                decisions=["breadth filter from the 2026-10-10 conditioning of the registered TREND_LIQ trend trades (t 3.31, q 0.007 over 8 preregistered splits; both halves, every year/coin/side agree)", "LIQ_REBOUND_LONG from the screen-1 F2 long_liquidation set (t 2.03, h72) and the 2021-23 down-shock rebound",
                           "TREND_LONG/TREND_SHORT = P1 C1 rules unchanged; its trend timing alpha (t ~1.4) motivates keeping both sides",
                           "beta-adjusted decision rule; all historical periods are seen, decision is forward-only",
                           "no pre-2022 data; power-limited registration acknowledged (M=1, one trial)",
                           "v2: identical re-registration of trend_breadth_liq_portfolio_20261010_v1 on controls v3 (sequential random null, MTM bootstrap); v1 evidence stays as recorded"])


def plan_dict(with_power):
    profile_ref = ref(f"{P1}/economic_profile_p1_v2.json")
    inputs = []
    for s in SYMBOLS:
        inputs += [ref(f"{SNAP}/historical/{s}USDT_1h.parquet", role="data", input_kind="ohlcv_1h", symbol=s),
                   ref(f"{SNAP}/historical/{s}USDT_5m.parquet", role="data", input_kind="ohlcv_5m", symbol=s),
                   ref(f"{SNAP}/futures_context/{s}USDT_mark_price_1h.parquet", role="data", input_kind="mark_price_1h", symbol=s),
                   ref(f"{SNAP}/futures_context/{s}USDT_mark_price_5m.parquet", role="data", input_kind="mark_price_5m", symbol=s),
                   ref(f"{SNAP}/derived/{s}USDT_funding_mark_filled.parquet", role="context", input_kind="funding", symbol=s),
                   ref(f"{SNAP}/futures_context/{s}USDT_metrics_5m.parquet", role="context", input_kind="metrics_5m", symbol=s,
                       timestamp_column="create_time")]
    inputs += [ref(f"{SNAP}/derived/funding_mark_fill_provenance.json", role="catalog"),
               dict(write("forward_protocol_p3v2.json", forward), role="catalog"), dict(write("proposal_p3v2.json", proposal), role="catalog"),
               ref("analysis/research_protocol/registrations/p1_component_portfolio_20261009_v1/registration.json", role="catalog"),
               ref("analysis/research_protocol/registrations/trend_liq_portfolio_20261010_v1/registration.json", role="catalog"),
               ref("analysis/strategy_factory/ideas/mechanism_screen_20261009/trend_context_conditioning.json", role="catalog")]
    plan = dict(
        schema_version="research_plan_v2", experiment_id=EXPERIMENT, candidate_id="TREND_BREADTH_LIQ_PORTFOLIO", candidate_version="trend_breadth_v1_20261010",
        candidate_family="TREND_LIQ_PORTFOLIO",
        question="Does the fixed LIQ_REBOUND_LONG + breadth-filtered TREND wallet earn positive daily MTM alpha over the equal-weight BTC/ETH/SOL market?",
        hypothesis="Fixed rules chosen from previously seen data; one beta-adjusted M=1 test, decided on forward data only.",
        falsification="Not supported if the F12 forward alpha t < 1.645, the F6 early-stop rule fires, or 2x cost stress is not positive. "
                      "No parameter change; a new idea is a new registration.",
        change_scope=["mechanism"], baseline=ref(f"{P1}/baseline_p1.json"), blueprint=write("blueprint_p3v2.json", blueprint), inputs=inputs,
        scope=dict(start=SCOPE_START, end=SCOPE_END, symbols=list(SYMBOLS), regimes=["ALL"], timeframe="1h"),
        split=dict(train_end="2023-11-19T00:00:00Z", evaluation_start="2023-12-04T00:00:00Z", holdout_start="2025-11-05T00:00:00Z",
                   purge_bars=290, embargo_bars=48, holdout_previously_seen=True),
        execution=dict(profile_id="p1_v2_10k_5m_stop_diagnostic_v1", fee_model="5bps_per_side", slippage_model="5bps_per_side_adverse_5m_stop",
                       portfolio_initial_equity_usd=10000, monte_carlo_max_drawdown_p95_bps=1500, return_basis="unlevered_fixed_notional_bps",
                       stress_additional_cost_bps=30, wallet_return_basis="funded_cash_and_mark_equity_usdt", walk_forward_min_net_bps=0,
                       study_window=dict(schema_version="closed_lifecycle_study_v1", signal_end=SIGNAL_END)),
        input_time_policy=dict(naive_timezone="UTC"),
        selection=dict(metric="train_score", score_formula="sum_net_bps", direction="max", objective="maximize_train_score",
                       tie_breaker="lexicographic_trial_id", threshold_source="train_only", max_trials=1),
        seed=20261011,
        evaluated_periods=[dict(period_id="all_seen_by_p1_and_screens", start=SCOPE_START, end=SCOPE_END, previously_seen=True)],
        prior_exposure_note="v2 re-registration of trend_breadth_liq_portfolio_20261010_v1 with identical rules after its registered raw run (seen). New identity built AFTER inspecting this whole scope, including the registered TREND_LIQ run whose trend trades motivated the breadth filter: P1 (registered 2026-10-09, NOT_SUPPORTED), its beta "
                            "decomposition and the 2026-10-09/10 mechanism screens (64 tests, none FDR-significant). No period here is "
                            "untouched; the decision is forward-only by the pinned lockbox. Power-limited registration acknowledged.")
    if with_power:
        calibration = ref(f"{P3}/{CALIBRATION}")
        plan["inputs"].append(dict(calibration, role="context"))
        plan["research_feasibility"] = dict(method="portfolio_daily_sharpe_power_v1", calibration_artifact=calibration, prior_haircut=.5,
                                            alpha=.05, power=.8, max_hypotheses=1, power_limited_acknowledged=True)
    return bind_rule_plan(plan, ROOT, ref(f"{P3}/portfolio_p3.json"), profile_ref)


def calibrate():
    """Diagnostic (not a trial): P2 on its registered inputs over the seen scope -> daily alpha residuals before the tail."""
    import pandas as pd
    from research.execution.registered_inputs import verify_registered_inputs
    from research.execution.rule_execution import prepare, run_raw, study_signal_end
    from research.validation.portfolio_hypothesis import _alpha_stats, _stats, daily_market_returns, daily_mtm_returns
    from research.validation.rule_lifecycle_reference import compare_funded_lifecycle
    plan = json.loads((HERE / "research_plan_p3v2_draft.json").read_text(encoding="utf-8"))
    program, raw, clocks, marks, events, rules, _ = prepare(plan, verify_registered_inputs(ROOT, plan["inputs"]))
    profile = plan["trial_specs"][0]["parameters"]["economic_profile"]
    result, _, _ = run_raw(program, raw, clocks, marks, events, profile, rules, signal_end=study_signal_end(plan))
    compared = compare_funded_lifecycle(program, raw, clocks, result, profile, marks=marks)
    period = [dict(period_id="seen_before_tail", start="2023-12-08T00:00:00+00:00", end=TAIL_START, previously_seen=True)]
    wallet = daily_mtm_returns(result["wallet_timeline"], period)[0]
    market = daily_market_returns({s: f[["close"]] for s, f in raw.items()})
    alpha = _alpha_stats(wallet, market)
    joined = pd.concat([wallet.rename("w"), market.rename("m")], axis=1, join="inner").dropna()
    residual = joined["w"] - alpha["beta"] * joined["m"]
    by = {}
    for r in result["trades"]:
        by.setdefault(r["component_id"], [0, 0.])
        by[r["component_id"]][0] += 1
        by[r["component_id"]][1] += r["net_pnl_usdt"]
    summary = dict(oracle_mismatches=compared["mismatches"], unfinished={k: len(v) for k, v in result["unfinished"].items()},
                   wallet=_stats(wallet), alpha=alpha, components={k: dict(trades=v[0], net_pnl_usdt=round(v[1], 1)) for k, v in by.items()},
                   final_equity=result["final_equity_usdt"])
    write(CALIBRATION, dict(schema_version="portfolio_power_calibration_v1",
                            description="TREND_BREADTH_LIQ diagnostic on previously seen data (2023-12-08 .. 2026-09-21): daily MTM wallet return minus "
                                        "beta x equal-weight market (the series the beta-adjusted rule tests). Prior source only.",
                            window=period[0], beta=alpha["beta"], summary=summary,
                            daily_returns=[{"day": d.isoformat(), "return": float(v)} for d, v in residual.items()]))
    print(json.dumps(summary, indent=1, default=str))


def main(stage):
    if stage == "draft":
        out = HERE / "research_plan_p3v2_draft.json"
        out.write_text(json.dumps(plan_dict(False), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("draft", out.relative_to(ROOT).as_posix())
    elif stage == "calibrate":
        calibrate()
    else:
        locked = lock_rule_controls(plan_dict(True), ROOT, controls_version=3, random_runs=1000, batch_runs=30,
                                    bootstrap_runs=10000, mean_block_days=7)
        out = HERE / "research_plan_p3v2.json"
        out.write_text(json.dumps(locked, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(dict(plan=out.relative_to(ROOT).as_posix(), sha256=gov.file_hash(out), preflight=preflight(locked, ROOT)), indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
