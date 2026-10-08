"""Central economic assumptions and synthetic sensitivity, not strategy PASSs."""
import copy
import math
import json
from pathlib import Path

import pandas as pd
import pytest

from research.execution.subbar_stops import MODEL, validate_subbars
from research.execution.economic_backtrader import run_economic_engine
from research.strategies.rule_program import execution_frames
from research.validation.rule_reference import reference_masks
from research.validation.research_statistics import power_budget, adjusted_pvalues, deflated_sharpe
from analysis.strategy_factory.registered_trial_reporting import _monte_carlo_reason
from tests.test_economic_backtrader import inputs, profile
from tests.test_rule_program_pipeline import program


def subbar_inputs(n=10):
    frames, marks = inputs(n)
    index = pd.date_range(frames["SOL"].index[0], periods=n * 12, freq="5min")
    pairs = {"SOL": {k: pd.DataFrame(dict(open=100., high=101., low=99., close=100.), index=index)
                     for k in ("trade", "mark")}}
    return frames, marks, pairs


def aggregate(frames, marks, pairs):
    for symbol, pair in pairs.items():
        for kind, collection in (("trade", frames), ("mark", marks)):
            hourly = pair[kind].resample("h").agg(dict(open="first", high="max", low="min", close="last"))
            collection[symbol].loc[:, ["open", "high", "low", "close"]] = hourly


def execute(frames, marks, pairs, *, side="LONG", events=()):
    p = profile()
    p["stop_fill_model"] = MODEL
    return run_economic_engine(frames, marks, list(events), p,
        exchange_rules=dict(filters=None, stop_subbars=pairs),
        side=side, delay=0, horizon=3, extensions=None, loss_pause=False,
        legacy_reservations=False, exit_mode="next_open", cost_bps=20.)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_first_mark_crossing_uses_paired_trade_close_not_hour_extreme(side):
    frames, marks, pairs = subbar_inputs()
    entry = frames["SOL"].index[1]
    crossing, later = entry + pd.Timedelta(minutes=5), entry + pd.Timedelta(minutes=50)
    if side == "LONG":
        pairs["SOL"]["mark"].loc[crossing, "low"] = 97.
        pairs["SOL"]["trade"].loc[crossing, ["low", "close"]] = [97., 97.8]
        pairs["SOL"]["trade"].loc[later, "low"] = 94.
    else:
        pairs["SOL"]["mark"].loc[crossing, "high"] = 103.
        pairs["SOL"]["trade"].loc[crossing, ["high", "close"]] = [103., 102.2]
        pairs["SOL"]["trade"].loc[later, "high"] = 106.
    aggregate(frames, marks, pairs)
    result = execute(frames, marks, pairs, side=side)
    row = result["trades"][0]
    assert row["exit_price"] == pytest.approx(97.8 if side == "LONG" else 102.2)
    assert row["exit_time"] == (entry + pd.Timedelta(minutes=10)).isoformat()
    assert row["stop_trigger_interval_start"] == crossing.isoformat()
    assert row["actual_exchange_fill"] is False
    assert result["broker_cash_match"]
    assert result["final_cash_usdt"] == pytest.approx(200 + row["net_pnl_usdt"])


@pytest.mark.parametrize("side,mark_open,trade_open", [("LONG", 97., 103.), ("SHORT", 103., 97.)])
def test_subbar_gap_uses_traded_open_even_when_mark_and_contract_diverge(side, mark_open, trade_open):
    frames, marks, pairs = subbar_inputs()
    crossing = frames["SOL"].index[1] + pd.Timedelta(minutes=5)
    for kind, price in (("mark", mark_open), ("trade", trade_open)):
        pairs["SOL"][kind].loc[crossing] = [price, price + 1, price - 1, price]
    aggregate(frames, marks, pairs)
    result = execute(frames, marks, pairs, side=side)
    assert result["trades"][0]["exit_price"] == trade_open
    assert result["trades"][0]["exit_time"] == crossing.isoformat()
    assert result["trades"][0]["stop_gap"]


@pytest.mark.parametrize("last_subbar", [False, True])
def test_funding_before_and_at_subbar_exit_not_after_exit(last_subbar):
    frames, marks, pairs = subbar_inputs()
    opened = frames["SOL"].index[1]
    crossing = opened + pd.Timedelta(minutes=55 if last_subbar else 5)
    pairs["SOL"]["mark"].loc[crossing, "low"] = 97.
    aggregate(frames, marks, pairs)
    exit_at = crossing + pd.Timedelta(minutes=5)
    events = [dict(symbol="SOL", timestamp=t, funding_rate=.001, mark_price=100.)
              for t in (exit_at - pd.Timedelta(milliseconds=1), exit_at, exit_at + pd.Timedelta(milliseconds=1))]
    result = execute(frames, marks, pairs, events=events)
    assert result["trades"][0]["funding_pnl_usdt"] == pytest.approx(-.1)
    assert len(result["funding_cash_events"]) == 2
    assert result["broker_cash_match"]


@pytest.mark.parametrize("change", ["gap", "duplicate", "naive", "nan", "bool", "missing_mark", "contradiction"])
def test_subbar_facts_fail_closed(change):
    frames, marks, pairs = subbar_inputs()
    table = pairs["SOL"]["mark"]
    if change == "gap": pairs["SOL"]["mark"] = table.iloc[1:]
    elif change == "duplicate": pairs["SOL"]["mark"] = pd.concat([table, table.iloc[-1:]])
    elif change == "naive": table.index = table.index.tz_localize(None)
    elif change == "nan": table.iloc[0, 0] = float("nan")
    elif change == "bool": table["open"] = True
    elif change == "missing_mark": del pairs["SOL"]["mark"]
    else: table.iloc[0, 1] += 1
    with pytest.raises(ValueError): execute(frames, marks, pairs)


def test_subbar_bytes_change_financial_hash_without_changing_hourly_bars():
    frames, marks, pairs = subbar_inputs()
    before = execute(frames, marks, pairs)
    pairs["SOL"]["trade"].iloc[1, 0] = 100.1
    after = execute(frames, marks, pairs)
    assert before["engine_input_hash"] == after["engine_input_hash"]
    assert before["economic_input_hash"] != after["economic_input_hash"]


def test_v2_shared_wallet_stops_each_leg_at_its_own_5m_interval():
    from tests.test_rule_multi_position import basket
    frames, marks, p, _ = basket()
    p["stop_fill_model"] = MODEL
    index = pd.date_range(frames["SOL"].index[0], periods=len(frames["SOL"]) * 12, freq="5min")
    pairs = {s: {k: pd.DataFrame(dict(open=100., high=101., low=99., close=100.), index=index)
                 for k in ("trade", "mark")} for s in frames}
    entry = frames["SOL"].index[1]
    for symbol, minutes, close in (("SOL", 5, 97.8), ("ETH", 40, 97.5)):
        crossing = entry + pd.Timedelta(minutes=minutes)
        pairs[symbol]["mark"].loc[crossing, "low"] = 97.
        pairs[symbol]["trade"].loc[crossing, ["low", "close"]] = [97., close]
    for symbol in frames:
        aggregate({symbol: frames[symbol]}, {symbol: marks[symbol]}, {symbol: pairs[symbol]})
    # Funding inside the stop hour: SOL is already flat, ETH and BTC still hold.
    events = [dict(symbol=s, timestamp=entry + pd.Timedelta(minutes=20), funding_rate=.001, mark_price=100.)
              for s in frames]
    result = run_economic_engine(frames, marks, events, p, exchange_rules=dict(filters=None, stop_subbars=pairs),
        side="LONG", delay=0, horizon=3, extensions=None, loss_pause=False,
        legacy_reservations=False, exit_mode="next_open", cost_bps=20.)
    rows = {row["symbol"]: row for row in result["trades"]}
    assert rows["SOL"]["exit_price"] == pytest.approx(97.8)
    assert rows["SOL"]["exit_time"] == (entry + pd.Timedelta(minutes=10)).isoformat()
    assert rows["ETH"]["exit_price"] == pytest.approx(97.5)
    assert rows["ETH"]["exit_time"] == (entry + pd.Timedelta(minutes=45)).isoformat()
    assert rows["BTC"]["exit_reason"] == "MAX_TIME"
    assert rows["SOL"]["funding_pnl_usdt"] == 0
    assert rows["ETH"]["funding_pnl_usdt"] < 0 and rows["BTC"]["funding_pnl_usdt"] < 0
    assert len(result["funding_cash_events"]) == 2
    assert {row["entry_time"] for row in rows.values()} == {entry.isoformat()}
    assert result["broker_cash_match"]
    assert result["final_cash_usdt"] == pytest.approx(200 + sum(r["net_pnl_usdt"] for r in result["trades"]))


def test_subbar_stop_model_stays_out_of_release_profiles():
    from research.execution.rule_release import create_profile
    from tests.test_rule_multi_position import basket
    _, _, p, _ = basket()
    p["stop_fill_model"] = MODEL
    with pytest.raises(ValueError, match="release profile"):
        create_profile(p, program(), "subbar_release_must_fail")


@pytest.mark.parametrize("edge", [0., 10., 20., 40.])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_known_raw_price_edge_through_full_rule_oracle_and_wallet(edge, side):
    # Alternating entry/exit prices on preregistered synthetic raw bars.
    # No trade list or fabricated native market report is used as an input.
    raw = inputs(36)[0]["SOL"][["open", "high", "low", "close", "volume"]]
    p = program(side)
    p["exit"]["horizon_bars"] = 1
    sign = 1 if side == "LONG" else -1
    raw["open"] = [100. * (1 + sign * edge / 10000) if i % 2 == 0 and i > 0 else 100. for i in range(len(raw))]
    raw["close"] = raw.open
    raw["high"] = raw.open + .1
    raw["low"] = raw.open - .1
    p["setup"] = dict(left={"field": "open"}, op="gt" if side == "LONG" else "lt", right={"value": 100.}) if edge else dict(left={"field": "open"}, op="eq", right={"value": 100.})
    clock = pd.Series(raw.index + pd.Timedelta(hours=1), index=raw.index)
    frames, decisions = execution_frames(p, {"SOL": raw}, observed_clocks={"SOL": clock})
    signal, eligible = reference_masks(p, raw)
    assert decisions["SOL"].setup.tolist() == signal.tolist()
    assert decisions["SOL"].eligible.tolist() == eligible.tolist()
    marks = {"SOL": raw[["open", "high", "low", "close"]]}
    result = run_economic_engine(frames, marks, [], profile(), side=side, delay=0, horizon=1,
        extensions=None, loss_pause=False, legacy_reservations=False, exit_mode="next_open", cost_bps=20.)
    assert result["trades"]
    for row in result["trades"]:
        assert row["gross_return_bps"] == pytest.approx(edge)
        assert row["net_return_bps"] == pytest.approx(edge - 20 - sign * edge * .001)
    # Gross 10bps is correctly killed by 20bps costs; 40bps remains positive.
    assert all(row["net_pnl_usdt"] > 0 for row in result["trades"]) == (edge - 20 - sign * edge * .001 > 0)


def test_mc_reason_follows_evidenced_count_not_locked_budget():
    assert "Zero" in _monte_carlo_reason()
    assert "Zero" in _monte_carlo_reason({"hourly_calendar_monte_carlo": {"runs": True}})
    assert "Zero" in _monte_carlo_reason({"hourly_calendar_monte_carlo": {"runs": 0}})
    assert "7 hourly" in _monte_carlo_reason({"hourly_calendar_monte_carlo": {"runs": 7}})
    assert "1000" not in _monte_carlo_reason({"planned_runs": 1000})


def test_power_uses_alpha_and_power_and_penalizes_dependence_and_multiplicity():
    request = dict(expected_trades=90, std_bps=200., effective_sample_fraction=1., gross_edge_bps=90., cost_bps=20.)
    base = power_budget(**request)
    from scipy.special import ndtri
    expected = (ndtri(.95) + ndtri(.8)) * 200 / math.sqrt(90)
    assert base["mde_net_bps"] == pytest.approx(expected)
    assert base["required_gross_edge_bps"] == pytest.approx(20 + expected)
    assert power_budget(**dict(request, effective_sample_fraction=.5))["mde_net_bps"] == pytest.approx(base["mde_net_bps"] * math.sqrt(2))
    assert power_budget(**request, max_hypotheses=120)["status"] == "POWER_COST_BLOCKED"
    assert base["scientific_status"] == "NOT_VALIDATED"


@pytest.mark.parametrize("change", [dict(std_bps=0.), dict(std_bps=float("nan")), dict(expected_trades=True),
    dict(effective_sample_fraction=0.), dict(effective_sample_fraction=2.), dict(alpha=0.), dict(power=1.)])
def test_bad_power_assumptions_do_not_pass(change):
    request = dict(expected_trades=90, std_bps=200., effective_sample_fraction=1., gross_edge_bps=90., cost_bps=20.)
    with pytest.raises(ValueError): power_budget(**dict(request, **change))


def test_fdr_step_up_correction_is_monotone_and_by_no_weaker_than_bh():
    p = {"a": .01, "b": .02, "c": .2}
    assert adjusted_pvalues(p, method="BH") == pytest.approx(dict(a=.03, b=.03, c=.2))
    by = adjusted_pvalues(p)
    assert by == pytest.approx(dict(a=.055, b=.055, c=.2 * 11 / 6))
    assert adjusted_pvalues({"b": .02, "a": .01, "c": .2}) == {k: by[k] for k in ("b", "a", "c")}
    with pytest.raises(ValueError): adjusted_pvalues({"x": float("nan")})
    with pytest.raises(ValueError): adjusted_pvalues({})


def test_dsr_does_not_turn_missing_search_or_seen_data_into_significance():
    returns = [.03, -.01, .02, -.02] * 20
    one = deflated_sharpe(returns, effective_trials=1, trial_sharpe_variance=.01,
        history_complete=True, previously_seen=False, temporally_independent=True)
    many = deflated_sharpe(returns, effective_trials=120, trial_sharpe_variance=.01,
        history_complete=False, previously_seen=True, temporally_independent=False)
    assert many["expected_max_sharpe"] > one["expected_max_sharpe"]
    assert many["diagnostic_probability"] < one["diagnostic_probability"]
    assert many["status"] == "NOT_VALIDATED"
    assert many["missing"] == ["complete_search_history", "unseen_confirmation_data", "serial_dependence_method"]
    unknown = deflated_sharpe(returns, effective_trials=None, trial_sharpe_variance=None,
        history_complete=False, previously_seen=True, temporally_independent=False)
    assert unknown["diagnostic_probability"] is None
    assert unknown["shadow_allowed"] is False
    fractional = deflated_sharpe(returns, effective_trials=1.01, trial_sharpe_variance=.01,
        history_complete=True, previously_seen=False, temporally_independent=True)
    assert fractional["expected_max_sharpe"] >= 0.
    assert fractional["diagnostic_probability"] <= one["diagnostic_probability"]


def test_new_mechanism_power_precheck_is_before_registration_claim_and_old_reads_survive(tmp_path):
    from analysis.strategy_factory import research_governance as gov
    from tests.test_rule_program_pipeline import rule_plan
    from research.validation.research_feasibility import SOURCE, STATISTICS_SOURCE
    plan = rule_plan(tmp_path)
    # Existing maintenance registrations stay readable/idempotent, even when
    # legacy plans have no power record. New mechanism search cannot omit it.
    old_path = gov.register(plan, tmp_path)
    old_raw = old_path.read_bytes()
    new = copy.deepcopy(plan)
    new["experiment_id"] = "new_alpha_power_check"
    new["change_scope"] = ["mechanism"]
    with pytest.raises(ValueError, match="power/cost"):
        gov.register(new, tmp_path)
    assert not (tmp_path / gov.STORE / new["experiment_id"] / "registration.json").exists()
    start = pd.Timestamp(new["scope"]["start"])
    body = dict(events=[dict(event_id=f"cal_{i}", signal_available_at=(start+pd.Timedelta(hours=i+1)).isoformat(),
                            outcome_available_at=(start+pd.Timedelta(hours=i+2)).isoformat(), net_bps=net)
                        for i, net in enumerate((-100., 100., -100., 100.))])
    path = tmp_path / "train_power_calibration.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    ref = dict(path=path.name, sha256=gov.file_hash(path))
    new["inputs"].append(dict(ref, role="context"))
    new["research_feasibility"] = dict(method="train_only_power_cost_planning_v1", calibration_artifact=ref,
        expected_trades=90, effective_sample_fraction=.5, hypothesized_gross_edge_bps=0.,
        expected_funding_debit_bps=0., alpha=.05, power=.8, max_hypotheses=120)
    for relative in (SOURCE, STATISTICS_SOURCE):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((Path(__file__).resolve().parents[1] / relative).read_bytes())
        new["inputs"].append(dict(path=relative, sha256=gov.file_hash(target), role="code"))
    with pytest.raises(ValueError, match="POWER_COST_BLOCKED"):
        gov.register(new, tmp_path)
    new["research_feasibility"]["hypothesized_gross_edge_bps"] = 200.
    new["research_feasibility"]["expected_trades"] = 1000000000
    with pytest.raises(ValueError, match="opportunity ceiling"):
        gov.register(new, tmp_path)
    new["research_feasibility"]["expected_trades"] = 90
    registered = gov.register(new, tmp_path)
    assert registered.exists()
    assert gov.register(plan, tmp_path) == old_path
    assert old_path.read_bytes() == old_raw
    assert not (tmp_path / "analysis/research_protocol/trial_receipts_v2" / new["experiment_id"]).exists()


@pytest.mark.parametrize("bad", ["metadata", "duplicate", "evaluation", "negative_funding"])
def test_power_calibration_content_and_train_window_checked(tmp_path, bad):
    from analysis.strategy_factory import research_governance as gov
    from research.validation.research_feasibility import assess
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = [dict(event_id=f"e{i}", signal_available_at=(start+pd.Timedelta(hours=i)).isoformat(),
                 outcome_available_at=(start+pd.Timedelta(hours=i+1)).isoformat(), net_bps=v)
            for i, v in enumerate((-100., 100.))]
    body = dict(events=rows)
    if bad == "metadata": body = dict(std_bps=100., trade_count=80)
    if bad == "duplicate": rows[1]["event_id"] = rows[0]["event_id"]
    if bad == "evaluation": rows[1]["outcome_available_at"] = (start+pd.Timedelta(days=365)).isoformat()
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    risk = tmp_path / "profile.json"
    risk.write_text(json.dumps(profile()), encoding="utf-8")
    ref = dict(path=path.name, sha256=gov.file_hash(path))
    plan = dict(inputs=[dict(ref, role="context")], scope=dict(start=start.isoformat()),
        split=dict(train_end=(start+pd.Timedelta(days=30)).isoformat()),
        execution=dict(profile_artifact=dict(path=risk.name, sha256=gov.file_hash(risk))),
        research_feasibility=dict(method="train_only_power_cost_planning_v1", calibration_artifact=ref,
        expected_trades=90, effective_sample_fraction=.5, hypothesized_gross_edge_bps=200.,
        expected_funding_debit_bps=-1. if bad == "negative_funding" else 0., alpha=.05, power=.8, max_hypotheses=120))
    with pytest.raises(ValueError): assess(plan, tmp_path)


def test_registered_5m_stop_inputs_native_report_and_fail_closed_mc(tmp_path):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.rule_plan import bind_rule_plan, lock_rule_controls
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from tests.test_rule_program_pipeline import rule_plan
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    from research.validation.rule_controls import run_case
    plan = rule_plan(tmp_path)
    risk = profile()
    risk["stop_fill_model"] = MODEL
    risk_path = tmp_path / "subbar_profile.json"
    risk_path.write_text(json.dumps(risk), encoding="utf-8")
    start = pd.Timestamp(plan["scope"]["start"])
    end = pd.Timestamp(plan["scope"]["end"])
    index = pd.date_range(start, end, freq="5min", inclusive="left")
    table = pd.DataFrame(dict(timestamp=index, open=100., high=101., low=99., close=100.), index=index)
    for kind in ("ohlcv_5m", "mark_price_5m"):
        path = tmp_path / (kind + ".parquet")
        selected = table.copy()
        if kind == "mark_price_5m":
            # An actual stop must traverse the native registered chain, not
            # only the direct-broker unit path. Trade prices need not cross mark.
            selected.loc[start + pd.Timedelta(hours=2, minutes=5), "low"] = 97.
            hourly_ref = next(r for r in plan["inputs"] if r.get("input_kind") == "mark_price_1h")
            hourly_path = tmp_path / hourly_ref["path"]
            hourly = pd.read_parquet(hourly_path)
            hourly.loc[hourly.timestamp == start + pd.Timedelta(hours=2), "low"] = 97.
            hourly.to_parquet(hourly_path, index=False)
            hourly_ref["sha256"] = gov.file_hash(hourly_path)
        selected.to_parquet(path, index=False)
        plan["inputs"].append(dict(path=path.name, sha256=gov.file_hash(path), role="data", input_kind=kind, symbol="SOL"))
    helper = tmp_path / "research/execution/subbar_stops.py"
    helper.write_bytes((Path(__file__).resolve().parents[1] / "research/execution/subbar_stops.py").read_bytes())
    plan = bind_rule_plan(plan, tmp_path, plan["execution"]["program_artifact"],
                         dict(path=risk_path.name, sha256=gov.file_hash(risk_path)))
    for relative in ("research/validation/rule_controls.py", "research/validation/financial_portfolio_blocks.py",
                     "research/validation/economic_assessment.py", "analysis/strategy_factory/registered_control_replay.py"):
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((Path(__file__).resolve().parents[1] / relative).read_bytes())
    plan = lock_rule_controls(plan, tmp_path, random_runs=1, monte_carlo_runs=1)
    reg_path = gov.register(plan, tmp_path)
    reg_ref = dict(path=reg_path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(reg_path))
    outcome = runner.run_registered_trial(tmp_path, reg_ref, "fixed_rules")
    result = gov._read_verified_json(tmp_path, outcome["result_artifact"])
    assert outcome["status"] == "RESEARCH_MORE", result["reason"]
    ledger = gov._read_verified_json(tmp_path, result["execution_artifacts"]["ledger"])
    stops = [r for r in ledger["rows"] if r["exit_reason"] == "PROTECTIVE_MARK_STOP"]
    assert len(stops) == 1
    assert stops[0]["exit_time"] == (start + pd.Timedelta(hours=2, minutes=10)).isoformat()
    assert stops[0]["exit_price"] == 100.
    report = publish_terminal_report(tmp_path, reg_ref)
    assert report["validation"]["status"] == "REPORT_CONTRACT_PASS"
    body = gov._read_verified_json(tmp_path, report["report_artifact"])
    assert body["reporting_revision"] == "evaluation_close_clock_v3"
    assert "Zero Monte Carlo" in body["checks"]["monte_carlo"]["reason"]
    prepared = prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))
    mc = next(c for c in plan["rule_gate_protocol"]["cases"] if c["kind"] == "monte_carlo")
    with pytest.raises(ValueError, match="joint 5m"):
        run_case(plan, prepared, mc)
