import copy

import pandas as pd
import pytest

from research.execution.economic_backtrader import PROFILE_SCHEMA, run_economic_engine


def profile(mode="continuous_quantity_diagnostic_only"):
    return dict(schema_version=PROFILE_SCHEMA, initial_equity_usdt=200., margin_per_trade_usdt=10.,
        leverage=5., stop_fraction=.02, fee_bps_per_side=5., slippage_bps_per_side=5.,
        cost_reserve_usdt=1., max_total_drawdown_pct=10., max_daily_drawdown_pct=3.,
        max_weekly_drawdown_pct=6., max_gross_exposure_pct=30., max_margin_pct=6.,
        max_maintenance_utilization_pct=50., max_funding_debit_pct=2.,
        exchange_rules_mode=mode, stop_fill_model="mark_cross_adverse_trade_range_v1", symbol_priority=["SOL"], portfolio_start=None)


def inputs(n=10):
    index = pd.date_range("2026-01-01", periods=n, freq="h", tz="UTC")
    frame = pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=1000.,
                             setup=0, oi6=0., shock=0., context_available=True), index=index)
    frame.loc[index[0], "setup"] = 1
    mark = frame[["open", "high", "low", "close"]].copy()
    return {"SOL": frame}, {"SOL": mark}


def execute(frames, marks, events=(), settings=None, **kw):
    return run_economic_engine(frames, marks, list(events), settings or profile(),
        side="LONG", delay=0, horizon=3, extensions=None, loss_pause=False,
        legacy_reservations=False, exit_mode="next_open", cost_bps=20., **kw)


def test_sized_wallet_and_real_funding_settlement():
    frames, marks = inputs()
    t = frames["SOL"].index
    events = [dict(symbol="SOL", timestamp=t[2], funding_rate=.001, mark_price=100.)]
    result = execute(frames, marks, events)
    assert len(result["trades"]) == 1
    row = result["trades"][0]
    assert row["quantity"] == .5
    assert row["entry_time"] == t[1].isoformat()
    assert row["exit_time"] == t[4].isoformat()
    assert row["funding_pnl_usdt"] == pytest.approx(-.05)
    assert row["net_pnl_usdt"] == pytest.approx(-.15)
    assert result["final_cash_usdt"] == pytest.approx(199.85)
    assert result["broker_cash_match"] is True


def test_entry_bar_mark_stop_is_not_skipped_or_guaranteed_at_stop():
    frames, marks = inputs()
    t = frames["SOL"].index
    marks["SOL"].loc[t[1], "low"] = 97.
    frames["SOL"].loc[t[1], "low"] = 94.
    result = execute(frames, marks)
    assert len(result["trades"]) == 1
    row = result["trades"][0]
    assert row["exit_reason"] == "PROTECTIVE_MARK_STOP"
    assert row["stop_price"] == 98.
    assert row["exit_price"] == 94.
    assert row["exit_time"] == t[2].isoformat()
    assert result["final_cash_usdt"] == pytest.approx(196.903)


def test_gap_stop_fills_executable_open_and_funding_at_open_precedes_exit():
    frames, marks = inputs()
    t = frames["SOL"].index
    for collection in (frames, marks):
        collection["SOL"].loc[t[2], ["open", "high", "low", "close"]] = [90., 91., 89., 90.]
    result = execute(frames, marks, [dict(symbol="SOL", timestamp=t[2], funding_rate=.001, mark_price=90.)])
    row = result["trades"][0]
    assert row["exit_price"] == 90.
    assert row["exit_time"] == t[2].isoformat()
    assert row["funding_pnl_usdt"] == pytest.approx(-.045)
    assert row["stop_gap"] is True


def test_funding_milliseconds_not_snapped_and_not_paid_after_open_exit():
    frames, marks = inputs()
    t = frames["SOL"].index
    event = dict(symbol="SOL", timestamp=t[1] + pd.Timedelta(milliseconds=1), funding_rate=.001, mark_price=100.)
    post_exit = dict(symbol="SOL", timestamp=t[4] + pd.Timedelta(milliseconds=1), funding_rate=.01, mark_price=100.)
    result = execute(frames, marks, [event, post_exit])
    assert len(result["funding_cash_events"]) == 1
    assert result["funding_cash_events"][0]["time"] == event["timestamp"].isoformat()
    assert result["trades"][0]["funding_pnl_usdt"] == pytest.approx(-.05)


def test_missing_historical_rules_block_entries_without_upsize():
    frames, marks = inputs()
    result = execute(frames, marks, settings=profile("dated_rules_required"))
    assert result["trades"] == []
    assert result["final_cash_usdt"] == 200.
    assert any(row.get("reason") == "historical_exchange_rules_missing" for row in result["events"])


@pytest.mark.parametrize("kind", ["mark_gap", "duplicate_funding", "invalid_mark", "naive_funding"])
def test_invalid_economic_inputs_fail_closed(kind):
    frames, marks = inputs()
    event = dict(symbol="SOL", timestamp=frames["SOL"].index[2], funding_rate=.001, mark_price=100.)
    events = [event]
    if kind == "mark_gap":
        marks["SOL"] = marks["SOL"].iloc[1:]
    elif kind == "duplicate_funding":
        events.append(copy.deepcopy(event))
    elif kind == "invalid_mark":
        event["mark_price"] = 0.
    else:
        event["timestamp"] = event["timestamp"].tz_localize(None)
    with pytest.raises(ValueError):
        execute(frames, marks, events)


def test_funding_at_entry_instant_is_not_charged_to_new_position():
    frames, marks = inputs()
    event = dict(symbol="SOL", timestamp=frames["SOL"].index[1], funding_rate=.01, mark_price=100.)
    result = execute(frames, marks, [event])
    assert result["trades"][0]["funding_pnl_usdt"] == 0.
    assert result["funding_cash_events"] == []


def test_same_bar_stop_does_not_hide_fractional_timestamp_funding():
    frames, marks = inputs()
    stamp = frames["SOL"].index[1]
    marks["SOL"].loc[stamp, "low"] = 97.
    frames["SOL"].loc[stamp, "low"] = 94.
    event = dict(symbol="SOL", timestamp=stamp + pd.Timedelta(milliseconds=3), funding_rate=.001, mark_price=99.)
    result = execute(frames, marks, [event])
    assert result["trades"][0]["funding_pnl_usdt"] == pytest.approx(-.0495)
    assert result["funding_cash_events"][0]["time"] == event["timestamp"].isoformat()


def test_global_halt_never_resets_with_new_day_and_losses_are_not_clipped():
    frames, marks = inputs(100)
    frame, mark = frames["SOL"], marks["SOL"]
    frame.loc[frame.index[1], "low"] = 40.
    mark.loc[mark.index[1], "low"] = 40.
    frame.loc[frame.index[60], "setup"] = 1
    result = execute(frames, marks)
    assert len(result["trades"]) == 1
    assert result["final_equity_usdt"] < 180.
    assert result["wallet_timeline"][-1]["total_halt"] is True
    decision = next(row for row in result["decisions"] if row["bar_open"] == frame.index[60].isoformat())
    assert decision["reason"] == "risk_halt"


def test_one_wallet_position_priority_blocks_simultaneous_symbols():
    frames, marks = inputs()
    frames["BTC"] = frames["SOL"].copy()
    marks["BTC"] = marks["SOL"].copy()
    settings = profile()
    settings["symbol_priority"] = ["BTC", "SOL"]
    result = execute(frames, marks, settings=settings)
    assert [row["symbol"] for row in result["trades"]] == ["BTC"]
    assert next(row for row in result["decisions"] if row["symbol"] == "SOL")["reason"] == "common_wallet_position_limit"


def test_wallet_start_does_not_consume_warmup_profits_or_risk():
    frames, marks = inputs(12)
    settings = profile()
    settings["portfolio_start"] = frames["SOL"].index[5].isoformat()
    frames["SOL"].loc[frames["SOL"].index[6], "setup"] = 1
    result = execute(frames, marks, settings=settings)
    assert len(result["trades"]) == 1
    assert result["trades"][0]["entry_time"] == frames["SOL"].index[7].isoformat()
    assert result["wallet_timeline"][0]["equity_usdt"] == 200.
    assert result["decisions"][0]["reason"] == "before_preregistered_portfolio_start"


def test_short_funding_credit_and_mark_stop_are_directional():
    frames, marks = inputs()
    stamp = frames["SOL"].index[1]
    marks["SOL"].loc[stamp, "high"] = 103.
    frames["SOL"].loc[stamp, "high"] = 106.
    event = dict(symbol="SOL", timestamp=stamp + pd.Timedelta(milliseconds=1), funding_rate=.001, mark_price=101.)
    result = run_economic_engine(frames, marks, [event], profile(), side="SHORT", delay=0, horizon=3,
        extensions=None, loss_pause=False, legacy_reservations=False, exit_mode="next_open", cost_bps=20.)
    assert result["trades"][0]["exit_price"] == 106.
    assert result["trades"][0]["funding_pnl_usdt"] == pytest.approx(.0505)


def test_future_prices_and_funding_do_not_change_prefix_decisions():
    frames, marks = inputs(20)
    short_frames = {key: value.iloc[:6].copy() for key, value in frames.items()}
    short_marks = {key: value.iloc[:6].copy() for key, value in marks.items()}
    prefix = execute(short_frames, short_marks)
    future = dict(symbol="SOL", timestamp=frames["SOL"].index[15], funding_rate=.1, mark_price=100.)
    full = execute(frames, marks, [future])
    assert full["decisions"][:6] == prefix["decisions"]


def dated_rule():
    return dict(valid_from="2025-01-01T00:00:00Z", valid_until="2027-01-01T00:00:00Z",
        quantity_step=.1, price_tick=.1, minimum_quantity=.1, maximum_quantity=100.,
        minimum_notional=10., maintenance_rate=.005)


@pytest.mark.parametrize("field,value", [("quantity_step", 0.), ("price_tick", -1.), ("maintenance_rate", True), ("valid_from", "2025-01-01")])
def test_bad_dated_rules_reject_before_orders(field, value):
    frames, marks = inputs()
    rule = dated_rule()
    rule[field] = value
    with pytest.raises(ValueError):
        execute(frames, marks, exchange_rules={"SOL": [rule]})


def test_minimum_notional_never_upsizes_and_financial_hash_binds_funding():
    frames, marks = inputs()
    rule = dated_rule()
    rule["minimum_notional"] = 51.
    strict = execute(frames, marks, settings=profile("dated_rules_required"), exchange_rules={"SOL": [rule]})
    assert not strict["trades"]
    assert strict["final_cash_usdt"] == 200.
    ordinary = execute(frames, marks)
    event = dict(symbol="SOL", timestamp=frames["SOL"].index[2], funding_rate=.001, mark_price=100.)
    funded = execute(frames, marks, [event])
    assert ordinary["engine_input_hash"] == funded["engine_input_hash"]
    assert ordinary["economic_input_hash"] != funded["economic_input_hash"]


def test_midnight_daily_breach_still_flattens_at_next_open():
    frames, marks = inputs(32)
    frame = frames["SOL"]
    frame["setup"] = 0
    frame.loc[frame.index[21], "setup"] = 1
    settings = profile()
    settings.update(max_total_drawdown_pct=100., max_weekly_drawdown_pct=100., max_funding_debit_pct=100.)
    event = dict(symbol="SOL", timestamp=frame.index[23], funding_rate=.2, mark_price=100.)
    result = execute(frames, marks, [event], settings)
    assert result["trades"][0]["exit_reason"] == "WALLET_RISK_HALT"
    assert result["trades"][0]["exit_time"] == frame.index[24].isoformat()


def test_missing_context_reason_has_priority_over_wallet_suppression():
    frames, marks = inputs()
    settings = profile()
    settings["portfolio_start"] = frames["SOL"].index[5].isoformat()
    frames["SOL"].loc[frames["SOL"].index[0], "context_available"] = False
    result = execute(frames, marks, settings=settings)
    assert result["decisions"][0]["reason"] == "required_context_unavailable"


def test_open_short_reserves_margin_and_never_creates_sale_proceeds_equity():
    frames, marks = inputs(3)
    event = dict(symbol="SOL", timestamp=frames["SOL"].index[2], funding_rate=.001, mark_price=100.)
    result = run_economic_engine(frames, marks, [event], profile(), side="SHORT", delay=0, horizon=3,
        extensions=None, loss_pause=False, legacy_reservations=False, exit_mode="next_open", cost_bps=20.)
    assert result["wallet_timeline"][1]["cash_usdt"] == pytest.approx(189.95)
    assert result["wallet_timeline"][1]["equity_usdt"] == pytest.approx(199.95)
    assert result["wallet_timeline"][2]["equity_usdt"] == pytest.approx(200.)
    assert result["broker_cash_match"] is False  # still open, not a flat reconciliation


@pytest.mark.parametrize("limit", ["max_total_drawdown_pct", "max_daily_drawdown_pct", "max_weekly_drawdown_pct"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_entry_bar_wallet_halt_closes_real_position_without_active_scheduler(limit, side):
    frames, marks = inputs(12)
    settings = profile()
    settings[limit] = .01  # Entry commission alone breaches this regression limit.
    result = run_economic_engine(frames, marks, [], settings, side=side, delay=0, horizon=3,
        extensions=None, loss_pause=False, legacy_reservations=False, exit_mode="next_open", cost_bps=20.)
    assert len(result["trades"]) == 1
    row = result["trades"][0]
    assert row["exit_reason"] == "WALLET_RISK_HALT"
    assert row["entry_time"] == frames["SOL"].index[1].isoformat()
    assert row["exit_time"] == frames["SOL"].index[2].isoformat()
    assert row["bars_held"] == 1
    assert result["broker_cash_match"] is True
    assert not result["unfinished"]["open"]
    assert len([o for o in result["orders"] if o["kind"] == "exit"]) == 1


def test_entry_bar_halt_at_midnight_closes_before_new_day_entry():
    frames, marks = inputs(32)
    frame = frames["SOL"]
    frame["setup"] = 0
    frame.loc[frame.index[22], "setup"] = 1  # fill at 23:00, halt at midnight
    frame.loc[frame.index[23], "setup"] = 1
    settings = profile()
    settings["max_daily_drawdown_pct"] = .01
    result = execute(frames, marks, settings=settings)
    assert result["trades"][0]["exit_time"] == frame.index[24].isoformat()
    assert result["trades"][0]["exit_reason"] == "WALLET_RISK_HALT"
    assert len(result["trades"]) == 1


def test_intrabar_stop_does_not_charge_another_symbols_later_funding():
    """Hourly stop model: SOL's intrabar stop settles only SOL's in-hour funding. BTC gaps through its stop at
    the same open and exits BEFORE its in-hour settlement, so it must not pay it."""
    from research.execution.economic_backtrader import PORTFOLIO_PROFILE_SCHEMA
    frames, marks = inputs()
    frames["BTC"], marks["BTC"] = frames["SOL"].copy(), marks["SOL"].copy()
    t = frames["SOL"].index
    marks["SOL"].loc[t[2], "low"] = 97.            # SOL: intrabar mark cross, no gap
    frames["SOL"].loc[t[2], "low"] = 96.
    for collection in (frames, marks):             # BTC: opens through its stop
        collection["BTC"].loc[t[2], ["open", "high", "low", "close"]] = [90., 91., 89., 90.]
    settings = profile()
    settings.update(schema_version=PORTFOLIO_PROFILE_SCHEMA, symbol_priority=["SOL", "BTC"], max_positions=2,
                    max_positions_per_symbol=1, max_open_stop_risk_pct=50., max_gross_exposure_pct=80., max_margin_pct=20.)
    event = dict(symbol="BTC", timestamp=t[2] + pd.Timedelta(minutes=30), funding_rate=.001, mark_price=90.)
    result = execute(frames, marks, [event], settings=settings)
    btc = next(row for row in result["trades"] if row["symbol"] == "BTC")
    assert btc["stop_gap"] is True and btc["exit_time"] == t[2].isoformat()
    assert btc["funding_pnl_usdt"] == 0.0
    assert not [row for row in result["funding_cash_events"] if row["symbol"] == "BTC"]
