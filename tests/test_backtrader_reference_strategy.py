import pandas as pd
import pytest

from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs, run_engine


def bars(n=130):
    index = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return pd.DataFrame(dict(open=100., high=103., low=98., close=102., volume=100., setup=0., oi6=.01, shock=1.), index=index)


def test_market_next_open_not_signal_close_and_exact_horizon():
    f = bars(); f.iloc[0, f.columns.get_loc("setup")] = 1
    r = run_engine({"BTC": f}, horizon=96)
    t = r["trades"][0]
    assert t["entry_time"] == f.index[1].isoformat()
    assert t["exit_time"] == f.index[96].isoformat()
    assert t["entry_price"] == 100 and t["exit_price"] == 102
    assert t["net_return_bps"] == pytest.approx(-220)
    assert r["broker_cash_match"]
    signal_decisions = {(row["symbol"], row["bar_open"]) for row in r["decisions"] if row["decision"] == "SIGNAL"}
    assert all((order["symbol"], order["signal_time"]) in signal_decisions for order in r["orders"])
    assert all(order["signal_time"] == t["signal_time"] for order in r["orders"])


def test_long_delayed_entry_and_causal_extension():
    f = bars(); f.iloc[0, f.columns.get_loc("setup")] = 1
    ext = {"SOL": dict(horizon=96, conditions=[dict(feature="shock", operator="ge", threshold=.9)])}
    a = run_engine({"SOL": f}, side="LONG", delay=4, horizon=48, extensions=ext)
    assert a["trades"][0]["entry_time"] == f.index[5].isoformat()
    assert a["trades"][0]["exit_time"] == f.index[100].isoformat()
    # Future shock cannot alter the decision taken at the bar-48 checkpoint.
    f.loc[f.index[53]:, "shock"] = 0
    b = run_engine({"SOL": f}, side="LONG", delay=4, horizon=48, extensions=ext)
    assert a["trades"] == b["trades"]
    f.loc[f.index[52], "shock"] = 0
    c = run_engine({"SOL": f}, side="LONG", delay=4, horizon=48, extensions=ext)
    assert c["trades"][0]["exit_time"] == f.index[52].isoformat()


def test_pause_uses_completed_broker_losses_not_future_outcomes():
    f = bars(); f["close"] = 99.; f.loc[f.index[[0, 5, 10, 65]], "setup"] = 1
    r = run_engine({"BTC": f}, side="LONG", horizon=2, loss_pause=True)
    assert len(r["trades"]) == 3
    assert [e["allowed"] for e in r["events"] if e["event"] == "signal"] == [True, True, False, True]
    assert r["events"][1]["event"] != "pause"
    paused = [d for d in r["decisions"] if d["reason"] == "loss_pause"]
    assert len(paused) == 1 and paused[0]["decision"] == "BLOCKED"


def test_independent_symbols_and_no_selected_trade_input():
    f = bars(); f.iloc[0, f.columns.get_loc("setup")] = 1
    r = run_engine({"BTC": f, "ETH": f.copy(), "SOL": f.copy()}, horizon=3)
    assert len(r["trades"]) == 3
    assert set(t["symbol"] for t in r["trades"]) == {"BTC", "ETH", "SOL"}
    f["made_up_exit_price"] = 1e9
    assert run_engine({"BTC": f}, horizon=3)["trades"] == [t for t in r["trades"] if t["symbol"] == "BTC"]


def test_staggered_symbol_starts_keep_early_decisions_and_fills():
    btc = bars(10)
    eth = btc.iloc[2:].copy()
    btc.loc[btc.index[0], "setup"] = 1
    eth.loc[eth.index[0], "setup"] = 1
    result = run_engine({"BTC": btc, "ETH": eth}, horizon=2)
    assert len(result["decisions"]) == len(btc) + len(eth)
    assert [row["bar_open"] for row in result["decisions"] if row["symbol"] == "BTC"][:2] == [
        btc.index[0].isoformat(), btc.index[1].isoformat(),
    ]
    assert result["decisions"][0]["decision"] == "SIGNAL"
    assert [trade["entry_time"] for trade in result["trades"] if trade["symbol"] == "BTC"] == [
        btc.index[1].isoformat(),
    ]


def test_gap_fail_closed():
    with pytest.raises(ValueError, match="gap"):
        run_engine({"BTC": bars().drop(bars().index[12])})


def test_next_open_exit_is_separate_execution_assumption():
    f = bars(); f.iloc[0, f.columns.get_loc("setup")] = 1
    r = run_engine({"BTC": f}, horizon=3, exit_mode="next_open")
    assert r["trades"][0]["exit_time"] == f.index[4].isoformat()
    assert r["trades"][0]["exit_price"] == 100


def test_dense_short_signals_follow_first_signal_wins():
    f = bars(30); f["setup"] = 1
    r = run_engine({"BTC": f}, horizon=3)
    signals = [pd.Timestamp(t["signal_time"]) for t in r["trades"]]
    assert signals == list(f.index[[0, 4, 8, 12, 16, 20, 24]])
    assert r["unfinished"]["open"] == ["BTC"]  # not silently closed at dataset end


def test_engine_records_every_candle_decision_including_suppressed_setups():
    f = bars(9)
    f["setup"] = 1
    f.loc[f.index[7], "setup"] = 0
    result = run_engine({"BTC": f}, horizon=3)
    decisions = result["decisions"]
    assert len(decisions) == len(f)
    assert [row["bar_open"] for row in decisions] == [stamp.isoformat() for stamp in f.index]
    assert [row["decision"] for row in decisions] == [
        "SIGNAL", "BLOCKED", "BLOCKED", "BLOCKED", "SIGNAL",
        "BLOCKED", "BLOCKED", "NO_SIGNAL", "SIGNAL",
    ]
    assert decisions[1]["reason"] == "scheduler_cooldown"
    assert decisions[7]["reason"] == "setup_false"
    assert all(row["decision_at"] == row["bar_close"] for row in decisions)
    assert all(row["availability_basis"] == "bar-close-assumed" for row in decisions)


def test_legacy_paused_opportunity_is_not_real_trade_or_loss():
    f = bars(40); f["setup"] = 1; f["close"] = 99.
    r = run_engine({"BTC": f}, side="LONG", horizon=3, loss_pause=True, legacy_reservations=True)
    assert len(r["trades"]) == 2
    assert len([e for e in r["events"] if e["event"] == "pause"]) == 1
    assert any(e["event"] == "signal" and not e["allowed"] for e in r["events"])
    assert r["unfinished"]["open"] == []


def test_increasing_cost_cannot_improve_identical_fills():
    f = bars(); f.iloc[0, f.columns.get_loc("setup")] = 1
    a = run_engine({"BTC": f}, horizon=3, cost_bps=20)
    b = run_engine({"BTC": f}, horizon=3, cost_bps=100)
    assert a["orders"] == b["orders"]
    assert a["trades"][0]["net_return_bps"]-b["trades"][0]["net_return_bps"] == pytest.approx(80)


def test_engine_decision_prefix_invariant_to_future_prices():
    f = bars(130); f["setup"] = 1
    a = run_engine({"BTC": f}, horizon=3)
    f.loc[f.index[50]:,["open","high","low","close"]] *= 3
    b = run_engine({"BTC": f}, horizon=3)
    cutoff = f.index[50]
    before = lambda r: [x for x in r["trades"] if pd.Timestamp(x["outcome_available_at"]) < cutoff]
    assert before(a) == before(b)
    decision_prefix = lambda r: [x for x in r["decisions"] if pd.Timestamp(x["bar_open"]) < cutoff]
    assert decision_prefix(a) == decision_prefix(b)


def test_extension_does_not_consume_other_symbols_signal():
    f = bars(); f.loc[f.index[[0, 55]], "setup"] = 1
    ext = {"SOL": dict(horizon=96, conditions=[dict(feature="shock",operator="ge",threshold=.9)])}
    r = run_engine({"SOL": f,"ETH":f.copy()}, side="LONG", horizon=48, extensions=ext, legacy_reservations=True)
    assert len([t for t in r["trades"] if t["symbol"]=="ETH"]) == 2
    assert len([t for t in r["trades"] if t["symbol"]=="SOL"]) == 1
    blocked = [d for d in r["decisions"] if d["symbol"] == "SOL" and d["bar_open"] == f.index[55].isoformat()]
    assert len(blocked) == 1 and blocked[0]["reason"] == "position_occupied"


def test_cached_dataframe_metadata_not_an_execution_input():
    f=bars(); f.iloc[0,f.columns.get_loc("setup")]=1
    a=run_engine({"BTC":f},horizon=3)
    f.attrs["legacy_cache"]={"entire_history":bars(1000)}
    assert a["trades"]==run_engine({"BTC":f},horizon=3)["trades"]


def test_engine_result_is_bound_to_exact_consumed_candles_and_context():
    frame = bars(8)
    frame.loc[frame.index[0], "setup"] = 1
    result = run_engine({"BTC": frame}, horizon=2)
    assert result["engine_input_hash"] == hash_engine_inputs({"BTC": frame})
    changed = frame.copy()
    changed.loc[changed.index[5], "close"] = 101
    assert hash_engine_inputs({"BTC": changed}) != result["engine_input_hash"]
    changed = frame.copy()
    changed.loc[changed.index[5], "shock"] = 2
    assert hash_engine_inputs({"BTC": changed}) != result["engine_input_hash"]
    frame.attrs["irrelevant_cache"] = {"precomputed_trades": ["not an input"]}
    assert hash_engine_inputs({"BTC": frame}) == result["engine_input_hash"]


def test_unavailable_context_blocks_every_row_without_scheduling_entries():
    frame = bars(8)
    frame["setup"] = 1
    frame.loc[frame.index[1], "setup"] = 0
    frame["context_available"] = False

    result = run_engine({"BTC": frame}, horizon=2)

    assert len(result["decisions"]) == len(frame)
    assert all(row["decision"] == "BLOCKED" for row in result["decisions"])
    assert all(
        row["reason"] == "required_context_unavailable"
        for row in result["decisions"]
    )
    assert result["orders"] == []
    assert result["trades"] == []
    assert result["unfinished"]["pending"] == []
    assert not any(event["event"] == "signal" for event in result["events"])


def test_unavailable_context_does_not_extend_active_position_past_base_horizon():
    frame = bars(12)
    frame.loc[frame.index[0], "setup"] = 1
    frame["context_available"] = True
    frame.loc[frame.index[3], "context_available"] = False
    extension = {
        "BTC": {
            "horizon": 6,
            "conditions": [dict(feature="shock", operator="ge", threshold=0.9)],
        }
    }

    result = run_engine(
        {"BTC": frame}, side="LONG", horizon=3, extensions=extension
    )

    assert result["trades"][0]["exit_time"] == frame.index[3].isoformat()
    assert result["trades"][0]["exit_reason"] == "MAX_TIME"
    assert not any(event["event"] == "extension" for event in result["events"])


@pytest.mark.parametrize("invalid", [0, 1, "true", float("nan"), pd.NA])
def test_context_available_requires_explicit_non_null_boolean_values(invalid):
    frame = bars(4)
    frame["context_available"] = pd.Series(
        [True, True, True, True], index=frame.index, dtype=object
    )
    frame.iloc[1, frame.columns.get_loc("context_available")] = invalid

    with pytest.raises(ValueError, match="context_available.*bool"):
        run_engine({"BTC": frame})


def test_context_availability_hash_is_normalized_and_affects_input_identity():
    legacy = bars(5)
    explicit_true = legacy.assign(context_available=True)
    explicit_false = explicit_true.copy()
    explicit_false.loc[explicit_false.index[2], "context_available"] = False

    assert hash_engine_inputs({"BTC": legacy}) == hash_engine_inputs(
        {"BTC": explicit_true}
    )
    assert hash_engine_inputs({"BTC": explicit_false}) != hash_engine_inputs(
        {"BTC": explicit_true}
    )


def test_nan_setup_cannot_become_truthy_signal():
    f=bars(); f.iloc[0,f.columns.get_loc("setup")]=float("nan")
    with pytest.raises(ValueError,match="setup state"):
        run_engine({"BTC":f})


@pytest.mark.parametrize("mutation,pattern",[
    (lambda f: f.assign(high=90.), "OHLC envelope"),
    (lambda f: f.assign(volume=float("nan")), "invalid volume"),
    (lambda f: f.assign(shock=float("nan")), "invalid context"),
])
def test_malformed_engine_inputs_are_rejected(mutation,pattern):
    frame=mutation(bars())
    with pytest.raises(ValueError,match=pattern):
        run_engine({"BTC":frame})


def test_engine_requires_normalized_utc_hourly_index():
    frame=bars()
    frame.index=pd.RangeIndex(len(frame))
    with pytest.raises(ValueError,match="timezone-aware UTC DatetimeIndex"):
        run_engine({"BTC":frame})


@pytest.mark.parametrize("config",[
    {"side":"INVALID"},
    {"horizon":0},
    {"exit_mode":"invalid"},
])
def test_invalid_engine_configuration_is_rejected(config):
    with pytest.raises(ValueError,match="invalid execution configuration"):
        run_engine({"BTC":bars()},**config)


def test_extension_horizon_cannot_be_shorter_than_main_horizon():
    with pytest.raises(ValueError,match="extension SOL horizon shorter"):
        run_engine({"SOL":bars(20)},horizon=5,
                   extensions={"SOL":dict(horizon=2,conditions=[])})
