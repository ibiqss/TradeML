import numpy as np
import pandas as pd
import pytest
from live_trading.core.reference_features import build_closed_features
from live_trading.strategies.three_reference import short_features


def sources():
    rng=np.random.default_rng(4)
    stamps=pd.date_range("2026-01-01",periods=400,freq="h",tz="UTC")
    values={}
    for symbol in ("BTC","ETH","SOL"):
        close=100+np.cumsum(rng.normal(0,.2,400))
        f=pd.DataFrame(dict(open=close,high=close+1,low=close-1,close=close,volume=100.,delta_ratio=.1,
            open_interest=1000+np.arange(400),funding_rate=rng.normal(0,.0001,400),
            agg_trade_quote_volume=10000.,agg_large_delta_quote_10k=rng.normal(0,1000,400),
            agg_large_delta_quote_50k=20.,agg_large_sell_quote_50k=rng.uniform(0,100,400)),index=stamps)
        for name in ("ohlcv_available_at","flow_available_at","oi_available_at","funding_available_at"):
            f[name]=stamps+pd.Timedelta(hours=1)
        values[symbol]=f
    return values


def test_prefix_features_do_not_depend_on_future():
    raw=sources()
    end=raw["BTC"].index[-1]+pd.Timedelta(hours=1)
    full=build_closed_features(raw,decision_at=end,schema_hashes={})
    for length in (260,320,399):
        at=raw["BTC"].index[length-1]+pd.Timedelta(hours=1)
        partial=build_closed_features(raw,decision_at=at,schema_hashes={})
        for symbol in raw:
            pd.testing.assert_frame_equal(short_features(partial[symbol]),short_features(full[symbol].iloc[:length]))
            assert partial[symbol].regime_id.equals(full[symbol].regime_id.iloc[:length])


@pytest.mark.parametrize("problem", ["oi_missing","flow_future","peer_gap"])
def test_invalid_context_cannot_be_imputed(problem):
    raw=sources()
    if problem=="oi_missing": raw["SOL"].iloc[-1,raw["SOL"].columns.get_loc("open_interest")]=np.nan
    if problem=="flow_future": raw["BTC"].iloc[-1,raw["BTC"].columns.get_loc("flow_available_at")]+=pd.Timedelta(hours=1)
    if problem=="peer_gap": raw["ETH"]=raw["ETH"].drop(raw["ETH"].index[250])
    with pytest.raises(RuntimeError,match="INCOMPLETE_RECOVERY"):
        build_closed_features(raw,decision_at=raw["BTC"].index[-1]+pd.Timedelta(hours=1),schema_hashes={})


def test_bootstrap_to_live_context_policy_transition_is_valid():
    raw=sources()
    # The first live hour legitimately follows an immutable retrospective
    # bootstrap.  The policy transition must not be misclassified as missing
    # data or force that hour into recovery-only processing.
    for frame in raw.values():
        frame["source_context_policy"]="frozen_archive_end_v2"
        frame.iloc[-1,frame.columns.get_loc("source_context_policy")]='live_asof_v1'
    result=build_closed_features(raw,decision_at=raw["BTC"].index[-1]+pd.Timedelta(hours=1),schema_hashes={})
    assert set(result)=={"BTC","ETH","SOL"}


def test_context_receipt_may_precede_close_when_event_is_open_or_close_asof():
    raw=sources()
    for frame in raw.values():
        frame["funding_available_at"]=frame.index
        frame["oi_available_at"]=frame.index
    result=build_closed_features(raw,decision_at=raw["BTC"].index[-1]+pd.Timedelta(hours=1),schema_hashes={})
    assert set(result)=={"BTC","ETH","SOL"}


def test_equations_match_frozen_research_loader(tmp_path):
    from analysis.strategy_factory.contextual_regime_research import _fast_asset_frame
    from analysis.strategy_factory.regime_mechanism_search import _join_context
    from analysis.strategy_factory.regime_contract import build_regime_table
    raw=sources()
    actual=build_closed_features(raw,decision_at=raw["BTC"].index[-1]+pd.Timedelta(hours=1),schema_hashes={})
    for symbol,frame in raw.items():
        data=frame[["open","high","low","close","volume","delta_ratio"]].rename_axis("timestamp").reset_index()
        data.to_parquet(tmp_path/(symbol+"USDT_1h.parquet"))
        micro=frame[[name for name in frame if name.startswith("agg_")]].copy()
        for name in ("agg_large_buy_quote_10k","agg_large_sell_quote_10k","agg_large_buy_quote_50k"):
            micro[name]=0.
        micro.rename_axis("timestamp").reset_index().to_parquet(tmp_path/(symbol+"USDT_aggtrades_1h.parquet"))
        frame[["open_interest"]].rename_axis("timestamp").reset_index().to_parquet(tmp_path/(symbol+"USDT_open_interest_1h.parquet"))
        frame[["funding_rate"]].rename_axis("timestamp").reset_index().to_parquet(tmp_path/(symbol+"USDT_funding.parquet"))
        expected=_join_context(_fast_asset_frame(symbol,tmp_path,tmp_path),symbol,tmp_path)
        regimes=build_regime_table(expected,stable=True)
        for name in ("efficiency_96","atr_14","atr_rank_240","shock_ratio"):
            expected[name]=regimes[name]
        returns=pd.DataFrame({s:f.close.pct_change(24) for s,f in raw.items()})
        expected["peer_basket_return_24"]=returns.median(axis=1)
        expected["relative_strength_24"]=returns[symbol]-returns.median(axis=1)
        pd.testing.assert_frame_equal(short_features(actual[symbol]).rename_axis("timestamp"),short_features(expected),check_dtype=False,check_freq=False)


def test_loaded_asset_tables_match_path_wrapper_without_rereading(tmp_path, monkeypatch):
    from analysis.strategy_factory.contextual_regime_research import (
        _fast_asset_frame,
        _fast_asset_frame_from_frames,
    )

    frame = sources()["BTC"]
    ohlcv = frame[["open", "high", "low", "close", "volume", "delta_ratio"]].rename_axis("timestamp").reset_index()
    rng = np.random.default_rng(83)
    aggtrades = pd.DataFrame(
        {
            "timestamp": frame.index,
            "agg_trade_quote_volume": rng.uniform(1000.0, 5000.0, len(frame)),
            "agg_large_buy_quote_10k": rng.uniform(0.0, 1000.0, len(frame)),
            "agg_large_sell_quote_10k": rng.uniform(0.0, 1000.0, len(frame)),
            "agg_large_delta_quote_10k": rng.uniform(-500.0, 500.0, len(frame)),
            "agg_large_buy_quote_50k": rng.uniform(0.0, 500.0, len(frame)),
            "agg_large_sell_quote_50k": rng.uniform(0.0, 500.0, len(frame)),
            "agg_large_delta_quote_50k": rng.uniform(-250.0, 250.0, len(frame)),
        }
    )
    ohlcv.to_parquet(tmp_path / "BTCUSDT_1h.parquet", index=False)
    aggtrades.to_parquet(tmp_path / "BTCUSDT_aggtrades_1h.parquet", index=False)

    expected = _fast_asset_frame("BTC", tmp_path, tmp_path)
    loaded_ohlcv = pd.read_parquet(tmp_path / "BTCUSDT_1h.parquet")
    loaded_aggtrades = pd.read_parquet(tmp_path / "BTCUSDT_aggtrades_1h.parquet")

    def reject_path_read(*args, **kwargs):
        raise AssertionError("in-memory asset helper attempted a parquet read")

    monkeypatch.setattr(pd, "read_parquet", reject_path_read)
    actual = _fast_asset_frame_from_frames(loaded_ohlcv, loaded_aggtrades, "BTC")

    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs == expected.attrs
