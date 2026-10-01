import pandas as pd

from live_trading.core.research_context import (
    add_base_research_features,
    add_futures_research_context,
    research_context_readiness,
)


def _ohlcv(rows: int = 120) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=rows, freq="h")
    return pd.DataFrame(
        {
            "open": 100.0,
            "high": 102.0,
            "low": 99.0,
            "close": 101.0,
            "volume": 1000.0,
            "taker_buy_volume": 550.0,
        },
        index=idx,
    )


def test_add_base_research_features_produces_shadow_columns() -> None:
    out = add_base_research_features(_ohlcv())

    assert "atr" in out.columns
    assert "close_location" in out.columns
    assert "ema21_reclaim" in out.columns
    assert out["taker_buy_ratio"].dropna().iloc[-1] == 0.55
    assert out["atr"].dropna().iloc[-1] > 0


def test_add_futures_research_context_joins_premium(tmp_path) -> None:
    futures = tmp_path / "futures_context"
    futures.mkdir()
    premium = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=120, freq="h"),
            "premium_index_close": [0.0001] * 120,
        }
    )
    premium.to_parquet(futures / "BTCUSDT_premium_index_1h.parquet", index=False)

    out = add_futures_research_context(_ohlcv(), "BTC", futures_dir=futures)

    assert "premium_z96" in out.columns
    assert "premium_delta4" in out.columns
    assert out["premium_index_close"].notna().all()


def test_add_futures_research_context_never_carries_stale_premium_forward(tmp_path) -> None:
    futures = tmp_path / "futures_context"
    futures.mkdir()
    premium = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=4, freq="h"),
            "premium_index_close": [0.0001] * 4,
        }
    )
    premium.to_parquet(futures / "BTCUSDT_premium_index_1h.parquet", index=False)

    out = add_futures_research_context(_ohlcv(rows=10), "BTC", futures_dir=futures)

    assert out.loc[pd.Timestamp("2026-01-01 05:00"), "premium_index_close"] == 0.0001
    assert pd.isna(out.loc[pd.Timestamp("2026-01-01 06:00"), "premium_index_close"])
    assert bool(out.loc[pd.Timestamp("2026-01-01 06:00"), "futures_context_ready"]) is False


def test_research_context_readiness_reports_missing_and_null_columns() -> None:
    frame = pd.DataFrame({"a": [1.0], "b": [None]})

    status = research_context_readiness(frame, ["a", "b", "c"])

    assert status["ready"] is False
    assert status["missing_columns"] == ["c"]


def test_research_context_readiness_passes_when_latest_values_exist() -> None:
    frame = pd.DataFrame({"a": [1.0], "b": [2.0]})

    status = research_context_readiness(frame, ["a", "b"])

    assert status["ready"] is True


def test_research_context_readiness_blocks_false_readiness_flag() -> None:
    status = research_context_readiness(
        pd.DataFrame({"spot_perp_flow_ready": [False], "value": [1.0]}),
        ["spot_perp_flow_ready", "value"],
    )

    assert status["ready"] is False
    assert status["latest_false_columns"] == ["spot_perp_flow_ready"]


def test_research_context_readiness_does_not_treat_signal_condition_as_readiness() -> None:
    status = research_context_readiness(
        pd.DataFrame({"ema21_reclaim": [False], "value": [1.0]}),
        ["ema21_reclaim", "value"],
    )

    assert status["ready"] is True
