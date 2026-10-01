# -*- coding: utf-8 -*-

from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

from analysis.spot_perp_flow_features import add_spot_perp_flow_context


def _flow_rows(timestamps: list[pd.Timestamp], deltas: list[float]) -> pd.DataFrame:
    rows = []
    for ts, delta in zip(timestamps, deltas):
        quote = 100_000.0
        buy = quote * (1.0 + delta) / 2.0
        sell = quote - buy
        rows.append(
            {
                "timestamp": ts,
                "agg_trade_quote_volume": quote,
                "agg_delta_ratio": delta,
                "agg_large_buy_quote_10k": buy * 0.50,
                "agg_large_sell_quote_10k": sell * 0.50,
                "agg_large_buy_quote_50k": buy * 0.25,
                "agg_large_sell_quote_50k": sell * 0.25,
            }
        )
    return pd.DataFrame(rows)


def test_spot_perp_context_uses_exact_bar_and_does_not_forward_fill(tmp_path: Path):
    index = pd.date_range("2026-01-01", periods=3, freq="1h")
    frame = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=index)
    perp_dir = tmp_path / "perp"
    spot_dir = tmp_path / "spot"
    perp_dir.mkdir()
    spot_dir.mkdir()
    _flow_rows(list(index), [-0.20, -0.10, 0.00]).to_parquet(perp_dir / "SOLUSDT_aggtrades_1h.parquet", index=False)
    _flow_rows([index[0], index[2]], [0.10, 0.20]).to_parquet(spot_dir / "SOLUSDT_aggtrades_1h.parquet", index=False)

    out = add_spot_perp_flow_context(frame, "SOL", perp_dir=perp_dir, spot_dir=spot_dir)

    assert out.loc[index[0], "spot_perp_delta_spread"] == pytest.approx(0.30)
    assert bool(out.loc[index[0], "spot_perp_flow_ready"])
    assert pd.isna(out.loc[index[1], "spot_agg_delta_ratio"])
    assert not bool(out.loc[index[1], "spot_perp_flow_ready"])
    assert out.loc[index[2], "spot_perp_delta_spread"] == pytest.approx(0.20)


def test_timestamp_column_and_index_inputs_match(tmp_path: Path):
    index = pd.date_range("2026-01-01", periods=2, freq="1h")
    indexed = pd.DataFrame({"close": [100.0, 101.0]}, index=index)
    columned = indexed.reset_index(names="timestamp")
    perp_dir = tmp_path / "perp"
    spot_dir = tmp_path / "spot"
    perp_dir.mkdir()
    spot_dir.mkdir()
    _flow_rows(list(index), [-0.10, -0.20]).to_parquet(perp_dir / "SOLUSDT_aggtrades_1h.parquet", index=False)
    _flow_rows(list(index), [0.20, 0.10]).to_parquet(spot_dir / "SOLUSDT_aggtrades_1h.parquet", index=False)

    left = add_spot_perp_flow_context(indexed, "SOL", perp_dir=perp_dir, spot_dir=spot_dir)
    right = add_spot_perp_flow_context(columned, "SOL", perp_dir=perp_dir, spot_dir=spot_dir)

    pd.testing.assert_series_equal(left["spot_perp_delta_spread"], right["spot_perp_delta_spread"])


def test_completed_runtime_flow_overlays_only_its_exact_timestamp(tmp_path: Path):
    index = pd.date_range("2026-01-01", periods=3, freq="1h")
    frame = pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=index)
    perp_dir = tmp_path / "perp"
    spot_dir = tmp_path / "spot"
    perp_dir.mkdir()
    spot_dir.mkdir()
    _flow_rows(list(index), [-0.10, -0.10, -0.10]).to_parquet(
        perp_dir / "SOLUSDT_aggtrades_1h.parquet", index=False
    )
    _flow_rows(list(index), [0.10, 0.10, 0.10]).to_parquet(
        spot_dir / "SOLUSDT_aggtrades_1h.parquet", index=False
    )
    runtime_perp = _flow_rows([index[2]], [-0.40]).set_index("timestamp")
    runtime_spot = _flow_rows([index[2]], [0.30]).set_index("timestamp")

    out = add_spot_perp_flow_context(
        frame,
        "SOL",
        perp_dir=perp_dir,
        spot_dir=spot_dir,
        perp_runtime_completed=runtime_perp,
        spot_runtime_completed=runtime_spot,
    )

    assert out.loc[index[1], "spot_perp_delta_spread"] == pytest.approx(0.20)
    assert out.loc[index[2], "spot_perp_delta_spread"] == pytest.approx(0.70)
    assert bool(out.loc[index[2], "spot_perp_flow_ready"])
