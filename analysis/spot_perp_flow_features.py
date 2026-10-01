# -*- coding: utf-8 -*-
"""Runtime-only spot/perp aggTrade divergence features for closed-bar research."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _ensure_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        out = out.dropna(subset=["timestamp"]).set_index("timestamp")
    out.index = pd.to_datetime(out.index)
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out.index = pd.DatetimeIndex(out.index.to_numpy(), name="timestamp")
    return out.sort_index()


def _symbol_key(symbol: str) -> str:
    raw = str(symbol).upper().replace("/", "").replace("-", "")
    return raw if raw.endswith("USDT") else f"{raw}USDT"


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return _ensure_index(pd.read_parquet(path))


def _overlay_completed_runtime(
    historical: pd.DataFrame,
    runtime: pd.DataFrame | None,
) -> pd.DataFrame:
    """Overlay causal runtime bars without mutating the historical source.

    Binance Vision files are intentionally retained as historical warmup. The
    live runtime feed wins only on exact matching *completed* timestamps; it
    never forward-fills across a missing hour.
    """
    if runtime is None or runtime.empty:
        return historical
    current = _ensure_index(runtime)
    if historical.empty:
        return current
    combined = pd.concat([historical, current], axis=0, sort=False)
    return combined[~combined.index.duplicated(keep="last")].sort_index()


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (pd.to_numeric(num, errors="coerce") / pd.to_numeric(den, errors="coerce").replace(0.0, np.nan)).replace(
        [np.inf, -np.inf], np.nan
    )


def _rolling_z(series: pd.Series, window: int = 96) -> pd.Series:
    mean = series.rolling(window, min_periods=max(20, window // 2)).mean().shift(1)
    std = series.rolling(window, min_periods=max(20, window // 2)).std().shift(1)
    return (series - mean) / std.replace(0.0, np.nan)


def add_spot_perp_flow_context(
    frame: pd.DataFrame,
    symbol: str,
    *,
    timeframe: str = "1h",
    perp_dir: str | Path = "data/microstructure",
    spot_dir: str | Path = "data/microstructure_spot",
    perp_runtime_completed: pd.DataFrame | None = None,
    spot_runtime_completed: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Join exact closed-bar spot/perp flow context without forward filling.

    ``timeframe`` selects the matching archive (for example ``1h`` or ``5m``)
    while runtime aggregators provide the latest completed bars.
    """

    out = _ensure_index(frame)
    key = _symbol_key(symbol)
    tf = str(timeframe).lower().strip()
    perp = _overlay_completed_runtime(
        _load(Path(perp_dir) / f"{key}_aggtrades_{tf}.parquet"),
        perp_runtime_completed,
    )
    spot = _overlay_completed_runtime(
        _load(Path(spot_dir) / f"{key}_aggtrades_{tf}.parquet"),
        spot_runtime_completed,
    )
    required = (
        "agg_trade_quote_volume",
        "agg_delta_quote_volume",
        "agg_delta_ratio",
        "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k",
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
    )
    for name, source in (("perp", perp), ("spot", spot)):
        for col in required:
            if not source.empty and col in source.columns:
                values = pd.to_numeric(source[col], errors="coerce").reindex(out.index)
            elif (
                col == "agg_delta_quote_volume"
                and not source.empty
                and {"agg_delta_ratio", "agg_trade_quote_volume"}.issubset(source.columns)
            ):
                values = (
                    pd.to_numeric(source["agg_delta_ratio"], errors="coerce")
                    * pd.to_numeric(source["agg_trade_quote_volume"], errors="coerce")
                ).reindex(out.index)
            else:
                values = np.nan
            out[f"{name}_{col}"] = values

    out["perp_large_delta_ratio_10k"] = _safe_div(
        out["perp_agg_large_buy_quote_10k"] - out["perp_agg_large_sell_quote_10k"],
        out["perp_agg_trade_quote_volume"],
    )
    out["spot_large_delta_ratio_10k"] = _safe_div(
        out["spot_agg_large_buy_quote_10k"] - out["spot_agg_large_sell_quote_10k"],
        out["spot_agg_trade_quote_volume"],
    )
    out["perp_large_delta_ratio_50k"] = _safe_div(
        out["perp_agg_large_buy_quote_50k"] - out["perp_agg_large_sell_quote_50k"],
        out["perp_agg_trade_quote_volume"],
    )
    out["spot_large_delta_ratio_50k"] = _safe_div(
        out["spot_agg_large_buy_quote_50k"] - out["spot_agg_large_sell_quote_50k"],
        out["spot_agg_trade_quote_volume"],
    )
    out["spot_perp_delta_spread"] = out["spot_agg_delta_ratio"] - out["perp_agg_delta_ratio"]
    out["spot_perp_large_delta_spread_10k"] = out["spot_large_delta_ratio_10k"] - out["perp_large_delta_ratio_10k"]
    out["spot_perp_large_delta_spread_50k"] = out["spot_large_delta_ratio_50k"] - out["perp_large_delta_ratio_50k"]
    out["spot_perp_quote_volume_ratio"] = _safe_div(
        out["spot_agg_trade_quote_volume"],
        out["perp_agg_trade_quote_volume"],
    )
    out["spot_perp_delta_spread_z96"] = _rolling_z(out["spot_perp_delta_spread"], 96)
    out["spot_perp_large_spread_z96"] = _rolling_z(out["spot_perp_large_delta_spread_10k"], 96)
    out["spot_flow_3"] = out["spot_agg_delta_ratio"].rolling(3, min_periods=3).sum()
    out["perp_flow_3"] = out["perp_agg_delta_ratio"].rolling(3, min_periods=3).sum()
    spot_notional_12 = out["spot_agg_trade_quote_volume"].rolling(12, min_periods=12).sum()
    perp_notional_12 = out["perp_agg_trade_quote_volume"].rolling(12, min_periods=12).sum()
    out["spot_flow_12"] = _safe_div(
        out["spot_agg_delta_quote_volume"].rolling(12, min_periods=12).sum(),
        spot_notional_12,
    )
    out["perp_flow_12"] = _safe_div(
        out["perp_agg_delta_quote_volume"].rolling(12, min_periods=12).sum(),
        perp_notional_12,
    )
    out["spot_perp_flow_spread_12"] = out["spot_flow_12"] - out["perp_flow_12"]
    out["spot_flow_12_z"] = _rolling_z(out["spot_flow_12"], 1440)
    out["perp_flow_12_z"] = _rolling_z(out["perp_flow_12"], 1440)
    out["spot_perp_flow_spread_12_z"] = _rolling_z(
        out["spot_perp_flow_spread_12"],
        1440,
    )
    out["spot_perp_flow_ready"] = out[
        [
            "spot_agg_delta_ratio",
            "perp_agg_delta_ratio",
            "spot_agg_trade_quote_volume",
            "perp_agg_trade_quote_volume",
        ]
    ].notna().all(axis=1)
    return out
