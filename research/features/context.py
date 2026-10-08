"""In-memory OI/funding enrichment. Availability is checked by the raw adapter."""
from __future__ import annotations
import numpy as np
import pandas as pd

def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _join_context_from_tables(
    frame: pd.DataFrame,
    symbol: str,
    *,
    metrics_5m: pd.DataFrame | None = None,
    open_interest_1h: pd.DataFrame | None = None,
    funding: pd.DataFrame | None = None,
    allow_derived_oi: bool = True,
) -> pd.DataFrame:
    """Attach context from already-loaded tables without accessing paths."""

    value = frame.copy()
    # Binance's historical metrics archive is 5-minute data even when the
    # alpha frame is 1h.  Resampling its last observation per hour preserves
    # the causal as-of boundary.  A native 1h series is authoritative where
    # it overlaps the derived history.
    oi_source = "unavailable"
    value.attrs["oi_source"] = oi_source
    oi_series: pd.Series | None = None
    if allow_derived_oi and metrics_5m is not None:
        metrics = metrics_5m.copy()
        timestamp_column = "create_time" if "create_time" in metrics.columns else "timestamp"
        metrics[timestamp_column] = pd.to_datetime(metrics[timestamp_column], utc=True)
        metrics = metrics.set_index(timestamp_column).sort_index()
        oi_column = "sum_open_interest" if "sum_open_interest" in metrics.columns else "open_interest"
        if oi_column in metrics.columns:
            oi_series = pd.to_numeric(metrics[oi_column], errors="coerce").resample("1h").last()
            oi_source = "historical_metrics_5m_resampled"
    if open_interest_1h is not None:
        direct = open_interest_1h.copy()
        timestamp_column = "timestamp" if "timestamp" in direct.columns else "create_time"
        direct[timestamp_column] = pd.to_datetime(direct[timestamp_column], utc=True)
        direct = direct.set_index(timestamp_column).sort_index()
        oi_column = "sum_open_interest" if "sum_open_interest" in direct.columns else "open_interest"
        if oi_column in direct.columns:
            direct_series = pd.to_numeric(direct[oi_column], errors="coerce")
            oi_series = direct_series if oi_series is None else direct_series.combine_first(oi_series)
            oi_source = (
                "historical_metrics_5m_resampled+direct_1h"
                if metrics_5m is not None and allow_derived_oi
                else "direct_1h"
            )
    if oi_series is not None:
        value = value.join(oi_series.rename("open_interest"), how="left")
    # DataFrame.join can drop attrs; restore lineage after all joins.
    value.attrs["oi_source"] = oi_source
    if "open_interest" not in value.columns:
        value["open_interest"] = np.nan

    if funding is not None:
        funding_table = funding.copy()
        funding_table["timestamp"] = pd.to_datetime(funding_table["timestamp"], utc=True)
        funding_series = funding_table.set_index("timestamp").sort_index()["funding_rate"]
        value["funding_rate"] = funding_series.reindex(value.index, method="ffill")
    else:
        value["funding_rate"] = np.nan

    # Missing source rows remain missing. The default pct_change fill would
    # forward-fill an OI outage and make the resulting features look observed.
    value["oi_pct_6"] = value["open_interest"].pct_change(6, fill_method=None)
    value["oi_pct_24"] = value["open_interest"].pct_change(24, fill_method=None)
    value["funding_mean_48"] = value["funding_rate"].rolling(48, min_periods=12).mean()
    value["funding_std_48"] = value["funding_rate"].rolling(48, min_periods=12).std()
    value["funding_z_48"] = _safe_div(value["funding_rate"] - value["funding_mean_48"], value["funding_std_48"])
    value["ema24"] = value["close"].ewm(span=24, adjust=False, min_periods=24).mean()
    value["ema96"] = value["close"].ewm(span=96, adjust=False, min_periods=96).mean()
    mean48 = value["close"].rolling(48, min_periods=48).mean()
    std48 = value["close"].rolling(48, min_periods=48).std()
    value["z48"] = _safe_div(value["close"] - mean48, std48)
    value["low48_prev"] = value["low"].rolling(48, min_periods=48).min().shift(1)
    value["high48_prev"] = value["high"].rolling(48, min_periods=48).max().shift(1)
    value["low96_prev"] = value["low"].rolling(96, min_periods=96).min().shift(1)
    value["high96_prev"] = value["high"].rolling(96, min_periods=96).max().shift(1)
    value["range20_mean"] = value["range"].rolling(20, min_periods=5).mean()
    value["shock_ratio"] = _safe_div(value["range"], value["atr14"].shift(1))
    value["delta_ratio_1h"] = value["delta_ratio"].astype(float)
    # _fast_asset_frame intentionally joins only the large-flow columns.  Use
    # their quote-volume ratio as the microstructure flow feature and fall back
    # to the canonical OHLCV taker delta when the aggregate feed is sparse.
    value["agg_delta_ratio_1h"] = _safe_div(value["agg_large_delta_quote_10k"], value["agg_trade_quote_volume"])
    value["flow_delta"] = value["agg_delta_ratio_1h"].fillna(value["delta_ratio_1h"])
    # Additional causal context for the first canonical regime research pass.
    # These are measured on the closed signal candle and never use a future
    # candle to define the setup.
    value["mid48_prev"] = (value["high48_prev"] + value["low48_prev"]) / 2.0
    value["mid24_prev"] = (
        value["high"].shift(1).rolling(24, min_periods=24).max()
        + value["low"].shift(1).rolling(24, min_periods=24).min()
    ) / 2.0
    value["atr_pct"] = _safe_div(value["atr14"], value["close"])
    atr_pct_prior = value["atr_pct"].shift(1)
    value["atr_pct_median96_prev"] = atr_pct_prior.rolling(96, min_periods=48).median()
    value["compression_ratio96"] = _safe_div(value["atr_pct"], value["atr_pct_median96_prev"])
    flow_mean48 = value["flow_delta"].rolling(48, min_periods=24).mean()
    flow_std48 = value["flow_delta"].rolling(48, min_periods=24).std().replace(0.0, np.nan)
    value["flow_z48"] = _safe_div(value["flow_delta"] - flow_mean48, flow_std48)
    value["return24"] = value["close"].pct_change(24)
    value["ema12"] = value["close"].ewm(span=12, adjust=False, min_periods=12).mean()
    value["range_position48"] = _safe_div(
        value["close"] - value["low48_prev"],
        value["high48_prev"] - value["low48_prev"],
    ).clip(0.0, 1.0)
    return value
