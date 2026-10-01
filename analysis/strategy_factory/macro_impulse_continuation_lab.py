# -*- coding: utf-8 -*-
"""Discovery study for the missing macro impulse/continuation sleeve.

This is a research-only event study.  It deliberately does not optimize a
parameter grid or write a shadow/live configuration.  The study looks for a
repeatable sequence across BTC, ETH and SOL:

    BTC impulse -> local pullback/reclaim or breakout acceptance

The output keeps the structural (540d), active (180d) and holdout (90d)
windows separate.  OI is read from the canonical full metrics
file plus the separately refreshed recent research input when available.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SYMBOLS = ("BTC", "ETH", "SOL")
BASE_COST_BPS = 20.0
STRESS_COST_BPS = 40.0
HORIZONS = (8, 16, 24, 48)
WINDOWS = {
    # The active research universe is intentionally regime-local.  The raw
    # archive happens to contain older candles, but that does not make a
    # multi-year aggregate an appropriate strategy-selection window.
    "structural_540d": 540,
    "active_180d": 180,
    "holdout_90d": 90,
}


def _as_index(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    out = frame.copy()
    out[column] = pd.to_datetime(out[column], errors="coerce", utc=True)
    out = out.dropna(subset=[column]).set_index(column).sort_index()
    out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def _finite(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _load_metrics(symbol: str, refresh_dir: Path | None) -> pd.DataFrame:
    paths = [ROOT / "data" / "futures_context" / f"{symbol}USDT_metrics_5m.parquet"]
    if refresh_dir is not None:
        paths.append(refresh_dir / f"{symbol}USDT_metrics_5m.parquet")
    chunks: list[pd.DataFrame] = []
    for path in paths:
        if path.exists():
            chunks.append(pd.read_parquet(path))
    if not chunks:
        return pd.DataFrame()
    out = pd.concat(chunks, ignore_index=True)
    out = _as_index(out, "create_time")
    out = out[~out.index.duplicated(keep="last")]
    return out


def build_frame(symbol: str, refresh_dir: Path | None) -> pd.DataFrame:
    price_path = ROOT / "data" / "historical" / f"{symbol}USDT_1h.parquet"
    price = _as_index(pd.read_parquet(price_path), "timestamp")
    numeric = ["open", "high", "low", "close", "volume", "quote_volume", "delta_ratio"]
    for col in numeric:
        if col in price:
            price[col] = _finite(price[col])

    prev_close = price.close.shift(1)
    true_range = pd.concat(
        [price.high - price.low, (price.high - prev_close).abs(), (price.low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    price["atr14"] = true_range.rolling(14, min_periods=14).mean()
    price["atr_rel240"] = price.atr14 / price.atr14.rolling(240, min_periods=120).median()
    price["ret4"] = price.close.pct_change(4)
    price["ret8"] = price.close.pct_change(8)
    price["ret24"] = price.close.pct_change(24)
    price["high20_prev"] = price.high.rolling(20, min_periods=20).max().shift(1)
    price["low20_prev"] = price.low.rolling(20, min_periods=20).min().shift(1)
    price["range"] = (price.high - price.low).replace(0.0, np.nan)
    price["close_location"] = ((price.close - price.low) / price.range).clip(0.0, 1.0)
    price["range_expansion"] = price.range / price.range.rolling(20, min_periods=10).median()
    price["flow4"] = price.delta_ratio.rolling(4, min_periods=4).mean()
    price["volume_ratio"] = price.volume / price.volume.rolling(20, min_periods=10).median()
    price["high_vol"] = (price.atr_rel240 >= 1.20) & (price.ret4.abs() >= 0.010)

    metrics = _load_metrics(symbol, refresh_dir)
    if metrics.empty:
        price["oi_level"] = np.nan
    else:
        oi_col = "sum_open_interest"
        if oi_col not in metrics.columns:
            oi_col = "sum_open_interest_value"
        hourly = metrics[[oi_col]].resample("1h", label="left", closed="left").last()
        hourly = hourly.rename(columns={oi_col: "oi_level"})
        price["oi_level"] = _finite(
            hourly.oi_level.reindex(price.index, method="ffill", tolerance=pd.Timedelta(hours=2))
        )
    price["oi1"] = price.oi_level.pct_change(1)
    price["oi4"] = price.oi_level.pct_change(4)
    price["oi8"] = price.oi_level.pct_change(8)
    price["oi_ready"] = price.oi_level.notna()
    return price.replace([np.inf, -np.inf], np.nan)


def _within_after(source: pd.Series, bars: int) -> pd.Series:
    """True on bars 1..bars after a source event, never on the event bar."""

    return source.astype(bool).shift(1).rolling(bars, min_periods=1).max().fillna(0).astype(bool)


def _event_indices(signal: pd.Series, horizon: int) -> pd.Index:
    idx = signal.index[signal.fillna(False)]
    selected: list[pd.Timestamp] = []
    last: pd.Timestamp | None = None
    for ts in idx:
        if last is None or ts - last >= pd.Timedelta(hours=horizon):
            selected.append(ts)
            last = ts
    return pd.Index(selected)


def _values(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int) -> pd.Series:
    if len(events) == 0:
        return pd.Series(dtype=float)
    entry = frame.open.shift(-1)
    exit_close = frame.close.shift(-horizon)
    direction = 1.0 if side == "LONG" else -1.0
    gross = (exit_close - entry) / entry * 10000.0 * direction
    return gross.reindex(events).dropna()


def _stats(values: pd.Series, cost: float = BASE_COST_BPS) -> dict[str, Any]:
    gross = values.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "gross_bps": None, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - cost
    wins = net[net > 0].sum()
    losses = -net[net < 0].sum()
    curve = net.cumsum()
    return {
        "trades": int(len(net)),
        "gross_bps": float(gross.sum()),
        "net_bps": float(net.sum()),
        "pf": float(wins / losses) if losses > 0 else None,
        "win_rate": float((net > 0).mean()),
        "max_dd_bps": float((curve.cummax() - curve).max()),
    }


def _window_stats(values: pd.Series, end: pd.Timestamp) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, days in WINDOWS.items():
        start = end - pd.Timedelta(days=days)
        sample = values[values.index >= start]
        out[name] = {
            "base": _stats(sample, BASE_COST_BPS),
            "stress": _stats(sample, STRESS_COST_BPS),
        }
    return out


def _walk_forward(values: pd.Series, end: pd.Timestamp, days: int = 1095) -> dict[str, Any]:
    sample = values[values.index >= end - pd.Timedelta(days=days)]
    if sample.empty:
        return {"segments": 0, "positive_segments": 0, "failed_segments": 0}
    edges = pd.date_range(end=end, start=end - pd.Timedelta(days=days), periods=7)
    segment_rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        part = sample[(sample.index >= left) & (sample.index < right)]
        stat = _stats(part)
        segment_rows.append(stat)
    positive = sum((row["trades"] >= 2 and (row["net_bps"] or -1e12) > 0) for row in segment_rows)
    return {"segments": len(segment_rows), "positive_segments": int(positive), "failed_segments": int(len(segment_rows) - positive), "detail": segment_rows}


def _random_timing(frame: pd.DataFrame, signal: pd.Series, side: str, horizon: int, runs: int = 250) -> dict[str, Any]:
    target = len(_event_indices(signal, horizon))
    if target == 0:
        return {"runs": runs, "p05_net_bps": None, "p50_net_bps": None, "p95_net_bps": None}
    eligible = frame.index[frame.index < frame.index.max() - pd.Timedelta(hours=horizon + 2)]
    if len(eligible) < target:
        return {"runs": runs, "p05_net_bps": None, "p50_net_bps": None, "p95_net_bps": None}
    rng = np.random.default_rng(20260820)
    totals = []
    for _ in range(runs):
        chosen = pd.Index(rng.choice(eligible.to_numpy(), size=target, replace=False)).sort_values()
        totals.append(float(_stats(_values(frame, chosen, side, horizon))["net_bps"] or 0.0))
    arr = np.asarray(totals)
    return {"runs": runs, "p05_net_bps": float(np.quantile(arr, 0.05)), "p50_net_bps": float(np.quantile(arr, 0.50)), "p95_net_bps": float(np.quantile(arr, 0.95))}


def _make_candidates(frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    btc = frames["BTC"]
    # Discovery deliberately keeps a mid-close impulse class.  A violent
    # breakout can close around the middle of its candle after a liquidation
    # wick; requiring a 0.60 close location would erase exactly that event.
    # The eventual runtime bundle must choose strict vs mid-close using
    # out-of-sample evidence, not this discovery definition alone.
    btc_up = (
        btc.high_vol & (btc.ret4 >= 0.015) & (btc.close > btc.high20_prev)
        & (btc.close_location >= 0.50) & btc.oi_ready
    )
    btc_down = (
        btc.high_vol & (btc.ret4 <= -0.015) & (btc.close < btc.low20_prev)
        & (btc.close_location <= 0.50) & btc.oi_ready
    )
    btc_up_cover = btc_up & (btc.oi4 <= -0.005)
    btc_up_build = btc_up & (btc.oi4 >= 0.005)
    btc_down_cover = btc_down & (btc.oi4 <= -0.005)
    btc_down_build = btc_down & (btc.oi4 >= 0.005)
    candidates: list[dict[str, Any]] = []

    for local in ("ETH", "SOL"):
        f = frames[local]
        up_after = _within_after(btc_up, 12).reindex(f.index, method="ffill").fillna(False)
        down_after = _within_after(btc_down, 12).reindex(f.index, method="ffill").fillna(False)
        cover_after = _within_after(btc_up_cover, 12).reindex(f.index, method="ffill").fillna(False)
        build_after = _within_after(btc_up_build, 12).reindex(f.index, method="ffill").fillna(False)
        down_cover_after = _within_after(btc_down_cover, 12).reindex(f.index, method="ffill").fillna(False)
        down_build_after = _within_after(btc_down_build, 12).reindex(f.index, method="ffill").fillna(False)
        local_breakout = (f.close > f.high20_prev) & (f.close_location >= 0.55) & (f.flow4 >= 0)
        local_reclaim = (
            (f.low <= f.high20_prev) & (f.close >= f.high20_prev * 0.998)
            & (f.close_location >= 0.55) & (f.flow4 >= 0)
        )
        local_failed = (
            (f.high > f.high20_prev) & (f.close < f.high20_prev)
            & (f.close_location <= 0.40) & (f.flow4 <= 0)
        )
        local_down_break = (f.close < f.low20_prev) & (f.close_location <= 0.45) & (f.flow4 <= 0)
        local_down_reclaim = (
            (f.low < f.low20_prev) & (f.close > f.low20_prev * 0.998)
            & (f.close_location >= 0.55) & (f.flow4 >= 0)
        )
        specs = [
            ("btc_lead_catchup_pullback_reclaim_cover", "LONG", cover_after & local_reclaim),
            ("btc_lead_catchup_pullback_reclaim_build", "LONG", build_after & local_reclaim & (f.oi4 >= 0.0)),
            ("btc_lead_catchup_breakout_acceptance", "LONG", up_after & local_breakout),
            ("btc_lead_catchup_failed_auction", "SHORT", up_after & local_failed),
            ("btc_breakdown_local_continuation", "SHORT", down_build_after & local_down_break),
            ("btc_breakdown_local_reclaim_long", "LONG", down_cover_after & local_down_reclaim),
        ]
        for name, side, signal in specs:
            candidates.append({"candidate": name, "symbol": local, "side": side, "signal": signal})

    # BTC self-continuation is kept separate because the leader should not be
    # used as its own confirmation for ETH/SOL.
    self_reclaim = (
        _within_after(btc_up, 12) & (btc.low <= btc.high20_prev)
        & (btc.close >= btc.high20_prev * 0.998) & (btc.close_location >= 0.55) & (btc.flow4 >= 0)
    )
    self_failure = (
        _within_after(btc_up, 12) & (btc.high > btc.high20_prev)
        & (btc.close < btc.high20_prev) & (btc.close_location <= 0.40) & (btc.flow4 <= 0)
    )
    candidates.extend([
        {"candidate": "btc_impulse_pullback_reclaim", "symbol": "BTC", "side": "LONG", "signal": self_reclaim},
        {"candidate": "btc_impulse_failed_auction", "symbol": "BTC", "side": "SHORT", "signal": self_failure},
    ])
    return candidates


def run(refresh_dir: Path | None, output_path: Path) -> dict[str, Any]:
    frames = {symbol: build_frame(symbol, refresh_dir) for symbol in SYMBOLS}
    end = max(frame.index.max() for frame in frames.values())
    candidates = _make_candidates(frames)
    rows: list[dict[str, Any]] = []
    for item in candidates:
        frame = frames[item["symbol"]]
        signal = item["signal"].reindex(frame.index).fillna(False)
        for horizon in HORIZONS:
            events = _event_indices(signal, horizon)
            values = _values(frame, events, item["side"], horizon)
            shifts: dict[str, dict[str, Any]] = {}
            for shift in (-4, -1, 0, 1, 4):
                shifted = events + pd.to_timedelta(shift, unit="h")
                shifts[str(shift)] = _stats(_values(frame, shifted, item["side"], horizon))
            rows.append({
                "candidate": item["candidate"],
                "symbol": item["symbol"],
                "side": item["side"],
                "horizon_hours": horizon,
                "event_count": int(len(events)),
                "windows": _window_stats(values, end),
                "shifted_hours": shifts,
                "random_timing": _random_timing(frame, signal, item["side"], horizon),
                "walk_forward": _walk_forward(values, end),
                "context_start": frame.oi_level.dropna().index.min().isoformat() if frame.oi_level.notna().any() else None,
                "context_end": frame.oi_level.dropna().index.max().isoformat() if frame.oi_level.notna().any() else None,
            })
    rows.sort(key=lambda row: (
        row["windows"]["active_180d"]["base"]["net_bps"] or -1e12,
        row["windows"]["structural_540d"]["base"]["net_bps"] or -1e12,
    ), reverse=True)
    output = {
        "schema_version": "macro_impulse_continuation_lab_v1",
        "symbols": list(SYMBOLS),
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "base_cost_bps": BASE_COST_BPS,
        "stress_cost_bps": STRESS_COST_BPS,
        "windows_days": WINDOWS,
        "notes": [
            "Discovery only; no shadow/live configuration is written.",
            "Research selection is regime-local: 540d context, 180d active validation and 90d holdout. Older candles remain archival context only.",
            "OI uses sum_open_interest quantity when available to avoid price-denominator contamination.",
            "Impulse discovery uses a mid-close threshold of 0.50; strict close-location variants remain a separate validation decision.",
            "A positive result is not a validation pass; independent event count and holdout are required.",
        ],
        "results": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-dir", default="data/futures_context/research_metrics_refresh_20260820")
    parser.add_argument("--save", default="analysis/reports/macro_impulse_continuation_scan_20260820.json")
    args = parser.parse_args()
    output = run(Path(args.refresh_dir), Path(args.save))
    print("loaded and saved", args.save, "rows", len(output["results"]))
    for row in output["results"][:20]:
        active = row["windows"]["active_180d"]["base"]
        discovery = row["windows"]["structural_540d"]["base"]
        hold = row["windows"]["holdout_90d"]["base"]
        stress = row["windows"]["active_180d"]["stress"]
        print(
            row["candidate"], row["symbol"], "H" + str(row["horizon_hours"]),
            "events", row["event_count"],
            "540d", round(discovery["net_bps"] or 0, 1),
            "180d", round(active["net_bps"] or 0, 1),
            "hold90", round(hold["net_bps"] or 0, 1),
            "stress180", round(stress["net_bps"] or 0, 1),
            "WFfail", row["walk_forward"]["failed_segments"],
        )


if __name__ == "__main__":
    main()
