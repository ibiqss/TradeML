# -*- coding: utf-8 -*-
"""Long-only high-volatility flush research with causal microstructure triggers.

Hypotheses are the four proposed state transitions: OI capitulation, futures
vs spot CVD divergence, a delayed 2--4 hour reclaim, and a negative funding
spike.  The event loop never reads a bar after the trigger timestamp.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.high_vol_state_transition_lab import BASE_COST_BPS, SYMBOLS, stats  # noqa: E402


def _index(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    out = frame.copy()
    out[col] = pd.to_datetime(out[col], errors="coerce")
    out = out.dropna(subset=[col]).set_index(col).sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def build(symbol: str) -> pd.DataFrame:
    root = Path("data")
    f = _index(pd.read_parquet(root / "historical" / f"{symbol}USDT_1h.parquet"), "timestamp")
    prev = f.close.shift(1)
    tr = pd.concat([f.high - f.low, (f.high - prev).abs(), (f.low - prev).abs()], axis=1).max(axis=1)
    f["atr6"] = tr.rolling(6, min_periods=6).mean()
    f["atr_rel72"] = f.atr6 / f.atr6.rolling(72, min_periods=36).median()
    for n in (4, 6, 12, 24, 48):
        f[f"ret{n}"] = f.close.pct_change(n)
        f[f"high{n}_prev"] = f.high.rolling(n, min_periods=n).max().shift(1)
        f[f"low{n}_prev"] = f.low.rolling(n, min_periods=n).min().shift(1)
    f["range"] = (f.high - f.low).replace(0.0, np.nan)
    f["close_location"] = ((f.close - f.low) / f.range).clip(0.0, 1.0).fillna(0.5)
    f["flow"] = pd.to_numeric(f.delta_ratio, errors="coerce")
    f["flow4"] = f.flow.rolling(4, min_periods=4).mean()
    f["flow6"] = f.flow.rolling(6, min_periods=6).mean()
    f["flow_flip_up"] = (f.flow4 > f.flow4.shift(4)) & (f.flow4 >= 0.02)

    metrics = _index(pd.read_parquet(root / "futures_context" / f"{symbol}USDT_metrics_5m.parquet"), "create_time")
    oi_col = "sum_open_interest_value" if "sum_open_interest_value" in metrics.columns else "sum_open_interest"
    oi_1h = pd.to_numeric(metrics[oi_col], errors="coerce").resample("1h").last()
    f["oi_level"] = oi_1h.reindex(f.index, method="ffill", tolerance=pd.Timedelta(hours=1))
    for n in (4, 6, 12, 24, 48):
        f[f"oi{n}"] = f.oi_level.pct_change(n)
    f["oi_stable4"] = f.oi4 >= -0.002

    # Futures CVD uses taker delta from the futures kline schema.  Spot CVD
    # uses taker-buy minus taker-sell volume from the audited spot klines.
    spot = _index(pd.read_parquet(root / "spot_historical" / f"{symbol}USDT_1h.parquet"), "timestamp")
    spot["spot_delta"] = 2.0 * pd.to_numeric(spot.taker_buy_volume, errors="coerce") - pd.to_numeric(spot.volume, errors="coerce")
    spot["spot_flow"] = spot.spot_delta / pd.to_numeric(spot.volume, errors="coerce").replace(0.0, np.nan)
    f["spot_flow4"] = spot.spot_flow.reindex(f.index)
    f["spot_delta4"] = spot.spot_delta.reindex(f.index).rolling(4, min_periods=4).sum()
    f["spot_delta12"] = spot.spot_delta.reindex(f.index).rolling(12, min_periods=12).sum()
    spot_volume = pd.to_numeric(spot.volume, errors="coerce")
    f["spot_flow12"] = (spot.spot_delta.reindex(f.index).rolling(12, min_periods=12).sum() / spot_volume.reindex(f.index).rolling(12, min_periods=12).sum())
    f["fut_cvd12"] = pd.to_numeric(f.delta_volume, errors="coerce").rolling(12, min_periods=12).sum()
    fut_volume = pd.to_numeric(f.volume, errors="coerce")
    f["fut_flow12"] = f.fut_cvd12 / fut_volume.rolling(12, min_periods=12).sum()
    f["spot_cvd12"] = spot.spot_delta.reindex(f.index).rolling(12, min_periods=12).sum()
    f["fut_cvd_new_low"] = f.fut_cvd12 <= f.fut_cvd12.rolling(48, min_periods=24).min().shift(1)
    f["spot_cvd_not_low"] = f.spot_cvd12 > f.spot_cvd12.rolling(48, min_periods=24).min().shift(1)
    f["cvd_divergence"] = f.fut_cvd_new_low & f.spot_cvd_not_low & (f.spot_flow12 >= 0)
    f["cvd_div_soft"] = (f.fut_flow12 <= -0.02) & (f.spot_flow12 >= 0)
    f["cvd_div_mid"] = (f.fut_flow12 <= -0.01) & (f.spot_flow12 >= 0)
    f["cvd_div_sign"] = (f.fut_flow12 < 0) & (f.spot_flow12 >= 0)

    funding = _index(pd.read_parquet(root / "futures_context" / f"{symbol}USDT_funding.parquet"), "timestamp")
    funding_rate = pd.to_numeric(funding.funding_rate, errors="coerce").reindex(f.index, method="ffill", tolerance=pd.Timedelta(hours=8))
    f["funding_rate"] = funding_rate
    fund_q10 = funding_rate.rolling(270, min_periods=60).quantile(0.10).shift(1)
    f["funding_negative_spike"] = (funding_rate < 0) & (funding_rate <= fund_q10)
    f["high_vol"] = (f.atr_rel72 >= 1.20) & (f.ret6.abs() >= 0.010)
    return f.replace([np.inf, -np.inf], np.nan)


def delayed_events(frame: pd.DataFrame, name: str) -> pd.Index:
    """Find the first valid reclaim 2--4 bars after a flush shock."""
    if name.startswith("shock12"):
        shock_n, oi_n, level_n = 12, 12, 24
    elif name.startswith("shock6_level48"):
        shock_n, oi_n, level_n = 6, 6, 48
    else:
        shock_n, oi_n, level_n = 6, 6, 24
    ret_threshold = -0.010 if "soft" in name else -0.015
    oi_threshold = -0.002 if "soft" in name else -0.005
    shock = (
        (frame.atr_rel72 >= 1.20)
        & (frame[f"ret{shock_n}"] <= ret_threshold)
        & (frame[f"oi{oi_n}"] <= oi_threshold)
        & (frame.low <= frame[f"low{level_n}_prev"] * 0.999)
        & (frame.close < frame[f"low{level_n}_prev"])
    )
    out: list[pd.Timestamp] = []
    idx = frame.index
    for i in np.flatnonzero(shock.fillna(False).to_numpy()):
        if i + 1 >= len(frame):
            continue
        level = frame[f"low{level_n}_prev"].iloc[i]
        if not np.isfinite(level):
            continue
        for j in range(i + 2, min(i + 5, len(frame))):
            reclaim = (frame.close.iloc[j] > level) and (frame.close_location.iloc[j] >= 0.55)
            if not reclaim:
                continue
            # All confirmation features are evaluated at the actual trigger
            # bar, not at the future exit.
            ok = frame.flow4.iloc[j] >= 0 and frame.oi_stable4.iloc[j]
            if "cvdstrict" in name:
                ok = ok and bool(frame.cvd_divergence.iloc[i] or frame.cvd_divergence.iloc[j])
            elif "cvdsoft" in name:
                ok = ok and bool(frame.cvd_div_soft.iloc[i] or frame.cvd_div_soft.iloc[j])
            elif "cvdmid" in name:
                ok = ok and bool(frame.cvd_div_mid.iloc[i] or frame.cvd_div_mid.iloc[j])
            elif "cvdsign" in name:
                ok = ok and bool(frame.cvd_div_sign.iloc[i] or frame.cvd_div_sign.iloc[j])
            if "funding" in name:
                ok = ok and bool(frame.funding_negative_spike.iloc[i] or frame.funding_negative_spike.iloc[j])
            if "flowflip" in name:
                ok = ok and bool(frame.flow_flip_up.iloc[j])
            if ok:
                out.append(idx[j])
                break
    return pd.Index(sorted(set(out)))


def non_overlap(events: pd.Index, horizon: int) -> pd.Index:
    out: list[pd.Timestamp] = []
    last = None
    for ts in events:
        if last is None or ts - last >= pd.Timedelta(hours=horizon):
            out.append(ts)
            last = ts
    return pd.Index(out)


def values_at(frame: pd.DataFrame, events: pd.Index, horizon: int) -> pd.Series:
    events = non_overlap(events, horizon)
    entry = frame.open.shift(-1)
    gross = ((frame.close.shift(-horizon) - entry) / entry) * 10000.0
    return gross.reindex(events).dropna()


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    end = max(f.index.max() for f in frames.values())
    names = (
        "shock6_oi_cap_reclaim",
        "shock6_oi_cap_reclaim_funding",
        "shock6_oi_cap_reclaim_flowflip_funding",
        "shock6_oi_cap_reclaim_flowflip",
        "shock6_oi_cap_reclaim_cvdstrict",
        "shock6_oi_cap_reclaim_cvdsoft",
        "shock6_oi_cap_reclaim_cvdmid",
        "shock6_oi_cap_reclaim_cvdsign",
        "shock6_oi_cap_reclaim_cvdsoft_funding",
        "shock6_oi_cap_reclaim_cvdsign_funding",
        "shock6_oi_cap_reclaim_flowflip_cvdsoft",
        "shock6_level48_oi_cap_reclaim_cvdsoft",
        "shock12_soft_oi_cap_reclaim_cvdsoft",
        "shock12_soft_oi_cap_reclaim_cvdsoft_funding",
    )
    rows = []
    for name in names:
        for horizon in (4, 8, 12, 24):
            parts = []
            counts = {}
            for symbol, frame in frames.items():
                ev = delayed_events(frame, name)
                vals = values_at(frame, ev, horizon)
                parts.append(vals)
                counts[symbol] = len(vals)
            pooled = pd.concat(parts).sort_index() if parts else pd.Series(dtype=float)
            last270 = pooled[pooled.index >= end - pd.Timedelta(days=270)]
            row = {
                "mechanism": name,
                "side": "LONG",
                "horizon_hours": horizon,
                "full_since_spot": stats(pooled),
                "last270d": stats(last270),
                "last120d": stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]),
                "holdout81d": stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]),
                "extra_cost_20bps": stats(pooled, extra_cost=20),
                "counts": counts,
            }
            rows.append(row)
            if (row["last270d"]["net_bps"] or -1e12) > 0 or (row["full_since_spot"]["net_bps"] or -1e12) > 0:
                print(name, "H" + str(horizon), "full", row["full_since_spot"], "R270", row["last270d"], "R120", row["last120d"], "hold", row["holdout81d"], counts)
    rows.sort(key=lambda x: ((x["last270d"]["net_bps"] or -1e12), (x["full_since_spot"]["net_bps"] or -1e12)), reverse=True)
    path = Path("analysis/reports/high_vol_long_microstructure_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("TOP")
    for row in rows[:30]:
        print(row["mechanism"], "H" + str(row["horizon_hours"]), row["full_since_spot"]["trades"], round(row["full_since_spot"]["net_bps"] or 0, 1), round(row["last270d"]["net_bps"] or 0, 1), round(row["last120d"]["net_bps"] or 0, 1), round(row["holdout81d"]["net_bps"] or 0, 1), row["counts"])
    print(f"saved {path}")


if __name__ == "__main__":
    main()
