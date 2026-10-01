# -*- coding: utf-8 -*-
"""5M OI execution lab for the three primary coins.

The historical Binance metrics archive contains 5M OI observations from
2021-12 onward.  The lab is still research-only, but its scope is configurable
so a 730-day SHORT study can be compared with the 1H evidence without silently
falling back to the recent 270-day tail.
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


SYMBOLS = ("SOL", "BTC", "ETH")
HORIZON = 288  # 24 hours on 5M bars
BASE_COST_BPS = 20.0
SCOPE_DAYS = 730
SHIFTS = (-96, -48, -24, -12, 12, 24, 48, 96)


def _index(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    out = frame.copy()
    out[col] = pd.to_datetime(out[col], errors="coerce")
    out = out.dropna(subset=[col]).set_index(col).sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def _efficiency(close: pd.Series, window: int) -> pd.Series:
    path = close.diff().abs().rolling(window, min_periods=window).sum()
    return (close.diff(window).abs() / path.replace(0.0, np.nan)).clip(0.0, 1.0)


def build(symbol: str) -> pd.DataFrame:
    root = Path("data")
    f = _index(pd.read_parquet(root / "historical" / f"{symbol}USDT_5m.parquet"), "timestamp")
    prev = f.close.shift(1)
    tr = pd.concat([f.high - f.low, (f.high - prev).abs(), (f.low - prev).abs()], axis=1).max(axis=1)
    f["atr48"] = tr.rolling(48, min_periods=48).mean()
    f["atr_rel288"] = f.atr48 / f.atr48.rolling(288, min_periods=144).median()
    f["ret12"] = f.close.pct_change(12)
    f["ret48"] = f.close.pct_change(48)
    f["ret96"] = f.close.pct_change(96)
    f["range"] = (f.high - f.low).replace(0.0, np.nan)
    f["close_location"] = ((f.close - f.low) / f.range).clip(0.0, 1.0).fillna(0.5)
    f["range_expansion"] = f.range / f.range.rolling(48, min_periods=24).median()
    f["high96_prev"] = f.high.rolling(96, min_periods=96).max().shift(1)
    f["low96_prev"] = f.low.rolling(96, min_periods=96).min().shift(1)
    f["position240"] = ((f.close - f.low96_prev) / (f.high96_prev - f.low96_prev)).clip(0.0, 1.0)
    f["efficiency288"] = _efficiency(f.close, 288)
    f["flow"] = pd.to_numeric(f.delta_ratio, errors="coerce")
    f["flow12"] = f.flow.rolling(12, min_periods=12).mean()
    f["flow48"] = f.flow.rolling(48, min_periods=48).mean()

    metrics = _index(pd.read_parquet(root / "futures_context" / f"{symbol}USDT_metrics_5m.parquet"), "create_time")
    oi_col = "sum_open_interest_value" if "sum_open_interest_value" in metrics.columns else "sum_open_interest"
    f["oi_level"] = pd.to_numeric(metrics[oi_col].reindex(f.index), errors="coerce")
    f["oi12"] = f.oi_level.pct_change(12)
    f["oi48"] = f.oi_level.pct_change(48)
    f["oi96"] = f.oi_level.pct_change(96)
    f["oi48_z576"] = (f.oi48 - f.oi48.rolling(576, min_periods=288).mean()) / f.oi48.rolling(576, min_periods=288).std()
    f["high_vol"] = (f.atr_rel288 >= 1.20) & ((f.ret48.abs() >= 0.010) | (f.range_expansion >= 1.30))
    f["sideways"] = (f.efficiency288 <= 0.35) & (f.position240.notna()) & (f.atr_rel288 <= 1.15)
    return f.replace([np.inf, -np.inf], np.nan)


def signal_map(f: pd.DataFrame) -> dict[str, pd.Series]:
    hv = f.high_vol
    down = f.ret48 <= -0.010
    up = f.ret48 >= 0.010
    return {
        "hv_short_oi_buildup": hv & down & (f.oi48 >= 0.005) & (f.flow12 <= -0.02) & (f.close_location <= 0.45),
        "hv_short_breakdown_oi": hv & (f.close < f.low96_prev) & (f.oi48 >= 0.005) & (f.flow12 <= -0.02),
        "hv_short_oi_z_buildup": hv & down & (f.oi48_z576 >= 1.0) & (f.flow12 <= -0.02) & (f.close_location <= 0.45),
        "hv_short_failed_breakout": hv & (f.high > f.high96_prev) & (f.close < f.high96_prev) & (f.oi48 >= 0.005) & (f.flow12 >= 0.02),
        "range_short_upper_oi_buy_trap": f.sideways & (f.position240 >= 0.70) & (f.close_location <= 0.45) & (f.oi48 >= 0.005) & (f.flow12 >= 0.02),
        "range_long_lower_oi_sell_trap": f.sideways & (f.position240 <= 0.30) & (f.close_location >= 0.55) & (f.oi48 >= 0.005) & (f.flow12 <= -0.02),
    }


def selected(frame: pd.DataFrame, signal: pd.Series) -> pd.Index:
    idx = frame.index[signal.fillna(False)]
    chosen: list[pd.Timestamp] = []
    last = None
    for ts in idx:
        if last is None or ts - last >= pd.Timedelta(minutes=5 * HORIZON):
            chosen.append(ts)
            last = ts
    return pd.Index(chosen)


def values_at(frame: pd.DataFrame, events: pd.Index, side: str, shift_bars: int = 0) -> pd.Series:
    if len(events) == 0:
        return pd.Series(dtype=float)
    exec_idx = events + pd.Timedelta(minutes=5 * shift_bars)
    exec_idx = exec_idx.intersection(frame.index)
    entry = frame.open.shift(-1)
    direction = 1.0 if side == "LONG" else -1.0
    gross = ((frame.close.shift(-HORIZON) - entry) / entry) * 10000.0 * direction
    return gross.reindex(exec_idx).dropna()


def stats(values: pd.Series, extra_cost: float = 0.0) -> dict[str, float | int | None]:
    gross = values.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - BASE_COST_BPS - extra_cost
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    curve = net.cumsum()
    return {"trades": int(len(net)), "net_bps": float(net.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((net > 0).mean()), "max_dd_bps": float((curve.cummax() - curve).max())}


def pooled(frames: dict[str, pd.DataFrame], name: str, side: str, shift_bars: int = 0, scope_days: int = SCOPE_DAYS) -> tuple[pd.Series, dict[str, int]]:
    chunks, counts = [], {}
    for symbol, frame in frames.items():
        end = frame.index.max()
        ev = selected(frame, signal_map(frame)[name])
        ev = ev[ev >= end - pd.Timedelta(days=int(scope_days))]
        vals = values_at(frame, ev, side, shift_bars=shift_bars)
        chunks.append(vals)
        counts[symbol] = len(vals)
    return (pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)), counts


def random_null(frames: dict[str, pd.DataFrame], counts: dict[str, int], side: str, shift_bars: int, runs: int = 300, scope_days: int = SCOPE_DAYS) -> dict[str, float | None]:
    rng = np.random.default_rng(20260815)
    totals = []
    for _ in range(runs):
        total = 0.0
        for symbol, frame in frames.items():
            n = counts.get(symbol, 0)
            if not n:
                continue
            end = frame.index.max()
            eligible = frame.index[(frame.index >= end - pd.Timedelta(days=int(scope_days))) & (frame.index < end - pd.Timedelta(minutes=5 * (HORIZON + max(shift_bars, 0) + 1)))]
            if len(eligible) < n:
                continue
            ev = pd.Index(rng.choice(eligible.to_numpy(), size=n, replace=False)).sort_values()
            total += float((values_at(frame, ev, side, shift_bars=shift_bars) - BASE_COST_BPS).sum())
        totals.append(total)
    arr = np.asarray(totals, dtype=float)
    return {"p05": float(np.quantile(arr, 0.05)), "p50": float(np.quantile(arr, 0.5)), "p95": float(np.quantile(arr, 0.95))}


def walk_forward(values: pd.Series) -> int:
    if values.empty:
        return 6
    edges = pd.date_range(values.index.min(), values.index.max() + pd.Timedelta(minutes=5), periods=7)
    failed = 0
    for i in range(6):
        s = stats(values[(values.index >= edges[i]) & (values.index < edges[i + 1])])
        failed += not ((s["trades"] or 0) >= 10 and (s["net_bps"] or -1e9) > 0 and (s["pf"] or 0) >= 1.0)
    return int(failed)


def monte_carlo(values: pd.Series, runs: int = 300) -> float | None:
    net = (values.dropna().astype(float) - BASE_COST_BPS).to_numpy()
    if len(net) == 0:
        return None
    rng = np.random.default_rng(20260816)
    totals = np.asarray([rng.choice(net, size=len(net), replace=True).sum() for _ in range(runs)])
    return float(np.quantile(totals, 0.05))


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("SHORT", "LONG", "BOTH"), default="BOTH")
    parser.add_argument("--random-runs", type=int, default=300)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--save", default="analysis/reports/oi_three_coin_5m_lab.json")
    args = parser.parse_args()
    frames = {s: build(s) for s in SYMBOLS}
    side_by_name = {name: ("LONG" if name.startswith("range_long") else "SHORT") for name in signal_map(frames["SOL"])}
    if args.side != "BOTH":
        side_by_name = {name: side for name, side in side_by_name.items() if side == args.side}
    rows = []
    scope_days = max(60, int(args.scope_days))
    holdout_days = max(30, int(round(scope_days * 0.30)))
    for name, side in side_by_name.items():
        values, counts = pooled(frames, name, side, shift_bars=0, scope_days=scope_days)
        end = max(frame.index.max() for frame in frames.values())
        lag_stats = {}
        for shift in SHIFTS:
            v, c = pooled(frames, name, side, shift_bars=shift, scope_days=scope_days)
            lag_stats[str(shift)] = {"stats": stats(v), "counts": c}
        r120 = values[values.index >= end - pd.Timedelta(days=120)]
        hold = values[values.index >= end - pd.Timedelta(days=holdout_days)]
        row = {"signal": name, "side": side, "base": stats(values), "last120": stats(r120), "holdout": stats(hold), "holdout81d": stats(hold), "extra_cost_20bps": stats(values, extra_cost=20.0), "per_symbol_counts": counts, "lags": lag_stats, "random_p05": random_null(frames, counts, side, 0, runs=max(10, int(args.random_runs)), scope_days=scope_days)["p05"], "walk_forward_failed": walk_forward(values), "monte_carlo_p05": monte_carlo(values, runs=max(10, int(args.random_runs)))}
        rows.append(row)
        print(name, row["base"], "R120", row["last120"], "lags", {k: round(v["stats"]["net_bps"] or 0, 1) for k, v in lag_stats.items()}, "WF", row["walk_forward_failed"], "MCp05", row["monte_carlo_p05"])
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "horizon_bars": HORIZON, "base_cost_bps": BASE_COST_BPS, "side_scope": args.side, "scope_days": scope_days, "holdout_days": holdout_days, "random_runs": max(10, int(args.random_runs)), "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
