# -*- coding: utf-8 -*-
"""Deep dive on the best recent OI/upper-rejection traces for SOL/BTC/ETH."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.oi_mechanism_scan import build_frame  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
HORIZON = 24
BASE_COST_BPS = 20.0
EXTRA_STRESS_BPS = 20.0
LAGS = (-4, -2, -1, 0, 1, 2, 4, 8)


def _index(frame: pd.DataFrame, time_col: str) -> pd.DataFrame:
    out = frame.copy()
    out[time_col] = pd.to_datetime(out[time_col], errors="coerce")
    out = out.dropna(subset=[time_col]).set_index(time_col).sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def enrich(symbol: str, frame: pd.DataFrame) -> pd.DataFrame:
    root = Path("data")
    out = frame.copy()
    context_specs = [
        (root / "futures_context" / f"{symbol}USDT_premium_index_1h.parquet", "timestamp", ["premium_index_close"], 0),
        (root / "futures_context" / f"{symbol}USDT_funding.parquet", "timestamp", ["funding_rate"], 8),
        (root / "orderbook_context" / f"{symbol}USDT_bookdepth_1h.parquet", "timestamp", [
            "book_imbalance_0_2_mean", "book_imbalance_0_2_last", "book_bid_depletion_0_2",
            "book_bid_replenishment_0_2", "book_ask_withdrawal_0_2", "book_imbalance_1_0_mean",
            "book_bid_depletion_1_0", "book_ask_withdrawal_1_0", "book_snapshot_count",
        ], 0),
    ]
    for path, time_col, cols, fill_limit in context_specs:
        if not path.exists():
            continue
        context = _index(pd.read_parquet(path), time_col)
        cols = [c for c in cols if c in context.columns]
        if not cols:
            continue
        values = context[cols].reindex(out.index)
        if fill_limit:
            values = values.ffill(limit=fill_limit)
        out = out.join(values, how="left")
    out["premium_bps"] = out.get("premium_index_close", pd.Series(index=out.index, dtype=float)) * 10000.0
    out["premium_z96"] = (out.premium_bps - out.premium_bps.rolling(96, min_periods=48).mean()) / out.premium_bps.rolling(96, min_periods=48).std()
    out["premium_delta4"] = out.premium_bps.diff(4)
    out["funding_pos"] = out.get("funding_rate", pd.Series(index=out.index, dtype=float)) > 0
    out["funding_extreme_pos"] = out.get("funding_rate", pd.Series(index=out.index, dtype=float)) >= 0.0002
    out["book_ready"] = out.get("book_snapshot_count", pd.Series(index=out.index, dtype=float)).fillna(0) >= 1
    out["book_ask_dominant"] = out.get("book_imbalance_0_2_mean", pd.Series(index=out.index, dtype=float)) <= 0
    out["book_bid_depleted"] = out.get("book_bid_depletion_0_2", pd.Series(index=out.index, dtype=float)) <= -0.03
    out["book_depth_confirm"] = out.book_ready & out.book_ask_dominant & out.book_bid_depleted
    return out


def signals(f: pd.DataFrame) -> dict[str, pd.Series]:
    base_hv_rejection = f.high_vol & (f.high > f.high20_prev) & (f.close_location <= 0.40) & (f.flow <= -0.02)
    base_range_trap = f.sideways & (f.position20 >= 0.70) & (f.close_location <= 0.45) & (f.oi4 >= 0.005) & ((f.flow >= 0.02) | (f.large_flow >= 0.02))
    return {
        "hv_upper_rejection": base_hv_rejection,
        "hv_upper_rejection_oi_buildup": base_hv_rejection & (f.oi4 >= 0.005),
        "hv_upper_rejection_oi_z": base_hv_rejection & (f.oi4_z48 >= 1.0),
        "hv_upper_rejection_funding": base_hv_rejection & f.funding_pos,
        "hv_upper_rejection_funding_extreme": base_hv_rejection & f.funding_extreme_pos,
        "hv_upper_rejection_premium_still_rising": base_hv_rejection & (f.premium_delta4 >= 0),
        "hv_upper_rejection_premium_not_recovering": base_hv_rejection & (f.premium_delta4 <= 0),
        "hv_upper_rejection_book": base_hv_rejection & f.book_depth_confirm,
        "hv_upper_rejection_oi_book": base_hv_rejection & (f.oi4 >= 0.005) & f.book_depth_confirm,
        "hv_upper_rejection_funding_book": base_hv_rejection & f.funding_pos & f.book_depth_confirm,
        "range_upper_oi_z_trap": base_range_trap & (f.oi4_z48 >= 1.0),
        "range_upper_oi_z_trap_book": base_range_trap & (f.oi4_z48 >= 1.0) & f.book_depth_confirm,
    }


def selected(frame: pd.DataFrame, signal: pd.Series) -> pd.Index:
    idx = frame.index[signal.fillna(False)]
    chosen: list[pd.Timestamp] = []
    last = None
    for ts in idx:
        if last is None or ts - last >= pd.Timedelta(hours=HORIZON):
            chosen.append(ts)
            last = ts
    return pd.Index(chosen)


def values_at(frame: pd.DataFrame, events: pd.Index, lag: int = 0) -> pd.Series:
    if len(events) == 0:
        return pd.Series(dtype=float)
    exec_idx = events + pd.Timedelta(hours=lag)
    exec_idx = exec_idx.intersection(frame.index)
    entry = frame.open.shift(-1)
    gross = ((frame.close.shift(-HORIZON) - entry) / entry) * -10000.0
    return gross.reindex(exec_idx).dropna()


def stats(values: pd.Series, extra_cost: float = 0.0) -> dict[str, float | int | None]:
    gross = values.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - BASE_COST_BPS - extra_cost
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    curve = net.cumsum()
    return {
        "trades": int(len(net)),
        "net_bps": float(net.sum()),
        "pf": float(wins / losses) if losses else None,
        "win_rate": float((net > 0).mean()),
        "max_dd_bps": float((curve.cummax() - curve).max()),
    }


def pooled_events(frames: dict[str, pd.DataFrame], signal_name: str, lag: int = 0) -> tuple[pd.Series, dict[str, int]]:
    chunks: list[pd.Series] = []
    counts: dict[str, int] = {}
    for symbol, frame in frames.items():
        end = frame.index.max()
        ev = selected(frame, signals(frame)[signal_name])
        ev = ev[ev >= end - pd.Timedelta(days=270)]
        vals = values_at(frame, ev, lag=lag)
        chunks.append(vals)
        counts[symbol] = len(vals)
    return (pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)), counts


def random_null(frames: dict[str, pd.DataFrame], counts: dict[str, int], lag: int, runs: int = 500) -> dict[str, float | None]:
    rng = np.random.default_rng(20260813)
    totals: list[float] = []
    for _ in range(runs):
        total = 0.0
        for symbol, frame in frames.items():
            n = counts.get(symbol, 0)
            if not n:
                continue
            end = frame.index.max()
            eligible = frame.index[(frame.index >= end - pd.Timedelta(days=270)) & (frame.index < end - pd.Timedelta(hours=HORIZON + max(lag, 0) + 1))]
            if len(eligible) < n:
                continue
            ev = pd.Index(rng.choice(eligible.to_numpy(), size=n, replace=False)).sort_values()
            total += float((values_at(frame, ev, lag=lag) - BASE_COST_BPS).sum())
        totals.append(total)
    arr = np.asarray(totals, dtype=float)
    return {"p05": float(np.quantile(arr, 0.05)), "p50": float(np.quantile(arr, 0.50)), "p95": float(np.quantile(arr, 0.95))}


def walk_forward(values: pd.Series) -> dict[str, object]:
    if values.empty:
        return {"failed_windows": 6, "windows": []}
    start, end = values.index.min(), values.index.max()
    edges = pd.date_range(start, end + pd.Timedelta(hours=1), periods=7)
    failed = 0
    windows = []
    for i in range(6):
        part = values[(values.index >= edges[i]) & (values.index < edges[i + 1])]
        s = stats(part)
        passed = bool((s["trades"] or 0) >= 3 and (s["net_bps"] or -1e9) > 0 and (s["pf"] or 0) >= 1.0)
        failed += not passed
        windows.append({"start": edges[i].isoformat(), "end": edges[i + 1].isoformat(), **s, "passed": passed})
    return {"failed_windows": int(failed), "windows": windows}


def monte_carlo(values: pd.Series, runs: int = 500) -> dict[str, float | None]:
    net = (values.dropna().astype(float) - BASE_COST_BPS).to_numpy()
    if len(net) == 0:
        return {"p05": None, "p50": None, "p95": None}
    rng = np.random.default_rng(20260814)
    totals = np.asarray([rng.choice(net, size=len(net), replace=True).sum() for _ in range(runs)], dtype=float)
    return {"p05": float(np.quantile(totals, 0.05)), "p50": float(np.quantile(totals, 0.50)), "p95": float(np.quantile(totals, 0.95))}


def main() -> None:
    frames = {s: enrich(s, build_frame(s)) for s in SYMBOLS}
    rows = []
    for name in signals(frames["SOL"]):
        base, counts = pooled_events(frames, name, lag=0)
        lag_stats = {}
        for lag in LAGS:
            vals, lag_counts = pooled_events(frames, name, lag=lag)
            lag_stats[str(lag)] = {"stats": stats(vals), "counts": lag_counts}
        r120 = base[base.index >= base.index.max() - pd.Timedelta(days=120)] if not base.empty else base
        hold = base[base.index >= base.index.max() - pd.Timedelta(days=81)] if not base.empty else base
        item = {
            "signal": name,
            "base": stats(base),
            "per_symbol_counts": counts,
            "last120": stats(r120),
            "holdout81d": stats(hold),
            "extra_cost_20bps": stats(base, extra_cost=EXTRA_STRESS_BPS),
            "lags": lag_stats,
            "random_timing_lag0": random_null(frames, counts, lag=0),
            "walk_forward_lag0": walk_forward(base),
            "monte_carlo_lag0": monte_carlo(base),
        }
        rows.append(item)
        print(name, "base", item["base"], "R120", item["last120"], "lags", {k: round(v["stats"]["net_bps"] or 0, 1) for k, v in lag_stats.items()}, "WF", item["walk_forward_lag0"]["failed_windows"], "MCp05", item["monte_carlo_lag0"]["p05"])
    path = Path("analysis/reports/oi_three_coin_deep_dive.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "horizon": HORIZON, "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
