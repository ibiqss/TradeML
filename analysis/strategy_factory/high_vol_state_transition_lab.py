# -*- coding: utf-8 -*-
"""State-transition research for high-volatility OI mechanisms.

The setup is separated from the trigger: a price/OI shock identifies whether
the move looks like liquidation or fresh positioning, then a reclaim/ rejection
confirms that the forced flow has actually changed state.  This avoids treating
all filters as simultaneous magic gates.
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
BASE_COST_BPS = 20.0


def _index(frame: pd.DataFrame, col: str) -> pd.DataFrame:
    out = frame.copy()
    out[col] = pd.to_datetime(out[col], errors="coerce")
    out = out.dropna(subset=[col]).set_index(col).sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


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
    f["high48_prev"] = f.high.rolling(48, min_periods=48).max().shift(1)
    f["low48_prev"] = f.low.rolling(48, min_periods=48).min().shift(1)
    f["flow"] = pd.to_numeric(f.delta_ratio, errors="coerce")
    f["flow12"] = f.flow.rolling(12, min_periods=12).mean()
    f["flow48"] = f.flow.rolling(48, min_periods=48).mean()
    f["flow_flip_up"] = f.flow12 > f.flow12.shift(12)
    f["flow_flip_down"] = f.flow12 < f.flow12.shift(12)

    metrics = _index(pd.read_parquet(root / "futures_context" / f"{symbol}USDT_metrics_5m.parquet"), "create_time")
    oi_col = "sum_open_interest_value" if "sum_open_interest_value" in metrics.columns else "sum_open_interest"
    f["oi_level"] = pd.to_numeric(metrics[oi_col].reindex(f.index), errors="coerce")
    f["oi4"] = f.oi_level.pct_change(4)
    f["oi12"] = f.oi_level.pct_change(12)
    f["oi48"] = f.oi_level.pct_change(48)
    f["oi96"] = f.oi_level.pct_change(96)
    f["oi_stable"] = f.oi12 >= -0.0015

    book_path = root / "orderbook_context" / f"{symbol}USDT_bookdepth_1h.parquet"
    if book_path.exists():
        book = _index(pd.read_parquet(book_path), "timestamp")
        cols = [c for c in ["book_imbalance_0_2_mean", "book_bid_replenishment_0_2", "book_bid_depletion_0_2", "book_ask_withdrawal_0_2"] if c in book.columns]
        values = book[cols].reindex(f.index, method="ffill", tolerance=pd.Timedelta(hours=1))
        f = f.join(values, how="left")
    for col in ["book_imbalance_0_2_mean", "book_bid_replenishment_0_2", "book_bid_depletion_0_2", "book_ask_withdrawal_0_2"]:
        if col not in f.columns:
            f[col] = np.nan
    f["book_bid_side"] = f.book_imbalance_0_2_mean >= 0
    f["book_ask_side"] = f.book_imbalance_0_2_mean <= 0
    f["book_bid_replenished"] = f.book_bid_replenishment_0_2 >= 0.02
    f["book_bid_depleted"] = f.book_bid_depletion_0_2 <= -0.03

    premium_path = root / "futures_context" / f"{symbol}USDT_premium_index_1h.parquet"
    if premium_path.exists():
        prem = _index(pd.read_parquet(premium_path), "timestamp")[["premium_index_close"]]
        f = f.join(prem.reindex(f.index, method="ffill", tolerance=pd.Timedelta(hours=1)), how="left")
    funding_path = root / "futures_context" / f"{symbol}USDT_funding.parquet"
    if funding_path.exists():
        funding = _index(pd.read_parquet(funding_path), "timestamp")[["funding_rate"]]
        f = f.join(funding.reindex(f.index, method="ffill", tolerance=pd.Timedelta(hours=8)), how="left")
    f["funding_rate"] = f.get("funding_rate", pd.Series(index=f.index, dtype=float))
    f["premium_index_close"] = f.get("premium_index_close", pd.Series(index=f.index, dtype=float))
    f["premium_bps"] = f.premium_index_close * 10000.0
    f["premium_delta12"] = f.premium_bps.diff(12)

    f["high_vol"] = (f.atr_rel288 >= 1.20) & (f.ret48.abs() >= 0.010)
    return f.replace([np.inf, -np.inf], np.nan)


def mechanisms(f: pd.DataFrame) -> dict[str, tuple[str, pd.Series]]:
    hv = f.high_vol
    flush = hv & (f.ret48 <= -0.015) & (f.oi48 <= -0.005)
    cover = hv & (f.ret48 >= 0.015) & (f.oi48 <= -0.005)
    long_reclaim = (f.close > f.low48_prev) & (f.close_location >= 0.60) & f.oi_stable
    long_accept = (f.close > f.high48_prev) & (f.close_location >= 0.60) & f.oi_stable
    short_reject = (f.close < f.high48_prev) & (f.close_location <= 0.40) & f.oi_stable
    long_core = flush & long_reclaim & (f.flow12 >= 0)
    long_cover_accept = hv & (f.ret48 >= 0.015) & (f.oi48 <= -0.005) & long_accept & (f.flow12 >= 0)
    long_buildup_accept = hv & (f.ret48 >= 0.015) & (f.oi48 >= 0.005) & long_accept & (f.flow12 >= 0.02)
    short_cover_core = cover & short_reject & (f.flow12 <= 0)
    short_buildup = hv & (f.ret48 >= 0.015) & (f.oi48 >= 0.005) & short_reject & (f.flow12 >= 0)
    short_breakdown = hv & (f.ret48 <= -0.015) & (f.oi48 >= 0.005) & (f.close < f.low48_prev) & (f.flow12 <= -0.02)
    return {
        "long_flush_reclaim_core": ("LONG", long_core),
        "long_flush_reclaim_flowflip": ("LONG", long_core & f.flow_flip_up & (f.flow12 >= 0.02)),
        "long_flush_reclaim_book": ("LONG", long_core & f.book_bid_side & f.book_bid_replenished & ~f.book_bid_depleted),
        "long_flush_reclaim_funding": ("LONG", long_core & (f.funding_rate <= 0)),
        "long_flush_reclaim_book_funding": ("LONG", long_core & f.book_bid_side & f.book_bid_replenished & (f.funding_rate <= 0)),
        "long_flush_overshoot_reclaim": ("LONG", (hv & (f.ret48 <= -0.030) & (f.oi48 <= -0.015) & long_reclaim & (f.flow12 >= 0))),
        "long_short_cover_acceptance": ("LONG", long_cover_accept),
        "long_short_cover_acceptance_flowflip": ("LONG", long_cover_accept & f.flow_flip_up & (f.flow12 >= 0.02)),
        "long_short_cover_acceptance_funding": ("LONG", long_cover_accept & (f.funding_rate <= 0)),
        "long_buildup_acceptance": ("LONG", long_buildup_accept),
        "long_buildup_acceptance_book": ("LONG", long_buildup_accept & f.book_bid_side),
        "short_cover_reject_core": ("SHORT", short_cover_core),
        "short_cover_reject_book": ("SHORT", short_cover_core & f.book_ask_side),
        "short_cover_reject_funding": ("SHORT", short_cover_core & (f.funding_rate >= 0)),
        "short_buildup_reject": ("SHORT", short_buildup),
        "short_buildup_reject_book": ("SHORT", short_buildup & f.book_ask_side & f.book_bid_depleted),
        "short_buildup_breakdown": ("SHORT", short_breakdown),
    }


def selected(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Index:
    idx = frame.index[signal.fillna(False)]
    chosen: list[pd.Timestamp] = []
    last = None
    for ts in idx:
        if last is None or ts - last >= pd.Timedelta(minutes=5 * horizon):
            chosen.append(ts)
            last = ts
    return pd.Index(chosen)


def values_at(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int) -> pd.Series:
    if len(events) == 0:
        return pd.Series(dtype=float)
    entry = frame.open.shift(-1)
    direction = 1.0 if side == "LONG" else -1.0
    gross = ((frame.close.shift(-horizon) - entry) / entry) * 10000.0 * direction
    return gross.reindex(events).dropna()


def stats(values: pd.Series, extra_cost: float = 0.0) -> dict[str, float | int | None]:
    gross = values.dropna().astype(float)
    if gross.empty:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    net = gross - BASE_COST_BPS - extra_cost
    wins, losses = net[net > 0].sum(), -net[net < 0].sum()
    curve = net.cumsum()
    return {"trades": int(len(net)), "net_bps": float(net.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((net > 0).mean()), "max_dd_bps": float((curve.cummax() - curve).max())}


def scan(frames: dict[str, pd.DataFrame], name: str, side: str, signal: pd.Series, horizon: int) -> dict[str, object]:
    chunks, counts = [], {}
    for symbol, frame in frames.items():
        end = frame.index.max()
        ev = selected(frame, signal.reindex(frame.index, fill_value=False), horizon)
        ev = ev[ev >= end - pd.Timedelta(days=270)]
        vals = values_at(frame, ev, side, horizon)
        chunks.append(vals)
        counts[symbol] = len(vals)
    pooled = pd.concat(chunks).sort_index() if chunks else pd.Series(dtype=float)
    end = max(frame.index.max() for frame in frames.values())
    return {"stats": stats(pooled), "last120": stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]), "holdout81d": stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]), "extra_cost_20bps": stats(pooled, extra_cost=20.0), "counts": counts}


def main() -> None:
    frames = {s: build(s) for s in SYMBOLS}
    rows = []
    for symbol in SYMBOLS:
        print("loaded", symbol, len(frames[symbol]), frames[symbol].index.min(), frames[symbol].index.max())
    for name, (side, _) in mechanisms(frames["SOL"]).items():
        for horizon in (96, 288):
            # The signal expression is symbol-specific because the context data
            # is symbol-specific; do not reuse SOL's boolean series.
            pooled_chunks = []
            counts = {}
            for symbol, frame in frames.items():
                sig = mechanisms(frame)[name][1]
                end = frame.index.max()
                ev = selected(frame, sig, horizon)
                ev = ev[ev >= end - pd.Timedelta(days=270)]
                vals = values_at(frame, ev, side, horizon)
                pooled_chunks.append(vals)
                counts[symbol] = len(vals)
            pooled = pd.concat(pooled_chunks).sort_index() if pooled_chunks else pd.Series(dtype=float)
            end = max(frame.index.max() for frame in frames.values())
            row = {"mechanism": name, "side": side, "horizon_bars": horizon, "stats": stats(pooled), "last120": stats(pooled[pooled.index >= end - pd.Timedelta(days=120)]), "holdout81d": stats(pooled[pooled.index >= end - pd.Timedelta(days=81)]), "extra_cost_20bps": stats(pooled, extra_cost=20.0), "counts": counts}
            rows.append(row)
            print(name, "H" + str(horizon), row["stats"], "R120", row["last120"], "hold", row["holdout81d"])
    rows.sort(key=lambda x: (x["last120"]["net_bps"] or -1e12), reverse=True)
    path = Path("analysis/reports/high_vol_state_transition_scan.json")
    path.write_text(json.dumps({"symbols": list(SYMBOLS), "base_cost_bps": BASE_COST_BPS, "results": rows}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved {path}")


if __name__ == "__main__":
    main()
