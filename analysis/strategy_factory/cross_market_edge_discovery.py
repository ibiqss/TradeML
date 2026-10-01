# -*- coding: utf-8 -*-
"""Cross-market SOL 1h edge discovery.

Frozen candidates only. No threshold fitting. The tested family asks whether
SOL has exploitable behavior relative to BTC/ETH basket movement.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


MIN_EVENTS = 100
MIN_EVENTS_PER_30D = 8.0
NULL_RUNS = 300
HORIZON = 16
MFE_HORIZON = 8
MIN_MFE_MAE = 1.2
TOTAL_COST_BPS = 20.0


@dataclass(frozen=True)
class Candidate:
    name: str
    side: str
    trapped_actor: str
    pressure_source: str
    observable_signal: str
    release_trigger: str
    trade: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _load_symbol(symbol: str, data_dir: str | Path = "data/historical") -> pd.DataFrame:
    df = pd.read_parquet(Path(data_dir) / f"{symbol}USDT_1h.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    return df.add_prefix(f"{symbol.lower()}_")


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_frame(data_dir: str | Path = "data/historical") -> pd.DataFrame:
    sol = _load_symbol("SOL", data_dir)
    btc = _load_symbol("BTC", data_dir)
    eth = _load_symbol("ETH", data_dir)
    frame = sol.join([btc, eth], how="inner")

    frame["sol_ret1"] = np.log(frame["sol_close"]).diff()
    frame["btc_ret1"] = np.log(frame["btc_close"]).diff()
    frame["eth_ret1"] = np.log(frame["eth_close"]).diff()
    frame["basket_ret1"] = 0.5 * frame["btc_ret1"] + 0.5 * frame["eth_ret1"]
    frame["basket_ret4"] = frame["basket_ret1"].rolling(4, min_periods=4).sum()
    frame["basket_ret16"] = frame["basket_ret1"].rolling(16, min_periods=16).sum()
    frame["sol_ret4"] = frame["sol_ret1"].rolling(4, min_periods=4).sum()
    frame["sol_ret16"] = frame["sol_ret1"].rolling(16, min_periods=16).sum()
    frame["sol_ema55"] = _ema(frame["sol_close"], 55)
    frame["sol_ema200"] = _ema(frame["sol_close"], 200)
    frame["basket_ema55"] = _ema((frame["btc_close"] / frame["btc_close"].iloc[0] + frame["eth_close"] / frame["eth_close"].iloc[0]) / 2.0, 55)
    frame["basket_ema200"] = _ema((frame["btc_close"] / frame["btc_close"].iloc[0] + frame["eth_close"] / frame["eth_close"].iloc[0]) / 2.0, 200)

    basket_var = frame["basket_ret1"].rolling(240, min_periods=120).var()
    beta = frame["sol_ret1"].rolling(240, min_periods=120).cov(frame["basket_ret1"]) / basket_var
    frame["beta_basket"] = beta.shift(1)
    frame["residual_ret"] = frame["sol_ret1"] - frame["beta_basket"] * frame["basket_ret1"]
    frame["residual_16"] = frame["residual_ret"].rolling(16, min_periods=16).sum()
    frame["residual_z96"] = (frame["residual_16"] - frame["residual_16"].rolling(96, min_periods=50).mean()) / frame["residual_16"].rolling(96, min_periods=50).std()
    frame["relative_strength_16"] = frame["sol_ret16"] - frame["basket_ret16"]
    frame["rs_z96"] = (frame["relative_strength_16"] - frame["relative_strength_16"].rolling(96, min_periods=50).mean()) / frame["relative_strength_16"].rolling(96, min_periods=50).std()
    frame["basket_impulse_z"] = frame["basket_ret4"] / frame["basket_ret4"].rolling(240, min_periods=120).std()
    frame["sol_lag_vs_basket4"] = frame["basket_ret4"] - frame["sol_ret4"]
    frame["sol_high20_prev"] = frame["sol_high"].rolling(20, min_periods=20).max().shift(1)
    frame["sol_low20_prev"] = frame["sol_low"].rolling(20, min_periods=20).min().shift(1)
    prev = frame["sol_close"].shift(1)
    tr = pd.concat(
        [
            frame["sol_high"] - frame["sol_low"],
            (frame["sol_high"] - prev).abs(),
            (frame["sol_low"] - prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    frame["atr14"] = tr.rolling(14, min_periods=14).mean()
    frame["rvol20"] = _safe_div(frame["sol_volume"], frame["sol_volume"].rolling(20, min_periods=5).mean())
    return frame


def candidates() -> list[Candidate]:
    out: list[Candidate] = []
    def add(name, side, actor, pressure, signal, trigger, trade, fn):
        out.append(Candidate(name, side, actor, pressure, signal, trigger, trade, fn))

    add("residual_reversion_long", "LONG", "SOL underperformers / crowded shorts", "SOL is too weak vs BTC/ETH basket and stops falling", "residual_z96, delta_ratio", "residual_z96<-2 and sol_delta_ratio>-0.05", "LONG residual mean reversion", lambda f: (f.residual_z96 < -2) & (f.sol_delta_ratio > -0.05))
    add("residual_reversion_short", "SHORT", "SOL outperformers / crowded longs", "SOL is too strong vs BTC/ETH basket and stops rising", "residual_z96, delta_ratio", "residual_z96>2 and sol_delta_ratio<0.05", "SHORT residual mean reversion", lambda f: (f.residual_z96 > 2) & (f.sol_delta_ratio < 0.05))
    add("residual_momentum_long", "LONG", "under-positioned longs", "SOL residual strength persists with buy flow", "residual_z96, taker_buy_ratio", "residual_z96>1.5 and taker_buy_ratio>0.55 and close>ema55", "LONG residual momentum", lambda f: (f.residual_z96 > 1.5) & (f.sol_taker_buy_ratio > 0.55) & (f.sol_close > f.sol_ema55))
    add("residual_momentum_short", "SHORT", "under-positioned shorts", "SOL residual weakness persists with sell flow", "residual_z96, taker_buy_ratio", "residual_z96<-1.5 and taker_buy_ratio<0.45 and close<ema55", "SHORT residual momentum", lambda f: (f.residual_z96 < -1.5) & (f.sol_taker_buy_ratio < 0.45) & (f.sol_close < f.sol_ema55))
    add("basket_impulse_sol_lag_long", "LONG", "SOL lagging BTC/ETH impulse", "BTC/ETH impulse up may pull SOL after lag", "basket_impulse_z, sol_lag_vs_basket4", "basket_impulse_z>1.5 and SOL lags basket by >1%", "LONG lag catch-up", lambda f: (f.basket_impulse_z > 1.5) & (f.sol_lag_vs_basket4 > 0.01) & (f.sol_close > f.sol_ema55))
    add("basket_impulse_sol_lag_short", "SHORT", "SOL lagging BTC/ETH dump", "BTC/ETH impulse down may pull SOL after lag", "basket_impulse_z, sol_lag_vs_basket4", "basket_impulse_z<-1.5 and SOL lags downside by >1%", "SHORT lag catch-up", lambda f: (f.basket_impulse_z < -1.5) & (f.sol_lag_vs_basket4 < -0.01) & (f.sol_close < f.sol_ema55))
    add("relative_strength_breakout_long", "LONG", "SOL relative-strength buyers", "SOL leads basket and breaks local high", "rs_z96, high20_prev, rvol20", "rs_z96>1.5 and close>prior20 high and rvol20>1", "LONG SOL leadership", lambda f: (f.rs_z96 > 1.5) & (f.sol_close > f.sol_high20_prev) & (f.rvol20 > 1.0))
    add("relative_weakness_breakdown_short", "SHORT", "SOL relative-weakness sellers", "SOL lags basket and breaks local low", "rs_z96, low20_prev, rvol20", "rs_z96<-1.5 and close<prior20 low and rvol20>1", "SHORT SOL weakness", lambda f: (f.rs_z96 < -1.5) & (f.sol_close < f.sol_low20_prev) & (f.rvol20 > 1.0))
    return out


def _events(frame: pd.DataFrame, sig: pd.Series) -> pd.Index:
    mask = sig.fillna(False).astype(bool).copy()
    mask.iloc[-(HORIZON + 1):] = False
    return frame.index[mask]


def _forward(frame: pd.DataFrame, ev: pd.Index, side: str, horizon: int = HORIZON) -> pd.Series:
    direction = 1.0 if side == "LONG" else -1.0
    entry = frame["sol_open"].shift(-1)
    ret = ((frame["sol_close"].shift(-horizon) - entry) / entry) * 10000.0 * direction
    return ret.reindex(ev).dropna()


def _null(frame: pd.DataFrame, sig: pd.Series, side: str) -> dict[str, Any]:
    mask = sig.fillna(False).astype(bool).copy()
    mask.iloc[-(HORIZON + 1):] = False
    arr = mask.to_numpy()
    n = int(mask.sum())
    real = _forward(frame, frame.index[mask], side)
    rng = np.random.default_rng(91)
    means = []
    for _ in range(NULL_RUNS):
        shift = int(rng.integers(1, max(len(arr) - HORIZON - 1, 2)))
        rolled = pd.Series(np.roll(arr, shift), index=frame.index)
        rolled.iloc[-(HORIZON + 1):] = False
        vals = _forward(frame, frame.index[rolled], side)
        if len(vals) > n:
            vals = vals.iloc[:n]
        means.append(float(vals.mean()) if len(vals) else np.nan)
    ns = pd.Series(means).dropna()
    real_mean = float(real.mean()) if len(real) else np.nan
    p90 = float(ns.quantile(0.90)) if len(ns) else None
    return {
        "real_mean_bps": real_mean,
        "p10": float(ns.quantile(0.10)) if len(ns) else None,
        "p50": float(ns.quantile(0.50)) if len(ns) else None,
        "p90": p90,
        "passed": bool(np.isfinite(real_mean) and p90 is not None and real_mean > p90),
    }


def _mfe_mae(frame: pd.DataFrame, ev: pd.Index, side: str) -> dict[str, Any]:
    entry = frame["sol_open"].shift(-1)
    mfes, maes = [], []
    for loc in frame.index.get_indexer(ev):
        if loc < 0 or loc + MFE_HORIZON >= len(frame):
            continue
        ep = float(entry.iloc[loc])
        w = frame.iloc[loc + 1: loc + MFE_HORIZON + 1]
        if side == "LONG":
            mfe = (float(w["sol_high"].max()) - ep) / ep * 10000
            mae = (ep - float(w["sol_low"].min())) / ep * 10000
        else:
            mfe = (ep - float(w["sol_low"].min())) / ep * 10000
            mae = (float(w["sol_high"].max()) - ep) / ep * 10000
        mfes.append(max(0, mfe)); maes.append(max(0, mae))
    avg_mfe = float(np.mean(mfes)) if mfes else None
    avg_mae = float(np.mean(maes)) if maes else None
    return {"avg_mfe_bps": avg_mfe, "avg_mae_bps": avg_mae, "ratio": float(avg_mfe / avg_mae) if avg_mfe is not None and avg_mae and avg_mae > 0 else None}


def _year_stats(frame: pd.DataFrame, ev: pd.Index, side: str) -> dict[str, Any]:
    vals = _forward(frame, ev, side)
    rows = pd.DataFrame({"ret": vals}, index=vals.index)
    rows["year"] = rows.index.year
    return {str(y): {"n": int(len(g)), "mean_bps": float(g.ret.mean()), "hit_rate": float((g.ret > 0).mean())} for y, g in rows.groupby("year")}


def _cadence(frame: pd.DataFrame, n: int) -> dict[str, Any]:
    days = float((frame.index.max() - frame.index.min()) / pd.Timedelta(days=1))
    per30 = n / days * 30 if days > 0 else 0
    return {"coverage_days": days, "events_per_30d": per30, "active_frequency_pass": per30 >= MIN_EVENTS_PER_30D}


def evaluate(frame: pd.DataFrame, c: Candidate) -> dict[str, Any]:
    sig = c.fn(frame)
    ev = _events(frame, sig)
    fwd = _forward(frame, ev, c.side)
    null = _null(frame, sig, c.side)
    mm = _mfe_mae(frame, ev, c.side)
    years = _year_stats(frame, ev, c.side)
    cad = _cadence(frame, len(ev))
    positive_years = sum(1 for v in years.values() if v["n"] >= 10 and v["hit_rate"] > 0.5)
    serious_neg = any(v["n"] >= 10 and v["mean_bps"] < -10 for v in years.values())
    failed = []
    if len(ev) < MIN_EVENTS: failed.append("event_count_below_min")
    if not cad["active_frequency_pass"]: failed.append("cadence_below_min")
    if not null["passed"]: failed.append("null_failed")
    if mm["ratio"] is None or mm["ratio"] < MIN_MFE_MAE: failed.append("mfe_mae_failed")
    if positive_years < 2: failed.append("year_hit_rate_failed")
    if serious_neg: failed.append("serious_negative_year")
    return {
        "name": c.name,
        "side": c.side,
        "definition": {
            "trapped_actor": c.trapped_actor,
            "pressure_source": c.pressure_source,
            "observable_signal": c.observable_signal,
            "release_trigger": c.release_trigger,
            "trade": c.trade,
        },
        "decision": "DEVAM" if not failed else "KILL",
        "failed": failed,
        "events": int(len(ev)),
        "cadence": cad,
        "forward_16": {"mean_bps": float(fwd.mean()) if len(fwd) else None, "median_bps": float(fwd.median()) if len(fwd) else None, "hit_rate": float((fwd > 0).mean()) if len(fwd) else None},
        "null": null,
        "mfe_mae": mm,
        "year_stats": years,
    }


def build_report() -> dict[str, Any]:
    frame = build_frame()
    results = [evaluate(frame, c) for c in candidates()]
    return {
        "schema_version": "cross_market_edge_discovery_v1",
        "report": "SOL_1H_CROSS_MARKET_EDGE_DISCOVERY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data": {"rows": int(len(frame)), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()},
        "gates": {"min_events": MIN_EVENTS, "min_events_per_30d": MIN_EVENTS_PER_30D, "null_runs": NULL_RUNS, "mfe_mae_min": MIN_MFE_MAE},
        "results": results,
        "summary": {"passed": [r["name"] for r in results if r["decision"] == "DEVAM"], "killed": [r["name"] for r in results if r["decision"] == "KILL"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/cross_market_edge_discovery_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | passed={len(report['summary']['passed'])} killed={len(report['summary']['killed'])}")
    for r in report["results"]:
        print(f"{r['name']}: {r['decision']} | events={r['events']} | per30={r['cadence']['events_per_30d']:.2f} | real={r['null']['real_mean_bps']:.2f} p90={r['null']['p90']:.2f} | mfe/mae={r['mfe_mae']['ratio']} | failed={','.join(r['failed'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
