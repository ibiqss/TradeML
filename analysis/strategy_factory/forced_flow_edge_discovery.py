# -*- coding: utf-8 -*-
"""Forced-flow and large-aggTrade edge discovery for SOLUSDT 1h.

This module intentionally avoids retail bar-pattern libraries. Each frozen
candidate must name a trapped actor, an observable forced-flow pressure source,
and a measurable release trigger. No threshold is optimized in this file.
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
MIN_MFE_MAE = 1.20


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


def _load(path: str | Path) -> pd.DataFrame:
    item = Path(path)
    return pd.read_parquet(item) if item.exists() else pd.DataFrame()


def _index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
    out = out.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _rolling_rank(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=max(20, window // 2)).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1],
        raw=False,
    )


def _join_asof(left: pd.DataFrame, right: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if right.empty:
        for col in cols:
            left[col] = np.nan
        return left
    lhs = left.reset_index(names="timestamp").sort_values("timestamp")
    rhs = right.reset_index(names="timestamp").sort_values("timestamp")[["timestamp", *cols]]
    joined = pd.merge_asof(lhs, rhs, on="timestamp", direction="backward")
    return joined.set_index("timestamp").reindex(left.index)


def build_frame(
    data_dir: str | Path = "data/historical",
    futures_dir: str | Path = "data/futures_context",
    micro_dir: str | Path = "data/microstructure",
) -> pd.DataFrame:
    df = _index(_load(Path(data_dir) / "SOLUSDT_1h.parquet"))

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.rolling(14, min_periods=14).mean()
    df["atr_rank_240"] = _rolling_rank(df["atr14"] / df["close"], 240)
    df["ema55"] = _ema(df["close"], 55)
    df["ema200"] = _ema(df["close"], 200)
    df["range"] = (df["high"] - df["low"]).replace(0.0, np.nan)
    df["close_location"] = ((df["close"] - df["low"]) / df["range"]).clip(0, 1).fillna(0.5)
    df["high20_prev"] = df["high"].rolling(20, min_periods=20).max().shift(1)
    df["low20_prev"] = df["low"].rolling(20, min_periods=20).min().shift(1)
    df["rvol20"] = _safe_div(df["volume"], df["volume"].rolling(20, min_periods=5).mean()).fillna(0.0)

    micro = _index(_load(Path(micro_dir) / "SOLUSDT_aggtrades_1h.parquet"))
    micro_cols = [
        "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k",
        "agg_large_delta_quote_10k",
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_large_delta_quote_50k",
        "agg_delta_ratio",
        "agg_max_trade_quote",
        "agg_trade_count",
        "agg_trade_quote_volume",
    ]
    if micro.empty:
        for col in micro_cols:
            df[col] = np.nan
    else:
        df = df.join(micro[micro_cols], how="left")

    notional = pd.to_numeric(df["agg_trade_quote_volume"], errors="coerce")
    df["large_delta_ratio_50k"] = _safe_div(df["agg_large_delta_quote_50k"], notional).clip(-1.0, 1.0)
    df["large_sell_share_50k"] = _safe_div(df["agg_large_sell_quote_50k"], notional).clip(0.0, 1.0)
    df["large_buy_share_50k"] = _safe_div(df["agg_large_buy_quote_50k"], notional).clip(0.0, 1.0)
    df["large_sell_p95_240"] = df["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    df["large_buy_p95_240"] = df["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    df["max_trade_p95_240"] = df["agg_max_trade_quote"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    df["large_delta_3"] = df["large_delta_ratio_50k"].rolling(3, min_periods=3).sum()
    df["large_delta_8"] = df["large_delta_ratio_50k"].rolling(8, min_periods=8).sum()
    df["large_delta_flip_up"] = (df["large_delta_3"].shift(1) < -0.10) & (df["large_delta_ratio_50k"] > 0.02)
    df["large_delta_flip_down"] = (df["large_delta_3"].shift(1) > 0.10) & (df["large_delta_ratio_50k"] < -0.02)

    premium = _index(_load(Path(futures_dir) / "SOLUSDT_premium_index_1h.parquet"))
    if not premium.empty:
        df = _join_asof(df, premium[["premium_index_close"]], ["premium_index_close"])
    else:
        df["premium_index_close"] = np.nan
    df["premium_bps"] = df["premium_index_close"] * 10000.0
    pmean = df["premium_bps"].rolling(96, min_periods=50).mean()
    pstd = df["premium_bps"].rolling(96, min_periods=50).std().replace(0.0, np.nan)
    df["premium_z96"] = (df["premium_bps"] - pmean) / pstd
    df["premium_delta4"] = df["premium_bps"].diff(4)

    funding = _index(_load(Path(futures_dir) / "SOLUSDT_funding.parquet"))
    if not funding.empty:
        df = _join_asof(df, funding[["funding_rate"]], ["funding_rate"])
    else:
        df["funding_rate"] = np.nan
    return df


def candidates() -> list[Candidate]:
    out: list[Candidate] = []

    def add(name, side, actor, pressure, signal, trigger, trade, fn):
        out.append(Candidate(name, side, actor, pressure, signal, trigger, trade, fn))

    add(
        "large_sell_absorption_reclaim_long",
        "LONG",
        "aggressive sellers below local lows",
        "50k+ market sells spike but price reclaims the prior 20h low",
        "agg_large_sell_quote_50k, low20_prev, close_location, large_delta_ratio_50k",
        "sell quote > rolling p95, low sweeps prior 20h low, close reclaims it with close_location >= 0.60",
        "LONG because sellers spent force and failed to move price lower",
        lambda f: (f.agg_large_sell_quote_50k > f.large_sell_p95_240)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location >= 0.60)
        & (f.large_delta_ratio_50k > -0.08),
    )
    add(
        "large_buy_absorption_reject_short",
        "SHORT",
        "aggressive buyers above local highs",
        "50k+ market buys spike but price rejects the prior 20h high",
        "agg_large_buy_quote_50k, high20_prev, close_location, large_delta_ratio_50k",
        "buy quote > rolling p95, high sweeps prior 20h high, close loses it with close_location <= 0.40",
        "SHORT because buyers spent force and failed to move price higher",
        lambda f: (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
        & (f.high > f.high20_prev)
        & (f.close < f.high20_prev)
        & (f.close_location <= 0.40)
        & (f.large_delta_ratio_50k < 0.08),
    )
    add(
        "negative_funding_sell_absorption_long",
        "LONG",
        "negative-funding shorts",
        "shorts pay funding while large sells fail to break lows and perp discount is stretched",
        "funding_rate, premium_z96, agg_large_sell_quote_50k, low20_prev",
        "funding < 0, premium_z96 < -1, sell spike, prior-low reclaim",
        "LONG squeeze/reversion after forced shorts fail to push lower",
        lambda f: (f.funding_rate < 0)
        & (f.premium_z96 < -1.0)
        & (f.agg_large_sell_quote_50k > f.large_sell_p95_240)
        & (f.low < f.low20_prev)
        & (f.close > f.low20_prev)
        & (f.close_location >= 0.55),
    )
    add(
        "positive_funding_buy_absorption_short",
        "SHORT",
        "positive-funding longs",
        "longs pay funding while large buys fail to hold highs and perp premium is stretched",
        "funding_rate, premium_z96, agg_large_buy_quote_50k, high20_prev",
        "funding > 0, premium_z96 > 1, buy spike, prior-high rejection",
        "SHORT unwind/reversion after forced longs fail to push higher",
        lambda f: (f.funding_rate > 0)
        & (f.premium_z96 > 1.0)
        & (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
        & (f.high > f.high20_prev)
        & (f.close < f.high20_prev)
        & (f.close_location <= 0.45),
    )
    add(
        "large_delta_flip_reclaim_long",
        "LONG",
        "late large sellers",
        "3h large-flow selling flips positive while price closes green",
        "large_delta_3, large_delta_ratio_50k, close/open",
        "prior 3h large delta < -0.10, current large delta > 0.02, green close",
        "LONG after large seller exhaustion flips to buyer control",
        lambda f: f.large_delta_flip_up & (f.close > f.open) & (f.close_location >= 0.55),
    )
    add(
        "large_delta_flip_reject_short",
        "SHORT",
        "late large buyers",
        "3h large-flow buying flips negative while price closes red",
        "large_delta_3, large_delta_ratio_50k, close/open",
        "prior 3h large delta > 0.10, current large delta < -0.02, red close",
        "SHORT after large buyer exhaustion flips to seller control",
        lambda f: f.large_delta_flip_down & (f.close < f.open) & (f.close_location <= 0.45),
    )
    add(
        "sell_climax_vwapless_continuation_short",
        "SHORT",
        "overwhelmed passive buyers",
        "large sell climax is accepted below prior low with weak close",
        "agg_large_sell_quote_50k, low20_prev, close_location, taker_buy_ratio",
        "sell quote > rolling p95, close < prior 20h low, close_location <= 0.35",
        "SHORT continuation because forced selling is accepted, not absorbed",
        lambda f: (f.agg_large_sell_quote_50k > f.large_sell_p95_240)
        & (f.close < f.low20_prev)
        & (f.close_location <= 0.35)
        & (f.taker_buy_ratio <= 0.47),
    )
    add(
        "buy_climax_vwapless_continuation_long",
        "LONG",
        "overwhelmed passive sellers",
        "large buy climax is accepted above prior high with strong close",
        "agg_large_buy_quote_50k, high20_prev, close_location, taker_buy_ratio",
        "buy quote > rolling p95, close > prior 20h high, close_location >= 0.65",
        "LONG continuation because forced buying is accepted, not absorbed",
        lambda f: (f.agg_large_buy_quote_50k > f.large_buy_p95_240)
        & (f.close > f.high20_prev)
        & (f.close_location >= 0.65)
        & (f.taker_buy_ratio >= 0.53),
    )
    add(
        "max_trade_exhaustion_reclaim_long",
        "LONG",
        "single large seller / liquidation-like print",
        "max trade notional spikes during low sweep but bar recovers",
        "agg_max_trade_quote, max_trade_p95_240, low20_prev, close_location",
        "max trade > rolling p95, low sweep, close_location >= 0.65",
        "LONG after a large print fails to continue lower",
        lambda f: (f.agg_max_trade_quote > f.max_trade_p95_240)
        & (f.low < f.low20_prev)
        & (f.close > f.open)
        & (f.close_location >= 0.65),
    )
    add(
        "max_trade_exhaustion_reject_short",
        "SHORT",
        "single large buyer / squeeze-like print",
        "max trade notional spikes during high sweep but bar rejects",
        "agg_max_trade_quote, max_trade_p95_240, high20_prev, close_location",
        "max trade > rolling p95, high sweep, close_location <= 0.35",
        "SHORT after a large print fails to continue higher",
        lambda f: (f.agg_max_trade_quote > f.max_trade_p95_240)
        & (f.high > f.high20_prev)
        & (f.close < f.open)
        & (f.close_location <= 0.35),
    )
    return out


def _events(frame: pd.DataFrame, sig: pd.Series) -> pd.Index:
    mask = sig.fillna(False).astype(bool).copy()
    mask.iloc[-(HORIZON + 1) :] = False
    return frame.index[mask]


def _forward(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int = HORIZON) -> pd.Series:
    direction = 1 if side == "LONG" else -1
    entry = frame["open"].shift(-1)
    ret = ((frame["close"].shift(-horizon) - entry) / entry) * 10000.0 * direction
    return ret.reindex(events).dropna()


def _null(frame: pd.DataFrame, sig: pd.Series, side: str) -> dict[str, Any]:
    mask = sig.fillna(False).astype(bool).copy()
    mask.iloc[-(HORIZON + 1) :] = False
    n = int(mask.sum())
    arr = mask.to_numpy()
    real = _forward(frame, frame.index[mask], side)
    rng = np.random.default_rng(20260526)
    means = []
    for _ in range(NULL_RUNS):
        shift = int(rng.integers(1, max(len(arr) - HORIZON - 1, 2)))
        rolled = pd.Series(np.roll(arr, shift), index=frame.index)
        rolled.iloc[-(HORIZON + 1) :] = False
        vals = _forward(frame, frame.index[rolled], side)
        if len(vals) > n:
            vals = vals.iloc[:n]
        means.append(float(vals.mean()) if len(vals) else np.nan)
    null = pd.Series(means).dropna()
    real_mean = float(real.mean()) if len(real) else np.nan
    p90 = float(null.quantile(0.90)) if len(null) else None
    return {
        "real_mean_bps": real_mean,
        "p10": float(null.quantile(0.10)) if len(null) else None,
        "p50": float(null.quantile(0.50)) if len(null) else None,
        "p90": p90,
        "passed": bool(np.isfinite(real_mean) and p90 is not None and real_mean > p90),
    }


def _mfe_mae(frame: pd.DataFrame, events: pd.Index, side: str) -> dict[str, Any]:
    entry = frame["open"].shift(-1)
    mfes, maes = [], []
    for loc in frame.index.get_indexer(events):
        if loc < 0 or loc + MFE_HORIZON >= len(frame):
            continue
        ep = float(entry.iloc[loc])
        window = frame.iloc[loc + 1 : loc + MFE_HORIZON + 1]
        if side == "LONG":
            mfe = (float(window["high"].max()) - ep) / ep * 10000.0
            mae = (ep - float(window["low"].min())) / ep * 10000.0
        else:
            mfe = (ep - float(window["low"].min())) / ep * 10000.0
            mae = (float(window["high"].max()) - ep) / ep * 10000.0
        mfes.append(max(0.0, mfe))
        maes.append(max(0.0, mae))
    avg_mfe = float(np.mean(mfes)) if mfes else None
    avg_mae = float(np.mean(maes)) if maes else None
    return {
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "ratio": float(avg_mfe / avg_mae) if avg_mfe is not None and avg_mae and avg_mae > 0 else None,
    }


def _year_stats(frame: pd.DataFrame, events: pd.Index, side: str) -> dict[str, Any]:
    vals = _forward(frame, events, side)
    rows = pd.DataFrame({"ret": vals}, index=vals.index)
    rows["year"] = rows.index.year
    return {
        str(year): {
            "n": int(len(group)),
            "mean_bps": float(group["ret"].mean()),
            "hit_rate": float((group["ret"] > 0).mean()),
        }
        for year, group in rows.groupby("year")
    }


def _cadence(frame: pd.DataFrame, n: int) -> dict[str, Any]:
    days = float((frame.index.max() - frame.index.min()) / pd.Timedelta(days=1))
    per30 = n / days * 30.0 if days > 0 else 0.0
    return {
        "coverage_days": days,
        "events_per_30d": per30,
        "active_frequency_pass": per30 >= MIN_EVENTS_PER_30D,
    }


def evaluate(frame: pd.DataFrame, candidate: Candidate) -> dict[str, Any]:
    sig = candidate.fn(frame)
    events = _events(frame, sig)
    fwd = _forward(frame, events, candidate.side)
    null = _null(frame, sig, candidate.side)
    mm = _mfe_mae(frame, events, candidate.side)
    years = _year_stats(frame, events, candidate.side)
    cad = _cadence(frame, len(events))
    positive_years = sum(1 for v in years.values() if v["n"] >= 10 and v["hit_rate"] > 0.5)
    serious_neg = any(v["n"] >= 10 and v["mean_bps"] < -10 for v in years.values())
    failed: list[str] = []
    if len(events) < MIN_EVENTS:
        failed.append("event_count_below_min")
    if not cad["active_frequency_pass"]:
        failed.append("cadence_below_min")
    if not null["passed"]:
        failed.append("null_failed")
    if mm["ratio"] is None or mm["ratio"] < MIN_MFE_MAE:
        failed.append("mfe_mae_failed")
    if positive_years < 2:
        failed.append("year_hit_rate_failed")
    if serious_neg:
        failed.append("serious_negative_year")
    return {
        "name": candidate.name,
        "side": candidate.side,
        "definition": {
            "trapped_actor": candidate.trapped_actor,
            "pressure_source": candidate.pressure_source,
            "observable_signal": candidate.observable_signal,
            "release_trigger": candidate.release_trigger,
            "trade": candidate.trade,
        },
        "decision": "DEVAM" if not failed else "KILL",
        "failed": failed,
        "events": int(len(events)),
        "cadence": cad,
        "forward_16": {
            "mean_bps": float(fwd.mean()) if len(fwd) else None,
            "median_bps": float(fwd.median()) if len(fwd) else None,
            "hit_rate": float((fwd > 0).mean()) if len(fwd) else None,
        },
        "null": null,
        "mfe_mae": mm,
        "year_stats": years,
    }


def build_report(
    data_dir: str | Path = "data/historical",
    futures_dir: str | Path = "data/futures_context",
    micro_dir: str | Path = "data/microstructure",
) -> dict[str, Any]:
    frame = build_frame(data_dir=data_dir, futures_dir=futures_dir, micro_dir=micro_dir)
    results = [evaluate(frame, candidate) for candidate in candidates()]
    passed = [r["name"] for r in results if r["decision"] == "DEVAM"]
    near_misses = [
        r["name"]
        for r in results
        if r["decision"] == "KILL"
        and r["events"] >= MIN_EVENTS
        and r["null"]["passed"]
        and r["mfe_mae"]["ratio"] is not None
        and r["mfe_mae"]["ratio"] >= MIN_MFE_MAE
    ]
    micro_ready = float(frame["agg_trade_count"].notna().mean()) if len(frame) and "agg_trade_count" in frame else 0.0
    return {
        "schema_version": "forced_flow_edge_discovery_v1",
        "report": "SOL_1H_FORCED_FLOW_EDGE_DISCOVERY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "microstructure_ready_ratio": micro_ready,
            "microstructure_rows": int(frame["agg_trade_count"].notna().sum()) if "agg_trade_count" in frame else 0,
        },
        "gates": {
            "min_events": MIN_EVENTS,
            "min_events_per_30d": MIN_EVENTS_PER_30D,
            "null_runs": NULL_RUNS,
            "horizon": HORIZON,
            "mfe_horizon": MFE_HORIZON,
            "mfe_mae_min": MIN_MFE_MAE,
        },
        "results": results,
        "summary": {
            "passed": passed,
            "killed": [r["name"] for r in results if r["decision"] == "KILL"],
            "near_misses": near_misses,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/forced_flow_edge_discovery_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} | passed={len(report['summary']['passed'])} "
        f"killed={len(report['summary']['killed'])} near_misses={len(report['summary']['near_misses'])}"
    )
    for r in report["results"]:
        ratio = r["mfe_mae"]["ratio"]
        print(
            f"{r['name']}: {r['decision']} | events={r['events']} | "
            f"per30={r['cadence']['events_per_30d']:.2f} | "
            f"real={r['null']['real_mean_bps']:.2f} p90={r['null']['p90']:.2f} | "
            f"mfe/mae={ratio} | failed={','.join(r['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
