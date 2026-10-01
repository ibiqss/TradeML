# -*- coding: utf-8 -*-
"""Cross-asset validation for frozen SOL sniper motifs on BTC and ETH.

The goal is not to assume transferability. It applies the same microstructure
motifs to SOL/BTC/ETH and compares whether the edge is asset-specific or
structural.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    cost_summary,
    event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
    year_stats,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
RANDOM_RUNS = 500


@dataclass(frozen=True)
class AssetMotif:
    name: str
    side: str
    fixed_exit_bars: int
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _rolling_rank(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=max(20, window // 2)).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1],
        raw=False,
    )


def build_asset_frame(symbol: str, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure") -> pd.DataFrame:
    symbol_key = f"{symbol.upper()}USDT"
    frame = _load(Path(data_dir) / f"{symbol_key}_1h.parquet")
    micro = _load(Path(micro_dir) / f"{symbol_key}_aggtrades_1h.parquet")
    micro_cols = [
        "agg_trade_quote_volume",
        "agg_large_buy_quote_10k",
        "agg_large_sell_quote_10k",
        "agg_large_delta_quote_10k",
        "agg_large_buy_quote_50k",
        "agg_large_sell_quote_50k",
        "agg_large_delta_quote_50k",
    ]
    frame = frame.join(micro[micro_cols], how="left")

    prev_close = frame["close"].shift(1)
    tr = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - prev_close).abs(),
            (frame["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    frame["atr14"] = tr.rolling(14, min_periods=14).mean()
    frame["atr_rank_240"] = _rolling_rank(frame["atr14"] / frame["close"], 240)
    frame["ema55"] = frame["close"].ewm(span=55, adjust=False, min_periods=55).mean()
    frame["ema200"] = frame["close"].ewm(span=200, adjust=False, min_periods=200).mean()
    frame["range"] = (frame["high"] - frame["low"]).replace(0.0, np.nan)
    frame["close_location"] = ((frame["close"] - frame["low"]) / frame["range"]).clip(0, 1).fillna(0.5)
    frame["rvol20"] = _safe_div(frame["volume"], frame["volume"].rolling(20, min_periods=5).mean()).fillna(0.0)
    frame["low20_prev"] = frame["low"].rolling(20, min_periods=20).min().shift(1)
    frame["high20_prev"] = frame["high"].rolling(20, min_periods=20).max().shift(1)
    frame["low50_prev"] = frame["low"].rolling(50, min_periods=50).min().shift(1)
    frame["date"] = frame.index.date
    prev = frame.groupby("date").agg(prev_low=("low", "min"), prev_high=("high", "max")).shift(1)
    frame = frame.join(prev, on="date")
    frame["hour"] = frame.index.hour
    frame["session"] = np.select([frame["hour"] < 8, frame["hour"] < 16], ["Asia", "Europe"], default="US")

    notional = frame["agg_trade_quote_volume"]
    frame["large_delta_ratio_10k"] = _safe_div(frame["agg_large_delta_quote_10k"], notional).clip(-1.0, 1.0)
    frame["large_delta_ratio_50k"] = _safe_div(frame["agg_large_delta_quote_50k"], notional).clip(-1.0, 1.0)
    frame["large_sell_p95_240"] = frame["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    frame["large_buy_p95_240"] = frame["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.95).shift(1)
    frame["sell_p90_10k_240"] = frame["agg_large_sell_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    return frame


def motifs() -> list[AssetMotif]:
    return [
        AssetMotif(
            name="compression_breakdown_large_sell_acceptance_short",
            side="SHORT",
            fixed_exit_bars=24,
            description="Low-volatility compression breakdown confirmed by 50k sell acceptance",
            fn=lambda f: (f.atr_rank_240 < 0.35)
            & (f.close < f.low20_prev)
            & (f.range / f.range.rolling(20, min_periods=5).mean() > 1.2)
            & ((f.agg_large_sell_quote_50k > f.large_sell_p95_240) | (f.large_delta_ratio_50k < -0.02))
            & (f.close_location <= 0.45),
        ),
        AssetMotif(
            name="sell_absorption_reclaim_long_europe_us",
            side="LONG",
            fixed_exit_bars=16,
            description="10k sell pressure sweeps 20h/50h/prev-day liquidity and reclaims outside Asia",
            fn=lambda f: (f.session != "Asia")
            & (f.agg_large_sell_quote_10k > f.sell_p90_10k_240)
            & (f.large_delta_ratio_10k < -0.03)
            & (
                ((f.low < f.low20_prev) & (f.close > f.low20_prev))
                | ((f.low < f.low50_prev) & (f.close > f.low50_prev))
                | ((f.low < f.prev_low) & (f.close > f.prev_low))
            )
            & (f.close_location >= 0.55),
        ),
    ]


def _classify(real: dict[str, Any], randoms: dict[str, Any], shifted: dict[str, Any]) -> tuple[str, list[str]]:
    failed = []
    if real["trades"] < 80:
        failed.append("trades_below_80")
    if real["profit_factor"] is None or real["profit_factor"] < 1.2:
        failed.append("pf_below_1p2")
    if real["total_pnl_bps"] is None or real["total_pnl_bps"] <= 0:
        failed.append("pnl_not_positive")
    p90 = randoms.get("total_pnl_bps", {}).get("p90")
    if p90 is None or real["total_pnl_bps"] <= p90:
        failed.append("random_p90_not_beaten")
    competitive = [
        item for item in shifted.values() if item.get("total_pnl_bps") is not None and item["total_pnl_bps"] >= real["total_pnl_bps"]
    ]
    if len(competitive) > 1:
        failed.append("shifted_controls_competitive")
    if not failed:
        return "CROSS_ASSET_CONFIRMED_RESEARCH_ONLY", []
    if real["total_pnl_bps"] and real["total_pnl_bps"] > 0 and real["profit_factor"] and real["profit_factor"] >= 1.2:
        return "RESEARCH_MORE", failed
    return "KILL", failed


def validate(symbol: str, motif: AssetMotif) -> dict[str, Any]:
    frame = build_asset_frame(symbol)
    signal = motif.fn(frame)
    cfg = EventStudyConfig(horizon=motif.fixed_exit_bars, side=motif.side, cost_model="dynamic", random_runs=RANDOM_RUNS)
    events = event_index(frame, signal, cfg.horizon)
    real = summarize_pnl(pnl_for_events(frame, events, cfg))
    randoms = random_controls(frame, signal, cfg)
    shifted = shifted_controls(frame, signal, cfg)
    decision, failed = _classify(real, randoms, shifted)
    return {
        "symbol": symbol,
        "motif": motif.name,
        "side": motif.side,
        "fixed_exit_bars": motif.fixed_exit_bars,
        "description": motif.description,
        "data": {
            "rows": int(len(frame)),
            "micro_ready_ratio": float(frame["agg_trade_quote_volume"].notna().mean()),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
        },
        "cost_model": cost_summary(frame, events, cfg),
        "events": int(len(events)),
        "real": real,
        "random_controls": randoms,
        "shifted_controls": shifted,
        "year_stats": year_stats(frame, events, cfg),
        "decision": decision,
        "failed": failed,
    }


def build_report() -> dict[str, Any]:
    results = [validate(symbol, motif) for symbol in SYMBOLS for motif in motifs()]
    grouped: dict[str, dict[str, str]] = {}
    for row in results:
        grouped.setdefault(row["motif"], {})[row["symbol"]] = row["decision"]
    return {
        "schema_version": "cross_asset_sniper_validation_v1",
        "report": "SOL_BTC_ETH_1H_CROSS_ASSET_SNIPER_VALIDATION",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(SYMBOLS),
        "results": results,
        "summary": grouped,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/cross_asset_sniper_validation_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])}")
    for row in report["results"]:
        print(
            f"{row['symbol']} {row['motif']}: {row['decision']} | events={row['events']} "
            f"PF={row['real']['profit_factor']} pnl={row['real']['total_pnl_bps']} failed={','.join(row['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
