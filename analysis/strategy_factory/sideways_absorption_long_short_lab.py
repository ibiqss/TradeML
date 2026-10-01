# -*- coding: utf-8 -*-
"""Pre-registered sideways absorption LONG/SHORT research lab.

This is a research-only comparison of:

* the frozen sell-absorption reclaim LONG;
* an upper-range failed-close SHORT (the existing, non-symmetric short idea);
* a genuinely symmetric buy-absorption rejection SHORT.

The sideways masks are causal and fixed before this run:
``loose = efficiency96 <= .35, range_width96 <= .35, atr_rank240 <= .85``
and ``strict = .25, .25, .75``.  No live configuration or blueprint is
created by this module.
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

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
HORIZON = 16
RANDOM_RUNS = 250
MC_RUNS = 500
FROZEN_LONG_DELAYS = {"SOL": 4, "BTC": 1, "ETH": 2}


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _greedy_non_overlapping(events: pd.Index, horizon: int) -> pd.Index:
    kept: list[pd.Timestamp] = []
    last_exit: pd.Timestamp | None = None
    for raw in events:
        timestamp = pd.Timestamp(raw)
        if last_exit is not None and timestamp <= last_exit:
            continue
        kept.append(timestamp)
        last_exit = timestamp + pd.Timedelta(hours=int(horizon))
    return pd.DatetimeIndex(kept)


def _regime_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    path = out["close"].diff().abs().rolling(96, min_periods=96).sum()
    out["efficiency96"] = (out["close"] - out["close"].shift(96)).abs() / path.replace(0.0, np.nan)
    prior_high = out["high"].shift(1).rolling(96, min_periods=96).max()
    prior_low = out["low"].shift(1).rolling(96, min_periods=96).min()
    out["range_width96"] = (prior_high - prior_low) / out["close"]
    out["sideways_loose"] = (
        out["efficiency96"].le(0.35)
        & out["range_width96"].le(0.35)
        & out["atr_rank_240"].le(0.85)
    ).fillna(False)
    out["sideways_strict"] = (
        out["efficiency96"].le(0.25)
        & out["range_width96"].le(0.25)
        & out["atr_rank_240"].le(0.75)
    ).fillna(False)
    return out


def _short_signals(frame: pd.DataFrame) -> dict[str, pd.Series]:
    out = frame.copy()
    out["high50_prev"] = out["high"].rolling(50, min_periods=50).max().shift(1)
    out["buy_p90_10k_240"] = out["agg_large_buy_quote_10k"].rolling(
        240, min_periods=120
    ).quantile(0.90).shift(1)
    upper_mid = (out["high20_prev"] + out["low20_prev"]) / 2.0
    upper_distance = (out["close"] - upper_mid) / out["atr14"].replace(0.0, np.nan)
    range_expansion = out["range"] / out["range"].rolling(20, min_periods=5).mean()
    accepted_down = (
        (out["close"] < out["low20_prev"])
        & (out["close_location"] <= 0.35)
        & (range_expansion >= 1.05)
    )
    upper_rejection = (
        (~accepted_down)
        & (upper_distance >= 1.0)
        & (out["close_location"] <= 0.35)
    )
    sweep_rejection = (
        ((out["high"] > out["high20_prev"]) & (out["close"] < out["high20_prev"]))
        | ((out["high"] > out["high50_prev"]) & (out["close"] < out["high50_prev"]))
        | ((out["high"] > out["prev_high"]) & (out["close"] < out["prev_high"]))
    )
    symmetric = (
        (out["session"] != "Asia")
        & (out["agg_large_buy_quote_10k"] > out["buy_p90_10k_240"])
        & (out["large_delta_ratio_10k"] > 0.03)
        & sweep_rejection
        & (out["close_location"] <= 0.45)
    )
    return {
        "upper_range_weak_close_short": upper_rejection,
        "buy_absorption_rejection_short": symmetric,
    }


def _periods(pnl: pd.Series, frame: pd.DataFrame) -> dict[str, Any]:
    end = frame.index.max()
    holdout_start = frame.index.min() + (end - frame.index.min()) * 0.70
    recent_start = end - pd.Timedelta(days=120)
    return {
        "full": summarize_pnl(pnl.to_numpy(dtype=float)),
        "recent_120d": summarize_pnl(pnl[pnl.index >= recent_start].to_numpy(dtype=float)),
        "holdout_last_30pct": summarize_pnl(pnl[pnl.index >= holdout_start].to_numpy(dtype=float)),
    }


def _evaluate(frame: pd.DataFrame, signal: pd.Series, *, side: str, name: str) -> dict[str, Any]:
    signal = signal.reindex(frame.index).fillna(False).astype(bool)
    cfg = EventStudyConfig(
        horizon=HORIZON,
        side=side,
        cost_model="dynamic",
        random_runs=RANDOM_RUNS,
        random_seed=20260810,
    )
    events = _greedy_non_overlapping(event_index(frame, signal, HORIZON), HORIZON)
    pnl_values = pnl_for_events(frame, events, cfg)
    events = events[: len(pnl_values)]
    pnl = pd.Series(pnl_values, index=events, dtype=float)
    periods = _periods(pnl, frame)
    real_total = periods["full"].get("total_pnl_bps")
    randoms = random_controls(frame, signal, cfg)
    shifted = shifted_controls(frame, signal, cfg)
    better_shifted = [
        key
        for key, value in shifted.items()
        if real_total is not None
        and value.get("total_pnl_bps") is not None
        and value["total_pnl_bps"] >= real_total
    ]
    random_p90 = randoms.get("total_pnl_bps", {}).get("p90")
    wf = _walk_forward(pnl, windows=6)
    mc = _monte_carlo(pnl, runs=MC_RUNS, seed=20260810)
    stress = _scenario_stress(pnl)
    failed: list[str] = []
    if periods["full"]["trades"] < 80:
        failed.append("trades_below_80")
    if periods["full"]["profit_factor"] is None or periods["full"]["profit_factor"] < 1.20:
        failed.append("profit_factor_below_1p20")
    if real_total is None or real_total <= 0:
        failed.append("full_not_positive")
    if periods["recent_120d"]["total_pnl_bps"] is None or periods["recent_120d"]["total_pnl_bps"] <= 0:
        failed.append("recent120_not_positive")
    if periods["holdout_last_30pct"]["total_pnl_bps"] is None or periods["holdout_last_30pct"]["total_pnl_bps"] <= 0:
        failed.append("holdout_not_positive")
    if random_p90 is None or real_total <= random_p90:
        failed.append("random_p90_not_beaten")
    if better_shifted:
        failed.append("shifted_control_competitive")
    if wf["status"] != "PASS":
        failed.append("walk_forward")
    if mc["status"] != "PASS":
        failed.append("monte_carlo")
    if stress["status"] != "PASS":
        failed.append("cost_stress")
    return {
        "name": name,
        "side": side,
        "horizon_bars": HORIZON,
        "events": int(len(events)),
        **periods,
        "random_controls": randoms,
        "shifted_controls": shifted,
        "better_shifted": better_shifted,
        "walk_forward": wf,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "pnl_series": [
            {"timestamp": timestamp.isoformat(), "pnl_bps": float(value)}
            for timestamp, value in pnl.items()
        ],
        "failed": failed,
        "decision": "PASSING_RESEARCH_GATES" if not failed else "RESEARCH_MORE",
    }


def build_report() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = _regime_features(build_asset_frame(symbol))
        long_base = _absorption_base_long(frame)
        short_bases = _short_signals(frame)
        masks = {
            "loose": frame["sideways_loose"],
            "strict": frame["sideways_strict"],
        }
        long_delay = FROZEN_LONG_DELAYS[symbol]
        for regime_name, mask in masks.items():
            long_signal = long_base.shift(long_delay).fillna(False) & mask
            rows.append(
                {
                    "symbol": symbol,
                    "regime": regime_name,
                    "mechanism": "sell_absorption_reclaim",
                    "delay_bars": long_delay,
                    **_evaluate(frame, long_signal, side="LONG", name=f"{symbol}_long_{regime_name}"),
                }
            )
            for short_name, short_base in short_bases.items():
                short_signal = short_base & mask
                rows.append(
                    {
                        "symbol": symbol,
                        "regime": regime_name,
                        "mechanism": short_name,
                        "delay_bars": 0,
                        **_evaluate(frame, short_signal, side="SHORT", name=f"{symbol}_{short_name}_{regime_name}"),
                    }
                )
    portfolio_summary: dict[str, Any] = {}
    for regime_name in ("loose", "strict"):
        for mechanism in ("sell_absorption_reclaim", "upper_range_weak_close_short", "buy_absorption_rejection_short"):
            selected = [
                row for row in rows
                if row["regime"] == regime_name and row["mechanism"] == mechanism
            ]
            points: list[dict[str, Any]] = []
            for row in selected:
                points.extend(row["pnl_series"])
            if not points:
                continue
            pooled = (
                pd.DataFrame(points)
                .assign(timestamp=lambda x: pd.to_datetime(x["timestamp"]))
                .groupby("timestamp")["pnl_bps"]
                .sum()
                .sort_index()
            )
            stats = summarize_pnl(pooled.to_numpy(dtype=float))
            recent_start = pooled.index.max() - pd.Timedelta(days=120)
            holdout_start = pooled.index.min() + (pooled.index.max() - pooled.index.min()) * 0.70
            portfolio_summary[f"{regime_name}::{mechanism}"] = {
                "symbols": [row["symbol"] for row in selected],
                "full": stats,
                "recent_120d": summarize_pnl(pooled[pooled.index >= recent_start].to_numpy(dtype=float)),
                "holdout_last_30pct": summarize_pnl(pooled[pooled.index >= holdout_start].to_numpy(dtype=float)),
                "monte_carlo": _monte_carlo(pooled, runs=MC_RUNS, seed=20260810),
                "scenario_stress": _scenario_stress(pooled),
            }

    return {
        "schema_version": "sideways_absorption_long_short_lab_v1",
        "report": "SIDEWAYS_ABSORPTION_LONG_SHORT_EXIT_REPORT",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data_contract": {
            "symbols": list(SYMBOLS),
            "timeframe": "1h closed candle -> next 1h open -> fixed 16h exit",
            "sideways_loose": "efficiency96 <= .35, range_width96 <= .35, atr_rank_240 <= .85",
            "sideways_strict": "efficiency96 <= .25, range_width96 <= .25, atr_rank_240 <= .75",
            "open_interest_history": False,
            "raw_orderbook_replay": False,
        },
        "frozen_long_delays": FROZEN_LONG_DELAYS,
        "results": rows,
        "portfolio_summary": portfolio_summary,
        "summary": {
            "passing_rows": [
                {"symbol": row["symbol"], "regime": row["regime"], "mechanism": row["mechanism"]}
                for row in rows
                if row["decision"] == "PASSING_RESEARCH_GATES"
            ],
            "short_interpretation": "A symmetric buy-absorption SHORT is not assumed to be valid; upper-range rejection is evaluated as a separate mechanism.",
        },
        "interpretation": [
            "A sideways mask is a regime filter, not proof that the underlying signal is tradable.",
            "The minimum-80-trade gate is reported per asset; passing fewer events are still research-only.",
            "No OI condition was tested because historical OI is absent from the workspace.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/sideways_absorption_long_short_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for row in report["results"]:
        full = row["full"]
        recent = row["recent_120d"]
        print(
            f"{row['symbol']} {row['mechanism']} {row['regime']}: {row['decision']} "
            f"n={row['events']} full={full['total_pnl_bps']} pf={full['profit_factor']} "
            f"recent120={recent['total_pnl_bps']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
