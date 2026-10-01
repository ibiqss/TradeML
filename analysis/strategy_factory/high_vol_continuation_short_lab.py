# -*- coding: utf-8 -*-
"""Current-data research lab for high-vol continuation and new SHORT motifs.

The lab is deliberately small and frozen.  It tests two high-volatility
acceptance continuations and two distinct upper-range SHORT mechanisms:
same-bar buy-absorption rejection and a causal next-bar delta-flip trigger.
No optimizer or live promotion path is included.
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

from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.sideways_absorption_long_short_lab import (  # noqa: E402
    SYMBOLS,
    _evaluate,
    _regime_features,
)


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


def _features(symbol: str) -> pd.DataFrame:
    out = _regime_features(build_asset_frame(symbol))
    out["range_expansion20"] = out["range"] / out["range"].rolling(20, min_periods=5).mean()
    out["large_buy_p90_240"] = out["agg_large_buy_quote_50k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    out["large_sell_p90_240"] = out["agg_large_sell_quote_50k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    out["large_delta3_50k"] = out["large_delta_ratio_50k"].rolling(3, min_periods=3).sum()
    out["large_delta6_50k"] = out["large_delta_ratio_50k"].rolling(6, min_periods=4).sum()
    out["high_vol_directional"] = (
        out["atr_rank_240"].ge(0.85)
        & (out["efficiency96"].ge(0.35) | out["close"].pct_change(96).abs().ge(0.10))
    ).fillna(False)
    out["accepted_up"] = (
        (out["close"] > out["high20_prev"])
        & (out["close_location"] >= 0.65)
        & (out["range_expansion20"] >= 1.05)
    ).fillna(False)
    out["accepted_down"] = (
        (out["close"] < out["low20_prev"])
        & (out["close_location"] <= 0.35)
        & (out["range_expansion20"] >= 1.05)
    ).fillna(False)
    out["upper_sweep_rejection"] = (
        ((out["high"] > out["high20_prev"]) & (out["close"] < out["high20_prev"]))
        | ((out["high"] > out["prev_high"]) & (out["close"] < out["prev_high"]))
    ).fillna(False)
    return out


def _signals(frame: pd.DataFrame) -> dict[str, tuple[pd.Series, str, str]]:
    high_vol = frame["high_vol_directional"]
    long_continuation = (
        high_vol
        & (frame["ema55"] > frame["ema200"])
        & (frame["close"] > frame["ema55"])
        & frame["accepted_up"]
        & (frame["agg_large_buy_quote_50k"] > frame["large_buy_p90_240"])
        & (frame["large_delta_ratio_50k"] > 0.01)
    ).fillna(False)
    short_continuation = (
        high_vol
        & (frame["ema55"] < frame["ema200"])
        & (frame["close"] < frame["ema55"])
        & frame["accepted_down"]
        & (frame["agg_large_sell_quote_50k"] > frame["large_sell_p90_240"])
        & (frame["large_delta_ratio_50k"] < -0.01)
    ).fillna(False)
    same_bar_short = (
        frame["sideways_loose"]
        & (frame["session"] != "Asia")
        & frame["upper_sweep_rejection"]
        & (frame["agg_large_buy_quote_10k"] > frame["agg_large_buy_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1))
        & (frame["large_delta_ratio_10k"] > 0.03)
        & (frame["close_location"] <= 0.45)
    ).fillna(False)
    delta_flip_short = (
        frame["sideways_loose"]
        & frame["upper_sweep_rejection"].shift(1).fillna(False)
        & (frame["large_delta_ratio_10k"] < -0.02)
        & (frame["close"] < frame["low"].shift(1))
        & (frame["close_location"] <= 0.45)
    ).fillna(False)
    return {
        "high_vol_buy_acceptance_long": (long_continuation, "LONG", "high-volatility accepted buy flow continuation"),
        "high_vol_sell_acceptance_short": (short_continuation, "SHORT", "high-volatility accepted sell flow continuation"),
        "sideways_upper_buy_rejection_short": (same_bar_short, "SHORT", "same-bar upper sweep plus aggressive buy rejection"),
        "sideways_upper_delta_flip_short": (delta_flip_short, "SHORT", "upper sweep rejection followed by next-bar negative delta and lower close"),
    }


def build_report() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        frame = _features(symbol)
        for name, (signal, side, mechanism) in _signals(frame).items():
            rows.append(
                {
                    "symbol": symbol,
                    "mechanism": name,
                    "side": side,
                    "description": mechanism,
                    **_evaluate(frame, signal, side=side, name=f"{symbol}_{name}"),
                }
            )
    return {
        "schema_version": "high_vol_continuation_short_lab_v1",
        "report": "CURRENT_HIGH_VOL_CONTINUATION_AND_SHORT_RESEARCH",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "data_contract": {
            "symbols": list(SYMBOLS),
            "timeframe": "1h closed signal -> next 1h open -> fixed 16h exit",
            "high_vol_directional": "atr_rank_240 >= .85 and efficiency96 >= .35 or abs(return96) >= 10%",
            "order_book_history": False,
            "open_interest_history": False,
        },
        "results": rows,
        "summary": {
            "passing_research_rows": [
                {"symbol": row["symbol"], "mechanism": row["mechanism"]}
                for row in rows
                if row["decision"] == "PASSING_RESEARCH_GATES"
            ],
            "warning": "A row with positive recent PnL but failed controls/Monte Carlo remains RESEARCH_MORE.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_continuation_short_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for row in report["results"]:
        print(
            f"{row['symbol']} {row['mechanism']}: {row['decision']} "
            f"n={row['events']} full={row['full']['total_pnl_bps']} "
            f"recent120={row['recent_120d']['total_pnl_bps']} PF={row['full']['profit_factor']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
