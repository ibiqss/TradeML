# -*- coding: utf-8 -*-
"""Research-only candidate lab for high-volatility sideways range reversion.

This is deliberately a separate mechanism from sell-absorption reclaim.  It
requires high realised volatility but low directional efficiency, then trades a
two-sided 96h range sweep/rejection with same-bar aggressive-flow confirmation.
No result is promoted or converted into a blueprint by this module.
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
    cost_summary,
    event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)


SYMBOLS = ("SOL", "BTC", "ETH")
HORIZON_BARS = 8
RANDOM_RUNS = 500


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


def _context(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    path = out["close"].diff().abs().rolling(96, min_periods=96).sum()
    out["efficiency96"] = (out["close"] - out["close"].shift(96)).abs() / path.replace(0.0, np.nan)
    out["range_high96"] = out["high"].shift(1).rolling(96, min_periods=96).max()
    out["range_low96"] = out["low"].shift(1).rolling(96, min_periods=96).min()
    out["high_vol_sideways"] = (
        out["atr_rank_240"].ge(0.85) & out["efficiency96"].le(0.35)
    ).fillna(False)
    out["sell_p90_10k"] = out["agg_large_sell_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    out["buy_p90_10k"] = out["agg_large_buy_quote_10k"].rolling(240, min_periods=120).quantile(0.90).shift(1)
    out["lower_sweep_reclaim"] = (
        out["low"].lt(out["range_low96"])
        & out["close"].gt(out["range_low96"])
        & out["close_location"].ge(0.55)
    )
    out["upper_sweep_reject"] = (
        out["high"].gt(out["range_high96"])
        & out["close"].lt(out["range_high96"])
        & out["close_location"].le(0.45)
    )
    out["long_signal"] = (
        out["high_vol_sideways"]
        & out["lower_sweep_reclaim"]
        & out["agg_large_sell_quote_10k"].gt(out["sell_p90_10k"])
        & out["large_delta_ratio_10k"].lt(-0.03)
    ).fillna(False)
    out["short_signal"] = (
        out["high_vol_sideways"]
        & out["upper_sweep_reject"]
        & out["agg_large_buy_quote_10k"].gt(out["buy_p90_10k"])
        & out["large_delta_ratio_10k"].gt(0.03)
    ).fillna(False)
    return out


def _slices(pnl: pd.Series, frame_end: pd.Timestamp) -> dict[str, Any]:
    ordered = pnl.sort_index()
    if ordered.empty:
        empty = summarize_pnl(np.array([], dtype=float))
        return {"last_270d": empty, "last_120d": empty, "holdout_last_30pct": empty}
    cutoff = ordered.index.min() + (ordered.index.max() - ordered.index.min()) * 0.70
    return {
        "last_270d": summarize_pnl(ordered[ordered.index >= frame_end - pd.Timedelta(days=270)].to_numpy(dtype=float)),
        "last_120d": summarize_pnl(ordered[ordered.index >= frame_end - pd.Timedelta(days=120)].to_numpy(dtype=float)),
        "holdout_last_30pct": summarize_pnl(ordered[ordered.index >= cutoff].to_numpy(dtype=float)),
    }


def _evaluate(frame: pd.DataFrame, signal: pd.Series, side: str) -> dict[str, Any]:
    cfg = EventStudyConfig(
        horizon=HORIZON_BARS,
        side=side,
        cost_model="dynamic",
        random_runs=RANDOM_RUNS,
        random_seed=20260810,
    )
    events = event_index(frame, signal, cfg.horizon)
    pnl_values = pnl_for_events(frame, events, cfg)
    pnl = pd.Series(pnl_values, index=events[: len(pnl_values)], dtype=float)
    real = summarize_pnl(pnl.to_numpy(dtype=float))
    shifted = shifted_controls(frame, signal, cfg)
    randoms = random_controls(frame, signal, cfg)
    better_shifted = [
        key
        for key, value in shifted.items()
        if value.get("total_pnl_bps") is not None
        and real.get("total_pnl_bps") is not None
        and value["total_pnl_bps"] >= real["total_pnl_bps"]
    ]
    random_p90 = randoms.get("total_pnl_bps", {}).get("p90")
    controls_pass = not better_shifted and random_p90 is not None and real.get("total_pnl_bps", 0) > random_p90
    stress = _scenario_stress(pnl)
    wf = _walk_forward(pnl, windows=6)
    mc = _monte_carlo(pnl, runs=500, seed=20260810)
    failed = []
    if real.get("trades", 0) < 80:
        failed.append("events_below_80")
    if real.get("profit_factor") is None or real["profit_factor"] < 1.20:
        failed.append("profit_factor_below_1p20")
    if real.get("total_pnl_bps") is None or real["total_pnl_bps"] <= 0:
        failed.append("full_pnl_not_positive")
    if _slices(pnl, frame.index.max())["last_120d"].get("total_pnl_bps") is None or _slices(pnl, frame.index.max())["last_120d"]["total_pnl_bps"] <= 0:
        failed.append("last_120d_not_positive")
    if _slices(pnl, frame.index.max())["holdout_last_30pct"].get("total_pnl_bps") is None or _slices(pnl, frame.index.max())["holdout_last_30pct"]["total_pnl_bps"] <= 0:
        failed.append("holdout_not_positive")
    if not controls_pass:
        failed.append("shifted_random_controls")
    if stress["status"] != "PASS":
        failed.append("scenario_stress")
    if wf["status"] != "PASS":
        failed.append("walk_forward")
    if mc["status"] != "PASS":
        failed.append("monte_carlo")
    return {
        "side": side,
        "events": int(len(events)),
        "full": real,
        "slices": _slices(pnl, frame.index.max()),
        "cost_model": cost_summary(frame, events, cfg),
        "controls": {
            "pass": controls_pass,
            "better_shifted": better_shifted,
            "random_p90_total_pnl_bps": random_p90,
            "shifted_controls": shifted,
            "random_controls": randoms,
        },
        "walk_forward": wf,
        "scenario_stress": stress,
        "monte_carlo": mc,
        "decision": "RESEARCH_MORE" if failed else "PASSING_LAB_GATES",
        "failed": failed,
    }


def build_report() -> dict[str, Any]:
    assets = []
    for symbol in SYMBOLS:
        frame = _context(build_asset_frame(symbol))
        assets.append(
            {
                "symbol": symbol,
                "data": {
                    "ohlcv_start": frame.index.min(),
                    "ohlcv_end": frame.index.max(),
                    "microstructure_end": frame["agg_trade_quote_volume"].last_valid_index(),
                    "high_vol_sideways_hours": int(frame["high_vol_sideways"].sum()),
                    "high_vol_sideways_occupancy": float(frame["high_vol_sideways"].mean()),
                },
                "long": _evaluate(frame, frame["long_signal"], "LONG"),
                "short": _evaluate(frame, frame["short_signal"], "SHORT"),
            }
        )
    return {
        "schema_version": "high_vol_range_reversion_lab_v1",
        "report": "HIGH_VOLATILITY_SIDEWAYS_RANGE_REVERSION_RESEARCH",
        "generated_at_utc": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism": {
            "description": "In high realised volatility but low directional efficiency, trade a 96h range sweep/rejection back into the range with same-bar aggressive-flow confirmation.",
            "regime": "atr_rank_240 >= 0.85 and efficiency96 <= 0.35",
            "long_trigger": "lower 96h sweep/reclaim + p90 aggressive sell flow + large_delta_ratio_10k < -0.03",
            "short_trigger": "upper 96h sweep/reject + p90 aggressive buy flow + large_delta_ratio_10k > 0.03",
            "entry": "next 1h open",
            "fixed_exit_bars": HORIZON_BARS,
            "selection_policy": "no parameter selection from the report; this is one pre-stated candidate",
        },
        "assets": assets,
        "decision": "RESEARCH_MORE_NOT_BLUEPRINT_READY",
        "open_gates": [
            "standard minimum 80 events must be met per side or by a formally defined portfolio",
            "recent 120d, holdout, walk-forward, controls, stress, and Monte Carlo must pass",
            "candidate has not been tested with raw tick/order-queue replay",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_range_reversion_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | assets={len(report['assets'])}")
    for row in report["assets"]:
        print(
            f"{row['symbol']}: LONG {row['long']['events']} events/{row['long']['full']['profit_factor']} PF; "
            f"SHORT {row['short']['events']} events/{row['short']['full']['profit_factor']} PF"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
