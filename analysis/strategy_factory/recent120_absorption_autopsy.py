# -*- coding: utf-8 -*-
"""Trade-level autopsy for the latest 120 days of sell-absorption events.

Research-only.  The report explains where the frozen SOL/BTC/ETH absorption
family made and lost money; it does not change the signal or create a strategy.
Forward-return fields are used only for post-mortem labels, never as inputs to
the event signal.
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
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
DELAYS = {"SOL": 4, "BTC": 1, "ETH": 2}
EXIT_BARS = 16
WINDOW_DAYS = 120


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


def _with_regime_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ret96"] = out["close"].pct_change(96)
    path = out["close"].diff().abs().rolling(96, min_periods=96).sum()
    out["efficiency96"] = (out["close"] - out["close"].shift(96)).abs() / path.replace(0.0, np.nan)
    prior_high = out["high"].shift(1).rolling(96, min_periods=96).max()
    prior_low = out["low"].shift(1).rolling(96, min_periods=96).min()
    out["range_width96"] = (prior_high - prior_low) / out["close"]
    out["range_expansion20"] = out["range"] / out["range"].rolling(20, min_periods=5).mean()
    out["ema_gap_bps"] = (out["ema55"] / out["ema200"] - 1.0) * 10000.0
    out["sideways_strict"] = (
        out["efficiency96"].le(0.25)
        & out["range_width96"].le(0.25)
        & out["atr_rank_240"].le(0.75)
    ).fillna(False)
    out["sideways_loose"] = (
        out["efficiency96"].le(0.35)
        & out["range_width96"].le(0.35)
        & out["atr_rank_240"].le(0.85)
    ).fillna(False)
    out["high_volatility"] = out["atr_rank_240"].gt(0.85).fillna(False)
    out["directional"] = (
        out["efficiency96"].gt(0.35) | out["ret96"].abs().gt(0.10)
    ).fillna(False)
    return out


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _event_rows(symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = _with_regime_features(build_asset_frame(symbol))
    delay = DELAYS[symbol]
    base = _absorption_base_long(frame).fillna(False).astype(bool)
    signal = base.shift(delay).fillna(False).astype(bool)
    cfg = EventStudyConfig(horizon=EXIT_BARS, side="LONG", cost_model="dynamic")
    events = event_index(frame, signal, EXIT_BARS)
    pnl = pnl_for_events(frame, events, cfg)
    rows: list[dict[str, Any]] = []
    for event_time, pnl_bps in zip(events[: len(pnl)], pnl):
        event = pd.Timestamp(event_time)
        base_time = event - pd.Timedelta(hours=delay)
        if base_time not in frame.index or event not in frame.index:
            continue
        base_row = frame.loc[base_time]
        event_row = frame.loc[event]
        entry_time = event + pd.Timedelta(hours=1)
        entry_open = _number(frame["open"].get(entry_time))
        future4_time = event + pd.Timedelta(hours=4)
        future4_close = _number(frame["close"].get(future4_time))
        delay_move_bps = None
        if entry_open and _number(base_row.get("close")):
            delay_move_bps = (entry_open / float(base_row["close"]) - 1.0) * 10000.0
        post_entry4_bps = None
        if entry_open and future4_close:
            post_entry4_bps = (future4_close / entry_open - 1.0) * 10000.0
        sell_threshold = _number(base_row.get("sell_p90_10k_240"))
        sell_value = _number(base_row.get("agg_large_sell_quote_10k"))
        sell_ratio = sell_value / sell_threshold if sell_value and sell_threshold else None
        reclaim_levels = {
            "low20": _number(base_row.get("low20_prev")),
            "low50": _number(base_row.get("low50_prev")),
            "prev_day": _number(base_row.get("prev_low")),
        }
        swept_levels = [
            name
            for name, level in reclaim_levels.items()
            if level is not None
            and _number(base_row.get("low")) is not None
            and _number(base_row.get("close")) is not None
            and float(base_row["low"]) < level < float(base_row["close"])
        ]
        tags: list[str] = []
        if bool(event_row.get("high_volatility", False)):
            tags.append("high_volatility")
        if bool(event_row.get("directional", False)):
            tags.append("directional_transition")
        if not bool(event_row.get("sideways_loose", False)):
            tags.append("outside_loose_sideways")
        if _number(base_row.get("close_location")) is not None and float(base_row["close_location"]) < 0.60:
            tags.append("weak_reclaim_close")
        if sell_ratio is not None and sell_ratio < 1.25:
            tags.append("marginal_sell_pressure")
        if delay_move_bps is not None and delay_move_bps > 50.0:
            tags.append("delayed_entry_chase")
        if post_entry4_bps is not None and post_entry4_bps < -50.0:
            tags.append("seller_follow_through")
        if not tags:
            tags.append("no_simple_tag")
        rows.append(
            {
                "symbol": symbol,
                "event_time": event,
                "base_absorption_time": base_time,
                "entry_time": entry_time,
                "pnl_bps": float(pnl_bps),
                "outcome": "WIN" if pnl_bps > 0 else "LOSS" if pnl_bps < 0 else "FLAT",
                "delay_bars": delay,
                "session_at_event": str(event_row.get("session", "")),
                "sideways_strict": bool(event_row.get("sideways_strict", False)),
                "sideways_loose": bool(event_row.get("sideways_loose", False)),
                "high_volatility": bool(event_row.get("high_volatility", False)),
                "directional": bool(event_row.get("directional", False)),
                "atr_rank_240": _number(event_row.get("atr_rank_240")),
                "efficiency96": _number(event_row.get("efficiency96")),
                "range_width96": _number(event_row.get("range_width96")),
                "range_expansion20": _number(event_row.get("range_expansion20")),
                "ret96": _number(event_row.get("ret96")),
                "ema_gap_bps": _number(event_row.get("ema_gap_bps")),
                "base_close_location": _number(base_row.get("close_location")),
                "base_large_delta_ratio_10k": _number(base_row.get("large_delta_ratio_10k")),
                "base_sell_pressure_ratio_to_p90": sell_ratio,
                "swept_levels": swept_levels,
                "delay_move_bps": delay_move_bps,
                "post_entry_4h_bps": post_entry4_bps,
                "diagnostic_tags": tags,
            }
        )
    rows_frame = pd.DataFrame(rows).sort_values("event_time")
    return frame, rows_frame


def _summary(rows: pd.DataFrame) -> dict[str, Any]:
    if rows.empty:
        return summarize_pnl(np.array([], dtype=float))
    return summarize_pnl(rows["pnl_bps"].to_numpy(dtype=float))


def _tag_summary(rows: pd.DataFrame) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for outcome, subset in (("LOSS", rows[rows["pnl_bps"] < 0]), ("WIN", rows[rows["pnl_bps"] > 0])):
        counts: dict[str, int] = {}
        pnl_by_tag: dict[str, float] = {}
        for _, row in subset.iterrows():
            for tag in row["diagnostic_tags"]:
                counts[tag] = counts.get(tag, 0) + 1
                pnl_by_tag[tag] = pnl_by_tag.get(tag, 0.0) + float(row["pnl_bps"])
        output[outcome.lower()] = {
            "event_count": int(len(subset)),
            "tag_counts": counts,
            "pnl_sum_by_tag_bps": pnl_by_tag,
        }
    return output


def _regime_slices(rows: pd.DataFrame) -> dict[str, Any]:
    if rows.empty:
        return {}
    masks = {
        "sideways_loose": rows["sideways_loose"],
        "sideways_strict": rows["sideways_strict"],
        "high_volatility": rows["high_volatility"],
        "directional": rows["directional"],
        "outside_loose_sideways": ~rows["sideways_loose"],
    }
    return {
        name: {"events": int(mask.sum()), "stats": _summary(rows.loc[mask])}
        for name, mask in masks.items()
    }


def _period_stats(frame: pd.DataFrame, rows: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    period = frame.loc[(frame.index >= start) & (frame.index <= end)]
    events = rows.loc[(rows["event_time"] >= start) & (rows["event_time"] <= end)]
    feature_cols = ["atr_rank_240", "efficiency96", "range_width96", "range_expansion20", "rvol20", "ema_gap_bps"]
    feature_summary = {
        col: {
            "median": _number(period[col].median()),
            "p10": _number(period[col].quantile(0.10)),
            "p90": _number(period[col].quantile(0.90)),
        }
        for col in feature_cols
    }
    return {
        "start": start,
        "end": end,
        "hours": int(len(period)),
        "sideways_loose_occupancy": float(period["sideways_loose"].mean()) if len(period) else None,
        "sideways_strict_occupancy": float(period["sideways_strict"].mean()) if len(period) else None,
        "high_volatility_occupancy": float(period["high_volatility"].mean()) if len(period) else None,
        "feature_summary": feature_summary,
        "event_summary": _summary(events),
        "event_regime_slices": _regime_slices(events),
    }


def build_report() -> dict[str, Any]:
    assets: dict[str, Any] = {}
    for symbol in SYMBOLS:
        frame, rows = _event_rows(symbol)
        end = frame.index.max()
        recent_start = end - pd.Timedelta(days=WINDOW_DAYS)
        prior_start = recent_start - pd.Timedelta(days=WINDOW_DAYS)
        recent = rows.loc[rows["event_time"] >= recent_start]
        prior = rows.loc[(rows["event_time"] >= prior_start) & (rows["event_time"] < recent_start)]
        assets[symbol] = {
            "data_end": end,
            "microstructure_end": frame["agg_trade_quote_volume"].last_valid_index(),
            "recent_120d_start": recent_start,
            "recent_120d": {
                "stats": _summary(recent),
                "tag_summary": _tag_summary(recent),
                "regime_slices": _regime_slices(recent),
                "period_environment": _period_stats(frame, recent, recent_start, end),
                "event_rows": recent.to_dict(orient="records"),
            },
            "prior_120d": {
                "stats": _summary(prior),
                "period_environment": _period_stats(frame, prior, prior_start, recent_start - pd.Timedelta(hours=1)),
            },
            "all_events": int(len(rows)),
        }
    return {
        "schema_version": "recent120_absorption_autopsy_v1",
        "report": "SOL_BTC_ETH_RECENT_120D_ABSORPTION_AUTOPSY",
        "generated_at_utc": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "contract": {
            "delays": DELAYS,
            "exit_bars": EXIT_BARS,
            "window_days": WINDOW_DAYS,
            "pnl_after_dynamic_cost": True,
            "forward_fields_are_postmortem_only": True,
        },
        "assets": assets,
        "interpretation": {
            "purpose": "Identify the common failure conditions in the latest 120 days before changing the strategy.",
            "no_automatic_fix": True,
            "sideways_filter_status": "hypothesis_only; requires pre-registered out-of-sample validation",
            "common_failure_hypotheses": [
                "high-volatility/transition events are the dominant loss cluster across the three assets",
                "early-June 2026 contains a shared market-wide sell-follow-through cluster",
                "delayed-entry chase is an additional SOL/BTC failure tag and should be tested separately from regime filtering",
                "the same sideways filter is not yet equally supported across assets: ETH is strongest, SOL is near flat, BTC is too sparse",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/recent120_absorption_autopsy_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | assets={len(report['assets'])}")
    for symbol, item in report["assets"].items():
        stats = item["recent_120d"]["stats"]
        print(
            f"{symbol}: trades={stats['trades']} pnl={stats['total_pnl_bps']} "
            f"PF={stats['profit_factor']} tags={item['recent_120d']['tag_summary']['loss']['tag_counts']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
