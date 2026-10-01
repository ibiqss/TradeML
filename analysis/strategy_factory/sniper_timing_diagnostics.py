# -*- coding: utf-8 -*-
"""Causal timing diagnostics for sniper motifs with shifted-control weakness.

Shifted controls showed two different issues:
- compression SHORT is late if entered only after the formal breakdown.
- absorption LONG may need delayed confirmation after the reclaim.

This study tests only causal timing variants. Negative shifts are not reused as
signals; instead compression precursor states are defined from information
available on the decision bar.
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

from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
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
class TimingVariant:
    name: str
    family: str
    side: str
    exit_bars: int
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _range_expansion(frame: pd.DataFrame) -> pd.Series:
    return frame["range"] / frame["range"].rolling(20, min_periods=5).mean()


def _compression_formal_short(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame.atr_rank_240 < 0.35)
        & (frame.close < frame.low20_prev)
        & (_range_expansion(frame) > 1.2)
        & ((frame.agg_large_sell_quote_50k > frame.large_sell_p95_240) | (frame.large_delta_ratio_50k < -0.02))
        & (frame.close_location <= 0.45)
    )


def _compression_precursor_short(frame: pd.DataFrame) -> pd.Series:
    near_low = (frame.close - frame.low20_prev) / frame.close <= 0.006
    return (
        (frame.atr_rank_240 < 0.35)
        & near_low
        & (frame.close > frame.low20_prev)
        & ((frame.agg_large_sell_quote_50k > frame.large_sell_p95_240) | (frame.large_delta_ratio_50k < -0.02))
        & (frame.close_location <= 0.55)
    )


def _compression_acceptance_early_short(frame: pd.DataFrame) -> pd.Series:
    near_or_break = ((frame.close - frame.low20_prev) / frame.close <= 0.003) | (frame.close < frame.low20_prev)
    return (
        (frame.atr_rank_240 < 0.35)
        & near_or_break
        & (_range_expansion(frame) > 1.0)
        & (frame.large_delta_ratio_50k < -0.02)
        & (frame.close_location <= 0.50)
    )


def _absorption_base_long(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame.session != "Asia")
        & (frame.agg_large_sell_quote_10k > frame.sell_p90_10k_240)
        & (frame.large_delta_ratio_10k < -0.03)
        & (
            ((frame.low < frame.low20_prev) & (frame.close > frame.low20_prev))
            | ((frame.low < frame.low50_prev) & (frame.close > frame.low50_prev))
            | ((frame.low < frame.prev_low) & (frame.close > frame.prev_low))
        )
        & (frame.close_location >= 0.55)
    )


def _delayed(signal: pd.Series, bars: int) -> pd.Series:
    return signal.shift(bars).fillna(False).astype(bool)


def _delayed_with_confirmation(frame: pd.DataFrame, bars: int) -> pd.Series:
    base = _delayed(_absorption_base_long(frame), bars)
    reclaim_low = frame[["low20_prev", "low50_prev", "prev_low"]].max(axis=1)
    return base & (frame.close > reclaim_low) & (frame.close_location >= 0.45)


def variants() -> list[TimingVariant]:
    return [
        TimingVariant(
            "compression_formal_short_fixed24",
            "compression_short",
            "SHORT",
            24,
            "Original formal breakdown trigger, fixed 24h exit",
            _compression_formal_short,
        ),
        TimingVariant(
            "compression_precursor_near_low_short_fixed24",
            "compression_short",
            "SHORT",
            24,
            "Causal precursor: compression near prior 20h low with large sell pressure before close loses low",
            _compression_precursor_short,
        ),
        TimingVariant(
            "compression_acceptance_early_short_fixed24",
            "compression_short",
            "SHORT",
            24,
            "Early acceptance: near/below prior low, range expands mildly, large delta already negative",
            _compression_acceptance_early_short,
        ),
        TimingVariant(
            "absorption_base_long_fixed16",
            "absorption_long",
            "LONG",
            16,
            "Original outside-Asia absorption reclaim, fixed 16h exit",
            _absorption_base_long,
        ),
        TimingVariant(
            "absorption_delay_1h_long_fixed16",
            "absorption_long",
            "LONG",
            16,
            "Enter 1h after absorption event",
            lambda f: _delayed(_absorption_base_long(f), 1),
        ),
        TimingVariant(
            "absorption_delay_2h_long_fixed16",
            "absorption_long",
            "LONG",
            16,
            "Enter 2h after absorption event",
            lambda f: _delayed(_absorption_base_long(f), 2),
        ),
        TimingVariant(
            "absorption_delay_4h_long_fixed16",
            "absorption_long",
            "LONG",
            16,
            "Enter 4h after absorption event",
            lambda f: _delayed(_absorption_base_long(f), 4),
        ),
        TimingVariant(
            "absorption_delay_2h_confirmed_long_fixed16",
            "absorption_long",
            "LONG",
            16,
            "Enter 2h later only if reclaim still holds",
            lambda f: _delayed_with_confirmation(f, 2),
        ),
        TimingVariant(
            "absorption_delay_4h_confirmed_long_fixed16",
            "absorption_long",
            "LONG",
            16,
            "Enter 4h later only if reclaim still holds",
            lambda f: _delayed_with_confirmation(f, 4),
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
    better_shifted = [
        item for item in shifted.values() if item.get("total_pnl_bps") is not None and item["total_pnl_bps"] >= real["total_pnl_bps"]
    ]
    if len(better_shifted) > 1:
        failed.append("shifted_controls_competitive")
    if not failed:
        return "TIMING_VALIDATED_RESEARCH_ONLY", []
    if real["total_pnl_bps"] and real["total_pnl_bps"] > 0 and real["profit_factor"] and real["profit_factor"] >= 1.2:
        return "RESEARCH_MORE_TIMING_WEAKNESS", failed
    return "KILL", failed


def validate(symbol: str, variant: TimingVariant) -> dict[str, Any]:
    frame = build_asset_frame(symbol)
    signal = variant.fn(frame)
    cfg = EventStudyConfig(horizon=variant.exit_bars, side=variant.side, cost_model="dynamic", random_runs=RANDOM_RUNS)
    events = event_index(frame, signal, cfg.horizon)
    real = summarize_pnl(pnl_for_events(frame, events, cfg))
    randoms = random_controls(frame, signal, cfg)
    shifted = shifted_controls(frame, signal, cfg)
    decision, failed = _classify(real, randoms, shifted)
    return {
        "symbol": symbol,
        "variant": variant.name,
        "family": variant.family,
        "side": variant.side,
        "exit_bars": variant.exit_bars,
        "description": variant.description,
        "events": int(len(events)),
        "cost_model": cost_summary(frame, events, cfg),
        "real": real,
        "random_controls": randoms,
        "shifted_controls": shifted,
        "year_stats": year_stats(frame, events, cfg),
        "decision": decision,
        "failed": failed,
    }


def build_report() -> dict[str, Any]:
    rows = [validate(symbol, variant) for symbol in SYMBOLS for variant in variants()]
    best_by_symbol_family: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = f"{row['symbol']}::{row['family']}"
        current = best_by_symbol_family.get(key)
        score = row["real"].get("total_pnl_bps") or -10**12
        if current is None or score > (current["real"].get("total_pnl_bps") or -10**12):
            best_by_symbol_family[key] = row
    return {
        "schema_version": "sniper_timing_diagnostics_v1",
        "report": "SOL_BTC_ETH_1H_SNIPER_TIMING_DIAGNOSTICS",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(SYMBOLS),
        "results": rows,
        "summary": {
            "validated": [r["variant"] for r in rows if r["decision"] == "TIMING_VALIDATED_RESEARCH_ONLY"],
            "best_by_symbol_family": {
                key: {
                    "variant": row["variant"],
                    "decision": row["decision"],
                    "events": row["events"],
                    "pf": row["real"]["profit_factor"],
                    "pnl": row["real"]["total_pnl_bps"],
                    "failed": row["failed"],
                }
                for key, row in best_by_symbol_family.items()
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/sniper_timing_diagnostics_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])} validated={len(report['summary']['validated'])}")
    for key, row in report["summary"]["best_by_symbol_family"].items():
        print(
            f"{key}: {row['variant']} | {row['decision']} | events={row['events']} "
            f"PF={row['pf']} pnl={row['pnl']} failed={','.join(row['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
