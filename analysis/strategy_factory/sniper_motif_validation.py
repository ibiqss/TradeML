# -*- coding: utf-8 -*-
"""Validation harness for frozen SOLUSDT 1h sniper motifs.

This is a harsher identity test, not a strategy promotion script. It compares
each frozen motif against shifted and random controls under the same fixed-time
exit contract.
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

from analysis.strategy_factory.absorption_context_filter_study import (  # noqa: E402
    base_signal as absorption_base_signal,
    build_frame as absorption_frame,
)
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    DEFAULT_SHIFT_BARS,
    EventStudyConfig,
    cost_summary,
    event_index,
    pnl_for_events,
    random_controls,
    recent_stats,
    shifted_controls,
    summarize_pnl,
    year_stats,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.micro_confirmed_edge_discovery import (  # noqa: E402
    _add_session_levels,
    build_frame as micro_frame,
    candidates as micro_candidates,
)


RANDOM_RUNS = 500
SHIFT_BARS = DEFAULT_SHIFT_BARS
TOTAL_COST_BPS = 20.0
MIN_TRADES = 80
MIN_PF = 1.20
MIN_RANDOM_PCTL = 0.90


@dataclass(frozen=True)
class Motif:
    name: str
    side: str
    fixed_exit_bars: int
    frame_builder: Callable[[], pd.DataFrame]
    signal_builder: Callable[[pd.DataFrame], pd.Series]
    mechanism: str


def motifs() -> list[Motif]:
    def compression_signal(frame: pd.DataFrame) -> pd.Series:
        candidate = next(c for c in micro_candidates() if c.name == "compression_breakdown_large_sell_acceptance_short")
        return candidate.fn(frame)

    def absorption_europe_us_signal(frame: pd.DataFrame) -> pd.Series:
        return absorption_base_signal(frame) & (frame["session"] != "Asia")

    return [
        Motif(
            name="micro_compression_breakdown_short_fixed16",
            side="SHORT",
            fixed_exit_bars=16,
            frame_builder=lambda: _add_session_levels(micro_frame()),
            signal_builder=compression_signal,
            mechanism="low-vol compression breaks down with large sell acceptance",
        ),
        Motif(
            name="absorption_sell_reclaim_long_europe_us_fixed16",
            side="LONG",
            fixed_exit_bars=16,
            frame_builder=absorption_frame,
            signal_builder=absorption_europe_us_signal,
            mechanism="10k sell pressure sweeps liquidity then reclaims outside Asia",
        ),
    ]


def _classify(real: dict[str, Any], shifted: dict[str, Any], randoms: dict[str, Any]) -> tuple[str, list[str]]:
    failed: list[str] = []
    if real["trades"] < MIN_TRADES:
        failed.append("trades_below_min")
    if real["profit_factor"] is None or real["profit_factor"] < MIN_PF:
        failed.append("pf_below_min")
    if real["total_pnl_bps"] is None or real["total_pnl_bps"] <= 0:
        failed.append("pnl_not_positive")
    random_p90 = randoms.get("total_pnl_bps", {}).get("p90")
    if random_p90 is None or real["total_pnl_bps"] <= random_p90:
        failed.append("random_p90_not_beaten")
    shifted_totals = [
        item["total_pnl_bps"]
        for item in shifted.values()
        if item.get("total_pnl_bps") is not None
    ]
    better_shifted = sum(1 for value in shifted_totals if value >= real["total_pnl_bps"])
    if better_shifted > 1:
        failed.append("shifted_controls_competitive")
    if not failed:
        return "VALIDATION_READY_RESEARCH_ONLY", []
    if real["total_pnl_bps"] and real["total_pnl_bps"] > 0 and real["profit_factor"] and real["profit_factor"] >= 1.2:
        return "RESEARCH_MORE_CONTROL_WEAKNESS", failed
    return "KILL_OR_ARCHIVE", failed


def validate_motif(motif: Motif, *, cost_model: str = "dynamic") -> dict[str, Any]:
    frame = motif.frame_builder()
    signal = motif.signal_builder(frame)
    config = EventStudyConfig(
        horizon=motif.fixed_exit_bars,
        side=motif.side,
        cost_model=cost_model,
        random_runs=RANDOM_RUNS,
        shift_bars=SHIFT_BARS,
        fixed_cost_bps=TOTAL_COST_BPS,
    )
    events = event_index(frame, signal, motif.fixed_exit_bars)
    real = summarize_pnl(pnl_for_events(frame, events, config))
    shifted = shifted_controls(frame, signal, config)
    randoms = random_controls(frame, signal, config)
    decision, failed = _classify(real, shifted, randoms)
    return {
        "name": motif.name,
        "side": motif.side,
        "mechanism": motif.mechanism,
        "fixed_exit_bars": motif.fixed_exit_bars,
        "contract": f"entry_next_open_fixed_time_exit_{cost_model}_cost",
        "cost_model": cost_summary(frame, events, config),
        "real": real,
        "shifted_controls": shifted,
        "random_controls": randoms,
        "year_stats": year_stats(frame, events, config),
        "recent_stats": recent_stats(frame, events, config),
        "decision": decision,
        "failed": failed,
    }


def build_report() -> dict[str, Any]:
    results = [validate_motif(motif, cost_model="dynamic") for motif in motifs()]
    fixed20_reference = [validate_motif(motif, cost_model="fixed20") for motif in motifs()]
    return {
        "schema_version": "sniper_motif_validation_v1",
        "report": "SOL_1H_SNIPER_MOTIF_VALIDATION",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "controls": {
            "shift_bars": list(SHIFT_BARS),
            "random_runs": RANDOM_RUNS,
            "min_trades": MIN_TRADES,
            "min_pf": MIN_PF,
            "random_threshold": f"p{int(MIN_RANDOM_PCTL * 100)}",
        },
        "results": results,
        "fixed20_reference": fixed20_reference,
        "summary": {
            "validation_ready": [r["name"] for r in results if r["decision"] == "VALIDATION_READY_RESEARCH_ONLY"],
            "research_more": [r["name"] for r in results if r["decision"] == "RESEARCH_MORE_CONTROL_WEAKNESS"],
            "killed": [r["name"] for r in results if r["decision"] == "KILL_OR_ARCHIVE"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/sniper_motif_validation_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} | ready={len(report['summary']['validation_ready'])} "
        f"research_more={len(report['summary']['research_more'])} killed={len(report['summary']['killed'])}"
    )
    for result in report["results"]:
        real = result["real"]
        random_p90 = result["random_controls"].get("total_pnl_bps", {}).get("p90")
        print(
            f"{result['name']}: {result['decision']} | trades={real['trades']} "
            f"PF={real['profit_factor']} pnl={real['total_pnl_bps']} random_p90={random_p90} "
            f"failed={','.join(result['failed'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
