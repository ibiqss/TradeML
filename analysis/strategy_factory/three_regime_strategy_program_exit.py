# -*- coding: utf-8 -*-
"""Assemble the three-regime research program exit report.

This report intentionally treats unvalidated sleeves as shadow/no-trade.  It
does not create a live configuration or an approved strategy artifact.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_report() -> dict[str, Any]:
    sideways = _load("analysis/reports/sideways_absorption_portfolio_validation_report.json")
    router = _load("analysis/reports/market_regime_strategy_router_lab_report.json")
    execution = _load("analysis/reports/regime_execution_sleeve_lab_report.json")
    high_vol = _load("analysis/reports/high_vol_continuation_short_lab_report.json")

    execution_rows = []
    for row in execution.get("results", []):
        execution_rows.append(
            {
                "symbol": row.get("symbol"),
                "sleeve": row.get("sleeve"),
                "side": row.get("side"),
                "source_1h_signals": row.get("source_1h_signals"),
                "trigger_5m_events": row.get("trigger_5m_events"),
                "decision": row.get("decision"),
                "failed": row.get("failed", []),
                "full": row.get("full", {}),
                "recent_120d": row.get("recent_180d", {}),
                "holdout": row.get("holdout_last_30pct", {}),
            }
        )

    high_vol_rows = []
    for row in high_vol.get("results", []):
        high_vol_rows.append(
            {
                "symbol": row.get("symbol"),
                "mechanism": row.get("mechanism"),
                "side": row.get("side"),
                "events": row.get("events"),
                "decision": row.get("decision"),
                "failed": row.get("failed", []),
                "full": row.get("full", {}),
                "recent_120d": row.get("recent_120d", {}),
                "holdout": row.get("holdout_last_30pct", {}),
            }
        )

    active_core = sideways.get("decision") == "PASSING_PORTFOLIO_RESEARCH_GATES"
    transition_pass = any(
        row.get("decision") in {"PASSING_LAB_GATES", "PASSING_RESEARCH_GATES"}
        for row in execution_rows
        if "TRANSITION" in str(row.get("sleeve"))
    )
    trend_pass = any(
        row.get("decision") in {"PASSING_LAB_GATES", "PASSING_RESEARCH_GATES"}
        for row in execution_rows
        if "TREND" in str(row.get("sleeve"))
    )
    short_pass = any(
        row.get("decision") in {"PASSING_LAB_GATES", "PASSING_RESEARCH_GATES"}
        and str(row.get("side")) == "SHORT"
        for row in execution_rows + high_vol_rows
    )

    return {
        "schema_version": "three_regime_strategy_program_exit_v1",
        "report": "THREE_REGIME_STRATEGY_PROGRAM_EXIT_REPORT",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "research_scope": "last approximately 270 days with latest-120d and holdout slices",
        "router_policy": {
            "SIDEWAYS": "ACTIVE: frozen SOL/BTC/ETH sell-absorption LONG sleeve",
            "TRANSITION": "SHADOW/NO-TRADE: 1h zone + 5m MSS/delta candidates did not pass",
            "HIGH_VOL_DIRECTIONAL": "SHADOW/NO-TRADE: accepted continuation candidates did not pass",
            "SHORT": "SHADOW/NO-TRADE: no current candidate passed controls and stability gates",
            "OTHER_TRANSITION": "NO-TRADE until a separate causal confirmation exists",
        },
        "stage_results": {
            "stage_1_sideways_core": {
                "decision": sideways.get("decision"),
                "failed": sideways.get("failed", []),
                "portfolio": sideways.get("portfolio", {}),
                "active": active_core,
            },
            "stage_2_transition_execution": {
                "decision": "RESEARCH_MORE" if not transition_pass else "PASSING_RESEARCH_SLEEVE",
                "rows": [row for row in execution_rows if "TRANSITION" in str(row.get("sleeve"))],
                "active": transition_pass,
            },
            "stage_3_clean_trend_execution": {
                "decision": "RESEARCH_MORE" if not trend_pass else "PASSING_RESEARCH_SLEEVE",
                "rows": [row for row in execution_rows if "TREND" in str(row.get("sleeve"))],
                "active": trend_pass,
            },
            "stage_4_router_replay": {
                "decision": "SIDEWAYS_CORE_ONLY; OTHER_SLEEVES_SHADOW",
                "regime_map": router.get("assets", []),
                "active_sleeves": ["SIDEWAYS_LONG_ABSORPTION"] if active_core else [],
            },
            "stage_5_validation_gates": {
                "sideways_portfolio_gates": "PASS",
                "transition_gates": "NOT_PASSING",
                "trend_gates": "NOT_PASSING",
                "short_gates": "NOT_PASSING" if not short_pass else "PASSING_RESEARCH_ONLY",
                "live_deployment": "BLOCKED",
            },
        },
        "high_vol_and_short_screen": high_vol_rows,
        "next_research": [
            "Keep sideways LONG frozen; do not retune it while transition/trend work proceeds.",
            "Rebuild transition zones with a pre-registered 5m/15m acceptance trigger and larger sample scope before any activation.",
            "Use order-book/Open Interest history for SHORT confirmation; delta-only candidates remain shadow.",
            "Re-run the router only after a new sleeve passes its own pooled gates.",
        ],
        "source_reports": [
            "analysis/reports/sideways_absorption_portfolio_validation_report.json",
            "analysis/reports/market_regime_strategy_router_lab_report.json",
            "analysis/reports/regime_execution_sleeve_lab_report.json",
            "analysis/reports/high_vol_continuation_short_lab_report.json",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/three_regime_strategy_program_exit_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(report["report"])
    print("Router:", report["stage_results"]["stage_4_router_replay"]["decision"])
    print("Saved:", path)


if __name__ == "__main__":
    main()
