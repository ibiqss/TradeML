# -*- coding: utf-8 -*-
"""Research-only inventory of regime-specific mechanism evidence.

This module deliberately does not backtest, retune, create a blueprint, or
touch the shadow/live registry.  Its job is to answer a narrower question:
which regime/mechanism/side/timeframe cells already have evidence, and which
cells are only assumptions or underpowered observations?

The audit is intentionally conservative.  A positive number in a historical
report is not promoted to ``PASS`` here unless the source itself declares a
research status.  ``observed_positive`` means only that the source contains a
positive result; it is not a validation decision.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "analysis" / "reports"


# Expected cells are a research map, not a list of strategies to run.  The
# directional cells are kept separate from sideways/high-vol because the
# project is looking for conditional mechanisms, not one universal alpha.
EXPECTED_CELLS = [
    {"regime": "sideways_balance", "mechanism": "lower_sweep_sell_absorption_reclaim", "side": "LONG", "primary_timeframe": "1h"},
    {"regime": "sideways_balance", "mechanism": "upper_failed_auction_flow_rejection", "side": "SHORT", "primary_timeframe": "1h"},
    {"regime": "high_volatility", "mechanism": "impulse_pullback_reclaim", "side": "LONG", "primary_timeframe": "1h"},
    {"regime": "high_volatility", "mechanism": "sweep_flow_failure", "side": "SHORT", "primary_timeframe": "1h"},
    {"regime": "directional_trend", "mechanism": "continuation_acceptance", "side": "LONG", "primary_timeframe": "1h"},
    {"regime": "directional_trend", "mechanism": "continuation_acceptance", "side": "SHORT", "primary_timeframe": "1h"},
    {"regime": "cross_asset_dislocation", "mechanism": "relative_strength_failure_or_recovery", "side": "LONG", "primary_timeframe": "1h"},
    {"regime": "cross_asset_dislocation", "mechanism": "relative_strength_failure_or_recovery", "side": "SHORT", "primary_timeframe": "1h"},
]


SOURCE_CATALOG = [
    {
        "source_id": "registry_sideways_long",
        "path": "shadow_paper_candidate_registry.json",
        "regime": "sideways_balance",
        "mechanism": "lower_sweep_sell_absorption_reclaim",
        "side": "LONG",
        "primary_timeframe": "1h",
        "kind": "registry_candidate",
        "candidate_id": "SIDEWAYS_LONG_SELL_SWEEP_DELAY2_H16",
    },
    {
        "source_id": "registry_sideways_short",
        "path": "shadow_paper_candidate_registry.json",
        "regime": "sideways_balance",
        "mechanism": "upper_failed_auction_flow_rejection",
        "side": "SHORT",
        "primary_timeframe": "1h",
        "kind": "registry_candidate",
        "candidate_id": "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48",
    },
    {
        "source_id": "sideways_short_common_730d_expansion",
        "path": "sideways_short_upper_flow_confirm_1h_730d_v1.json",
        "regime": "sideways_balance",
        "mechanism": "upper_failed_auction_flow_rejection",
        "side": "SHORT",
        "primary_timeframe": "1h",
        "kind": "expanded_replay",
    },
    {
        "source_id": "registry_high_vol_long",
        "path": "shadow_paper_candidate_registry.json",
        "regime": "high_volatility",
        "mechanism": "impulse_pullback_reclaim",
        "side": "LONG",
        "primary_timeframe": "1h",
        "kind": "registry_candidate",
        "candidate_id": "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120",
    },
    {
        "source_id": "registry_high_vol_short",
        "path": "shadow_paper_candidate_registry.json",
        "regime": "high_volatility",
        "mechanism": "sweep_flow_failure",
        "side": "SHORT",
        "primary_timeframe": "1h",
        "kind": "registry_candidate",
        "candidate_id": "HIGH_VOL_SHORT_SWEEP_FLOW_SOFT_5M_H576",
    },
    {
        "source_id": "high_vol_short_mechanism_separation_block",
        "path": "high_vol_short_1h_mechanism_separation_review_v1.json",
        "regime": "high_volatility",
        "mechanism": "sweep_flow_failure",
        "side": "SHORT",
        "primary_timeframe": "1h",
        "kind": "mechanism_review_blocked",
    },
    {
        "source_id": "sideways_long_grid",
        "path": "sideways_long_sell_sweep_delay2_10x_exit_grid.json",
        "regime": "sideways_balance",
        "mechanism": "lower_sweep_sell_absorption_reclaim",
        "side": "LONG",
        "primary_timeframe": "1h",
        "kind": "frozen_exit_grid",
    },
    {
        "source_id": "sideways_absorption_engine_parity",
        "path": "sideways_absorption_5m_independent_backtests.json",
        "regime": "sideways_balance",
        "mechanism": "lower_sweep_sell_absorption_reclaim",
        "side": "LONG",
        "primary_timeframe": "1h",
        "kind": "engine_parity",
    },
    {
        "source_id": "balance_state_robustness",
        "path": "balance_state_robustness_lab_1h_730d_v1.json",
        "regime": "sideways_balance",
        "mechanism": "upper_failed_auction_flow_rejection",
        "side": "SHORT",
        "primary_timeframe": "1h",
        "kind": "mechanism_scan",
    },
    {
        "source_id": "balance_failed_auction_timing",
        "path": "balance_failed_auction_timing_lab_1h_730d_v1.json",
        "regime": "sideways_balance",
        "mechanism": "upper_failed_auction_flow_rejection",
        "side": "SHORT",
        "primary_timeframe": "1h",
        "kind": "mechanism_scan",
    },
    {
        "source_id": "high_vol_cross_asset_scan",
        "path": "high_vol_cross_asset_confirmation_scan.json",
        "regime": "high_volatility",
        "mechanism": "sweep_flow_failure",
        "side": "SHORT",
        "primary_timeframe": "1h",
        "kind": "mechanism_scan",
    },
    {
        "source_id": "high_vol_long_continuation_scan",
        "path": "high_vol_long_continuation_scan.json",
        "regime": "high_volatility",
        "mechanism": "impulse_pullback_reclaim",
        "side": "LONG",
        "primary_timeframe": "1h",
        "kind": "mechanism_scan",
    },
    {
        "source_id": "trend_continuation_context_v4",
        "path": "trend_continuation_context_lab_1h_730d_v4.json",
        "regime": "directional_trend",
        "mechanism": "continuation_acceptance",
        "side": "BOTH",
        "primary_timeframe": "1h",
        "kind": "context_scan",
    },
    {
        "source_id": "generic_continuation_negative_control",
        "path": "enhanced_trader_alpha_mechanism_lab_1h_730d_v3.json",
        "regime": "all_regimes",
        "mechanism": "unconditional_family_baseline",
        "side": "BOTH",
        "primary_timeframe": "1h",
        "kind": "negative_control",
    },
    {
        "source_id": "generic_flow_price_impact_kill",
        "path": "flow_price_impact_state_transition_1h_730d_v1.json",
        "regime": "all_regimes",
        "mechanism": "flow_price_impact_transition",
        "side": "BOTH",
        "primary_timeframe": "1h",
        "kind": "negative_control",
    },
    {
        "source_id": "generic_balance_absorption_kill",
        "path": "balance_absorption_edge_life_1h_730d_v1.json",
        "regime": "all_regimes",
        "mechanism": "unconditional_balance_absorption",
        "side": "LONG",
        "primary_timeframe": "1h",
        "kind": "negative_control",
    },
    {
        "source_id": "relative_strength_pair_scan",
        "path": "relative_strength_pair_lab_1h_730d_fast_v1.json",
        "regime": "cross_asset_dislocation",
        "mechanism": "relative_strength_failure_or_recovery",
        "side": "BOTH",
        "primary_timeframe": "1h",
        "kind": "mechanism_scan",
    },
    {
        "source_id": "workbench_eth_relative_strength_2026",
        "path": "event_sweep_pullback_workbench_1h_report.json",
        "regime": "cross_asset_dislocation",
        "mechanism": "relative_strength_failure_or_recovery",
        "side": "SHORT",
        "primary_timeframe": "1h",
        "kind": "workbench_blocked",
        "candidate_id": "eth_relative_strength_failure_short_2026",
    },
    {
        "source_id": "workbench_sol_absorption_2026",
        "path": "event_sweep_pullback_workbench_1h_report.json",
        "regime": "sideways_balance",
        "mechanism": "lower_sweep_sell_absorption_reclaim",
        "side": "LONG",
        "primary_timeframe": "1h",
        "kind": "workbench_blocked",
        "candidate_id": "sol_sell_absorption_reclaim_long_2026",
    },
]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result else None


def _positive_count(rows: Iterable[dict[str, Any]], *keys: str) -> int:
    count = 0
    for row in rows:
        value = next((row.get(key) for key in keys if key in row), None)
        number = _number(value)
        if number is not None and number > 0:
            count += 1
    return count


def _ranking_summary(payload: dict[str, Any]) -> dict[str, Any]:
    rankings = payload.get("rankings")
    if not isinstance(rankings, list):
        return {"ranking_count": 0}
    pf_values: list[float] = []
    eligible = []
    positive_holdout = 0
    positive_recent = 0
    control_pass = 0
    for row in rankings:
        if not isinstance(row, dict):
            continue
        pf = _number(row.get("mean_profit_factor"))
        if pf is not None:
            pf_values.append(pf)
        if row.get("portfolio_research_candidate") or row.get("portfolio_eligible") or row.get("research_lead"):
            eligible.append({k: row.get(k) for k in row if k in {
                "variant", "signal", "event_spec", "side", "horizon_bars", "horizon_hours",
                "mean_profit_factor", "full_net_bps", "net_20bps", "holdout_net_20bps",
                "holdout_positive_symbols", "recent_positive_symbols", "control_pass_symbols",
                "portfolio_research_candidate", "portfolio_eligible", "research_lead",
            }})
        positive_holdout += 1 if _number(row.get("holdout_net_20bps")) is not None and _number(row.get("holdout_net_20bps")) > 0 else 0
        positive_recent += 1 if _number(row.get("recent_net_20bps")) is not None and _number(row.get("recent_net_20bps")) > 0 else 0
        control_pass += 1 if row.get("control_pass_symbols", 0) and _number(row.get("control_pass_symbols")) > 0 else 0
    return {
        "ranking_count": len(rankings),
        "max_mean_profit_factor": max(pf_values) if pf_values else None,
        "eligible_rows": eligible[:20],
        "eligible_count": len(eligible),
        "rows_with_positive_holdout": positive_holdout,
        "rows_with_positive_recent": positive_recent,
        "rows_with_control_pass": control_pass,
    }


def _registry_rows(payload: dict[str, Any], source: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in payload.get("candidates", []):
        if candidate.get("candidate_id") != source.get("candidate_id"):
            continue
        summary = candidate.get("research_summary", {})
        rows.append({
            "symbol_scope": candidate.get("research_summary", {}).get("symbols", ["BTC", "ETH", "SOL"]),
            "timeframe_observed": candidate.get("paper_component", "").split("::")[-2] if "::" in candidate.get("paper_component", "") else candidate.get("timeframe"),
            "status": candidate.get("validation_status", "UNKNOWN"),
            "candidate_status": candidate.get("status"),
            "trades": summary.get("trades"),
            "profit_factor": summary.get("profit_factor"),
            "net_bps": summary.get("net_pnl_bps"),
            "recent_net_bps": summary.get("recent_120d_pnl_bps"),
            "holdout_net_bps": summary.get("holdout_pnl_bps"),
            "stress_net_bps": summary.get("stress30_pnl_bps"),
            "max_dd_bps": summary.get("max_dd_bps"),
            "caveat": candidate.get("research_caveat"),
        })
    return rows


def _source_evidence(source: dict[str, Any], registry_payload: dict[str, Any]) -> dict[str, Any]:
    path = REPORTS / source["path"]
    base = {k: source[k] for k in source if k not in {"path", "candidate_id"}}
    base["source_path"] = str(path.relative_to(ROOT))
    base["exists"] = path.exists()
    if not path.exists():
        base["status"] = "MISSING_SOURCE"
        return base
    if source["kind"] == "registry_candidate":
        rows = _registry_rows(registry_payload, source)
        base["observations"] = rows
        base["status"] = rows[0].get("status", "UNKNOWN") if rows else "CANDIDATE_NOT_FOUND"
        return base
    payload = _load_json(path)
    base["promotion_status"] = payload.get("promotion_status") if isinstance(payload, dict) else None
    if isinstance(payload, dict):
        base["date_window"] = payload.get("date_window") or payload.get("date_windows")
        base["timeframe_declared"] = payload.get("timeframe") or payload.get("timeframes") or payload.get("primary_timeframe")
        base["ranking_summary"] = _ranking_summary(payload)
        if isinstance(payload.get("decision"), str):
            base["decision"] = payload["decision"]
        if isinstance(payload.get("summary"), dict):
            base["summary"] = payload["summary"]
        if source["kind"] == "engine_parity":
            results = payload.get("results", [])
            base["observations"] = [
                {
                    "symbol": row.get("symbol"),
                    "events": row.get("events"),
                    "base_pf": row.get("vectorbt_base", {}).get("profit_factor"),
                    "base_net_bps": row.get("vectorbt_base", {}).get("total_pnl_bps"),
                    "stress_pf": row.get("vectorbt_stress", {}).get("profit_factor"),
                    "stress_net_bps": row.get("vectorbt_stress", {}).get("total_pnl_bps"),
                }
                for row in results if isinstance(row, dict)
            ]
        if source["kind"] == "frozen_exit_grid":
            selected = payload.get("selected")
            if isinstance(selected, dict):
                base["observations"] = [{
                    "selected_horizon": selected.get("horizon"),
                    "selected_stop_atr": selected.get("stop_atr"),
                    "selected_target_rr": selected.get("target_rr"),
                    "full": selected.get("full"),
                    "recent_120d": selected.get("recent_120d"),
                    "holdout": selected.get("holdout_54d") or selected.get("holdout"),
                    "stress": selected.get("stress_30bps"),
                    "gates": selected.get("gates"),
                }]
        if source["kind"] == "workbench_blocked":
            matches = [
                row for row in payload.get("evaluations", [])
                if isinstance(row, dict) and row.get("id") == source.get("candidate_id")
            ]
            base["observations"] = matches
            if matches:
                base["status"] = str(matches[0].get("decision", "UNKNOWN"))
                base["blocked_reason"] = matches[0].get("reason")
                base["mechanism_review_status"] = matches[0].get("mechanism_review_status")
            else:
                base["status"] = "CANDIDATE_NOT_FOUND"
        if source["kind"] == "mechanism_review_blocked":
            base["status"] = "BLOCKED_NO_MECHANISM_SEPARATION"
            base["decision"] = payload.get("decision", "BLOCK_NEW_BLUEPRINT")
            base["reason_codes"] = payload.get("reason_codes", [])
            base["council_unanimous"] = bool(payload.get("council", {}).get("unanimous"))
            base["next_action"] = payload.get("next_action")
    if source["kind"] == "negative_control":
        base["status"] = "NEGATIVE_CONTROL"
    elif source["kind"] == "expanded_replay":
        base["status"] = str(payload.get("decision", "UNKNOWN"))
        base["kill_reasons"] = payload.get("kill_reasons", [])
    elif source["kind"] == "workbench_blocked" and base.get("observations"):
        base["status"] = str(base["observations"][0].get("decision", "UNKNOWN"))
    elif source["kind"] == "mechanism_review_blocked":
        base["status"] = "BLOCKED_NO_MECHANISM_SEPARATION"
    else:
        base["status"] = "OBSERVED_POSITIVE_OR_MIXED"
    return base


def _cell_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (row["regime"], row["mechanism"], row["side"])


def build_audit() -> dict[str, Any]:
    registry_path = REPORTS / "shadow_paper_candidate_registry.json"
    registry = _load_json(registry_path) if registry_path.exists() else {}
    evidence = [_source_evidence(source, registry) for source in SOURCE_CATALOG]
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in evidence:
        grouped[_cell_key(row)].append(row)

    matrix: list[dict[str, Any]] = []
    for cell in EXPECTED_CELLS:
        key = (cell["regime"], cell["mechanism"], cell["side"])
        rows = grouped.get(key, []) + grouped.get((cell["regime"], cell["mechanism"], "BOTH"), [])
        source_ids = [row["source_id"] for row in rows]
        statuses = [str(row.get("status", "UNKNOWN")) for row in rows]
        observed_1h = any(row.get("primary_timeframe") == "1h" and row.get("exists") for row in rows)
        registry_statuses = [row.get("observations", [{}])[0].get("status") for row in rows if row.get("kind") == "registry_candidate" and row.get("observations")]
        if any(status == "KILL" for status in statuses):
            evidence_grade = "expanded_research_killed"
        elif any(status == "BLOCKED" or status.startswith("BLOCKED_") for status in statuses):
            evidence_grade = "mechanism_review_or_workbench_blocked"
        elif any(status == "PASS" for status in registry_statuses):
            evidence_grade = "registry_observed_pass_but_not_live"
        elif rows:
            evidence_grade = "observed_requires_research_read"
        else:
            evidence_grade = "untested_or_unmapped"
        matrix.append({
            **cell,
            "source_count": len(rows),
            "source_ids": source_ids,
            "observed_1h_source": observed_1h,
            "registry_statuses": registry_statuses,
            "evidence_grade": evidence_grade,
            "interpretation": (
                "Evidence exists; do not retune from this audit."
                if rows else
                "No mapped evidence; this is a coverage gap, not alpha evidence."
            ),
        })

    return {
        "schema_version": "regime_mechanism_coverage_audit_v1",
        "research_only": True,
        "live_promotion": False,
        "active_registry_mutated": False,
        "scope": {
            "symbols": ["BTC", "ETH", "SOL"],
            "primary_timeframe": "1h",
            "execution_timeframe": "5m_only_after_1h_setup",
            "window_policy": "existing_report_windows_are_preserved; no new backtest in this audit",
        },
        "source_catalog_count": len(SOURCE_CATALOG),
        "evidence": evidence,
        "coverage_matrix": matrix,
        "negative_controls": [
            row["source_id"] for row in evidence if row.get("kind") == "negative_control"
        ],
        "decision": "COUNCIL_REVIEW_REQUIRED_BEFORE_NEW_BLUEPRINT",
        "next_action": "Use the matrix to select one missing or underpowered regime-specific mechanism; do not invent a regime-independent baseline.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        default="analysis/reports/regime_mechanism_coverage_audit_1h_730d_v1.json",
        help="research-only output path",
    )
    args = parser.parse_args()
    output = ROOT / args.save
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build_audit(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "source_catalog_count": len(SOURCE_CATALOG),
        "matrix_cells": len(EXPECTED_CELLS),
        "decision": "COUNCIL_REVIEW_REQUIRED_BEFORE_NEW_BLUEPRINT",
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
