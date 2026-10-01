# -*- coding: utf-8 -*-
"""Portfolio-level gate for selected high-return sleeve candidates."""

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

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.high_return_batch_scanner_2026 import (  # noqa: E402
    CONTROL_SHIFTS,
    RANDOM_RUNS,
)
from analysis.strategy_factory.high_return_sleeve_dedup_2026 import (  # noqa: E402
    build_report as build_sleeve_report,
    combined_single_slot_ledger,
    summarize_overlay_ledger,
)


SLEEVE_DEDUP_REPORT = ROOT / "analysis" / "reports" / "high_return_sleeve_dedup_2026_report.json"
MIN_RETURN_PCT = 200.0
MAX_DD_PCT = 40.0
MAX_MC_P95_DD_PCT = 55.0
MIN_TRADES = 30


def load_sleeve_state() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    report, _ = build_sleeve_report()
    # build_report returns the in-memory sleeve ledger objects only internally,
    # so rebuild them once and attach IDs from the generated report order.
    from analysis.strategy_factory.high_return_sleeve_dedup_2026 import (
        FINALIST_LEDGER,
        FINALIST_REPORT,
        REPAIR_REPORT,
        deduplicate_sleeves,
        load_original_pass_sleeves,
        load_repair_pass_sleeves,
    )

    sleeves = load_original_pass_sleeves(FINALIST_REPORT, FINALIST_LEDGER)
    sleeves.extend(load_repair_pass_sleeves(REPAIR_REPORT))
    unique = deduplicate_sleeves(sleeves)
    sleeve_map = {}
    for i, sleeve in enumerate(unique, start=1):
        sleeve_id = f"SLEEVE_{i:02d}"
        sleeve["sleeve_id"] = sleeve_id
        sleeve_map[sleeve_id] = sleeve
    return report, sleeve_map


def candidate_sets() -> dict[str, list[str]]:
    return {
        "CANDIDATE_SINGLE_SLEEVE_01": ["SLEEVE_01"],
        "CANDIDATE_BEST_SUBSET_SLEEVE_02_07": ["SLEEVE_02", "SLEEVE_07"],
        "CANDIDATE_LOWER_DD_SUBSET_SLEEVE_05_07": ["SLEEVE_05", "SLEEVE_07"],
    }


def _drawdown_from_returns(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return 0.0
    equity = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(equity)
    return float(np.max((peak - equity) / peak) * 100.0)


def monte_carlo_drawdown(ledger: pd.DataFrame, *, runs: int = 1000, seed: int = 20260708) -> dict[str, Any]:
    returns = pd.to_numeric(ledger["portfolio_return_pct"], errors="coerce").dropna().to_numpy(dtype=float) / 100.0
    if not len(returns):
        return {"runs": 0, "max_drawdown_pct": {}}
    rng = np.random.default_rng(seed)
    values = [_drawdown_from_returns(rng.permutation(returns)) for _ in range(runs)]
    series = pd.Series(values)
    return {
        "runs": int(runs),
        "seed": int(seed),
        "max_drawdown_pct": {
            "p50": float(series.quantile(0.50)),
            "p90": float(series.quantile(0.90)),
            "p95": float(series.quantile(0.95)),
            "max": float(series.max()),
        },
    }


def calendar_summary(ledger: pd.DataFrame) -> dict[str, Any]:
    if ledger.empty:
        return {}
    entry = pd.to_datetime(ledger["entry_time"])
    periods = {
        "q1": (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")),
        "q2": (pd.Timestamp("2026-04-01"), pd.Timestamp("2026-07-01")),
        "q3_to_date": (pd.Timestamp("2026-07-01"), pd.Timestamp.max),
    }
    out = {}
    for name, (start, end) in periods.items():
        out[name] = summarize_overlay_ledger(ledger.loc[(entry >= start) & (entry < end)].copy())
    return out


def summarize_candidate(candidate_id: str, sleeve_ids: list[str], sleeve_map: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], pd.DataFrame]:
    sleeves = [sleeve_map[sleeve_id] for sleeve_id in sleeve_ids]
    ledger = combined_single_slot_ledger(sleeves)
    summary = summarize_overlay_ledger(ledger)
    summary["calendar"] = calendar_summary(ledger)
    summary["monte_carlo_order_risk"] = monte_carlo_drawdown(ledger)
    summary["sleeves"] = sleeve_ids
    summary["candidate_id"] = candidate_id
    return summary, ledger


def shifted_diagnostic(
    candidate_id: str,
    sleeve_ids: list[str],
    sleeve_map: dict[str, dict[str, Any]],
    real_return: float,
) -> dict[str, Any]:
    rows = {}
    better = []
    for shift in CONTROL_SHIFTS:
        shifted_sleeves = []
        for sleeve_id in sleeve_ids:
            sleeve = sleeve_map[sleeve_id]
            shifted = dict(sleeve)
            ledger = sleeve["ledger"].copy()
            shifted_ledger = ledger.copy()
            shifted_ledger["entry_time"] = pd.to_datetime(shifted_ledger["entry_time"]) + pd.Timedelta(hours=shift)
            shifted_ledger["exit_time"] = pd.to_datetime(shifted_ledger["exit_time"]) + pd.Timedelta(hours=shift)
            shifted["ledger"] = shifted_ledger[shifted_ledger["entry_time"] >= pd.Timestamp("2026-01-01")]
            shifted_sleeves.append(shifted)
        ledger = combined_single_slot_ledger(shifted_sleeves)
        summary = summarize_overlay_ledger(ledger)
        rows[str(shift)] = {
            "trades": summary["trades"],
            "compounded_return_pct": summary["compounded_return_pct"],
            "max_drawdown_pct": summary["max_drawdown_pct"],
            "profit_factor": summary["profit_factor"],
        }
        if summary["compounded_return_pct"] >= real_return:
            better.append(str(shift))
    return {
        "status": "DIAGNOSTIC_ONLY_NOT_A_HARD_GATE",
        "better_or_equal_shifted": better,
        "shifted": rows,
        "note": (
            "Diagnostic only. This shifts already-filled sleeve ledgers and does not recompute causal fills, "
            "so it must not be used as a portfolio hard gate. Sleeve-level shifted controls remain the signal identity evidence."
        ),
    }


def random_order_diagnostic(ledger: pd.DataFrame, *, runs: int = RANDOM_RUNS, seed: int = 20260708) -> dict[str, Any]:
    if ledger.empty:
        return {"status": "DIAGNOSTIC_ONLY_NOT_A_HARD_GATE", "runs": 0, "return_pct": {}}
    rng = np.random.default_rng(seed)
    returns = pd.to_numeric(ledger["portfolio_return_pct"], errors="coerce").dropna().to_numpy(dtype=float) / 100.0
    random_returns = []
    for _ in range(runs):
        sampled = rng.permutation(returns)
        random_returns.append(float((np.prod(1.0 + sampled) - 1.0) * 100.0))
    series = pd.Series(random_returns)
    return {
        "status": "DIAGNOSTIC_ONLY_NOT_A_HARD_GATE",
        "runs": int(runs),
        "seed": int(seed),
        "model": (
            "Order permutation of accepted portfolio trade returns. Compounded return is order-invariant, "
            "so use this for drawdown/path intuition only; MC drawdown is the hard path-risk gate."
        ),
        "return_pct": {
            "p50": float(series.quantile(0.50)),
            "p90": float(series.quantile(0.90)),
            "p95": float(series.quantile(0.95)),
            "max": float(series.max()),
        },
    }


def classify(summary: dict[str, Any]) -> tuple[str, list[str]]:
    failed = []
    calendar = summary.get("calendar", {})
    mc_p95 = summary.get("monte_carlo_order_risk", {}).get("max_drawdown_pct", {}).get("p95", 999.0)
    if summary["trades"] < MIN_TRADES:
        failed.append("trades_lt_min")
    if summary["compounded_return_pct"] < MIN_RETURN_PCT:
        failed.append("return_below_200")
    if summary["max_drawdown_pct"] > MAX_DD_PCT:
        failed.append("drawdown_gt_40")
    if mc_p95 > MAX_MC_P95_DD_PCT:
        failed.append("mc_p95_drawdown_gt_55")
    if calendar.get("q1", {}).get("compounded_return_pct", 0.0) <= 0.0:
        failed.append("q1_not_positive")
    if calendar.get("q2", {}).get("compounded_return_pct", 0.0) <= 0.0:
        failed.append("q2_not_positive")
    decision = "PORTFOLIO_INCUBATION_READY_RESEARCH_ONLY" if not failed else "PORTFOLIO_RESEARCH_MORE"
    return decision, failed


def build_report(*, random_runs: int = RANDOM_RUNS) -> tuple[dict[str, Any], pd.DataFrame]:
    sleeve_report, sleeve_map = load_sleeve_state()
    results = []
    ledgers = []
    for candidate_id, sleeve_ids in candidate_sets().items():
        summary, ledger = summarize_candidate(candidate_id, sleeve_ids, sleeve_map)
        shifted = shifted_diagnostic(candidate_id, sleeve_ids, sleeve_map, summary["compounded_return_pct"])
        randoms = random_order_diagnostic(ledger, runs=random_runs)
        decision, failed = classify(summary)
        row = {
            "candidate_id": candidate_id,
            "sleeves": sleeve_ids,
            "decision": decision,
            "failed_gates": failed,
            "summary": summary,
            "shifted_diagnostic": shifted,
            "random_order_diagnostic": randoms,
        }
        results.append(row)
        tagged = ledger.copy()
        tagged["portfolio_candidate_id"] = candidate_id
        tagged["portfolio_decision"] = decision
        ledgers.append(tagged)
    results.sort(
        key=lambda row: (
            row["decision"] == "PORTFOLIO_INCUBATION_READY_RESEARCH_ONLY",
            row["summary"]["compounded_return_pct"],
            -row["summary"]["max_drawdown_pct"],
        ),
        reverse=True,
    )
    pass_rows = [row for row in results if row["decision"] == "PORTFOLIO_INCUBATION_READY_RESEARCH_ONLY"]
    ledger_out = pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()
    return (
        {
            "schema_version": "high_return_portfolio_gate_2026_v1",
            "report": "HIGH_RETURN_PORTFOLIO_GATE_2026",
            "research_only": True,
            "live_promotion": False,
            "strategy_candidate_generation": False,
            "inputs": {
                "sleeve_dedup_report": str(SLEEVE_DEDUP_REPORT.relative_to(ROOT)),
            },
            "gate_contract": {
                "min_return_pct": MIN_RETURN_PCT,
                "max_drawdown_pct": MAX_DD_PCT,
                "max_mc_p95_drawdown_pct": MAX_MC_P95_DD_PCT,
                "min_trades": MIN_TRADES,
                "requires_q1_q2_positive": True,
                "requires_sleeve_level_shifted_and_random_pass": True,
                "portfolio_shifted_ledger_check": "diagnostic_only_not_hard_gate",
                "portfolio_random_order_return_check": "diagnostic_only_not_hard_gate",
            },
            "summary": {
                "candidates_tested": len(results),
                "incubation_ready": len(pass_rows),
                "research_more": len(results) - len(pass_rows),
                "best_candidate": results[0]["candidate_id"] if results else None,
                "best_decision": results[0]["decision"] if results else None,
            },
            "candidates": results,
            "incubation_ready_candidates": pass_rows,
            "limitations": [
                "Portfolio random order return is order-invariant and therefore diagnostic only; MC drawdown is the hard path-risk gate.",
                "Portfolio shifted ledger checks are diagnostic only because fills are inherited; sleeve-level shifted/null controls are the signal identity evidence.",
                "Sleeve-level timestamp/null controls remain the primary evidence for signal identity.",
                "This report is research-only; live requires shadow incubation and exact execution/liquidation checks.",
            ],
        },
        ledger_out,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    parser.add_argument("--save", default="analysis/reports/high_return_portfolio_gate_2026_report.json")
    parser.add_argument("--save-ledger", default="analysis/reports/high_return_portfolio_gate_2026_ledger.parquet")
    args = parser.parse_args()
    report, ledger = build_report(random_runs=args.random_runs)
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    ledger_path = ROOT / args.save_ledger
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(ledger_path, index=False)
    print(
        f"{report['report']} tested={report['summary']['candidates_tested']} "
        f"ready={report['summary']['incubation_ready']} best={report['summary']['best_candidate']}"
    )
    print(f"Saved: {save}")
    print(f"Ledger: {ledger_path}")


if __name__ == "__main__":
    main()
