# -*- coding: utf-8 -*-
"""Loss autopsy for 2026 high-return batch finalists.

This module is intentionally diagnostic. It can suggest simple repair
hypotheses, but it does not approve strategies or create live configs.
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

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.high_return_batch_scanner_2026 import DD_LIMIT_PCT, TARGET_RETURN_PCT  # noqa: E402
from analysis.strategy_factory.high_return_batch_scanner_2026 import overlay_universe  # noqa: E402
from analysis.strategy_factory.leveraged_rotation_risk_hardening import apply_overlay, summarize_overlay  # noqa: E402
from analysis.strategy_factory.pure_long_spot_perp_target_search import frame_for  # noqa: E402


DEFAULT_REPORT = ROOT / "analysis" / "reports" / "high_return_batch_scanner_2026_finalist_batch_report.json"
DEFAULT_LEDGER = ROOT / "analysis" / "reports" / "high_return_batch_scanner_2026_finalist_batch_ledger.parquet"
CONTEXT_COLUMNS = (
    "close",
    "taker_buy_ratio",
    "delta_ratio",
    "close_location",
    "rvol20",
    "atr_rank_240",
    "premium_z96",
    "funding_rate_bps",
    "spot_perp_large_spread_z96",
    "spot_perp_delta_spread_z96",
    "perp_large_delta_ratio_50k",
    "spot_large_delta_ratio_50k",
)


def session_label(ts: pd.Timestamp) -> str:
    hour = int(pd.Timestamp(ts).hour)
    if hour < 8:
        return "Asia"
    if hour < 16:
        return "Europe"
    return "US"


def quarter_label(ts: pd.Timestamp) -> str:
    ts = pd.Timestamp(ts)
    if ts < pd.Timestamp("2026-04-01"):
        return "q1"
    if ts < pd.Timestamp("2026-07-01"):
        return "q2"
    return "q3_to_date"


def load_inputs(report_path: Path = DEFAULT_REPORT, ledger_path: Path = DEFAULT_LEDGER) -> tuple[dict[str, Any], pd.DataFrame]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    ledger = pd.read_parquet(ledger_path)
    ledger["entry_time"] = pd.to_datetime(ledger["entry_time"])
    ledger["exit_time"] = pd.to_datetime(ledger["exit_time"])
    return report, ledger


def attach_entry_context(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    out = trades.copy()
    out["session"] = out["entry_time"].map(session_label)
    out["quarter"] = out["entry_time"].map(quarter_label)
    out["entry_hour"] = out["entry_time"].dt.hour
    frames = {symbol: frame_for(symbol) for symbol in sorted(out["symbol"].unique())}
    context_rows = []
    for _, row in out.iterrows():
        frame = frames[str(row["symbol"])]
        entry_time = pd.Timestamp(row["entry_time"])
        if entry_time not in frame.index:
            context_rows.append({})
            continue
        values = {}
        for column in CONTEXT_COLUMNS:
            if column in frame.columns:
                value = frame.at[entry_time, column]
                values[column] = None if pd.isna(value) else float(value)
        context_rows.append(values)
    context = pd.DataFrame(context_rows, index=out.index)
    return pd.concat([out, context], axis=1)


def summarize_returns(values: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return {
            "trades": 0,
            "sum_return_pct": 0.0,
            "compounded_return_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "loss_rate": None,
            "avg_return_pct": None,
            "worst_trade_pct": None,
            "best_trade_pct": None,
            "max_drawdown_pct": 0.0,
        }
    equity = (1.0 + values / 100.0).cumprod()
    drawdown = (equity.cummax() - equity) / equity.cummax()
    wins = values[values > 0].sum()
    losses = -values[values < 0].sum()
    return {
        "trades": int(len(values)),
        "sum_return_pct": float(values.sum()),
        "compounded_return_pct": float((equity.iloc[-1] - 1.0) * 100.0),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "win_rate": float((values > 0).mean()),
        "loss_rate": float((values < 0).mean()),
        "avg_return_pct": float(values.mean()),
        "worst_trade_pct": float(values.min()),
        "best_trade_pct": float(values.max()),
        "max_drawdown_pct": float(drawdown.max() * 100.0),
    }


def summarize_group(trades: pd.DataFrame, column: str) -> list[dict[str, Any]]:
    rows = []
    for key, group in trades.groupby(column, dropna=False):
        summary = summarize_returns(group["portfolio_return_pct"])
        summary.update(
            {
                "group": str(key),
                "avg_mae_bps": float(pd.to_numeric(group["mae_bps"], errors="coerce").mean()),
                "avg_mfe_bps": float(pd.to_numeric(group["mfe_bps"], errors="coerce").mean()),
                "loss_sum_pct": float(group.loc[group["portfolio_return_pct"] < 0, "portfolio_return_pct"].sum()),
            }
        )
        rows.append(summary)
    rows.sort(key=lambda row: (row["loss_sum_pct"], row["avg_return_pct"] or 0.0))
    return rows


def feature_contrast(trades: pd.DataFrame) -> dict[str, Any]:
    winners = trades[trades["portfolio_return_pct"] > 0]
    losers = trades[trades["portfolio_return_pct"] < 0]
    contrasts = {}
    for column in CONTEXT_COLUMNS:
        if column not in trades.columns:
            continue
        w = pd.to_numeric(winners[column], errors="coerce").dropna()
        l = pd.to_numeric(losers[column], errors="coerce").dropna()
        if len(w) < 3 or len(l) < 3:
            continue
        contrasts[column] = {
            "winner_median": float(w.median()),
            "loser_median": float(l.median()),
            "delta_loser_minus_winner": float(l.median() - w.median()),
        }
    return contrasts


def _overlay_by_name(name: str):
    overlays = {overlay.name: overlay for overlay in overlay_universe()}
    if name not in overlays:
        raise ValueError(f"unknown overlay={name}")
    return overlays[name]


def _calendar_positive(summary: dict[str, Any]) -> bool:
    calendar = summary.get("calendar", {})
    return (
        calendar.get("q1", {}).get("compounded_return_pct", 0.0) > 0.0
        and calendar.get("q2", {}).get("compounded_return_pct", 0.0) > 0.0
    )


def evaluate_filtered_repair(
    trades: pd.DataFrame,
    overlay_name: str,
    *,
    filter_name: str,
    keep_mask: pd.Series,
    baseline: dict[str, Any],
) -> dict[str, Any]:
    kept = trades.loc[keep_mask].copy()
    if kept.empty:
        return {"filter": filter_name, "trades": 0, "label": "EMPTY"}
    overlay_ledger = apply_overlay(kept, _overlay_by_name(overlay_name))
    summary = summarize_overlay(overlay_ledger)
    label = "WEAK_OR_OVERFIT_REPAIR"
    if (
        summary["trades"] >= 30
        and summary["compounded_return_pct"] >= TARGET_RETURN_PCT
        and summary["max_drawdown_pct"] < baseline["max_drawdown_pct"]
        and (summary["profit_factor"] or 0.0) >= (baseline["profit_factor"] or 0.0)
        and _calendar_positive(summary)
    ):
        label = "PROMISING_REPAIR_HYPOTHESIS_REQUIRES_FULL_CONTROLS"
    elif summary["max_drawdown_pct"] < baseline["max_drawdown_pct"] and summary["trades"] >= 20:
        label = "RISK_REDUCTION_ONLY"
    return {
        "filter": filter_name,
        "label": label,
        "trades": summary["trades"],
        "compounded_return_pct": summary["compounded_return_pct"],
        "profit_factor": summary["profit_factor"],
        "win_rate": summary["win_rate"],
        "max_drawdown_pct": summary["max_drawdown_pct"],
        "worst_trade_pct": summary["worst_trade_pct"],
        "calendar": summary["calendar"],
    }


def repair_tests(trades: pd.DataFrame, overlay_name: str, baseline: dict[str, Any]) -> list[dict[str, Any]]:
    tests = []
    for session in sorted(trades["session"].dropna().unique()):
        tests.append(
            evaluate_filtered_repair(
                trades,
                overlay_name,
                filter_name=f"veto_session::{session}",
                keep_mask=trades["session"] != session,
                baseline=baseline,
            )
        )
    for symbol in sorted(trades["symbol"].dropna().unique()):
        tests.append(
            evaluate_filtered_repair(
                trades,
                overlay_name,
                filter_name=f"veto_symbol::{symbol}",
                keep_mask=trades["symbol"] != symbol,
                baseline=baseline,
            )
        )
    for component in sorted(trades["component"].dropna().unique()):
        tests.append(
            evaluate_filtered_repair(
                trades,
                overlay_name,
                filter_name=f"veto_component::{component}",
                keep_mask=trades["component"] != component,
                baseline=baseline,
            )
        )
    tests.sort(
        key=lambda row: (
            row.get("label") == "PROMISING_REPAIR_HYPOTHESIS_REQUIRES_FULL_CONTROLS",
            row.get("compounded_return_pct", -1e9),
            -row.get("max_drawdown_pct", 1e9),
        ),
        reverse=True,
    )
    return tests[:12]


def candidate_autopsy(candidate: dict[str, Any], all_trades: pd.DataFrame) -> dict[str, Any]:
    trades = all_trades.loc[all_trades["candidate_id"] == candidate["candidate_id"]].copy()
    if trades.empty:
        return {"candidate_id": candidate["candidate_id"], "status": "NO_LEDGER_ROWS"}
    trades = trades.loc[trades["overlay"] == candidate["overlay"]].copy()
    trades = attach_entry_context(trades)
    baseline = summarize_overlay(apply_overlay(trades, _overlay_by_name(candidate["overlay"])))
    losses = trades[trades["portfolio_return_pct"] < 0].copy()
    worst = losses.sort_values("portfolio_return_pct").head(6)
    return {
        "candidate_id": candidate["candidate_id"],
        "overlay": candidate["overlay"],
        "decision": candidate.get("decision"),
        "failed_gates": candidate.get("failed_gates", []),
        "baseline": {
            "trades": baseline["trades"],
            "compounded_return_pct": baseline["compounded_return_pct"],
            "profit_factor": baseline["profit_factor"],
            "win_rate": baseline["win_rate"],
            "max_drawdown_pct": baseline["max_drawdown_pct"],
            "worst_trade_pct": baseline["worst_trade_pct"],
            "calendar": baseline["calendar"],
        },
        "loss_profile": {
            "loss_trades": int(len(losses)),
            "loss_sum_pct": float(losses["portfolio_return_pct"].sum()) if not losses.empty else 0.0,
            "avg_loss_pct": float(losses["portfolio_return_pct"].mean()) if not losses.empty else None,
            "avg_loss_mae_bps": float(pd.to_numeric(losses["mae_bps"], errors="coerce").mean()) if not losses.empty else None,
            "avg_loss_mfe_bps": float(pd.to_numeric(losses["mfe_bps"], errors="coerce").mean()) if not losses.empty else None,
        },
        "group_autopsy": {
            "by_symbol": summarize_group(trades, "symbol"),
            "by_component": summarize_group(trades, "component"),
            "by_session": summarize_group(trades, "session"),
            "by_quarter": summarize_group(trades, "quarter"),
        },
        "feature_contrast": feature_contrast(trades),
        "worst_losses": [
            {
                "entry_time": pd.Timestamp(row["entry_time"]).isoformat(),
                "symbol": str(row["symbol"]),
                "component": str(row["component"]),
                "session": str(row["session"]),
                "quarter": str(row["quarter"]),
                "return_pct": float(row["portfolio_return_pct"]),
                "mae_bps": float(row["mae_bps"]),
                "mfe_bps": float(row["mfe_bps"]),
            }
            for _, row in worst.iterrows()
        ],
        "repair_tests": repair_tests(trades, candidate["overlay"], baseline),
    }


def build_report(
    report_path: Path = DEFAULT_REPORT,
    ledger_path: Path = DEFAULT_LEDGER,
) -> dict[str, Any]:
    finalist_report, ledger = load_inputs(report_path, ledger_path)
    finalists = finalist_report.get("finalists", [])
    autopsies = [candidate_autopsy(candidate, ledger) for candidate in finalists]
    promising = [
        {
            "candidate_id": autopsy["candidate_id"],
            "overlay": autopsy["overlay"],
            "repairs": [
                repair
                for repair in autopsy.get("repair_tests", [])
                if repair.get("label") == "PROMISING_REPAIR_HYPOTHESIS_REQUIRES_FULL_CONTROLS"
            ],
        }
        for autopsy in autopsies
    ]
    promising = [row for row in promising if row["repairs"]]
    return {
        "schema_version": "high_return_candidate_autopsy_2026_v1",
        "report": "HIGH_RETURN_CANDIDATE_AUTOPSY_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_report": str(report_path.relative_to(ROOT) if report_path.is_relative_to(ROOT) else report_path),
        "source_ledger": str(ledger_path.relative_to(ROOT) if ledger_path.is_relative_to(ROOT) else ledger_path),
        "summary": {
            "candidates_analyzed": len(autopsies),
            "pass_candidates": int(sum(1 for row in autopsies if row.get("decision") == "TARGET_200_BATCH_PASS_RESEARCH_ONLY")),
            "candidates_with_promising_repair_hypothesis": len(promising),
        },
        "promising_repairs": promising,
        "autopsies": autopsies,
        "limitations": [
            "Repair tests are first-pass causal veto hypotheses and have not been re-run through shifted/random controls.",
            "Session/symbol/component vetoes can reduce sample size and may overfit the 2026 regime.",
            "The report diagnoses existing finalist trades; it does not create a live strategy.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-report", default=str(DEFAULT_REPORT.relative_to(ROOT)))
    parser.add_argument("--source-ledger", default=str(DEFAULT_LEDGER.relative_to(ROOT)))
    parser.add_argument("--save", default="analysis/reports/high_return_candidate_autopsy_2026_report.json")
    args = parser.parse_args()
    report = build_report(ROOT / args.source_report, ROOT / args.source_ledger)
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} candidates={report['summary']['candidates_analyzed']} "
        f"promising_repairs={report['summary']['candidates_with_promising_repair_hypothesis']}"
    )
    print(f"Saved: {save}")


if __name__ == "__main__":
    main()
