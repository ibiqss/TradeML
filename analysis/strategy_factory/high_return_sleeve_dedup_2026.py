# -*- coding: utf-8 -*-
"""Deduplicate high-return finalist and repair sleeves."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.high_return_repair_gauntlet_2026 import (  # noqa: E402
    collect_candidates,
    summarize_filtered,
)
from analysis.strategy_factory.leveraged_rotation_2026 import select_single_slot_rotation  # noqa: E402
from analysis.strategy_factory.leveraged_rotation_risk_hardening import summarize_returns  # noqa: E402
from analysis.strategy_factory.pure_long_spot_perp_target_search import frame_for  # noqa: E402


FINALIST_REPORT = ROOT / "analysis" / "reports" / "high_return_batch_scanner_2026_finalist_batch_report.json"
FINALIST_LEDGER = ROOT / "analysis" / "reports" / "high_return_batch_scanner_2026_finalist_batch_ledger.parquet"
REPAIR_REPORT = ROOT / "analysis" / "reports" / "high_return_repair_gauntlet_2026_report.json"


def trade_set_hash(ledger: pd.DataFrame) -> str:
    if ledger.empty:
        return "empty"
    cols = ["entry_time", "exit_time", "symbol", "component"]
    normalized = ledger[cols].copy()
    normalized["entry_time"] = pd.to_datetime(normalized["entry_time"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    normalized["exit_time"] = pd.to_datetime(normalized["exit_time"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    text = normalized.sort_values(cols).to_csv(index=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def summarize_overlay_ledger(ledger: pd.DataFrame) -> dict[str, Any]:
    if ledger.empty:
        return summarize_returns(pd.Series(dtype=float))
    return summarize_returns(pd.to_numeric(ledger["portfolio_return_pct"], errors="coerce") / 100.0)


def load_original_pass_sleeves(report_path: Path, ledger_path: Path) -> list[dict[str, Any]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    ledger = pd.read_parquet(ledger_path)
    rows = []
    for candidate in report.get("finalists", []):
        if candidate.get("decision") != "TARGET_200_BATCH_PASS_RESEARCH_ONLY":
            continue
        mask = (ledger["candidate_id"] == candidate["candidate_id"]) & (ledger["overlay"] == candidate["overlay"])
        sleeve_ledger = ledger.loc[mask].copy()
        rows.append(
            {
                "source": "finalist",
                "candidate_id": candidate["candidate_id"],
                "overlay": candidate["overlay"],
                "filter": None,
                "decision": candidate["decision"],
                "summary": summarize_overlay_ledger(sleeve_ledger),
                "trade_hash": trade_set_hash(sleeve_ledger),
                "ledger": sleeve_ledger,
            }
        )
    return rows


def load_repair_pass_sleeves(repair_path: Path) -> list[dict[str, Any]]:
    report = json.loads(repair_path.read_text(encoding="utf-8"))
    frames = {symbol: frame_for(symbol) for symbol in ("BTC", "ETH", "SOL")}
    rows = []
    for repair in report.get("repairs", []):
        if repair.get("decision") != "REPAIR_FULL_CONTROL_PASS_RESEARCH_ONLY":
            continue
        candidates = collect_candidates(repair["candidate_id"], frames)
        _, sleeve_ledger = summarize_filtered(candidates, repair["overlay"], repair["filter"])
        rows.append(
            {
                "source": "repair",
                "candidate_id": repair["candidate_id"],
                "overlay": repair["overlay"],
                "filter": repair["filter"],
                "decision": repair["decision"],
                "summary": summarize_overlay_ledger(sleeve_ledger),
                "trade_hash": trade_set_hash(sleeve_ledger),
                "ledger": sleeve_ledger,
            }
        )
    return rows


def deduplicate_sleeves(sleeves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    best_by_hash: dict[str, dict[str, Any]] = {}
    for sleeve in sleeves:
        key = sleeve["trade_hash"]
        current = best_by_hash.get(key)
        if current is None or sleeve["summary"]["compounded_return_pct"] > current["summary"]["compounded_return_pct"]:
            best_by_hash[key] = sleeve
    unique = list(best_by_hash.values())
    unique.sort(key=lambda row: row["summary"]["compounded_return_pct"], reverse=True)
    return unique


def overlap_ratio(a: pd.DataFrame, b: pd.DataFrame) -> float:
    if a.empty or b.empty:
        return 0.0
    key_cols = ["entry_time", "symbol", "component"]
    aset = set(map(tuple, a[key_cols].astype(str).to_numpy()))
    bset = set(map(tuple, b[key_cols].astype(str).to_numpy()))
    union = aset | bset
    return float(len(aset & bset) / len(union)) if union else 0.0


def overlap_matrix(sleeves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for i, left in enumerate(sleeves):
        for j, right in enumerate(sleeves):
            if j <= i:
                continue
            rows.append(
                {
                    "left": left["sleeve_id"],
                    "right": right["sleeve_id"],
                    "jaccard": overlap_ratio(left["ledger"], right["ledger"]),
                }
            )
    rows.sort(key=lambda row: row["jaccard"], reverse=True)
    return rows


def combined_single_slot_ledger(sleeves: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for sleeve in sleeves:
        ledger = sleeve["ledger"].copy()
        ledger["sleeve_id"] = sleeve["sleeve_id"]
        rows.append(ledger)
    if not rows:
        return pd.DataFrame()
    candidates = pd.concat(rows, ignore_index=True)
    candidates = candidates.drop_duplicates(["entry_time", "exit_time", "symbol", "component"])
    ledger, _ = select_single_slot_rotation(candidates.sort_values(["entry_time", "symbol", "component"]))
    return ledger


def subset_search(sleeves: list[dict[str, Any]], *, max_size: int = 4) -> list[dict[str, Any]]:
    rows = []
    for size in range(1, min(max_size, len(sleeves)) + 1):
        for subset in itertools.combinations(sleeves, size):
            ledger = combined_single_slot_ledger(list(subset))
            summary = summarize_overlay_ledger(ledger)
            rows.append(
                {
                    "sleeves": [sleeve["sleeve_id"] for sleeve in subset],
                    "size": size,
                    "summary": summary,
                }
            )
    rows.sort(
        key=lambda row: (
            row["summary"]["compounded_return_pct"],
            -row["summary"]["max_drawdown_pct"],
            row["summary"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    return rows


def build_report(
    finalist_report: Path = FINALIST_REPORT,
    finalist_ledger: Path = FINALIST_LEDGER,
    repair_report: Path = REPAIR_REPORT,
) -> tuple[dict[str, Any], pd.DataFrame]:
    sleeves = load_original_pass_sleeves(finalist_report, finalist_ledger)
    sleeves.extend(load_repair_pass_sleeves(repair_report))
    unique = deduplicate_sleeves(sleeves)
    for i, sleeve in enumerate(unique, start=1):
        sleeve["sleeve_id"] = f"SLEEVE_{i:02d}"
    combined = combined_single_slot_ledger(unique)
    subsets = subset_search(unique)
    report_sleeves = []
    for sleeve in unique:
        report_sleeves.append(
            {
                "sleeve_id": sleeve["sleeve_id"],
                "source": sleeve["source"],
                "candidate_id": sleeve["candidate_id"],
                "overlay": sleeve["overlay"],
                "filter": sleeve["filter"],
                "trade_hash": sleeve["trade_hash"],
                "summary": sleeve["summary"],
            }
        )
    return (
        {
            "schema_version": "high_return_sleeve_dedup_2026_v1",
            "report": "HIGH_RETURN_SLEEVE_DEDUP_2026",
            "research_only": True,
            "live_promotion": False,
            "strategy_candidate_generation": False,
            "inputs": {
                "finalist_report": str(finalist_report.relative_to(ROOT) if finalist_report.is_relative_to(ROOT) else finalist_report),
                "repair_report": str(repair_report.relative_to(ROOT) if repair_report.is_relative_to(ROOT) else repair_report),
            },
            "summary": {
                "raw_pass_sleeves": len(sleeves),
                "unique_sleeves": len(unique),
                "combined_single_slot": summarize_overlay_ledger(combined),
                "best_subset": subsets[0] if subsets else None,
            },
            "sleeves": report_sleeves,
            "top_subsets": subsets[:20],
            "overlap_matrix": overlap_matrix(unique),
            "limitations": [
                "Sleeve deduplication is based on accepted trade sets, not independent live incubation.",
                "The combined single-slot ledger uses already accepted sleeve trades; it is a portfolio diagnostic, not a new approved strategy.",
            ],
        },
        combined,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_return_sleeve_dedup_2026_report.json")
    parser.add_argument("--save-ledger", default="analysis/reports/high_return_sleeve_dedup_2026_ledger.parquet")
    args = parser.parse_args()
    report, ledger = build_report()
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    ledger_path = ROOT / args.save_ledger
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(ledger_path, index=False)
    print(
        f"{report['report']} raw={report['summary']['raw_pass_sleeves']} "
        f"unique={report['summary']['unique_sleeves']} "
        f"combined={report['summary']['combined_single_slot']['compounded_return_pct']:.2f}%"
    )
    print(f"Saved: {save}")
    print(f"Ledger: {ledger_path}")


if __name__ == "__main__":
    main()
