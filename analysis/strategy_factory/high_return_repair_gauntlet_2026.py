# -*- coding: utf-8 -*-
"""Full-control gauntlet for repair hypotheses from high-return autopsy."""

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
    DD_LIMIT_PCT,
    MC_DD_LIMIT_PCT,
    RANDOM_RUNS,
    REGIME_START,
    TARGET_RETURN_PCT,
    build_selected_stack_cache,
    candidate_trades_from_cache,
    overlay_universe,
    spec_from_id,
)
from analysis.strategy_factory.high_return_candidate_autopsy_2026 import quarter_label, session_label  # noqa: E402
from analysis.strategy_factory.leveraged_rotation_risk_hardening import apply_overlay, summarize_overlay  # noqa: E402
from analysis.strategy_factory.leveraged_rotation_2026 import select_single_slot_rotation  # noqa: E402
from analysis.strategy_factory.pure_long_spot_perp_target_search import frame_for  # noqa: E402
from analysis.strategy_factory.pure_long_target_search import _fill_prices  # noqa: E402


DEFAULT_AUTOPSY = ROOT / "analysis" / "reports" / "high_return_candidate_autopsy_2026_report.json"


def overlay_by_name(name: str):
    overlays = {overlay.name: overlay for overlay in overlay_universe()}
    if name not in overlays:
        raise ValueError(f"unknown overlay={name}")
    return overlays[name]


def add_filter_context(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    out = trades.copy()
    out["entry_time"] = pd.to_datetime(out["entry_time"])
    out["session"] = out["entry_time"].map(session_label)
    out["quarter"] = out["entry_time"].map(quarter_label)
    return out


def keep_mask_for_filter(trades: pd.DataFrame, filter_name: str) -> pd.Series:
    trades = add_filter_context(trades)
    if filter_name.startswith("veto_session::"):
        value = filter_name.split("::", 1)[1]
        return trades["session"] != value
    if filter_name.startswith("veto_symbol::"):
        value = filter_name.split("::", 1)[1]
        return trades["symbol"] != value
    if filter_name.startswith("veto_component::"):
        value = filter_name.split("::", 1)[1]
        return trades["component"] != value
    raise ValueError(f"unsupported repair filter={filter_name}")


def filter_trades(trades: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    trades = add_filter_context(trades)
    return trades.loc[keep_mask_for_filter(trades, filter_name)].copy()


def collect_candidates(candidate_id: str, frames: dict[str, pd.DataFrame], *, shift: int = 0) -> pd.DataFrame:
    spec = spec_from_id(candidate_id)
    cache = build_selected_stack_cache(frames, spec.stacks, shift=shift)
    return candidate_trades_from_cache(spec, cache)


def repaired_rotation(candidates: pd.DataFrame, filter_name: str) -> pd.DataFrame:
    filtered = filter_trades(candidates, filter_name)
    if filtered.empty:
        return filtered
    ledger, _ = select_single_slot_rotation(filtered.sort_values(["entry_time", "symbol", "component"]))
    return ledger


def summarize_filtered(candidates: pd.DataFrame, overlay_name: str, filter_name: str) -> tuple[dict[str, Any], pd.DataFrame]:
    ledger = repaired_rotation(candidates, filter_name)
    if ledger.empty:
        return {"trades": 0, "compounded_return_pct": 0.0, "max_drawdown_pct": 0.0}, ledger
    overlay_ledger = apply_overlay(ledger, overlay_by_name(overlay_name))
    return summarize_overlay(overlay_ledger), overlay_ledger


def shifted_controls(candidate_id: str, overlay_name: str, filter_name: str, frames: dict[str, pd.DataFrame], real_return: float) -> dict[str, Any]:
    rows = {}
    better = []
    for shift in CONTROL_SHIFTS:
        candidates = collect_candidates(candidate_id, frames, shift=shift)
        summary, _ = summarize_filtered(candidates, overlay_name, filter_name)
        rows[str(shift)] = {
            "trades": summary["trades"],
            "compounded_return_pct": summary["compounded_return_pct"],
            "max_drawdown_pct": summary["max_drawdown_pct"],
            "profit_factor": summary.get("profit_factor"),
        }
        if summary["compounded_return_pct"] >= real_return:
            better.append(str(shift))
    return {"status": "PASS" if not better else "FAIL", "better_or_equal_shifted": better, "shifted": rows}


def random_controls(
    candidate_id: str,
    overlay_name: str,
    filter_name: str,
    frames: dict[str, pd.DataFrame],
    real_candidates: pd.DataFrame,
    *,
    runs: int = RANDOM_RUNS,
    seed: int = 20260707,
) -> dict[str, Any]:
    spec = spec_from_id(candidate_id)
    component_counts = real_candidates.groupby(["symbol", "component"]).size().to_dict() if not real_candidates.empty else {}
    rng = np.random.default_rng(seed)
    returns = []
    for _ in range(runs):
        rows = []
        for stack in spec.stacks:
            frame = frames[stack.symbol]
            for component in stack.components:
                count = int(component_counts.get((stack.symbol, component.key), 0))
                max_signal_idx = len(frame) - component.exit_bars - 2
                eligible = np.flatnonzero(np.asarray(frame.index >= REGIME_START))
                eligible = eligible[eligible <= max_signal_idx]
                if count <= 0 or len(eligible) < count:
                    continue
                for signal_idx in np.sort(rng.choice(eligible, size=count, replace=False)):
                    fill = _fill_prices(frame, int(signal_idx), component.exit_bars, exit_model=component.exit_model)
                    if fill is None:
                        continue
                    fill["component"] = component.key
                    fill["symbol"] = stack.symbol
                    fill["stack_id"] = stack.id
                    rows.append(fill)
        candidates = pd.DataFrame(rows) if rows else pd.DataFrame()
        if candidates.empty:
            returns.append(0.0)
            continue
        # Random candidates already represent the unified candidate set, so use
        # the same one-slot selector directly.
        from analysis.strategy_factory.leveraged_rotation_2026 import select_single_slot_rotation

        summary, _ = summarize_filtered(candidates, overlay_name, filter_name)
        returns.append(float(summary["compounded_return_pct"]))
    series = pd.Series(returns, dtype=float)
    real_summary, _ = summarize_filtered(real_candidates, overlay_name, filter_name)
    p90 = float(series.quantile(0.90)) if len(series) else None
    return {
        "status": "PASS" if p90 is not None and real_summary["compounded_return_pct"] > p90 else "FAIL",
        "runs": int(runs),
        "seed": int(seed),
        "real_return_pct": real_summary["compounded_return_pct"],
        "return_pct": {
            "p50": float(series.quantile(0.50)) if len(series) else None,
            "p90": p90,
            "p95": float(series.quantile(0.95)) if len(series) else None,
            "max": float(series.max()) if len(series) else None,
        },
    }


def classify(summary: dict[str, Any], shifted: dict[str, Any], randoms: dict[str, Any]) -> tuple[str, list[str]]:
    failed = []
    calendar = summary.get("calendar", {})
    mc_p95 = summary.get("monte_carlo_order_risk", {}).get("max_drawdown_pct", {}).get("p95")
    if summary["trades"] < 30:
        failed.append("trades_lt_30")
    if summary["compounded_return_pct"] < TARGET_RETURN_PCT:
        failed.append("return_below_200")
    if summary["max_drawdown_pct"] > DD_LIMIT_PCT:
        failed.append("drawdown_gt_limit")
    if mc_p95 is not None and mc_p95 > MC_DD_LIMIT_PCT:
        failed.append("mc_p95_drawdown_gt_limit")
    if calendar.get("q1", {}).get("compounded_return_pct", 0.0) <= 0.0:
        failed.append("q1_not_positive")
    if calendar.get("q2", {}).get("compounded_return_pct", 0.0) <= 0.0:
        failed.append("q2_not_positive")
    if shifted["status"] != "PASS":
        failed.append("shifted_controls")
    if randoms["status"] != "PASS":
        failed.append("random_controls")
    return ("REPAIR_FULL_CONTROL_PASS_RESEARCH_ONLY" if not failed else "REPAIR_RESEARCH_MORE", failed)


def flattened_repair_hypotheses(autopsy: dict[str, Any], *, max_repairs: int) -> list[dict[str, str]]:
    rows = []
    for item in autopsy.get("promising_repairs", []):
        for repair in item.get("repairs", []):
            rows.append(
                {
                    "candidate_id": item["candidate_id"],
                    "overlay": item["overlay"],
                    "filter": repair["filter"],
                }
            )
    return rows[:max_repairs]


def build_report(autopsy_path: Path = DEFAULT_AUTOPSY, *, max_repairs: int = 20, random_runs: int = RANDOM_RUNS) -> dict[str, Any]:
    autopsy = json.loads(autopsy_path.read_text(encoding="utf-8"))
    repairs = flattened_repair_hypotheses(autopsy, max_repairs=max_repairs)
    frames = {symbol: frame_for(symbol) for symbol in ("BTC", "ETH", "SOL")}
    trade_cache = {candidate_id: collect_candidates(candidate_id, frames) for candidate_id in {row["candidate_id"] for row in repairs}}
    results = []
    for repair in repairs:
        candidate_id = repair["candidate_id"]
        overlay_name = repair["overlay"]
        filter_name = repair["filter"]
        real_candidates = trade_cache[candidate_id]
        summary, _ = summarize_filtered(real_candidates, overlay_name, filter_name)
        shifted = shifted_controls(candidate_id, overlay_name, filter_name, frames, summary["compounded_return_pct"])
        randoms = random_controls(
            candidate_id,
            overlay_name,
            filter_name,
            frames,
            real_candidates,
            runs=random_runs,
        )
        decision, failed = classify(summary, shifted, randoms)
        results.append(
            {
                **repair,
                "decision": decision,
                "failed_gates": failed,
                "summary": summary,
                "shifted_controls": shifted,
                "random_controls": randoms,
            }
        )
    pass_rows = [row for row in results if row["decision"] == "REPAIR_FULL_CONTROL_PASS_RESEARCH_ONLY"]
    return {
        "schema_version": "high_return_repair_gauntlet_2026_v1",
        "report": "HIGH_RETURN_REPAIR_GAUNTLET_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_autopsy": str(autopsy_path.relative_to(ROOT) if autopsy_path.is_relative_to(ROOT) else autopsy_path),
        "random_runs": random_runs,
        "summary": {
            "repairs_tested": len(results),
            "pass": len(pass_rows),
            "research_more": len(results) - len(pass_rows),
        },
        "pass_repairs": pass_rows,
        "repairs": results,
        "limitations": [
            "Repair hypotheses were discovered from the same 2026 finalist autopsy and are not independent holdout evidence.",
            "A repair pass means it survived this gauntlet, not that it is live-ready.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-autopsy", default=str(DEFAULT_AUTOPSY.relative_to(ROOT)))
    parser.add_argument("--max-repairs", type=int, default=20)
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    parser.add_argument("--save", default="analysis/reports/high_return_repair_gauntlet_2026_report.json")
    args = parser.parse_args()
    report = build_report(ROOT / args.source_autopsy, max_repairs=args.max_repairs, random_runs=args.random_runs)
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} repairs={report['summary']['repairs_tested']} "
        f"pass={report['summary']['pass']}"
    )
    print(f"Saved: {save}")


if __name__ == "__main__":
    main()
