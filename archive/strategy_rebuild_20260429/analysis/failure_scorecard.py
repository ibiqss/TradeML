# -*- coding: utf-8 -*-
"""Failure attribution scorecard for task-based indicator research.

This module does not build or promote strategies. It reads research reports and
turns losing backtests into a compact "why did it fail?" scorecard.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.evidence_ledger import utc_run_id, write_manifest  # noqa: E402


COMPONENTS = [
    "edge_health",
    "frequency_health",
    "risk_health",
    "exit_fit_health",
    "context_health",
    "filter_value_health",
    "cost_resilience_health",
]


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return float(max(low, min(high, value)))


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _metric(summary: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = summary.get(key, default)
    if value == "inf":
        return 999.0
    try:
        numeric = float(value)
    except Exception:
        return default
    return numeric if np.isfinite(numeric) else default


def _scale(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.0
    return _clamp((value - low) / (high - low) * 100.0)


def _best_exit(hypothesis: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    profile = str(hypothesis.get("best_exit_profile", "baseline"))
    for item in hypothesis.get("exit_profiles", []):
        if str(item.get("profile")) == profile:
            return profile, item.get("summary", {})
    profiles = hypothesis.get("exit_profiles", [])
    if not profiles:
        return profile, {"error": "missing_exit_profile"}
    first = profiles[0]
    return str(first.get("profile", profile)), first.get("summary", {})


def _edge_health(summary: dict[str, Any]) -> float:
    if "error" in summary:
        return 0.0
    pf = _metric(summary, "profit_factor")
    pnl = _metric(summary, "total_pnl_pct")
    wr = _metric(summary, "win_rate")
    sharpe = _metric(summary, "sharpe_ratio")
    return _round(
        0.35 * _scale(pf, 0.70, 1.25)
        + 0.30 * _scale(pnl, -30.0, 10.0)
        + 0.20 * _scale(wr, 30.0, 52.0)
        + 0.15 * _scale(sharpe, -1.0, 1.5)
    )


def _frequency_health(hypothesis: dict[str, Any], summary: dict[str, Any], bars: int) -> float:
    trades = _metric(summary, "total_trades")
    signals = float(hypothesis.get("final_signals", {}).get("total", trades) or 0.0)
    trades_per_10k = trades / max(float(bars), 1.0) * 10000.0
    health = 100.0
    if trades < 25:
        health -= _scale(25.0 - trades, 0.0, 25.0) * 0.50
    if trades > 700:
        health -= _scale(trades - 700.0, 0.0, 700.0) * 0.60
    if signals > 1000:
        health -= _scale(signals - 1000.0, 0.0, 1500.0) * 0.35
    if trades_per_10k > 80:
        health -= _scale(trades_per_10k - 80.0, 0.0, 120.0) * 0.30
    return _round(_clamp(health))


def _risk_health(summary: dict[str, Any]) -> float:
    if "error" in summary:
        return 0.0
    dd = _metric(summary, "max_drawdown", 100.0)
    avg_loss = abs(_metric(summary, "avg_loss"))
    avg_win = abs(_metric(summary, "avg_win"))
    loss_penalty = 0.0
    if avg_loss > 0 and avg_win > 0:
        loss_penalty = _scale((avg_loss / avg_win) - 1.0, 0.0, 2.0) * 20.0
    return _round(_clamp(100.0 - _scale(dd, 10.0, 45.0) - loss_penalty))


def _exit_fit_health(summary: dict[str, Any]) -> float:
    diagnostics = summary.get("diagnostics", {}) if isinstance(summary, dict) else {}
    mae_mfe = diagnostics.get("mae_mfe", {}) if isinstance(diagnostics, dict) else {}
    avg_mae = _metric(mae_mfe, "avg_mae_pct")
    avg_mfe = _metric(mae_mfe, "avg_mfe_pct")
    loss_mae_atr = _metric(mae_mfe, "loss_median_mae_atr")
    win_mfe_atr = _metric(mae_mfe, "win_median_mfe_atr")
    reason_counts = summary.get("reason_counts", {}) if isinstance(summary, dict) else {}
    trades = max(_metric(summary, "total_trades"), 1.0)
    sl_ratio = float(reason_counts.get("SL", 0) or 0) / trades
    stale_ratio = float(reason_counts.get("STALE", 0) or 0) / trades

    health = 70.0
    if avg_mfe > avg_mae and _metric(summary, "total_pnl_pct") < 0:
        health += 15.0
    if loss_mae_atr > 2.5:
        health -= _scale(loss_mae_atr, 2.5, 5.0) * 25.0
    if win_mfe_atr < 1.0:
        health -= _scale(1.0 - win_mfe_atr, 0.0, 1.0) * 20.0
    health -= _scale(sl_ratio, 0.35, 0.80) * 25.0
    health -= _scale(stale_ratio, 0.20, 0.70) * 10.0
    return _round(_clamp(health))


def _numeric_pf(value: Any) -> float:
    if value == "inf":
        return 999.0
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    return numeric if np.isfinite(numeric) else 0.0


def _context_health(summary: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    diagnostics = summary.get("diagnostics", {}) if isinstance(summary, dict) else {}
    candidates = diagnostics.get("filter_candidates", []) if isinstance(diagnostics, dict) else []
    worst = diagnostics.get("worst_failure_clusters", []) if isinstance(diagnostics, dict) else []
    side_rows = diagnostics.get("by_side", []) if isinstance(diagnostics, dict) else []

    useful_candidates = [
        item
        for item in candidates
        if _metric(item, "candidate_score") > 0 and float(item.get("dropped_trade_ratio", 0.0) or 0.0) <= 0.55
    ]
    side_pfs = [_numeric_pf(row.get("profit_factor")) for row in side_rows if int(row.get("trades", 0) or 0) >= 10]
    both_sides_bad = len(side_pfs) >= 2 and max(side_pfs) < 1.0

    health = 55.0
    if useful_candidates:
        health += min(30.0, 8.0 * len(useful_candidates))
    if both_sides_bad:
        health -= 25.0
    if len(worst) >= 5:
        health -= 10.0
    return _round(_clamp(health)), useful_candidates[:5]


def _filter_value_health(hypothesis: dict[str, Any]) -> float:
    effects = hypothesis.get("layer_effects", [])
    if not effects:
        return 40.0
    improved = 0
    removed = 0
    for item in effects:
        if item.get("improved_profit_factor") or item.get("improved_pnl"):
            improved += 1
        removed += max(0, int(item.get("signals_removed", 0) or 0))
    return _round(_clamp(25.0 + improved * 12.5 + _scale(removed, 0.0, 3000.0) * 0.20))


def _cost_resilience_health(summary: dict[str, Any]) -> float:
    pf = _metric(summary, "profit_factor")
    pnl = _metric(summary, "total_pnl_pct")
    if pf >= 1.10 and pnl > 0:
        return 85.0
    if 0.95 <= pf < 1.10 and pnl > -8.0:
        return 55.0
    if 0.85 <= pf < 0.95:
        return 35.0
    return 15.0


def _tags(
    hypothesis: dict[str, Any],
    summary: dict[str, Any],
    components: dict[str, float],
    useful_candidates: list[dict[str, Any]],
) -> list[str]:
    tags: list[str] = []
    trades = _metric(summary, "total_trades")
    signals = float(hypothesis.get("final_signals", {}).get("total", trades) or 0.0)
    pf = _metric(summary, "profit_factor")
    pnl = _metric(summary, "total_pnl_pct")
    dd = _metric(summary, "max_drawdown", 100.0)
    diagnostics = summary.get("diagnostics", {}) if isinstance(summary, dict) else {}
    mae_mfe = diagnostics.get("mae_mfe", {}) if isinstance(diagnostics, dict) else {}

    if pf < 0.90 and pnl < 0:
        tags.append("NO_EDGE")
    if trades > 700 or signals > 1000:
        tags.append("OVERTRADING")
    if dd > 30.0:
        tags.append("RISK_DAMAGE")
    if _metric(mae_mfe, "avg_mfe_pct") > _metric(mae_mfe, "avg_mae_pct") and pnl < 0:
        tags.append("EXIT_MISMATCH")
    if useful_candidates:
        tags.append("CONTEXT_FILTERABLE")
    if components["filter_value_health"] >= 65.0:
        tags.append("FILTERS_HELP")
    if components["cost_resilience_health"] <= 35.0:
        tags.append("COST_FRAGILE")
    if not tags:
        tags.append("UNCLASSIFIED_FAILURE")
    return tags


def _recommendation(tags: list[str], components: dict[str, float]) -> str:
    if "OVERTRADING" in tags and "FILTERS_HELP" in tags:
        return "REDUCE_FREQUENCY_AND_REFINE_FILTERS"
    if "CONTEXT_FILTERABLE" in tags:
        return "REFINE_CONTEXT_FILTERS"
    if "EXIT_MISMATCH" in tags and components["edge_health"] >= 35.0:
        return "REFINE_EXIT_MODEL"
    if "NO_EDGE" in tags and components["filter_value_health"] < 55.0:
        return "DROP_OR_REWRITE_TRIGGER"
    if "RISK_DAMAGE" in tags:
        return "TIGHTEN_RISK_OR_SKIP_REGIME"
    return "RESEARCH_MORE_DIAGNOSTICS"


def _weakest_components(components: dict[str, float], limit: int = 3) -> list[dict[str, Any]]:
    return [
        {"component": name, "health": _round(value)}
        for name, value in sorted(components.items(), key=lambda item: float(item[1]))[:limit]
    ]


def _root_cause_summary(tags: list[str], weakest: list[dict[str, Any]], recommendation: str) -> str:
    weak_names = ", ".join(str(item["component"]).replace("_health", "") for item in weakest)
    if "OVERTRADING" in tags and "RISK_DAMAGE" in tags:
        return f"Primary failure is excessive frequency plus drawdown pressure; weakest areas: {weak_names}. Action: {recommendation}."
    if "CONTEXT_FILTERABLE" in tags and "EXIT_MISMATCH" in tags:
        return f"Primary failure is context/exit mismatch rather than a clean trigger pass; weakest areas: {weak_names}. Action: {recommendation}."
    if "NO_EDGE" in tags and "COST_FRAGILE" in tags:
        return f"Primary failure is weak edge after execution costs; weakest areas: {weak_names}. Action: {recommendation}."
    return f"Failure remains mixed; weakest areas: {weak_names}. Action: {recommendation}."


def _next_experiments(
    tags: list[str],
    recommendation: str,
    useful_candidates: list[dict[str, Any]],
    weakest: list[dict[str, Any]],
) -> list[str]:
    experiments: list[str] = []
    if recommendation == "REDUCE_FREQUENCY_AND_REFINE_FILTERS":
        experiments.extend(
            [
                "Raise trigger selectivity and re-run S0->S5 ablation.",
                "Split long and short sides; disable the worse side before adding new indicators.",
            ]
        )
    if recommendation == "REFINE_CONTEXT_FILTERS":
        if useful_candidates:
            experiments.append(f"Test top context veto: {useful_candidates[0].get('filter')}.")
        experiments.append("Run market-type and volatility-bucket isolation for this trigger.")
    if recommendation == "REFINE_EXIT_MODEL":
        experiments.extend(
            [
                "Compare fixed ATR exits against MFE-aware fast escape.",
                "Check whether winners reach target before reversing into stale/SL exits.",
            ]
        )
    if "COST_FRAGILE" in tags:
        experiments.append("Re-run with stress execution costs; discard if PF remains below 1.0.")
    if "RISK_DAMAGE" in tags:
        experiments.append("Test no-trade veto for high ATR rank and recent loss-streak zones.")
    if not experiments and weakest:
        experiments.append(f"Start with weakest component: {weakest[0]['component']}.")
    return experiments[:5]


def _action_priority(failure_score: float, tags: list[str], recommendation: str) -> str:
    if recommendation == "DROP_OR_REWRITE_TRIGGER":
        return "P0_DROP"
    if failure_score >= 60.0 and ("OVERTRADING" in tags or "RISK_DAMAGE" in tags):
        return "P1_FIX_BEFORE_RETEST"
    if "CONTEXT_FILTERABLE" in tags:
        return "P2_RESEARCH_REFINEMENT"
    return "P3_OBSERVE"


def _load_optional_json(path: str | Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    report_path = Path(path)
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def _range_opportunities_by_trigger(range_report: dict[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
    if not range_report:
        return {}
    out: dict[str, list[dict[str, Any]]] = {}
    for item in range_report.get("triggers", []):
        trigger = str(item.get("trigger", ""))
        if not trigger:
            continue
        opportunities: list[dict[str, Any]] = []
        for row in item.get("suggested_filters", [])[:3]:
            opportunities.append(
                {
                    "type": "FILTER_RESEARCH",
                    "rule": row.get("filter"),
                    "feature": row.get("feature"),
                    "side": row.get("side"),
                    "profit_factor": row.get("profit_factor"),
                    "pnl": row.get("pnl"),
                    "trades": row.get("trades"),
                }
            )
        for row in item.get("suggested_vetoes", [])[:3]:
            opportunities.append(
                {
                    "type": "VETO_RESEARCH",
                    "rule": row.get("veto"),
                    "feature": row.get("feature"),
                    "side": row.get("side"),
                    "profit_factor": row.get("profit_factor"),
                    "pnl": row.get("pnl"),
                    "trades": row.get("trades"),
                }
            )
        out[trigger] = opportunities
    return out


def score_hypothesis_failure(hypothesis: dict[str, Any], bars: int) -> dict[str, Any]:
    """Return component scores and failure labels for one task hypothesis."""

    profile, summary = _best_exit(hypothesis)
    context_health, useful_candidates = _context_health(summary)
    components = {
        "edge_health": _edge_health(summary),
        "frequency_health": _frequency_health(hypothesis, summary, bars),
        "risk_health": _risk_health(summary),
        "exit_fit_health": _exit_fit_health(summary),
        "context_health": context_health,
        "filter_value_health": _filter_value_health(hypothesis),
        "cost_resilience_health": _cost_resilience_health(summary),
    }
    health = _round(sum(components.values()) / len(components))
    failure_score = _round(100.0 - health)
    tags = _tags(hypothesis, summary, components, useful_candidates)
    recommendation = _recommendation(tags, components)
    weakest = _weakest_components(components)
    next_experiments = _next_experiments(tags, recommendation, useful_candidates, weakest)
    return {
        "name": hypothesis.get("name"),
        "decision": hypothesis.get("decision"),
        "best_exit_profile": profile,
        "summary": {
            "trades": int(_metric(summary, "total_trades")),
            "signals": int(hypothesis.get("final_signals", {}).get("total", 0) or 0),
            "pnl_pct": _round(_metric(summary, "total_pnl_pct")),
            "profit_factor": _round(_metric(summary, "profit_factor")),
            "win_rate": _round(_metric(summary, "win_rate")),
            "max_drawdown": _round(_metric(summary, "max_drawdown")),
            "score": _round(_metric(summary, "score", -999.0)),
        },
        "component_health": components,
        "weakest_components": weakest,
        "failure_score": failure_score,
        "failure_tags": tags,
        "recommendation": recommendation,
        "action_priority": _action_priority(failure_score, tags, recommendation),
        "root_cause_summary": _root_cause_summary(tags, weakest, recommendation),
        "next_experiments": next_experiments,
        "top_context_filter_candidates": useful_candidates,
        "layer_effects": hypothesis.get("layer_effects", []),
    }


def build_failure_scorecard(task_report: dict[str, Any], range_report: dict[str, Any] | None = None) -> dict[str, Any]:
    bars = int(task_report.get("data", {}).get("bars", 0) or 0)
    rows = [score_hypothesis_failure(item, bars) for item in task_report.get("hypotheses", [])]
    ranked = sorted(rows, key=lambda item: (float(item["failure_score"]), -float(item["component_health"]["filter_value_health"])), reverse=True)
    range_opportunities = _range_opportunities_by_trigger(range_report)
    tag_counts: dict[str, int] = {}
    rec_counts: dict[str, int] = {}
    priority_counts: dict[str, int] = {}
    for row in rows:
        rec_counts[row["recommendation"]] = rec_counts.get(row["recommendation"], 0) + 1
        priority_counts[row["action_priority"]] = priority_counts.get(row["action_priority"], 0) + 1
        for tag in row["failure_tags"]:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    return {
        "schema_version": "failure_scorecard_v1",
        "report": "SOL_FAILURE_SCORECARD_V1",
        "generated_at_utc": utc_run_id("failure_scorecard", str(task_report.get("symbol", "SOL"))),
        "source_report": {
            "report": task_report.get("report"),
            "symbol": task_report.get("symbol"),
            "timeframe": task_report.get("timeframe"),
            "data": task_report.get("data"),
        },
        "range_report": {
            "report": range_report.get("report") if range_report else None,
            "samples": range_report.get("samples") if range_report else None,
        },
        "scoring_contract": {
            "component_scale": "0-100 health; lower means worse",
            "failure_score": "100 - average component health",
            "live_promotion": False,
            "strategy_candidate_generation": False,
        },
        "components": COMPONENTS,
        "scorecards": rows,
        "ranking_by_failure_score": [item["name"] for item in ranked],
        "failure_tag_counts": dict(sorted(tag_counts.items())),
        "recommendation_counts": dict(sorted(rec_counts.items())),
        "action_priority_counts": dict(sorted(priority_counts.items())),
        "playbook": [
            {
                "name": item["name"],
                "failure_score": item["failure_score"],
                "tags": item["failure_tags"],
                "recommendation": item["recommendation"],
                "action_priority": item["action_priority"],
                "root_cause_summary": item["root_cause_summary"],
                "next_experiments": item["next_experiments"],
                "range_opportunities": range_opportunities.get(str(item["name"]), []),
            }
            for item in ranked
        ],
    }


def build_report(
    task_report_path: str | Path = "analysis/task_indicator_report.json",
    range_report_path: str | Path | None = "analysis/feature_range_report.json",
) -> dict[str, Any]:
    path = Path(task_report_path)
    task_report = json.loads(path.read_text(encoding="utf-8"))
    range_report = _load_optional_json(range_report_path)
    return build_failure_scorecard(task_report, range_report)


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | source={report['source_report'].get('report')}")
    print(f"Recommendations: {report['recommendation_counts']}")
    print(f"Priorities: {report['action_priority_counts']}")
    print("Failure ranking: " + ", ".join(report["ranking_by_failure_score"]))
    for item in sorted(report["scorecards"], key=lambda row: row["failure_score"], reverse=True):
        summary = item["summary"]
        print(
            f"  {item['name']}: failure={item['failure_score']:.2f} "
            f"pf={summary['profit_factor']} pnl={summary['pnl_pct']:+.2f}% "
            f"dd={summary['max_drawdown']:.2f}% tags={','.join(item['failure_tags'])} "
            f"rec={item['recommendation']} priority={item['action_priority']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build failure attribution scorecard from task indicator report")
    parser.add_argument("--task-report", default="analysis/task_indicator_report.json")
    parser.add_argument("--range-report", default="analysis/feature_range_report.json")
    parser.add_argument("--save", default="analysis/failure_scorecard_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(args.task_report, args.range_report)
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        symbol = str(report.get("source_report", {}).get("symbol", "SOL"))
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("failure_scorecard", symbol, str(report.get("source_report", {}).get("timeframe", "15m"))),
            run_type="failure_scorecard",
            symbol=symbol,
            timeframe=str(report.get("source_report", {}).get("timeframe", "15m")),
            data_dir=ROOT / "data" / "historical",
            script="analysis/failure_scorecard.py",
            params={"task_report": str(args.task_report)},
            result={
                "ranking_by_failure_score": report["ranking_by_failure_score"],
                "failure_tag_counts": report["failure_tag_counts"],
                "recommendation_counts": report["recommendation_counts"],
                "range_report": report.get("range_report"),
            },
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
