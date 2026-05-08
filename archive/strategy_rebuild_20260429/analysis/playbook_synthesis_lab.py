# -*- coding: utf-8 -*-
"""Synthesize research playbook seeds from task, range, and failure reports.

The output is validation-ready research structure, not a strategy candidate and
not live configuration.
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


PLAYBOOK_NAMES = [
    "short_continuation_breakdown",
    "vwap_reclaim_momentum",
    "liquidity_sweep_reversal_contextual",
    "fvg_retest_reaction",
]


def _load_json(path: str | Path) -> dict[str, Any] | None:
    report_path = Path(path)
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def load_research_inputs(
    *,
    task_report_path: str | Path = "analysis/task_indicator_report.json",
    range_report_path: str | Path = "analysis/feature_range_report.json",
    failure_report_path: str | Path = "analysis/failure_scorecard_report.json",
    flow_confirmation_report_path: str | Path = "analysis/flow_confirmation_report.json",
) -> dict[str, Any]:
    """Load available research reports. Missing optional reports are tolerated."""

    return {
        "task": _load_json(task_report_path),
        "range": _load_json(range_report_path),
        "failure": _load_json(failure_report_path),
        "flow_confirmation": _load_json(flow_confirmation_report_path),
        "paths": {
            "task": str(task_report_path),
            "range": str(range_report_path),
            "failure": str(failure_report_path),
            "flow_confirmation": str(flow_confirmation_report_path),
        },
    }


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _numeric_pf(value: Any) -> float:
    if value == "inf":
        return 999.0
    return _round(value)


def _range_trigger(range_report: dict[str, Any] | None, trigger: str) -> dict[str, Any]:
    if not range_report:
        return {}
    return next((item for item in range_report.get("triggers", []) if item.get("trigger") == trigger), {})


def _failure_card(failure_report: dict[str, Any] | None, trigger: str) -> dict[str, Any]:
    if not failure_report:
        return {}
    return next((item for item in failure_report.get("scorecards", []) if item.get("name") == trigger), {})


def _range_filters(trigger_report: dict[str, Any], *, side: str | None = None, features: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in trigger_report.get("suggested_filters", []):
        if side and item.get("side") != side:
            continue
        if features and item.get("feature") not in features:
            continue
        rows.append(
            {
                "rule": item.get("filter"),
                "feature": item.get("feature"),
                "side": item.get("side"),
                "range": item.get("range"),
                "profit_factor": item.get("profit_factor"),
                "pnl": item.get("pnl"),
                "trades": item.get("trades"),
                "source": "feature_range_lab",
            }
        )
    return rows


def _vetoes(trigger_report: dict[str, Any], *, side: str | None = None, features: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in trigger_report.get("suggested_vetoes", []):
        if side and item.get("side") != side:
            continue
        if features and item.get("feature") not in features:
            continue
        rows.append(
            {
                "rule": item.get("veto"),
                "feature": item.get("feature"),
                "side": item.get("side"),
                "range": item.get("range"),
                "profit_factor": item.get("profit_factor"),
                "pnl": item.get("pnl"),
                "trades": item.get("trades"),
                "source": "feature_range_lab",
            }
        )
    return rows


def _evidence_from_ranges(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"range_count": 0, "best_profit_factor": 0.0, "total_positive_pnl": 0.0, "total_trades": 0}
    return {
        "range_count": len(rows),
        "best_profit_factor": max(_numeric_pf(row.get("profit_factor")) for row in rows),
        "total_positive_pnl": _round(sum(max(0.0, _round(row.get("pnl"))) for row in rows)),
        "total_trades": int(sum(int(row.get("trades", 0) or 0) for row in rows)),
    }


def _risk_flags(failure_report: dict[str, Any] | None, triggers: list[str]) -> list[str]:
    flags: list[str] = []
    for trigger in triggers:
        card = _failure_card(failure_report, trigger)
        flags.extend(str(tag) for tag in card.get("failure_tags", []))
        priority = card.get("action_priority")
        if priority:
            flags.append(str(priority))
    return sorted(set(flags))


def _score_playbook(range_filters: list[dict[str, Any]], risk_flags: list[str], source_triggers: list[str]) -> dict[str, Any]:
    evidence = _evidence_from_ranges(range_filters)
    evidence_score = min(100.0, evidence["best_profit_factor"] * 18.0 + min(evidence["total_trades"], 250) * 0.08)
    confluence_score = min(100.0, len(source_triggers) * 25.0 + evidence["range_count"] * 10.0)
    risk_penalty = 0.0
    if "OVERTRADING" in risk_flags:
        risk_penalty += 12.0
    if "RISK_DAMAGE" in risk_flags:
        risk_penalty += 15.0
    if "COST_FRAGILE" in risk_flags:
        risk_penalty += 10.0
    risk_score = max(0.0, 100.0 - risk_penalty)
    synthesis_score = round(0.45 * evidence_score + 0.35 * confluence_score + 0.20 * risk_score, 4)
    return {
        "evidence_score": _round(evidence_score),
        "confluence_score": _round(confluence_score),
        "risk_score": _round(risk_score),
        "synthesis_score": synthesis_score,
    }


def _validation_priority(status: str) -> str:
    if status == "VALIDATION_READY":
        return "P1_VALIDATE_FIRST"
    if status == "WATCHLIST_ONLY":
        return "P2_WATCHLIST"
    return "P3_REJECT"


def _base_playbook(
    *,
    name: str,
    status: str,
    direction: str,
    market_hypothesis: str,
    source_triggers: list[str],
    range_filters: list[dict[str, Any]],
    vetoes: list[dict[str, Any]],
    risk_flags: list[str],
    exit_candidates: list[str],
    regime_filters: list[str],
    setup_conditions: list[str],
    flow_confirmations: list[str],
    external_sentinel: list[str],
    validation_rules: list[dict[str, Any]],
) -> dict[str, Any]:
    scores = _score_playbook(range_filters, risk_flags, source_triggers)
    evidence = _evidence_from_ranges(range_filters)
    return {
        "name": name,
        "status": status,
        "validation_priority": _validation_priority(status),
        "direction": direction,
        "market_hypothesis": market_hypothesis,
        "source_triggers": source_triggers,
        "regime_filters": regime_filters,
        "setup_conditions": setup_conditions,
        "range_filters": range_filters,
        "flow_confirmations": flow_confirmations,
        "vetoes": vetoes,
        "external_sentinel": external_sentinel,
        "exit_candidates": exit_candidates,
        "evidence_summary": evidence,
        "risk_flags": risk_flags,
        "scores": scores,
        "validation_rules": validation_rules if status == "VALIDATION_READY" else validation_rules[:2],
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
    }


def _short_continuation(inputs: dict[str, Any]) -> dict[str, Any]:
    range_report = inputs.get("range")
    failure_report = inputs.get("failure")
    breakout = _range_trigger(range_report, "breakout_structure_retest")
    pullback = _range_trigger(range_report, "trend_pullback_reaction")
    filters = []
    filters.extend(_range_filters(breakout, side="SHORT", features={"close_location_pct", "delta_ratio"}))
    filters.extend(_range_filters(pullback, side="SHORT", features={"close_location_pct", "flow_strength", "atr_pct_rank_200"}))
    filters = filters[:5]
    vetoes = _vetoes(breakout, side="SHORT", features={"close_location_pct"})[:1]
    vetoes.extend(_vetoes(pullback, side="LONG", features={"range_expansion_ratio", "corr_btc_96", "delta_ratio"})[:3])
    risk_flags = _risk_flags(failure_report, ["breakout_structure_retest", "trend_pullback_reaction"])
    status = "VALIDATION_READY" if any(row.get("feature") == "close_location_pct" for row in filters) and any(row.get("feature") == "delta_ratio" for row in filters) else "WATCHLIST_ONLY"
    return _base_playbook(
        name="short_continuation_breakdown",
        status=status,
        direction="SHORT",
        market_hypothesis="SOL 15m may show short continuation after structure breaks or failed pullbacks when the candle closes weak and sell flow confirms.",
        source_triggers=["breakout_structure_retest", "trend_pullback_reaction"],
        range_filters=filters,
        vetoes=vetoes,
        risk_flags=risk_flags,
        exit_candidates=["trend_runner", "fast_escape"],
        regime_filters=["trend_down", "volatile_expansion", "range allowed only if flow confirms"],
        setup_conditions=["structure break or failed pullback", "weak close location", "short side only"],
        flow_confirmations=["negative delta alignment", "sufficient participation", "bullish CVD divergence veto", "sell exhaustion or absorption anomaly veto"],
        external_sentinel=["veto if BTC strongly up and SOL/BTC correlation is high", "no-trade if BTC volatility is extreme"],
        validation_rules=[
            {"rule": "breakout_structure_retest SHORT AND close_location_pct <= 0.2454", "frozen": True},
            {"rule": "breakout_structure_retest SHORT AND delta_ratio between -0.3054 and -0.1382", "frozen": True},
            {"rule": "breakout_structure_retest SHORT AND close_location_pct <= 0.2454 AND delta_ratio between -0.3054 and -0.1382", "frozen": True},
            {"rule": "trend_pullback_reaction SHORT AND close_location_pct <= 0.1922", "frozen": True},
        ],
    )


def _vwap_reclaim(inputs: dict[str, Any]) -> dict[str, Any]:
    range_report = inputs.get("range")
    failure_report = inputs.get("failure")
    trigger = _range_trigger(range_report, "vwap_reclaim_reject")
    filters = _range_filters(trigger, side="LONG", features={"vwap_z_96", "delta_ratio", "participation_score"})[:4]
    vetoes = _vetoes(trigger, side="LONG", features={"overextension_down_pct_50", "sol_vs_btc_rs_96", "vwap_z_96"})[:4]
    risk_flags = _risk_flags(failure_report, ["vwap_reclaim_reject"])
    return _base_playbook(
        name="vwap_reclaim_momentum",
        status="WATCHLIST_ONLY" if filters else "REJECTED_SEED",
        direction="LONG",
        market_hypothesis="VWAP reclaim may work only when price is above value by a controlled amount and flow confirms, but the broad trigger remains weak.",
        source_triggers=["vwap_reclaim_reject"],
        range_filters=filters,
        vetoes=vetoes,
        risk_flags=risk_flags,
        exit_candidates=["baseline", "fast_escape"],
        regime_filters=["trend_up", "range with positive flow", "avoid chaos_no_trade"],
        setup_conditions=["VWAP reclaim", "controlled positive VWAP z-score"],
        flow_confirmations=["positive delta alignment", "participation not dry", "bearish CVD divergence veto"],
        external_sentinel=["veto if BTC and ETH both down while correlation is high"],
        validation_rules=[
            {"rule": "vwap_reclaim_reject LONG AND vwap_z_96 between 0.5443 and 2.6779", "frozen": True},
        ],
    )


def _liquidity_sweep(inputs: dict[str, Any]) -> dict[str, Any]:
    range_report = inputs.get("range")
    failure_report = inputs.get("failure")
    trigger = _range_trigger(range_report, "liquidity_sweep_reversal")
    filters = _range_filters(trigger, side="LONG", features={"delta_ratio", "taker_buy_ratio", "close_location_pct"})[:4]
    vetoes = _vetoes(trigger, side="LONG", features={"sol_vs_btc_rs_96", "flow_strength", "btc_vol_rank"})[:4]
    risk_flags = _risk_flags(failure_report, ["liquidity_sweep_reversal"])
    return _base_playbook(
        name="liquidity_sweep_reversal_contextual",
        status="WATCHLIST_ONLY" if filters else "REJECTED_SEED",
        direction="LONG_PRIMARY_RESEARCH",
        market_hypothesis="Liquidity sweep reversal may need positive flow recovery and SOL relative strength; weak SOL/BTC context should veto longs.",
        source_triggers=["liquidity_sweep_reversal"],
        range_filters=filters,
        vetoes=vetoes,
        risk_flags=risk_flags,
        exit_candidates=["mean_revert_snap", "fast_escape"],
        regime_filters=["range", "volatile_expansion only with absorption recovery"],
        setup_conditions=["liquidity sweep", "close recovery after sweep"],
        flow_confirmations=["absorption plus close recovery", "positive delta recovery", "participation not dry"],
        external_sentinel=["veto long reversal when SOL/BTC relative strength is weak", "veto high BTC volatility"],
        validation_rules=[
            {"rule": "liquidity_sweep_reversal LONG AND delta_ratio between 0.1168 and 0.3546", "frozen": True},
            {"rule": "veto LONG when sol_vs_btc_rs_96 between -0.0355 and -0.0119", "frozen": True},
        ],
    )


def _fvg_seed(inputs: dict[str, Any]) -> dict[str, Any]:
    range_report = inputs.get("range")
    failure_report = inputs.get("failure")
    trigger = _range_trigger(range_report, "fvg_retest_reaction")
    filters = _range_filters(trigger)
    vetoes = _vetoes(trigger)[:5]
    risk_flags = _risk_flags(failure_report, ["fvg_retest_reaction"])
    status = "REJECTED_SEED" if not filters else "WATCHLIST_ONLY"
    return _base_playbook(
        name="fvg_retest_reaction",
        status=status,
        direction="BOTH_REJECTED_RESEARCH",
        market_hypothesis="FVG retest did not produce a promising range in V1 and should not consume validation budget without new context.",
        source_triggers=["fvg_retest_reaction"],
        range_filters=filters,
        vetoes=vetoes,
        risk_flags=sorted(set([*risk_flags, "NO_PROMISING_RANGE"])),
        exit_candidates=["mean_revert_snap"],
        regime_filters=["not assigned"],
        setup_conditions=["FVG retest plus reaction; insufficient V1 evidence"],
        flow_confirmations=["requires new evidence before validation"],
        external_sentinel=["not assigned"],
        validation_rules=[],
    )


def synthesize_playbooks(inputs: dict[str, Any]) -> dict[str, Any]:
    """Synthesize research-only playbook seeds from loaded reports."""

    playbooks = [
        _short_continuation(inputs),
        _vwap_reclaim(inputs),
        _liquidity_sweep(inputs),
        _fvg_seed(inputs),
    ]
    ranking = sorted(
        playbooks,
        key=lambda item: (
            {"VALIDATION_READY": 2, "WATCHLIST_ONLY": 1, "REJECTED_SEED": 0}.get(item["status"], 0),
            float(item["scores"]["synthesis_score"]),
        ),
        reverse=True,
    )
    status_counts: dict[str, int] = {}
    for item in playbooks:
        status_counts[item["status"]] = status_counts.get(item["status"], 0) + 1
    return {
        "playbooks": playbooks,
        "ranking": [item["name"] for item in ranking],
        "status_counts": dict(sorted(status_counts.items())),
    }


def build_report(
    symbol: str = "SOL",
    *,
    task_report_path: str | Path = "analysis/task_indicator_report.json",
    range_report_path: str | Path = "analysis/feature_range_report.json",
    failure_report_path: str | Path = "analysis/failure_scorecard_report.json",
    flow_confirmation_report_path: str | Path = "analysis/flow_confirmation_report.json",
) -> dict[str, Any]:
    inputs = load_research_inputs(
        task_report_path=task_report_path,
        range_report_path=range_report_path,
        failure_report_path=failure_report_path,
        flow_confirmation_report_path=flow_confirmation_report_path,
    )
    synthesized = synthesize_playbooks(inputs)
    source_reports = {
        name: report.get("report") if isinstance(report, dict) else None
        for name, report in inputs.items()
        if name != "paths"
    }
    return {
        "schema_version": "playbook_synthesis_lab_v1",
        "report": "SOL_PLAYBOOK_SYNTHESIS_LAB_V1",
        "generated_at_utc": utc_run_id("playbook_synthesis_lab", symbol),
        "symbol": symbol.upper(),
        "timeframe": "15m",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_reports": source_reports,
        "source_paths": inputs["paths"],
        "overfit_guards": [
            "Range discoveries may share the same trade cluster; overlap/Jaccard validation is required next.",
            "Exact bin thresholds are frozen and must not be optimized in this sprint.",
            "Validation rules are research hypotheses, not strategy candidates.",
            "Range neighborhood testing is deferred to the validation sprint.",
        ],
        **synthesized,
    }


def summarize_playbook_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report": report.get("report"),
        "ranking": report.get("ranking"),
        "status_counts": report.get("status_counts"),
        "validation_ready": [
            item.get("name")
            for item in report.get("playbooks", [])
            if item.get("status") == "VALIDATION_READY"
        ],
    }


def print_summary(report: dict[str, Any]) -> None:
    print(f"{report['report']} | {report['symbol']} | statuses={report['status_counts']}")
    print("Ranking: " + ", ".join(report["ranking"]))
    for name in report["ranking"]:
        item = next(row for row in report["playbooks"] if row["name"] == name)
        print(
            f"  {item['name']}: {item['status']} priority={item['validation_priority']} "
            f"score={item['scores']['synthesis_score']} direction={item['direction']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize SOL research playbook seeds")
    parser.add_argument("--symbol", default="SOL")
    parser.add_argument("--task-report", default="analysis/task_indicator_report.json")
    parser.add_argument("--range-report", default="analysis/feature_range_report.json")
    parser.add_argument("--failure-report", default="analysis/failure_scorecard_report.json")
    parser.add_argument("--flow-confirmation-report", default="analysis/flow_confirmation_report.json")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--save", default="analysis/playbook_synthesis_report.json")
    parser.add_argument("--ledger", action="store_true")
    args = parser.parse_args()

    report = build_report(
        args.symbol,
        task_report_path=args.task_report,
        range_report_path=args.range_report,
        failure_report_path=args.failure_report,
        flow_confirmation_report_path=args.flow_confirmation_report,
    )
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print_summary(report)
    print(f"Saved: {save_path}")
    if args.ledger:
        manifest_path = write_manifest(
            root=ROOT,
            run_id=utc_run_id("playbook_synthesis_lab", args.symbol, "15m"),
            run_type="playbook_synthesis_lab",
            symbol=args.symbol,
            timeframe="15m",
            data_dir=Path(args.data_dir),
            script="analysis/playbook_synthesis_lab.py",
            params={"symbol": args.symbol.upper()},
            result=summarize_playbook_report(report),
            output_path=save_path,
        )
        print(f"Evidence manifest: {manifest_path}")


if __name__ == "__main__":
    main()
