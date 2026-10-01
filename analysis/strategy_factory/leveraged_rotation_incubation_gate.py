# -*- coding: utf-8 -*-
"""Incubation gate for the 2026 leveraged rotation risk overlay.

The goal is not to improve alpha. This module checks whether the selected
risk-hardening overlay has enough liquidation-buffer and path-risk evidence to
move into paper/shadow incubation. Live promotion remains blocked.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402


RISK_REPORT_PATH = ROOT / "analysis" / "reports" / "leveraged_rotation_risk_hardening_report.json"
RISK_LEDGER_PATH = ROOT / "analysis" / "reports" / "leveraged_rotation_risk_hardening_ledger.parquet"

# Research proxy only. Exact Binance maintenance tiers must be fetched from the
# account/exchange bracket endpoint before any live decision.
CONSERVATIVE_MAINTENANCE_RATE = 0.025
LIQUIDATION_FEE_BUFFER_RATE = 0.002
MIN_BUFFER_FOR_SHADOW_PCT = 50.0
MIN_P05_BUFFER_FOR_SHADOW_PCT = 60.0
MAX_DD_FOR_SHADOW_PCT = 35.0
MAX_MC_P95_DD_FOR_SHADOW_PCT = 55.0
MAX_WORST_TRADE_FOR_SHADOW_PCT = -25.0


def load_risk_report(path: Path = RISK_REPORT_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_overlay_ledger(overlay: str, path: Path = RISK_LEDGER_PATH) -> pd.DataFrame:
    ledger = pd.read_parquet(path)
    selected = ledger[ledger["overlay"] == overlay].copy()
    if selected.empty:
        raise ValueError(f"overlay not found in ledger: {overlay}")
    selected["entry_time"] = pd.to_datetime(selected["entry_time"])
    selected["exit_time"] = pd.to_datetime(selected["exit_time"])
    return selected.sort_values(["entry_time", "symbol", "component"], kind="mergesort").reset_index(drop=True)


def liquidation_distance_bps(
    effective_leverage: float,
    *,
    maintenance_rate: float = CONSERVATIVE_MAINTENANCE_RATE,
    liquidation_fee_buffer_rate: float = LIQUIDATION_FEE_BUFFER_RATE,
) -> float:
    if effective_leverage <= 0:
        raise ValueError("effective_leverage must be positive")
    distance = (1.0 / effective_leverage) - maintenance_rate - liquidation_fee_buffer_rate
    return float(max(distance, 0.0) * 10000.0)


def add_liquidation_proxy_columns(ledger: pd.DataFrame) -> pd.DataFrame:
    out = ledger.copy()
    out["liquidation_distance_bps_proxy"] = out["effective_leverage"].astype(float).map(liquidation_distance_bps)
    out["liquidation_buffer_bps_proxy"] = (
        out["liquidation_distance_bps_proxy"] - pd.to_numeric(out["mae_bps"], errors="coerce")
    )
    out["liquidation_buffer_pct_proxy"] = (
        out["liquidation_buffer_bps_proxy"] / out["liquidation_distance_bps_proxy"] * 100.0
    )
    out.loc[out["liquidation_distance_bps_proxy"] <= 0, "liquidation_buffer_pct_proxy"] = -100.0
    out["liquidation_proxy_breach"] = out["liquidation_buffer_bps_proxy"] <= 0.0
    return out


def liquidation_buffer_summary(ledger: pd.DataFrame) -> dict[str, Any]:
    scored = add_liquidation_proxy_columns(ledger)
    buffer = scored["liquidation_buffer_pct_proxy"]
    return {
        "model": "CONSERVATIVE_PROXY_NOT_EXCHANGE_EXACT",
        "maintenance_rate_assumption": CONSERVATIVE_MAINTENANCE_RATE,
        "liquidation_fee_buffer_rate_assumption": LIQUIDATION_FEE_BUFFER_RATE,
        "exact_exchange_brackets_loaded": False,
        "trades": int(len(scored)),
        "proxy_breaches": int(scored["liquidation_proxy_breach"].sum()),
        "min_buffer_pct": float(buffer.min()),
        "p05_buffer_pct": float(buffer.quantile(0.05)),
        "p10_buffer_pct": float(buffer.quantile(0.10)),
        "median_buffer_pct": float(buffer.quantile(0.50)),
        "worst_rows": scored.sort_values("liquidation_buffer_pct_proxy")
        .head(10)[
            [
                "entry_time",
                "symbol",
                "component",
                "effective_leverage",
                "mae_bps",
                "liquidation_distance_bps_proxy",
                "liquidation_buffer_pct_proxy",
                "portfolio_return_pct",
                "deleveraged",
            ]
        ]
        .to_dict(orient="records"),
        "per_symbol": {
            symbol: {
                "trades": int(len(group)),
                "max_effective_leverage": float(group["effective_leverage"].max()),
                "max_mae_bps": float(pd.to_numeric(group["mae_bps"], errors="coerce").max()),
                "min_buffer_pct": float(group["liquidation_buffer_pct_proxy"].min()),
                "p05_buffer_pct": float(group["liquidation_buffer_pct_proxy"].quantile(0.05)),
            }
            for symbol, group in scored.groupby("symbol")
        },
    }


def _gate(name: str, passed: bool, value: Any, threshold: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "value": value, "threshold": threshold}


def evaluate_incubation_readiness(risk_report: dict[str, Any], liquidation: dict[str, Any]) -> dict[str, Any]:
    overlay_name = risk_report.get("recommended_research_overlay")
    variant = next(row for row in risk_report["variants"] if row["name"] == overlay_name)
    summary = variant["summary"]
    calendar = summary["calendar"]
    mc_p95 = summary["monte_carlo_order_risk"]["max_drawdown_pct"]["p95"]
    gates = [
        _gate("research_only_contract", risk_report.get("research_only") is True, risk_report.get("research_only"), True),
        _gate("live_promotion_false", risk_report.get("live_promotion") is False, risk_report.get("live_promotion"), False),
        _gate(
            "strategy_candidate_generation_false",
            risk_report.get("strategy_candidate_generation") is False,
            risk_report.get("strategy_candidate_generation"),
            False,
        ),
        _gate("stress_return_positive", summary["compounded_return_pct"] > 0.0, summary["compounded_return_pct"], "> 0"),
        _gate("q1_positive", calendar["q1"]["compounded_return_pct"] > 0.0, calendar["q1"]["compounded_return_pct"], "> 0"),
        _gate("q2_positive", calendar["q2"]["compounded_return_pct"] > 0.0, calendar["q2"]["compounded_return_pct"], "> 0"),
        _gate("max_dd_shadow_limit", summary["max_drawdown_pct"] <= MAX_DD_FOR_SHADOW_PCT, summary["max_drawdown_pct"], f"<= {MAX_DD_FOR_SHADOW_PCT}"),
        _gate("mc_p95_dd_shadow_limit", mc_p95 <= MAX_MC_P95_DD_FOR_SHADOW_PCT, mc_p95, f"<= {MAX_MC_P95_DD_FOR_SHADOW_PCT}"),
        _gate(
            "worst_trade_shadow_limit",
            summary["worst_trade_pct"] >= MAX_WORST_TRADE_FOR_SHADOW_PCT,
            summary["worst_trade_pct"],
            f">= {MAX_WORST_TRADE_FOR_SHADOW_PCT}",
        ),
        _gate("no_proxy_liquidation_breach", liquidation["proxy_breaches"] == 0, liquidation["proxy_breaches"], 0),
        _gate(
            "min_liquidation_buffer",
            liquidation["min_buffer_pct"] >= MIN_BUFFER_FOR_SHADOW_PCT,
            liquidation["min_buffer_pct"],
            f">= {MIN_BUFFER_FOR_SHADOW_PCT}",
        ),
        _gate(
            "p05_liquidation_buffer",
            liquidation["p05_buffer_pct"] >= MIN_P05_BUFFER_FOR_SHADOW_PCT,
            liquidation["p05_buffer_pct"],
            f">= {MIN_P05_BUFFER_FOR_SHADOW_PCT}",
        ),
    ]
    failed = [gate["name"] for gate in gates if not gate["passed"]]
    shadow_ready = not failed
    return {
        "state": "SHADOW_INCUBATION_READY_PROXY_PASS" if shadow_ready else "SHADOW_INCUBATION_BLOCKED",
        "live_state": "LIVE_BLOCKED",
        "reason": (
            "Risk proxy gates pass; begin paper/shadow monitoring only."
            if shadow_ready
            else "One or more risk proxy gates failed; do not incubate yet."
        ),
        "gates": gates,
        "failed_gates": failed,
        "required_next_evidence": [
            "Fresh Q3+ shadow events with the exact same overlay rule.",
            "Exchange bracket / maintenance margin model loaded from Binance before live use.",
            "Live-fee-tier and slippage measurement from paper execution.",
            "Kill switch test for cooldown state persistence across process restarts.",
        ],
    }


def build_report() -> dict[str, Any]:
    risk_report = load_risk_report()
    overlay = risk_report["recommended_research_overlay"]
    ledger = load_overlay_ledger(overlay)
    liquidation = liquidation_buffer_summary(ledger)
    incubation = evaluate_incubation_readiness(risk_report, liquidation)
    return {
        "schema_version": "leveraged_rotation_incubation_gate_v1",
        "report": "LEVERAGED_ROTATION_INCUBATION_GATE_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_risk_report": str(RISK_REPORT_PATH.relative_to(ROOT)),
        "source_risk_ledger": str(RISK_LEDGER_PATH.relative_to(ROOT)),
        "selected_overlay": overlay,
        "alpha_change": False,
        "risk_model": {
            "type": "liquidation_buffer_proxy",
            "exact_exchange_liquidation_model": False,
            "maintenance_rate_assumption": CONSERVATIVE_MAINTENANCE_RATE,
            "liquidation_fee_buffer_rate_assumption": LIQUIDATION_FEE_BUFFER_RATE,
            "warning": "Proxy passes do not authorize live trading.",
        },
        "liquidation_buffer": liquidation,
        "incubation": incubation,
        "decision": incubation["state"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate the 2026 leveraged rotation for paper/shadow incubation")
    parser.add_argument("--save", default="analysis/reports/leveraged_rotation_incubation_gate_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['decision']} overlay={report['selected_overlay']} "
        f"min_liq_buffer={report['liquidation_buffer']['min_buffer_pct']:.2f}% "
        f"live={report['incubation']['live_state']}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
