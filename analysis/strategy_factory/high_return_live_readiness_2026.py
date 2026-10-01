# -*- coding: utf-8 -*-
"""Live/shadow readiness audit for high-return portfolio candidates."""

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
from live_trading.core.config import BotConfig  # noqa: E402


PORTFOLIO_GATE_REPORT = ROOT / "analysis" / "reports" / "high_return_portfolio_gate_2026_report.json"
SETTINGS_PATH = ROOT / "config" / "settings.yaml"
PORTFOLIO_GATE_LEDGER = ROOT / "analysis" / "reports" / "high_return_portfolio_gate_2026_ledger.parquet"
LIVE_RISK_REPORT = ROOT / "analysis" / "reports" / "live_risk_candidate_2026_report.json"
LIVE_RISK_CANDIDATE_ID = "CANDIDATE_SINGLE_SLEEVE_01_LIVE_RISK_V1"
LIVE_RISK_SOURCE_ID = "CANDIDATE_SINGLE_SLEEVE_01"

LIVE_SUPPORTED_COMPONENTS = {
    "BTC": {
        "spot_perp::spot_flat_perp_panic_long::d4::x48::mid20_stop_low20_or_fixed",
    },
    "SOL": {
        "spot_perp::spot_large_spread_extreme_long::d8::x48::fixed",
    },
    "ETH": {
        "context::premium_discount_ema21_reclaim_long::d2::x8::fixed",
        "context::premium_discount_reclaim_long::d6::x32::fixed",
    },
}

LIVE_REQUIRED_CONTEXT = {
    "SOL": [
        "spot_perp_flow_ready",
        "spot_perp_large_spread_z96",
        "close_location",
        "taker_buy_ratio",
        "atr",
    ],
    "ETH": [
        "premium_z96",
        "premium_delta4",
        "close_location",
        "taker_buy_ratio",
        "ema21_reclaim",
        "atr",
    ],
    "BTC": [
        "spot_perp_flow_ready",
        "perp_agg_delta_ratio",
        "spot_agg_delta_ratio",
        "premium_z96",
        "close_location",
        "mid20",
        "low20_prev",
        "atr",
    ],
}


def component_symbol_from_key(key: str) -> str:
    if key.startswith("BTC::"):
        return "BTC"
    if key.startswith("ETH::"):
        return "ETH"
    if key.startswith("SOL::"):
        return "SOL"
    raise ValueError(f"cannot infer symbol from stack key={key}")


def parse_candidate_components(candidate_id: str) -> dict[str, list[str]]:
    if not candidate_id.startswith("portfolio::"):
        raise ValueError(f"candidate_id must start with portfolio::, got {candidate_id}")
    result: dict[str, list[str]] = {}
    for stack in candidate_id.removeprefix("portfolio::").split("||"):
        symbol, component_blob = stack.split("::", 1)
        result.setdefault(symbol, [])
        for component in component_blob.split("+"):
            result[symbol].append(component)
    return result


def sleeve_component_catalog() -> dict[str, dict[str, Any]]:
    return {
        "SLEEVE_01": {
            "candidate_id": (
                "portfolio::BTC::spot_perp::spot_flat_perp_panic_long::d4::x48::mid20_stop_low20_or_fixed"
                "||ETH::context::premium_discount_reclaim_long::d6::x32::fixed"
            ),
            "filter": None,
        },
        "SLEEVE_02": {
            "candidate_id": (
                "portfolio::ETH::context::premium_discount_ema21_reclaim_long::d2::x8::fixed"
                "+context::premium_discount_reclaim_long::d6::x32::fixed"
                "||SOL::spot_perp::spot_large_spread_extreme_long::d8::x48::fixed"
            ),
            "filter": None,
        },
        "SLEEVE_05": {
            "candidate_id": (
                "portfolio::BTC::spot_perp::spot_flat_perp_panic_long::d4::x48::mid20_stop_low20_or_fixed"
                "||ETH::context::premium_discount_reclaim_long::d6::x32::fixed"
                "||SOL::spot_perp::spot_large_spread_extreme_long::d8::x48::fixed"
            ),
            "filter": None,
        },
        "SLEEVE_07": {
            "candidate_id": (
                "portfolio::BTC::spot_perp::spot_flat_perp_panic_long::d4::x48::mid20_stop_low20_or_fixed"
                "||ETH::context::premium_discount_ema21_reclaim_long::d2::x8::fixed"
                "+context::premium_discount_reclaim_long::d6::x32::fixed"
            ),
            "filter": "veto_session::US",
        },
    }


def components_for_sleeves(sleeves: list[str]) -> dict[str, list[str]]:
    catalog = sleeve_component_catalog()
    out: dict[str, set[str]] = {}
    for sleeve_id in sleeves:
        if sleeve_id not in catalog:
            continue
        for symbol, components in parse_candidate_components(catalog[sleeve_id]["candidate_id"]).items():
            out.setdefault(symbol, set()).update(components)
    return {symbol: sorted(values) for symbol, values in out.items()}


def audit_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    sleeves = list(candidate.get("sleeves", []))
    components = components_for_sleeves(sleeves)
    missing = []
    for symbol, keys in components.items():
        supported = LIVE_SUPPORTED_COMPONENTS.get(symbol, set())
        for key in keys:
            if key not in supported:
                missing.append({"symbol": symbol, "component": key})
    unsupported_symbols = sorted(symbol for symbol in components if symbol not in LIVE_SUPPORTED_COMPONENTS)
    required_context = {
        symbol: LIVE_REQUIRED_CONTEXT.get(symbol, [])
        for symbol in sorted(components)
    }
    config_gaps = []
    cfg = BotConfig.from_project_config(ROOT)
    expected_components = sorted(component for values in components.values() for component in values)
    configured_components = sorted(str(value) for value in (cfg.research_paper_components or []))
    expected_candidate_id = (
        LIVE_RISK_CANDIDATE_ID
        if str(candidate.get("candidate_id")) == LIVE_RISK_SOURCE_ID
        else str(candidate.get("candidate_id"))
    )
    if str(cfg.research_paper_candidate_id) != expected_candidate_id:
        config_gaps.append(
            {
                "type": "paper_candidate_not_selected",
                "configured": str(cfg.research_paper_candidate_id),
                "required": expected_candidate_id,
            }
        )
    if configured_components != expected_components:
        config_gaps.append(
            {
                "type": "paper_component_allowlist_mismatch",
                "configured": configured_components,
                "required": expected_components,
            }
        )
    overlays = []
    if PORTFOLIO_GATE_LEDGER.exists():
        ledger = pd.read_parquet(PORTFOLIO_GATE_LEDGER, columns=["portfolio_candidate_id", "overlay"])
        overlays = sorted(
            str(value)
            for value in ledger.loc[
                ledger["portfolio_candidate_id"] == candidate.get("candidate_id"), "overlay"
            ].dropna().unique()
        )
        if len(overlays) != 1:
            config_gaps.append(
                {
                    "type": "mixed_risk_overlays",
                    "overlays": overlays,
                    "reason": "Candidate has no single executable risk policy.",
                }
            )
        elif overlays[0].startswith("static_") and bool(cfg.research_overlay_enabled):
            config_gaps.append({"type": "static_candidate_requires_overlay_disabled"})
        elif overlays[0].startswith("cooldown_") and not bool(cfg.research_overlay_enabled):
            config_gaps.append({"type": "cooldown_candidate_requires_overlay_enabled"})
    decision = (
        "READY_FOR_SHADOW_INCUBATION"
        if not missing and not unsupported_symbols and not config_gaps
        else "BLOCKED_MISSING_LIVE_MAPPING"
    )
    risk_report = {}
    if LIVE_RISK_REPORT.exists():
        risk_report = json.loads(LIVE_RISK_REPORT.read_text(encoding="utf-8"))
    risk_ready = (
        str(candidate.get("candidate_id")) != LIVE_RISK_SOURCE_ID
        or (
            risk_report.get("candidate_id") == LIVE_RISK_CANDIDATE_ID
            and risk_report.get("decision") == "LIVE_RISK_PAPER_READY_RESEARCH_ONLY"
            and bool(cfg.research_paper_risk_sizing_enabled)
        )
    )
    if not risk_ready:
        config_gaps.append({"type": "live_risk_candidate_evidence_missing_or_failed"})
        decision = "BLOCKED_MISSING_LIVE_MAPPING"
    return {
        "candidate_id": expected_candidate_id,
        "source_candidate_id": candidate.get("candidate_id"),
        "research_decision": candidate.get("decision"),
        "sleeves": sleeves,
        "components": components,
        "required_live_context": required_context,
        "missing_live_components": missing,
        "unsupported_symbols": unsupported_symbols,
        "config_gaps": config_gaps,
        "risk_overlay_contract": {"overlays": overlays, "coherent": len(overlays) == 1},
        "risk_sizing_contract": {
            "enabled": bool(cfg.research_paper_risk_sizing_enabled),
            "evidence_ready": risk_ready,
            "report": str(LIVE_RISK_REPORT.relative_to(ROOT)),
        },
        "live_readiness_decision": decision,
    }


def load_portfolio_gate(path: Path = PORTFOLIO_GATE_REPORT) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_report(path: Path = PORTFOLIO_GATE_REPORT) -> dict[str, Any]:
    portfolio = load_portfolio_gate(path)
    candidates = portfolio.get("incubation_ready_candidates", [])
    audits = [audit_candidate(candidate) for candidate in candidates]
    ready = [row for row in audits if row["live_readiness_decision"] == "READY_FOR_SHADOW_INCUBATION"]
    blocked = [row for row in audits if row["live_readiness_decision"] != "READY_FOR_SHADOW_INCUBATION"]
    if blocked:
        next_required_engineering = [
            "Resolve missing live component mappings before shadow/paper incubation.",
            "Resolve symbol leverage/config gaps before shadow/paper incubation.",
            "Run live research-context audit and require BTC/ETH/SOL latest required columns to be non-null.",
            "Do not enable research_live_execution_enabled.",
        ]
    else:
        next_required_engineering = [
            "Run live_research_context_audit_2026 and require all symbols to pass latest-column readiness.",
            "Start research-paper/shadow incubation only; do not enable research_live_execution_enabled.",
            "Record closed-candle parity decisions and compare paper fills against backtest contracts before any live discussion.",
        ]
    return {
        "schema_version": "high_return_live_readiness_2026_v1",
        "report": "HIGH_RETURN_LIVE_READINESS_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_portfolio_gate": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
        "summary": {
            "incubation_ready_research_candidates": len(candidates),
            "ready_for_shadow_incubation": len(ready),
            "blocked_missing_live_mapping": len(blocked),
        },
        "live_supported_components": {
            symbol: sorted(components)
            for symbol, components in LIVE_SUPPORTED_COMPONENTS.items()
        },
        "candidate_audits": audits,
        "next_required_engineering": next_required_engineering,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_return_live_readiness_2026_report.json")
    args = parser.parse_args()
    report = build_report()
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} ready={report['summary']['ready_for_shadow_incubation']} "
        f"blocked={report['summary']['blocked_missing_live_mapping']}"
    )
    print(f"Saved: {save}")


if __name__ == "__main__":
    main()
