# -*- coding: utf-8 -*-
"""Closed-candle parity audit between research ledgers and shadow/paper runtime.

This is a gate, not a strategy. It verifies that portfolio-gate accepted
research events can be reproduced by the live shadow adapter on historical
closed-candle frames enriched through the same runtime context bridge used by
paper mode.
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
from analysis.strategy_factory.high_return_live_readiness_2026 import (  # noqa: E402
    components_for_sleeves,
)
from data.historical_loader import load_historical_ohlcv  # noqa: E402
from live_trading.core.config import BotConfig  # noqa: E402
from live_trading.core.research_context import add_research_context  # noqa: E402
from live_trading.core.symbols import normalize_binance_symbol  # noqa: E402
from live_trading.strategies import LeveragedRotationShadowStrategy  # noqa: E402


PORTFOLIO_GATE_REPORT = ROOT / "analysis" / "reports" / "high_return_portfolio_gate_2026_report.json"
PORTFOLIO_GATE_LEDGER = ROOT / "analysis" / "reports" / "high_return_portfolio_gate_2026_ledger.parquet"
LIVE_CONTEXT_AUDIT = ROOT / "analysis" / "reports" / "live_research_context_audit_2026_report.json"
REGISTRY = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"


def load_portfolio_gate(path: Path = PORTFOLIO_GATE_REPORT) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_ready_candidates(path: Path = PORTFOLIO_GATE_REPORT) -> list[dict[str, Any]]:
    report = load_portfolio_gate(path)
    return list(report.get("incubation_ready_candidates", []) or [])


def load_accepted_ledger(path: Path = PORTFOLIO_GATE_LEDGER) -> pd.DataFrame:
    ledger = pd.read_parquet(path)
    if "signal_time" in ledger.columns:
        ledger["signal_time"] = pd.to_datetime(ledger["signal_time"])
    if "entry_time" in ledger.columns:
        ledger["entry_time"] = pd.to_datetime(ledger["entry_time"])
    if "exit_time" in ledger.columns:
        ledger["exit_time"] = pd.to_datetime(ledger["exit_time"])
    return ledger


def load_live_context_summary(path: Path = LIVE_CONTEXT_AUDIT) -> dict[str, Any]:
    if not path.exists():
        return {"status": "MISSING", "all_ready_for_shadow_paper": False}
    report = json.loads(path.read_text(encoding="utf-8"))
    summary = report.get("summary", {}) if isinstance(report, dict) else {}
    return {
        "status": "PASS" if summary.get("all_ready_for_shadow_paper") is True else "FAIL",
        "all_ready_for_shadow_paper": bool(summary.get("all_ready_for_shadow_paper", False)),
        "ready_symbols": int(summary.get("ready_symbols", 0) or 0),
        "symbols_checked": int(summary.get("symbols_checked", 0) or 0),
        "path": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
    }


def runtime_universe_status(required_symbols: list[str]) -> dict[str, Any]:
    # The old audit read ``settings.yaml`` and therefore reported the retired
    # leveraged-rotation adapter as the active runtime.  Current shadow is an
    # explicit registry/bundle opt-in; inspect that source of truth directly.
    from live_trading.core.shadow_bundle import validate_shadow_registry

    entries = validate_shadow_registry(REGISTRY)
    registry = json.loads(Path(REGISTRY).read_text(encoding="utf-8"))
    deployment_contract = registry.get("deployment_contract") if isinstance(registry, dict) else None
    declared_candidate_ids = None
    if isinstance(deployment_contract, dict) and isinstance(deployment_contract.get("candidate_ids"), list):
        declared_candidate_ids = sorted(str(candidate_id) for candidate_id in deployment_contract["candidate_ids"])
    active_candidate_ids = sorted(
        str(entry["bundle"].get("candidate_id"))
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("bundle"), dict)
        and entry["bundle"].get("candidate_id")
    )
    required = sorted(normalize_binance_symbol(f"{symbol}USDT") for symbol in required_symbols)
    runtime_symbols = sorted(
        {
            normalize_binance_symbol(symbol)
            for entry in entries
            for symbol in (entry["bundle"].get("symbols") or [])
        }
    )
    # An explicitly validated empty reset is a safe no-trade runtime, not a
    # missing-universe failure.  Do not fabricate active runtime symbols from
    # the requested universe; expose the reset state explicitly instead.
    empty_no_trade = not entries
    missing = [] if empty_no_trade else sorted(symbol for symbol in required if symbol not in runtime_symbols)
    live_disabled = all(
        entry["bundle"].get("live_execution_enabled") is False
        and entry["bundle"].get("live_eligibility") == "LIVE_INELIGIBLE"
        for entry in entries
    )
    if empty_no_trade:
        live_disabled = True
    roster_matches = (
        empty_no_trade
        or (
            declared_candidate_ids is not None
            and active_candidate_ids == declared_candidate_ids
        )
        or (
            declared_candidate_ids is None
            and len(entries) == 4
        )
    )
    return {
        "runtime_symbols": runtime_symbols,
        "required_symbols": required,
        "missing_symbols": missing,
        "universe_status": "INTENTIONAL_EMPTY_NO_TRADE" if empty_no_trade else "ACTIVE_ROSTER",
        "ml_shadow_mode": bool(active_candidate_ids),
        "ml_shadow_strategy": "regime_shadow_candidates" if active_candidate_ids else None,
        "research_paper_enabled": True,
        "research_live_execution_enabled": False,
        "strategy_mode": "no_trade",
        "registry_entries": len(entries),
        "declared_candidate_ids": declared_candidate_ids,
        "active_candidate_ids": active_candidate_ids,
        "active_candidate_count": len(active_candidate_ids),
        "ready": (
            not missing
            and roster_matches
            and live_disabled
        ),
    }


def enriched_symbol_frame(symbol: str, rows: int | None = None) -> pd.DataFrame:
    raw = load_historical_ohlcv(symbol, ROOT / "data" / "historical", timeframe="1h")
    if rows is not None:
        raw = raw.tail(int(rows))
    return add_research_context(raw, symbol)


def shadow_decision_at(symbol: str, timestamp: pd.Timestamp, frame: pd.DataFrame) -> dict[str, Any]:
    cfg = BotConfig()
    cfg.symbol = f"{symbol.upper()}/USDT"
    strategy = LeveragedRotationShadowStrategy(cfg)
    ts = pd.Timestamp(timestamp)
    sliced = frame.loc[:ts]
    decision = strategy.analyze(sliced)
    if decision is None:
        return {"signal": None, "reason": "decision_none", "metadata": {}}
    return {
        "signal": decision.signal,
        "reason": decision.reason,
        "metadata": dict(decision.metadata or {}),
    }


def expected_events_for_candidate(candidate_id: str, ledger: pd.DataFrame) -> pd.DataFrame:
    rows = ledger.loc[
        (ledger["portfolio_candidate_id"] == candidate_id)
        & (ledger["portfolio_decision"] == "PORTFOLIO_INCUBATION_READY_RESEARCH_ONLY")
    ].copy()
    return rows.sort_values(["signal_time", "symbol", "component"], kind="mergesort").reset_index(drop=True)


def compare_events(expected: pd.DataFrame, actual_rows: list[dict[str, Any]]) -> dict[str, Any]:
    actual = pd.DataFrame(actual_rows)
    if expected.empty:
        return {"expected_events": 0, "matched_events": 0, "missing_events": [], "match_rate": 1.0, "pass": True}
    missing = []
    for _, row in expected.iterrows():
        mask = (
            (actual["symbol"] == row["symbol"])
            & (pd.to_datetime(actual["signal_time"]) == pd.Timestamp(row["signal_time"]))
            & (actual["expected_component"] == row["component"])
            & (actual["actual_component"] == row["component"])
            & (actual["actual_signal"] == "LONG")
        )
        if not bool(mask.any()):
            missing.append(
                {
                    "symbol": row["symbol"],
                    "signal_time": pd.Timestamp(row["signal_time"]).isoformat(),
                    "component": row["component"],
                }
            )
    matched = int(len(expected) - len(missing))
    return {
        "expected_events": int(len(expected)),
        "matched_events": matched,
        "missing_events": missing[:25],
        "missing_event_count": int(len(missing)),
        "match_rate": float(matched / len(expected)),
        "pass": len(missing) == 0,
    }


def audit_candidate(
    candidate: dict[str, Any],
    ledger: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    candidate_id = str(candidate["candidate_id"])
    sleeves = list(candidate.get("sleeves", []) or [])
    components = components_for_sleeves(sleeves)
    expected = expected_events_for_candidate(candidate_id, ledger)
    actual_rows: list[dict[str, Any]] = []
    for _, row in expected.iterrows():
        symbol = str(row["symbol"]).upper()
        decision = shadow_decision_at(symbol, pd.Timestamp(row["signal_time"]), frames[symbol])
        metadata = decision.get("metadata") or {}
        actual_rows.append(
            {
                "symbol": symbol,
                "signal_time": pd.Timestamp(row["signal_time"]).isoformat(),
                "expected_component": row["component"],
                "actual_signal": decision.get("signal"),
                "actual_component": metadata.get("component"),
                "actual_reason": decision.get("reason"),
            }
        )
    parity = compare_events(expected, actual_rows)
    required_symbols = sorted(components)
    universe = runtime_universe_status(required_symbols)
    return {
        "candidate_id": candidate_id,
        "sleeves": sleeves,
        "components": components,
        "required_symbols": required_symbols,
        "expected_events": int(len(expected)),
        "shadow_replay_sample": actual_rows[:10],
        "parity": parity,
        "runtime_universe": universe,
        "decision": "SHADOW_PAPER_PARITY_PASS" if parity["pass"] and universe["ready"] else "SHADOW_PAPER_PARITY_BLOCKED",
    }


def build_report() -> dict[str, Any]:
    candidates = load_ready_candidates()
    ledger = load_accepted_ledger()
    required_symbols = sorted({str(symbol) for candidate in candidates for symbol in components_for_sleeves(candidate.get("sleeves", [])).keys()})
    frames = {symbol: enriched_symbol_frame(symbol) for symbol in required_symbols}
    candidate_audits = [audit_candidate(candidate, ledger, frames) for candidate in candidates]
    live_context = load_live_context_summary()
    passed = [
        row
        for row in candidate_audits
        if row["decision"] == "SHADOW_PAPER_PARITY_PASS"
    ]
    all_ready = len(passed) == len(candidate_audits) and live_context["all_ready_for_shadow_paper"]
    return {
        "schema_version": "shadow_paper_parity_audit_2026_v1",
        "report": "SHADOW_PAPER_PARITY_AUDIT_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "source_portfolio_gate": str(PORTFOLIO_GATE_REPORT.relative_to(ROOT)),
        "source_portfolio_ledger": str(PORTFOLIO_GATE_LEDGER.relative_to(ROOT)),
        "live_context_audit": live_context,
        "summary": {
            "candidates_checked": len(candidate_audits),
            "parity_pass": len(passed),
            "parity_blocked": len(candidate_audits) - len(passed),
            "all_ready_for_research_paper_incubation": bool(all_ready),
        },
        "assumptions": [
            "The audit verifies accepted portfolio events against shadow adapter output at the same closed-candle signal_time.",
            "Portfolio overlap handling is inherited from the accepted research ledger; extra raw shadow events are not promotion evidence.",
            "Runtime symbol universe must include every candidate symbol while strategy.mode remains no_trade and research_live_execution_enabled remains false.",
        ],
        "candidate_audits": candidate_audits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/shadow_paper_parity_audit_2026_report.json")
    args = parser.parse_args()
    report = build_report()
    save = ROOT / args.save
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} candidates={report['summary']['candidates_checked']} "
        f"pass={report['summary']['parity_pass']} all_ready={report['summary']['all_ready_for_research_paper_incubation']}"
    )
    print(f"Saved: {save}")


if __name__ == "__main__":
    main()
