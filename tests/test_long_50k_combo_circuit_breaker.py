"""Regression tests for the research-only 50k loss-cluster overlay."""

from __future__ import annotations

import json
from pathlib import Path

from analysis.strategy_factory.long_50k_combo_circuit_breaker_search import BreakerSpec, apply_breaker


def _row(symbol: str, signal: str, exit_time: str, index: int, result: float) -> dict:
    return {
        "symbol": symbol,
        "signal_time": f"2026-01-01T{signal}:00+00:00",
        "exit_time": f"2026-01-01T{exit_time}:00+00:00",
        "signal_index": index,
        "net_return_bps": result,
    }


def test_breaker_uses_only_outcomes_closed_before_signal() -> None:
    rows = [
        # This loss is still open when the next signal arrives; it must not
        # contribute to the loss streak yet.
        _row("SOL", "00", "10", 0, -100.0),
        _row("ETH", "02", "03", 1, -100.0),
        _row("BTC", "04", "13", 2, 100.0),
        # By this signal both earlier losses are closed, so the pause applies.
        _row("SOL", "12", "13", 3, 100.0),
    ]
    accepted, diagnostics = apply_breaker(rows, BreakerSpec("test", "global", 2, 48))
    assert [row["symbol"] for row in accepted] == ["SOL", "ETH", "BTC"]
    assert diagnostics["skipped_trades"] == 1
    assert diagnostics["trigger_count"] == 1


def test_final_report_has_no_unresolved_gate() -> None:
    report_path = Path("analysis/reports/long_50k_combo_circuit_breaker_validation_eth_none_final_730d_20260829.json")
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["hard_failures"] == []
    assert all(value == "PASS" or (isinstance(value, dict) and value.get("status") == "PASS") for value in report["gates"].values())
    assert report["independent_engine_parity"]["status"] == "PASS"
