"""Regression checks for the research-only rolling loss-window overlay."""

import json
from pathlib import Path

from analysis.strategy_factory.long_50k_rolling_loss_window_search import WindowSpec, apply_window


def test_window_uses_exit_time_and_skips_after_two_losses():
    rows = [
        {"symbol": "SOL", "signal_time": "2026-01-01T00:00:00Z", "exit_time": "2026-01-01T01:00:00Z", "signal_index": 0, "net_return_bps": -100.0},
        {"symbol": "ETH", "signal_time": "2026-01-01T00:30:00Z", "exit_time": "2026-01-01T02:00:00Z", "signal_index": 1, "net_return_bps": -100.0},
        # This signal is before either outcome is known and must be accepted.
        {"symbol": "BTC", "signal_time": "2026-01-01T00:45:00Z", "exit_time": "2026-01-01T03:00:00Z", "signal_index": 2, "net_return_bps": 100.0},
        # Both losses have closed by this point; the window is active.
        {"symbol": "SOL", "signal_time": "2026-01-01T02:30:00Z", "exit_time": "2026-01-01T04:00:00Z", "signal_index": 3, "net_return_bps": 100.0},
    ]
    accepted, diagnostics = apply_window(rows, WindowSpec("test", "global", 2, 48, 48))
    assert [row["symbol"] for row in accepted] == ["SOL", "ETH", "BTC"]
    assert diagnostics["skipped_trades"] == 1
    assert diagnostics["trigger_count"] == 1


def test_validated_report_is_all_pass_if_present():
    report_path = Path(__file__).resolve().parents[1] / "analysis/reports/long_50k_rolling_loss_window_validation_730d_20260829.json"
    if not report_path.exists():
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["risk_overlay"]["name"] == "global_loss2_window48h_pause48h"
    assert report["hard_failures"] == []
    assert all(value == "PASS" or (isinstance(value, dict) and value.get("status") == "PASS") for value in report["gates"].values())
