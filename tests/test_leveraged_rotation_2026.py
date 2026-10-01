# -*- coding: utf-8 -*-

import pandas as pd
import pytest
from analysis.strategy_factory import leveraged_rotation_2026 as rotation

from analysis.strategy_factory.leveraged_rotation_2026 import (
    MAX_LEVERAGE,
    build_report,
    select_single_slot_rotation,
)


def test_single_slot_rotation_rejects_overlapping_candidates():
    candidates = pd.DataFrame(
        [
            {
                "entry_time": pd.Timestamp("2026-01-01 01:00"),
                "exit_time": pd.Timestamp("2026-01-01 05:00"),
                "symbol": "ETH",
                "component": "a",
            },
            {
                "entry_time": pd.Timestamp("2026-01-01 02:00"),
                "exit_time": pd.Timestamp("2026-01-01 03:00"),
                "symbol": "SOL",
                "component": "b",
            },
            {
                "entry_time": pd.Timestamp("2026-01-01 05:00"),
                "exit_time": pd.Timestamp("2026-01-01 07:00"),
                "symbol": "SOL",
                "component": "b",
            },
        ]
    )
    ledger, diagnostics = select_single_slot_rotation(candidates)

    assert len(ledger) == 2
    assert diagnostics["overlap_rejections"] == 1
    assert pd.Timestamp(ledger.iloc[1]["entry_time"]) >= pd.Timestamp(ledger.iloc[0]["exit_time"])


@pytest.mark.parametrize("source_status,decision", [
    ("PASS", "TARGET_200_HIT_HIGH_RISK_RESEARCH_ONLY"),
    ("MISSING", "TARGET_200_NOT_VERIFIED"),
    ("FAIL", "TARGET_200_NOT_VERIFIED"),
])
def test_rotation_target_requires_source_evidence_and_remains_diagnostic(monkeypatch, source_status, decision):
    # Stable synthetic trades exercise the diagnostic's thresholds. They are
    # not proof that today's market data reproduces an old +200% result.
    trades = pd.DataFrame([
        {"entry_time": pd.Timestamp(stamp), "exit_time": pd.Timestamp(stamp) + pd.Timedelta(hours=1),
         "symbol": symbol, "component": "fixture", "net_return_bps": 2000.0,
         "mae_bps": 10.0, "mfe_bps": 2000.0}
        for stamp, symbol in [("2026-01-02", "ETH"), ("2026-04-02", "SOL")]
    ])
    monkeypatch.setattr(rotation, "frame_for", lambda symbol: pd.DataFrame())
    monkeypatch.setattr(rotation, "derive_leverage_policy", lambda frames: {
        "leverage": {"ETH": 5, "SOL": 5}, "target_return_used_for_calibration": False})
    monkeypatch.setattr(rotation, "collect_candidate_trades", lambda frames: trades.copy())
    monkeypatch.setattr(rotation, "_source_gate_evidence", lambda: {"status": source_status})
    report, ledger = build_report()

    assert report["decision"] == decision
    assert report["performance"]["extra_20bps"]["compounded_return_pct"] >= 200.0
    assert report["stress_20_calendar"]["q1"]["compounded_return_pct"] > 0.0
    assert report["stress_20_calendar"]["q2"]["compounded_return_pct"] > 0.0
    assert report["risk"]["risk_classification"] == "VERY_HIGH"
    assert report["leverage_policy"]["target_return_used_for_calibration"] is False
    assert max(report["leverage_policy"]["leverage"].values()) <= MAX_LEVERAGE
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert not ledger.empty
    assert report["failed_gates"] == ([] if source_status == "PASS" else ["source_controls_walk_forward_monte_carlo_pass"])
    if source_status != "PASS":
        assert "NOT verified" in report["interpretation"]
        assert "target is met" not in report["interpretation"]
