# -*- coding: utf-8 -*-

from analysis.strategy_factory.current_regime_2026_audit import build_report


def test_current_2026_report_is_profitable_but_not_control_validated():
    report = build_report()

    assert report["base"]["pnl_pct"] > 0.0
    assert report["stress_extra_20bps"]["pnl_pct"] > 0.0
    assert report["quarters"]["2026Q1"]["pnl_pct"] > 0.0
    assert report["quarters"]["2026Q2"]["pnl_pct"] > 0.0
    assert report["control_evidence"]["exact_control_passing_sleeves"] == 0
    assert (
        report["decision"]
        == "PROFITABLE_2026_REGIME_EXPOSURE_NOT_INDEPENDENT_TIMING_EDGE"
    )
