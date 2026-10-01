import json

import pandas as pd

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory.sideways_absorption_5m_pipeline_adapter import _profile, _selected_research


def test_sideways_golden_profile_is_base_contract():
    profile = _profile()
    assert profile.timeframe == "5m"
    assert profile.horizon_bars == 144
    assert profile.stress_bps == 0.0
    assert profile.required_context == ("1h_zone", "5m_ohlcv", "5m_delta_ratio", "aggtrade_1h")
    assert profile.validate()[0] is True


def test_sideways_selected_research_has_explicit_contract_and_safety_gates():
    metrics, gates = _selected_research()
    assert metrics["hypothesis"] == "base_sideways_loose_mss_delta05_W2_H12"
    assert "sample" in metrics and "recent_120d" in metrics and "holdout" in metrics
    assert gates["contract_pass"]["status"] == "PASS"
    assert gates["execution_profile_pass"]["status"] == "PASS"
    assert gates["safety_pass"]["status"] == "PASS"
