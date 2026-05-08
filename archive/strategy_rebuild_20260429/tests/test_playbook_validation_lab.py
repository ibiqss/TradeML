# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import analysis.playbook_validation_lab as pv  # noqa: E402


def _features(n=20):
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    return pd.DataFrame(
        {
            "close_location_pct": np.linspace(0.0, 1.0, n),
            "delta_ratio": np.linspace(-0.5, 0.5, n),
        },
        index=idx,
    )


def test_generate_rule_signals_filters_side_and_conditions(monkeypatch):
    features = _features(10)
    base = pd.Series(["SHORT", "LONG", "SHORT", "SHORT", np.nan, "SHORT", "LONG", "SHORT", "SHORT", "SHORT"], index=features.index, dtype=object)
    monkeypatch.setattr(pv, "generate_task_signals", lambda *args, **kwargs: base)

    rule = {
        "id": "test",
        "trigger": "breakout_structure_retest",
        "side": "SHORT",
        "conditions": [{"feature": "close_location_pct", "op": "<=", "value": 0.2454}],
    }

    signals = pv.generate_rule_signals(features, rule)

    assert int(signals.notna().sum()) == 2
    assert set(signals.dropna()) == {"SHORT"}
    assert signals.dropna().index.max() <= features.index[2]


def test_range_outside_is_short_baseline_complement(monkeypatch):
    features = _features(10)
    base = pd.Series("SHORT", index=features.index, dtype=object)
    monkeypatch.setattr(pv, "generate_task_signals", lambda *args, **kwargs: base)
    rule = {
        "id": "test",
        "trigger": "breakout_structure_retest",
        "side": "SHORT",
        "conditions": [{"feature": "close_location_pct", "op": "<=", "value": 0.2454}],
    }

    inside = pv.generate_rule_signals(features, rule)
    outside = pv.generate_range_outside_signals(features, rule)

    assert int(inside.notna().sum()) + int(outside.notna().sum()) == len(features)
    assert set(inside.dropna().index).isdisjoint(set(outside.dropna().index))


def test_rule_overlap_reports_jaccard():
    idx = pd.date_range("2026-01-01", periods=5, freq="15min")
    left = pd.Series([None, "SHORT", "SHORT", None, "SHORT"], index=idx, dtype=object)
    right = pd.Series(["SHORT", "SHORT", None, None, "SHORT"], index=idx, dtype=object)

    overlap = pv._rule_overlap({"left": left, "right": right})[0]

    assert overlap["overlap"] == 2
    assert overlap["jaccard"] == 0.5


def test_classification_pass_fail_and_research_more():
    windows = [{"total_pnl_pct": 1.0}, {"total_pnl_pct": 2.0}, {"total_pnl_pct": -1.0}]
    good = {"profit_factor": 1.3, "total_trades": 40, "total_pnl_pct": 5.0}
    stress = {"profit_factor": 1.05}
    outside = {"profit_factor": 0.8}

    assert pv._classify(good, stress, good, outside, windows) == "VALIDATION_PASS"

    weak = {"profit_factor": 0.9, "total_trades": 40, "total_pnl_pct": 5.0}
    assert pv._classify(weak, stress, weak, outside, windows) == "VALIDATION_FAIL"

    borderline = {"profit_factor": 1.15, "total_trades": 40, "total_pnl_pct": 5.0}
    assert pv._classify(borderline, stress, borderline, outside, windows) == "RESEARCH_MORE"


def test_build_report_is_research_only(monkeypatch, tmp_path):
    idx = pd.date_range("2026-01-01", periods=100, freq="15min")
    df = pd.DataFrame(
        {
            "open": np.linspace(100, 101, len(idx)),
            "high": np.linspace(101, 102, len(idx)),
            "low": np.linspace(99, 100, len(idx)),
            "close": np.linspace(100, 101, len(idx)),
            "volume": np.full(len(idx), 100.0),
        },
        index=idx,
    )
    features = pd.DataFrame({"close_location_pct": np.linspace(0, 1, len(idx)), "delta_ratio": np.linspace(-0.5, 0.5, len(idx))}, index=idx)

    monkeypatch.setattr(pv, "load_historical_ohlcv", lambda *args, **kwargs: df)
    monkeypatch.setattr(pv, "_load_references", lambda *args, **kwargs: {})
    monkeypatch.setattr(pv, "build_task_indicator_frame", lambda *args, **kwargs: features)
    monkeypatch.setattr(pv, "generate_rule_signals", lambda features, rule: pd.Series(["SHORT" if i % 5 == 0 else np.nan for i in range(len(features))], index=features.index, dtype=object))
    monkeypatch.setattr(pv, "generate_short_baseline_signals", lambda features, trigger: pd.Series(["SHORT" if i % 4 == 0 else np.nan for i in range(len(features))], index=features.index, dtype=object))
    monkeypatch.setattr(pv, "generate_range_outside_signals", lambda features, rule: pd.Series(["SHORT" if i % 7 == 0 else np.nan for i in range(len(features))], index=features.index, dtype=object))
    monkeypatch.setattr(
        pv,
        "_summary",
        lambda *args, **kwargs: {"total_trades": 35, "profit_factor": 1.25, "total_pnl_pct": 4.0, "max_drawdown": 5.0, "win_rate": 50.0},
    )
    monkeypatch.setattr(
        pv,
        "_window_results",
        lambda *args, **kwargs: [{"window": 1, "total_pnl_pct": 1.0}, {"window": 2, "total_pnl_pct": 1.0}, {"window": 3, "total_pnl_pct": 1.0}],
    )
    playbook_path = tmp_path / "playbook.json"
    playbook_path.write_text(
        '{"playbooks":[{"name":"short_continuation_breakdown","exit_candidates":["trend_runner","fast_escape"]}]}',
        encoding="utf-8",
    )

    report = pv.build_report("SOL", tmp_path, playbook_report_path=playbook_path, windows=3)

    assert report["schema_version"] == "playbook_validation_lab_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert len(report["rule_results"]) == 4
    assert set(report["decision_counts"]).issubset({"VALIDATION_PASS", "RESEARCH_MORE", "VALIDATION_FAIL"})
