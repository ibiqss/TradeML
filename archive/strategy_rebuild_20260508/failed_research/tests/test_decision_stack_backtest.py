# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes.decision_stack_backtest import (  # noqa: E402
    build_signal_families,
    classify_backtest,
)


def _decision_rows() -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=4, freq="15min")
    return pd.DataFrame(
        [
            {"timestamp": idx[0], "side": "LONG", "entry_allowed": True, "trigger_type": "trend_pullback_reaction"},
            {"timestamp": idx[0], "side": "SHORT", "entry_allowed": False, "trigger_type": "none"},
            {"timestamp": idx[1], "side": "LONG", "entry_allowed": False, "trigger_type": "none"},
            {"timestamp": idx[1], "side": "SHORT", "entry_allowed": True, "trigger_type": "trend_pullback_reaction"},
            {"timestamp": idx[2], "side": "LONG", "entry_allowed": True, "trigger_type": "breakout_continuation"},
            {"timestamp": idx[2], "side": "SHORT", "entry_allowed": True, "trigger_type": "failed_breakout_reversal"},
            {"timestamp": idx[3], "side": "LONG", "entry_allowed": False, "trigger_type": "none"},
            {"timestamp": idx[3], "side": "SHORT", "entry_allowed": False, "trigger_type": "none"},
        ]
    )


def test_signal_families_drop_conflicting_timestamps_and_build_side_sets():
    families = build_signal_families(_decision_rows())

    assert list(families["all"].index) == list(pd.date_range("2026-01-01", periods=2, freq="15min"))
    assert families["all"].to_dict() == {
        pd.Timestamp("2026-01-01 00:00:00"): "LONG",
        pd.Timestamp("2026-01-01 00:15:00"): "SHORT",
    }
    assert set(families["long_only"]) == {"LONG"}
    assert set(families["short_only"]) == {"SHORT"}
    assert families["inverse_all"].to_dict()[pd.Timestamp("2026-01-01 00:00:00")] == "SHORT"


def test_trigger_family_is_created_from_non_conflicting_allowed_rows():
    families = build_signal_families(_decision_rows())

    assert "trigger::trend_pullback_reaction" in families
    assert len(families["trigger::trend_pullback_reaction"]) == 2
    assert "trigger::breakout_continuation" not in families


def test_trend_regime_only_family_filters_range_rows():
    rows = _decision_rows()
    rows["trend_regime_bucket"] = ["uptrend", "uptrend", "range", "range", "uptrend", "downtrend", "range", "range"]

    families = build_signal_families(rows)

    assert "trend_regime_only" in families
    assert families["trend_regime_only"].to_dict() == {
        pd.Timestamp("2026-01-01 00:00:00"): "LONG",
    }


def test_classification_requires_real_sample_and_positive_stress():
    good = {"status": "OK", "total_trades": 120, "profit_factor": 1.2, "total_pnl_pct": 12.0, "max_drawdown": 12.0}
    stress = {"status": "OK", "profit_factor": 1.03, "total_pnl_pct": 0.5}
    assert classify_backtest(good, stress) == "EDGE_CANDIDATE_FOR_VALIDATION"

    weak = {"status": "OK", "total_trades": 120, "profit_factor": 1.02, "total_pnl_pct": 2.0, "max_drawdown": 18.0}
    assert classify_backtest(weak) == "WEAK_EDGE_RESEARCH_MORE"

    small = {"status": "OK", "total_trades": 20, "profit_factor": 2.0, "total_pnl_pct": 50.0, "max_drawdown": 5.0}
    assert classify_backtest(small) == "INSUFFICIENT_SAMPLE"

    bad = {"status": "OK", "total_trades": 120, "profit_factor": 0.7, "total_pnl_pct": -20.0, "max_drawdown": 40.0}
    assert classify_backtest(bad) == "NO_BACKTEST_EDGE"
