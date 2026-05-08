# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes.decision_stack_validation_lab import (  # noqa: E402
    chronological_windows,
    classify_validation,
    monte_carlo_trade_order,
)


def test_chronological_windows_are_deterministic_and_cover_index():
    idx = pd.date_range("2026-01-01", periods=12, freq="15min")
    windows = chronological_windows(idx, windows=3)

    assert len(windows) == 3
    assert windows[0][0] == idx[0]
    assert windows[-1][1] == idx[-1]


def test_monte_carlo_trade_order_is_seed_deterministic():
    trades = pd.DataFrame({"pnl": [10.0, -4.0, 8.0, -3.0, 6.0, -2.0]})

    first = monte_carlo_trade_order(trades, runs=50, seed=7)
    second = monte_carlo_trade_order(trades, runs=50, seed=7)

    assert first == second
    assert first["trade_count"] == 6
    assert first["max_drawdown_p95"] >= 0


def test_classification_passes_only_when_full_stress_holdout_and_windows_hold():
    full = {"profit_factor": 1.2, "total_pnl_pct": 10.0}
    stress = {"profit_factor": 1.05}
    windows = [
        {"status": "OK", "total_pnl_pct": 1.0},
        {"status": "OK", "total_pnl_pct": 2.0},
        {"status": "OK", "total_pnl_pct": -1.0},
        {"status": "OK", "total_pnl_pct": 3.0},
    ]
    holdout = {"holdout": {"profit_factor": 1.02}}
    mc = {"max_drawdown_p95": 20.0}

    assert classify_validation(full, stress, windows, holdout, mc) == "VALIDATION_PASS_RESEARCH_ONLY"

    stress_bad = {"profit_factor": 0.8}
    assert classify_validation(full, stress_bad, windows, holdout, mc) == "VALIDATION_FAIL"
