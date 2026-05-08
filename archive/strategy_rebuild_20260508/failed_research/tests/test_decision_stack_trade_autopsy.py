# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.probes.decision_stack_trade_autopsy import (  # noqa: E402
    analyze_categorical_buckets,
    analyze_numeric_features,
    analyze_numeric_ranges,
    summarize_report,
)


def _trades() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pnl": [10.0, 8.0, -5.0, -7.0, 6.0, -4.0],
            "reason": ["TP", "TP", "SL", "SL", "TS", "SL"],
            "holding_bars": [8, 7, 4, 5, 9, 3],
            "delta_ratio": [-0.30, -0.25, -0.05, 0.02, -0.28, 0.01],
            "taker_buy_ratio": [0.40, 0.42, 0.49, 0.51, 0.41, 0.50],
            "rvol_20": [1.4, 1.3, 0.8, 0.7, 1.5, 0.75],
            "trend_regime_bucket": ["downtrend", "downtrend", "range", "range", "downtrend", "range"],
            "trigger_type": ["trend_pullback_reaction"] * 6,
        }
    )


def test_numeric_feature_autopsy_compares_winners_and_losers():
    report = analyze_numeric_features(_trades())

    assert report["delta_ratio"]["winner_mean"] < report["delta_ratio"]["loser_mean"]
    assert report["rvol_20"]["winner_mean"] > report["rvol_20"]["loser_mean"]


def test_categorical_bucket_autopsy_reports_bucket_pnl_and_pf():
    report = analyze_categorical_buckets(_trades(), min_trades=2)

    downtrend = report["trend_regime_bucket"]["downtrend"]
    assert downtrend["trades"] == 3
    assert downtrend["pnl"] > 0
    assert downtrend["profit_factor"] > 1.0

    range_bucket = report["trend_regime_bucket"]["range"]
    assert range_bucket["pnl"] < 0


def test_numeric_range_autopsy_builds_quantile_bins():
    report = analyze_numeric_ranges(_trades(), bins=2, min_trades=2)

    assert "delta_ratio" in report
    assert len(report["delta_ratio"]) == 2


def test_summary_keeps_best_and_worst_ranges_compact():
    report = {
        "report": "X",
        "symbol": "SOL",
        "target": {"family": "short_only", "profile": "loose_trail_48"},
        "backtest_summary": {"trades": 6},
        "best_numeric_ranges": [{"feature": "delta_ratio"}] * 5,
        "worst_numeric_ranges": [{"feature": "rvol_20"}] * 5,
    }
    summary = summarize_report(report)

    assert len(summary["best_numeric_ranges"]) == 3
    assert len(summary["worst_numeric_ranges"]) == 3
