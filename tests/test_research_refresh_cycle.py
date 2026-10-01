# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.research_refresh_cycle import (  # noqa: E402
    refresh_futures_context,
    refresh_historical_data,
    refresh_microstructure_context,
    run_research_refresh_cycle,
)


def _historical_updater(symbol, **kwargs):
    return pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=3, freq="1h"), "close": [1, 2, 3]})


def _failing_historical_updater(symbol, **kwargs):
    return None


def _futures_updater(symbol, **kwargs):
    return [
        {
            "context": "funding",
            "fetched_rows": 1,
            "merged_rows": 10,
            "validation_errors": [],
            "coverage": {"coverage_days": 900},
        },
        {
            "context": "premium_index",
            "fetched_rows": 1,
            "merged_rows": 10,
            "validation_errors": [],
            "coverage": {"coverage_days": 900},
        },
    ]


def _microstructure_updater(symbol, **kwargs):
    return {
        "fetched_days": 1,
        "skipped_days": 899,
        "missing_day_count": 0,
        "error_count": 0,
        "coverage": {"rows": 100},
    }


def _incubation_runner(**kwargs):
    return {
        "schema_version": "edge_incubation_cycle_v1",
        "report": "test",
        "symbol": kwargs["symbol"].upper(),
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint_id": kwargs["blueprint_id"],
        "cycle_status": {
            "state": "INCUBATING_INSUFFICIENT_SAMPLE",
            "action": "FREEZE_AND_ACCUMULATE_MORE_EVIDENCE",
            "strict_rules": ["no_strategy_candidate_file"],
        },
    }


def test_refresh_historical_data_marks_failures():
    rows = refresh_historical_data(symbols=("SOL", "BTC"), updater=_failing_historical_updater)

    assert rows[0]["status"] == "FAIL"
    assert rows[1]["status"] == "FAIL"


def test_refresh_futures_context_summarizes_contexts():
    rows = refresh_futures_context(symbols=("SOL",), updater=_futures_updater)

    assert rows[0]["status"] == "PASS"
    assert rows[0]["contexts"][0]["context"] == "funding"


def test_refresh_microstructure_context_reports_pass():
    row = refresh_microstructure_context(updater=_microstructure_updater)

    assert row["status"] == "PASS"
    assert row["fetched_days"] == 1


def test_research_refresh_cycle_runs_refresh_then_incubation():
    report = run_research_refresh_cycle(
        symbols=("SOL",),
        historical_updater=_historical_updater,
        futures_updater=_futures_updater,
        microstructure_updater=_microstructure_updater,
        incubation_runner=_incubation_runner,
    )

    assert report["schema_version"] == "research_refresh_cycle_v1"
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
    assert report["refresh_status"]["status"] == "PASS"
    assert report["incubation_cycle"]["cycle_status"]["state"] == "INCUBATING_INSUFFICIENT_SAMPLE"
    assert "no_strategy_candidate_file" in report["strict_rules"]


def test_research_refresh_cycle_can_skip_refresh():
    report = run_research_refresh_cycle(skip_refresh=True, incubation_runner=_incubation_runner)

    assert report["refresh_status"]["status"] == "SKIPPED"
    assert report["refresh"]["historical"] == []
    assert report["incubation_cycle"]["cycle_status"]["state"] == "INCUBATING_INSUFFICIENT_SAMPLE"
