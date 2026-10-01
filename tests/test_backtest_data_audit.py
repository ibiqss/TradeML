# -*- coding: utf-8 -*-

import sys
import uuid
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.backtest_data_audit import (  # noqa: E402
    audit_backtest_engine,
    audit_cost_model,
    audit_csv,
    build_report,
)


def _tmp_dir(name: str) -> Path:
    path = ROOT / ".test_artifacts" / f"{name}_{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def test_audit_csv_detects_missing_timestamp_gap():
    tmp_path = _tmp_dir("backtest_data_audit_gap")
    csv_path = tmp_path / "TESTUSDT_1h.csv"
    df = pd.DataFrame(
        {
                "timestamp": [
                    "2026-01-01 00:00:00",
                    "2026-01-01 01:00:00",
                    "2026-01-01 03:00:00",
                ],
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [10.0, 11.0, 12.0],
            "taker_buy_volume": [4.0, 5.0, 6.0],
        }
    )
    df.to_csv(csv_path, index=False)

    report = audit_csv(csv_path)

    assert report["status"] == "WARN"
    assert report["estimated_missing_bars"] == 1
    continuity = [c for c in report["checks"] if c["name"] == "timestamp_continuity"][0]
    assert continuity["status"] == "WARN"


def test_audit_csv_detects_bad_taker_buy_volume():
    tmp_path = _tmp_dir("backtest_data_audit_bad_taker")
    csv_path = tmp_path / "TESTUSDT_1h.csv"
    df = pd.DataFrame(
        {
            "timestamp": ["2026-01-01 00:00:00", "2026-01-01 00:15:00"],
            "open": [100.0, 101.0],
            "high": [101.0, 102.0],
            "low": [99.0, 100.0],
            "close": [100.5, 101.5],
            "volume": [10.0, 11.0],
            "taker_buy_volume": [4.0, 12.0],
        }
    )
    df.to_csv(csv_path, index=False)

    report = audit_csv(csv_path)

    assert report["status"] == "FAIL"
    taker = [c for c in report["checks"] if c["name"] == "taker_buy_volume_quality"][0]
    assert taker["status"] == "FAIL"


def test_audit_csv_does_not_hide_malformed_source_rows():
    tmp_path = _tmp_dir("backtest_data_audit_malformed_source")
    csv_path = tmp_path / "TESTUSDT_1h.csv"
    pd.DataFrame(
        {
            "timestamp": [1704067200000, 1704070800000],
            "open": [100.0, "not-a-number"],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.5, 100.5],
            "volume": [10.0, 10.0],
            "taker_buy_volume": [4.0, 4.0],
        }
    ).to_csv(csv_path, index=False)

    report = audit_csv(csv_path)

    assert report["status"] == "FAIL"
    numeric = [c for c in report["checks"] if c["name"] == "numeric_values"][0]
    assert numeric["status"] == "FAIL"


def test_audit_csv_rejects_invalid_present_canonical_raw_values():
    tmp_path = _tmp_dir("backtest_data_audit_bad_canonical_raw")
    csv_path = tmp_path / "TESTUSDT_1h.csv"
    pd.DataFrame(
        {
            "timestamp": [1704067200000, 1704070800000],
            "open": [100.0, 100.0],
            "high": [101.0, 101.0],
            "low": [99.0, 99.0],
            "close": [100.5, 100.5],
            "volume": [10.0, 10.0],
            "quote_volume": [-1000.0, 1000.0],
            "num_trades": [42, 42],
            "taker_buy_volume": [4.0, 4.0],
            "taker_buy_quote_volume": [400.0, 400.0],
        }
    ).to_csv(csv_path, index=False)

    report = audit_csv(csv_path)

    assert report["status"] == "FAIL"
    canonical = [c for c in report["checks"] if c["name"] == "canonical_raw_values"][0]
    assert canonical["status"] == "FAIL"


def test_backtest_engine_audit_passes_core_realism_probes():
    report = audit_backtest_engine()

    assert report["status"] == "PASS"
    assert {c["name"] for c in report["checks"]} == {
        "backtest_contract_documented",
        "no_signal_no_trade",
        "closed_candle_next_open_entry",
        "entry_bar_protective_exit",
        "dual_hit_conservative",
        "state_reset_between_runs",
        "eod_loss_in_drawdown",
    }


def test_cost_model_audit_confirms_tp_execution_parity():
    report = audit_cost_model()

    assert report["status"] in {"PASS", "WARN"}
    tp_check = [c for c in report["checks"] if c["name"] == "tp_execution_parity"][0]
    assert tp_check["status"] == "PASS"


def test_build_data_report_contains_data_sections():
    tmp_path = _tmp_dir("backtest_data_audit_report")
    csv_path = tmp_path / "SOLUSDT_1h.csv"
    rows = []
    for ts in pd.date_range("2026-01-01", periods=120, freq="1h"):
        rows.append(
            {
                "timestamp": ts,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.5,
                "volume": 10.0,
                "taker_buy_volume": 5.0,
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    report = build_report(tmp_path)

    assert "cost_model" in report
    assert "live_backtest_parity" in report
    assert "historical_data" in report
    assert report["overall_status"] in {"PASS", "WARN", "FAIL"}
