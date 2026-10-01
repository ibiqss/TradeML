"""Identity and time-scope guards for raw-signal strategy comparisons."""

import json
from datetime import datetime, timedelta

import pandas as pd
import pytest

from analysis.strategy_factory import three_reference_strategy_backtrader as replay


def _trade(signal_time, net=10.0):
    signal = datetime.fromisoformat(signal_time.replace("Z", "+00:00"))
    return dict(symbol="BTC", signal_time=signal_time,
                entry_time=(signal + timedelta(hours=1)).isoformat(),
                exit_time=(signal + timedelta(hours=2)).isoformat(),
                entry_price=100.0, net_return_bps=net)


def _reference(rows, version="v1"):
    return dict(version=version, start=pd.Timestamp("2026-01-01T00:00:00Z"),
                end=pd.Timestamp("2026-02-01T00:00:00Z"), rows=rows)


def _compare(actual, reference, version="v1", end="2026-03-01T00:00:00Z",
             start="2026-01-01T00:00:00Z"):
    return replay.compare(actual, reference, actual_version=version,
                          actual_start=start, actual_end=end)


def test_extended_raw_run_preserves_reference_window_parity():
    baseline = _trade("2026-01-10T00:00:00Z")
    later = _trade("2026-02-10T00:00:00Z", net=-8.0)
    result = _compare([baseline, later], _reference([baseline]))
    assert result["status"] == "PASS"
    assert (result["expected_count"], result["actual_count"]) == (1, 1)
    assert result["outside_reference_count"] == 1
    assert result["outside_reference_net_bps"] == -8.0


def test_different_strategy_version_is_not_a_parity_failure_or_pass():
    result = _compare([_trade("2026-01-10T00:00:00Z")],
                      _reference([_trade("2026-01-10T00:00:00Z")]), version="v2")
    assert result["status"] == "NOT_COMPARABLE"
    assert result["reason"] == "candidate_version_mismatch"
    assert not result["changed"] and not result["missing"]


def test_reference_window_must_be_fully_covered():
    result = _compare([], _reference([]), end="2026-01-20T00:00:00Z")
    assert result["status"] == "NOT_COMPARABLE"
    assert result["reason"] == "reference_window_not_covered"


def test_later_signal_reset_cannot_pass_full_historical_reference():
    result = _compare([], _reference([]), start="2026-01-15T00:00:00Z")
    assert result["status"] == "NOT_COMPARABLE"
    assert result["reason"] == "reference_window_not_covered"


def test_trade_completing_after_reference_end_is_not_a_parity_failure():
    crossing = _trade("2026-01-31T23:00:00Z")
    crossing["exit_time"] = "2026-02-02T00:00:00+00:00"
    result = _compare([crossing], _reference([]))
    assert result["status"] == "PASS"
    assert result["boundary_crossing_count"] == 1


def test_same_version_missing_trade_is_a_real_failure():
    result = _compare([], _reference([_trade("2026-01-10T00:00:00Z")]))
    assert result["status"] == "FAIL"
    assert len(result["missing"]) == 1


def test_duplicate_signal_identity_cannot_pass_by_dictionary_collapse():
    trade = _trade("2026-01-10T00:00:00Z")
    result = _compare([trade, trade.copy()], _reference([trade]))
    assert result["status"] == "FAIL"
    assert result["actual_duplicate_count"] == 1


def test_frozen_model_preflight_rejects_before_inference_start(tmp_path):
    candidate = replay.IDS[1]
    model_dir = tmp_path / candidate.lower()
    model_dir.mkdir()
    for symbol in replay.SYMBOLS:
        (model_dir / f"{symbol}_production.json").write_text(json.dumps(dict(
            candidate_id=candidate, candidate_version="three_reference_runtime_prepare_v1",
            symbol=symbol, inference_start="2026-09-08T10:13:00Z")), encoding="utf-8")
        (model_dir / f"{symbol}_production.joblib").write_bytes(b"fixture")
    with pytest.raises(ValueError, match="precedes usable inference"):
        replay.preflight_frozen_availability((candidate,), tmp_path, pd.Timestamp("2026-08-22T09:00:00Z"))


def test_frozen_inference_implementation_is_pinned_in_source_inventory():
    paths = {path.relative_to(replay.ROOT).as_posix()
             for path in replay.research_code_files(frozen_models=True)}
    assert "live_trading/core/frozen_model.py" in paths
    assert "live_trading/strategies/three_reference.py" in paths


@pytest.mark.parametrize("variant", ["legacy_fit_close", "legacy_fit_next_open"])
def test_both_unpurged_short_variants_fail_causality(variant):
    result = replay.legacy_short_causality_failure(replay.IDS[1], variant)
    assert result["status"] == "FAIL"
    assert replay.legacy_short_causality_failure(replay.IDS[1], "runtime_frozen_close") is None
