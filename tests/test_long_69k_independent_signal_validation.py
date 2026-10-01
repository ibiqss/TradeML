from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory import long_69k_independent_signal_validation as validation
from analysis.strategy_factory.research_governance import BLUEPRINT_FIELDS
from live_trading.strategies.three_reference import long_setup
from tests.research_governance_fixture import registered_report


def _recipe() -> dict:
    config = {
        "range_floor": 0.5,
        "ret_floor": 0.0,
        "ema_gate": True,
        "slope_floor": 0.0,
        "flow_floor": 0.0,
        "rvol_floor": 1.0,
        "peer_floor": 0.0,
        "candle": "mild_upper_failure",
        "vol": "expansion",
        "context": "none",
    }
    rule = {
        "return48_max": 0.05,
        "return72_max": 0.05,
        "return96_max": 0.05,
        "prior_range48_max": 0.9,
        "prior_shift": 1,
    }
    return {
        "choices": {symbol: {"base_config": config, "rule": rule} for symbol in validation.SYMBOLS},
        "gates": [],
        "extensions": {symbol: None for symbol in validation.SYMBOLS},
    }


def _frame(rows: int = 220) -> pd.DataFrame:
    index = pd.date_range("2024-08-22T09:00:00Z", periods=rows, freq="h")
    close = pd.Series(100.1, index=index)
    frame = pd.DataFrame(
        {
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": close,
            "volume": 1000.0,
            "ema24": 100.0,
            "range_position48": 0.8,
            "return24": 0.0,
            "flow_delta": 0.1,
            "rvol20": 2.0,
            "peer_basket_return_24": 0.0,
            "close_location": 0.5,
            "atr_rank_240": 0.8,
            "shock_ratio": 1.3,
            "oi_pct_6": 0.0,
            "oi_pct_24": 0.0,
            "funding_z_48": 0.0,
            "flow_z48": 0.0,
            "relative_strength_24": 0.0,
            "compression_ratio96": 1.0,
        },
        index=index,
    )
    return frame


def _event() -> dict:
    return {
        "symbol": "BTC",
        "signal_time": validation.START,
        "entry_time": validation.START + pd.Timedelta(5, unit="h"),
        "entry_price": 100.0,
        "exit_time": validation.START + pd.Timedelta(53, unit="h"),
        "exit_reason": "MAX_TIME",
        "net_return_bps": 10.0,
        "signal_index": 0,
        "entry_index": 5,
        "exit_index": 53,
        "scheduled_exit_index": 53,
    }


def test_raw_generator_never_reads_comparison_csv(monkeypatch) -> None:
    frames = {symbol: _frame() for symbol in validation.SYMBOLS}
    captured: dict[str, np.ndarray] = {}

    monkeypatch.setattr(validation, "_recipe", lambda registration: _recipe())
    monkeypatch.setattr(validation, "_load_frames", lambda *args, **kwargs: frames)

    def make_events(frames_arg, masks):
        captured.update({symbol: values.copy() for symbol, values in masks.items()})
        return [_event()], {}, {}

    monkeypatch.setattr(validation, "_make_events", make_events)
    monkeypatch.setattr(validation, "_multiscope_rows", lambda base, alternatives, contexts, extensions: base)
    monkeypatch.setattr(validation, "apply_window", lambda rows, spec: (list(rows), {"offline": True}))

    def forbidden_csv(*args, **kwargs):
        raise AssertionError("comparison CSV was read during raw generation")

    monkeypatch.setattr(validation.pd, "read_csv", forbidden_csv)
    generated, scheduler, counts = validation.generate_raw_events({"plan": {"inputs": []}})

    assert scheduler == {"offline": True}
    assert generated.loc[0, "entry_index"] - generated.loc[0, "signal_index"] == 5
    assert counts == {symbol: int(values.sum()) for symbol, values in captured.items()}
    assert all(values[100] for values in captured.values())


def test_independent_equations_match_live_reference_without_importing_it() -> None:
    recipe = _recipe()
    frame = _frame()

    expected = long_setup(frame, "BTC", recipe)
    actual = validation.independent_long_setup(frame, "BTC", recipe)

    pd.testing.assert_series_equal(actual, expected)


def test_comparison_is_a_post_generation_operation(tmp_path, monkeypatch) -> None:
    source = validation._event_frame([_event()])
    source_path = tmp_path / "comparison.csv"
    source.to_csv(source_path, index=False)
    registration = {"plan": {"baseline": {"path": str(source_path.relative_to(tmp_path)).replace("\\", "/")}}}
    monkeypatch.setattr(validation, "SOURCE_LEDGER", source_path)
    monkeypatch.setattr(validation.research_governance, "resolve", lambda root, name: source_path)

    loaded = validation.load_comparison_source(registration)
    result = validation.compare_events(loaded, source)

    assert result["status"] == "PASS"
    assert result["mismatch_count"] == 0


def test_full_signal_mask_comparison_sees_suppressed_decisions() -> None:
    frames = {symbol: _frame(3) for symbol in validation.SYMBOLS}
    expected = {symbol: pd.Series(False, index=frames[symbol].index) for symbol in validation.SYMBOLS}
    actual = {symbol: values.copy() for symbol, values in expected.items()}
    actual["BTC"].iloc[1] = True

    result = validation.compare_signal_masks(expected, actual, frames)

    assert result["status"] == "FAIL"
    assert result["mismatch_count"] == 1
    assert result["by_symbol"]["BTC"]["expected"]["rows"] == 3


def test_long_metrics_use_disjoint_evaluation_and_holdout_windows() -> None:
    holdout_start = validation.END - pd.Timedelta(days=54)
    generated = pd.DataFrame([
        {"signal_time": validation.SPLIT, "parent_exit_time": validation.SPLIT, "parent_net_return_bps": 1.0},
        {"signal_time": holdout_start + pd.Timedelta(hours=1), "parent_exit_time": holdout_start + pd.Timedelta(hours=1), "parent_net_return_bps": 2.0},
    ])

    result = validation._metrics(generated)

    assert result["evaluation"]["trade_count"] == 1
    assert result["holdout"]["trade_count"] == 1
    assert result["recent_120d"]["trade_count"] == 0


def test_long_metrics_purge_outcomes_crossing_each_window_boundary() -> None:
    hour = pd.Timedelta(hours=1)
    holdout_start = validation.END - pd.Timedelta(days=54)
    recent_start = holdout_start - pd.Timedelta(days=120)
    generated = pd.DataFrame([
        # Equality at a window end is available by that boundary and remains eligible.
        {"signal_time": validation.START, "parent_exit_time": validation.SPLIT, "parent_net_return_bps": 1.0},
        {"signal_time": validation.SPLIT, "parent_exit_time": validation.SPLIT, "parent_net_return_bps": 2.0},
        {"signal_time": holdout_start, "parent_exit_time": validation.END, "parent_net_return_bps": 3.0},
        {"signal_time": recent_start, "parent_exit_time": holdout_start, "parent_net_return_bps": 4.0},
        # An outcome after each cohort's end purges that trade from the cohort.
        {"signal_time": validation.START + hour, "parent_exit_time": validation.SPLIT + hour, "parent_net_return_bps": 10.0},
        {"signal_time": holdout_start - hour, "parent_exit_time": holdout_start + hour, "parent_net_return_bps": 20.0},
        {"signal_time": validation.END - hour, "parent_exit_time": validation.END + hour, "parent_net_return_bps": 30.0},
        {"signal_time": recent_start + hour, "parent_exit_time": holdout_start + hour, "parent_net_return_bps": 40.0},
    ])

    result = validation._metrics(generated)

    assert result["train_diagnostic"]["trade_count"] == 1
    assert result["evaluation"]["trade_count"] == 2
    assert result["holdout"]["trade_count"] == 1
    assert result["recent_120d"]["trade_count"] == 1


def test_registration_failure_happens_before_raw_generation(monkeypatch, tmp_path) -> None:
    generated: list[str] = []

    def fail_registration():
        raise ValueError("registration drift")

    def should_not_generate(registration):
        generated.append("called")
        raise AssertionError("raw generator was reached")

    monkeypatch.setattr(validation, "_validate_registration", fail_registration)
    monkeypatch.setattr(validation, "generate_raw_events", should_not_generate)

    with pytest.raises(ValueError, match="registration drift"):
        validation.run(tmp_path / "out")
    assert generated == []


def test_delay_evidence_fails_when_signal_latency_changes() -> None:
    frame = validation._event_frame([_event()])
    frame.loc[0, "entry_index"] = 4

    evidence = validation._delay_evidence(frame)

    assert evidence["status"] == "FAIL"
    assert evidence["unique_delays"] == [4]


def test_failed_comparison_propagates_to_independent_gate_and_contract(monkeypatch, tmp_path) -> None:
    blueprint = tmp_path / "blueprint.json"
    blueprint.write_text(json.dumps({field: "test" for field in BLUEPRINT_FIELDS}), encoding="utf-8")
    ledger = tmp_path / "ledger.json"
    ledger.write_text('{"trades": []}', encoding="utf-8")
    registered_report(
        tmp_path,
        blueprint,
        ledger,
        ExecutionProfile(timeframe="1h", horizon_bars=2),
        {},
        candidate=validation.CANDIDATE_ID,
        version=validation.CANDIDATE_VERSION,
    )
    registration_path = tmp_path / "analysis/research_protocol/registrations/test_registered_run/registration.json"
    registration = validation.research_governance.read(registration_path)
    monkeypatch.setattr(validation, "ROOT", tmp_path)
    monkeypatch.setattr(validation, "REGISTRATION_PATH", registration_path)

    generated = validation._event_frame([_event()])
    comparison = {
        "status": "FAIL",
        "expected_count": 1,
        "actual_count": 1,
        "expected_net_bps": 10.0,
        "actual_net_bps": 10.0,
        "mismatch_count": 1,
        "mismatches": [{"field": "parent_entry_price"}],
    }
    delays = {"status": "PASS", "expected_bars": validation.EXPECTED_ENTRY_DELAY_BARS, "event_count": 1, "unique_delays": [5]}
    monkeypatch.setattr(validation, "_validate_registration", lambda: registration)
    monkeypatch.setattr(validation, "generate_raw_events", lambda _: (generated, {}, {symbol: 1 for symbol in validation.SYMBOLS}))
    monkeypatch.setattr(validation, "load_comparison_source", lambda _: generated)
    monkeypatch.setattr(validation, "compare_events", lambda source, actual: comparison)
    monkeypatch.setattr(validation, "_delay_evidence", lambda _: delays)

    result = validation.run(tmp_path / "out")
    evidence = json.loads((tmp_path / "out" / "independent_signal_evidence.json").read_text(encoding="utf-8"))

    assert result["report"]["independent_signal"]["status"] == "FAIL"
    assert evidence["status"] == "FAIL"
    assert result["contract"]["checks"]["independent_signal"]["status"] == "FAIL"
    assert result["contract"]["checks"]["independent_signal"]["reason"]
    assert result["validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert "independent_signal" in result["validation"]["unresolved"]

    missing_reason = deepcopy(result["contract"])
    del missing_reason["checks"]["independent_signal"]["reason"]
    with pytest.raises(ValueError, match="unresolved check needs reason: independent_signal"):
        validation.research_governance.validate_report(missing_reason, tmp_path)
