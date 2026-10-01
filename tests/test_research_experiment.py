import numpy as np
import pandas as pd
import pytest

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory.research_experiment import (
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    frame_data_quality,
    replay_events,
    summarize_rows,
)
from analysis.strategy_factory.research_experiment import (
    _latency_control,
    _non_overlapping_signal_indices,
    _random_timing_control,
    _sample_exact_non_overlapping_indices,
)


def _frame(n=12, start="2026-01-01T00:00:00Z"):
    index = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    close = np.linspace(100.0, 100.0 + n - 1, n)
    frame = pd.DataFrame(
        {
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "atr_14": np.full(n, 1.0),
        },
        index=index,
    )
    frame.attrs["timeframe"] = "1h"
    return frame


def test_explicit_entry_latency_and_inclusive_horizon():
    frame = _frame()
    rows = replay_events(
        frame,
        [1],
        side="LONG",
        profile=ExecutionProfile(timeframe="1h", horizon_bars=3),
        exit_spec=ExitSpec("time", horizon_bars=3),
        latency_bars=2,
    )
    assert len(rows) == 1
    # Signal N=1, latency 2 -> entry N+3; horizon 3 -> exit N+5.
    assert rows[0]["signal_index"] == 1
    assert rows[0]["entry_index"] == 4
    assert rows[0]["exit_index"] == 6
    assert rows[0]["bars_held"] == 3
    assert rows[0]["entry_latency_bars"] == 2


def test_stop_wins_when_one_candle_touches_stop_and_target():
    frame = _frame()
    frame.iloc[1, frame.columns.get_loc("open")] = 100.0
    frame.iloc[1, frame.columns.get_loc("high")] = 103.0
    frame.iloc[1, frame.columns.get_loc("low")] = 97.0
    rows = replay_events(
        frame,
        [0],
        side="LONG",
        profile=ExecutionProfile(timeframe="1h", horizon_bars=2),
        exit_spec=ExitSpec("protected", horizon_bars=2, stop_atr_mult=2.0, target_rr=1.0),
    )
    assert len(rows) == 1
    assert rows[0]["exit_reason"] == "STOP"
    assert rows[0]["exit_price"] == 98.0


def test_retrace_exit_locks_part_of_mfe_before_time_exit():
    frame = _frame()
    frame.iloc[1, frame.columns.get_loc("open")] = 100.0
    frame.iloc[1, frame.columns.get_loc("high")] = 104.0
    frame.iloc[1, frame.columns.get_loc("close")] = 103.0
    frame.iloc[2, frame.columns.get_loc("high")] = 103.0
    frame.iloc[2, frame.columns.get_loc("low")] = 100.0
    frame.iloc[2, frame.columns.get_loc("close")] = 101.5
    rows = replay_events(
        frame,
        [0],
        side="LONG",
        profile=ExecutionProfile(timeframe="1h", horizon_bars=4),
        exit_spec=ExitSpec("retrace", horizon_bars=4, retrace_fraction=0.5),
    )
    assert len(rows) == 1
    assert rows[0]["exit_reason"] == "RETRACE"
    assert rows[0]["exit_index"] == 2


def test_fixed_bps_protection_ratcheting_is_causal_and_locks_profit():
    frame = _frame(8)
    frame.iloc[1, frame.columns.get_loc("open")] = 100.0
    frame.iloc[1, frame.columns.get_loc("high")] = 102.2
    frame.iloc[1, frame.columns.get_loc("low")] = 99.0
    frame.iloc[1, frame.columns.get_loc("close")] = 102.0
    frame.iloc[2, frame.columns.get_loc("open")] = 100.8
    frame.iloc[2, frame.columns.get_loc("high")] = 101.0
    frame.iloc[2, frame.columns.get_loc("low")] = 100.4
    frame.iloc[2, frame.columns.get_loc("close")] = 100.6
    rows = replay_events(
        frame,
        [0],
        side="LONG",
        profile=ExecutionProfile(timeframe="1h", horizon_bars=4),
        exit_spec=ExitSpec(
            "fixed_protection",
            horizon_bars=4,
            hard_stop_bps=700.0,
            break_even_trigger_bps=150.0,
            profit_lock_trigger_bps=200.0,
            profit_lock_bps=50.0,
        ),
        latency_bars=0,
    )
    assert len(rows) == 1
    # +200 bps is seen on the first entry candle; the +50 lock is effective
    # only on the following candle and therefore exits at the locked price.
    assert rows[0]["exit_reason"] == "PROFIT_LOCK"
    assert rows[0]["exit_index"] == 2
    assert rows[0]["gross_return_bps"] == pytest.approx(50.0)
    assert rows[0]["net_return_bps"] == pytest.approx(30.0)


def test_fixed_bps_exit_spec_validation_requires_consistent_triggers():
    assert "break_even_trigger_requires_hard_stop" in ExitSpec(
        "invalid", 10, break_even_trigger_bps=150.0
    ).validate()


def test_mfe_step_ladder_and_stale_tightening_are_causal():
    frame = _frame(16)
    frame.iloc[1, frame.columns.get_loc("open")] = 100.0
    frame.iloc[1, frame.columns.get_loc("high")] = 102.2  # +220 MFE
    frame.iloc[1, frame.columns.get_loc("low")] = 99.5
    frame.iloc[1, frame.columns.get_loc("close")] = 102.0
    # Eight following candles do not renew the high.  The stale update should
    # tighten the already-active -300 rung to the next -100 rung, effective on
    # the next bar only.
    for i in range(2, 10):
        frame.iloc[i, frame.columns.get_loc("open")] = 100.5
        frame.iloc[i, frame.columns.get_loc("high")] = 101.5
        frame.iloc[i, frame.columns.get_loc("low")] = 100.0
        frame.iloc[i, frame.columns.get_loc("close")] = 100.5
    frame.iloc[10, frame.columns.get_loc("open")] = 99.5
    frame.iloc[10, frame.columns.get_loc("high")] = 99.8
    frame.iloc[10, frame.columns.get_loc("low")] = 98.8
    frame.iloc[10, frame.columns.get_loc("close")] = 99.0
    steps = ((200.0, -300.0), (300.0, -100.0), (400.0, 50.0), (600.0, 150.0))
    rows = replay_events(
        frame,
        [0],
        side="LONG",
        profile=ExecutionProfile(timeframe="1h", horizon_bars=12),
        exit_spec=ExitSpec(
            "step_stale",
            horizon_bars=12,
            hard_stop_bps=700.0,
            mfe_stop_steps=steps,
            stale_high_tighten_bars=8,
        ),
        latency_bars=0,
    )
    assert len(rows) == 1
    assert rows[0]["exit_reason"] == "STALE_TIGHTEN"
    assert rows[0]["exit_index"] == 10
    assert rows[0]["gross_return_bps"] == pytest.approx(-100.0)
    assert rows[0]["mfe_step_index_at_exit"] == 1
    assert rows[0]["stale_tighten_applied"] is True


def test_mfe_step_validation_requires_hard_stop_and_monotonic_levels():
    assert "mfe_stop_steps_requires_hard_stop" in ExitSpec(
        "invalid_steps", 10, mfe_stop_steps=((200.0, -300.0),)
    ).validate()
    assert "mfe_stop_levels_not_tightening" in ExitSpec(
        "invalid_steps", 10, hard_stop_bps=700.0,
        mfe_stop_steps=((200.0, -300.0), (300.0, -400.0)),
    ).validate()
    assert "profit_lock_must_be_below_trigger" in ExitSpec(
        "invalid", 10, hard_stop_bps=700.0,
        profit_lock_trigger_bps=200.0, profit_lock_bps=200.0
    ).validate()


def test_regime_features_are_causal_at_a_timestamp():
    frame = _frame(500)
    first = classify_regimes(frame, timeframe="1h")
    changed = frame.copy()
    changed.iloc[-1, changed.columns.get_loc("high")] = 10_000.0
    changed.iloc[-1, changed.columns.get_loc("low")] = 1.0
    second = classify_regimes(changed, timeframe="1h")
    cutoff = frame.index[-2]
    pd.testing.assert_frame_equal(first.loc[:cutoff], second.loc[:cutoff])


def test_data_gap_is_reported_without_repairing_the_frame():
    frame = _frame()
    frame = frame.drop(frame.index[5])
    quality = frame_data_quality(frame, timeframe="1h")
    assert quality["gap_count"] == 1
    assert quality["gaps"][0]["missing_bars"] == 1


def test_profile_mismatch_is_non_comparable():
    frame = _frame(500)
    signals = pd.Series(False, index=frame.index)
    spec = ExperimentSpec(
        experiment_id="mismatch",
        candidate_id="candidate",
        candidate_version="v1",
        sleeve="sideways_long",
        side="LONG",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=("ETHUSDT",),
        execution_profile=ExecutionProfile(timeframe="5m", horizon_bars=3),
        exit_spec=ExitSpec("time", horizon_bars=3),
        data_snapshot_id="data-test",
    )
    report = evaluate_experiment({"ETHUSDT": frame}, {"ETHUSDT": signals}, spec)
    assert report["status"] == "NON_COMPARABLE"
    assert "profile_timeframe_mismatch" in report["errors"]


def test_profile_horizon_mismatch_is_non_comparable():
    frame = _frame(500)
    signals = pd.Series(False, index=frame.index)
    spec = ExperimentSpec(
        experiment_id="horizon-mismatch",
        candidate_id="candidate",
        candidate_version="v1",
        sleeve="sideways_long",
        side="LONG",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=("ETHUSDT",),
        execution_profile=ExecutionProfile(timeframe="1h", horizon_bars=3),
        exit_spec=ExitSpec("time", horizon_bars=4),
        data_snapshot_id="data-test",
    )
    report = evaluate_experiment({"ETHUSDT": frame}, {"ETHUSDT": signals}, spec)
    assert report["status"] == "NON_COMPARABLE"
    assert "profile_horizon_mismatch" in report["errors"]


def test_required_context_missing_is_non_comparable():
    frame = _frame(500)
    signals = pd.Series(False, index=frame.index)
    profile = ExecutionProfile(timeframe="1h", horizon_bars=3, required_context=("oi",))
    spec = ExperimentSpec(
        experiment_id="context-missing",
        candidate_id="candidate",
        candidate_version="v1",
        sleeve="sideways_long",
        side="LONG",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=("ETHUSDT",),
        execution_profile=profile,
        exit_spec=ExitSpec("time", horizon_bars=3),
        data_snapshot_id="data-test",
    )
    report = evaluate_experiment({"ETHUSDT": frame}, {"ETHUSDT": signals}, spec)
    assert report["status"] == "NON_COMPARABLE"
    assert "context_missing:ETHUSDT:oi" in report["errors"]


def test_summary_keeps_coin_results_separate_from_pooling():
    frame_a = _frame()
    frame_b = _frame(start="2026-01-02T00:00:00Z")
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    exit_spec = ExitSpec("time", horizon_bars=2)
    a = replay_events(frame_a, [1, 2], side="LONG", profile=profile, exit_spec=exit_spec)
    b = replay_events(frame_b, [1], side="LONG", profile=profile, exit_spec=exit_spec)
    a_summary = summarize_rows(a)
    b_summary = summarize_rows(b)
    pooled = summarize_rows(a + b)
    assert a_summary["trade_count"] == 2
    assert b_summary["trade_count"] == 1
    assert pooled["trade_count"] == 3
    assert pooled["net_return_bps"] == a_summary["net_return_bps"] + b_summary["net_return_bps"]


def test_evaluate_experiment_rejects_overlapping_entries():
    frame = _frame(20)
    frame.attrs["_contract_regime_table"] = pd.DataFrame(
        {"regime_id": "SIDEWAYS_LOWVOL"}, index=frame.index
    )
    signal = pd.Series(False, index=frame.index)
    signal.iloc[[1, 2, 3]] = True
    profile = ExecutionProfile(timeframe="1h", horizon_bars=3)
    spec = ExperimentSpec(
        experiment_id="non-overlap",
        candidate_id="candidate",
        candidate_version="v1",
        sleeve="sideways_short",
        side="SHORT",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=("ETHUSDT",),
        execution_profile=profile,
        exit_spec=ExitSpec("time", horizon_bars=3),
        data_snapshot_id="data-test",
    )
    report = evaluate_experiment({"ETHUSDT": frame}, {"ETHUSDT": signal}, spec)
    symbol = report["per_symbol"]["ETHUSDT"]
    assert symbol["raw_signal_count"] == 3
    assert symbol["eligible_signal_count"] == 1
    assert symbol["overlap_removed"] == 2
    assert symbol["summary"]["trade_count"] == 1


def test_recent_window_is_anchored_to_common_data_end_not_last_signal():
    frame = _frame(5000)
    frame.attrs["_contract_regime_table"] = pd.DataFrame(
        {"regime_id": "SIDEWAYS_LOWVOL"}, index=frame.index
    )
    signal = pd.Series(False, index=frame.index)
    signal.iloc[10] = True
    profile = ExecutionProfile(timeframe="1h", horizon_bars=2)
    spec = ExperimentSpec(
        experiment_id="recent-anchor",
        candidate_id="candidate",
        candidate_version="v1",
        sleeve="sideways_short",
        side="SHORT",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=("ETHUSDT",),
        execution_profile=profile,
        exit_spec=ExitSpec("time", horizon_bars=2),
        data_snapshot_id="data-test",
    )
    report = evaluate_experiment({"ETHUSDT": frame}, {"ETHUSDT": signal}, spec)
    assert report["pooled"]["full"]["trade_count"] == 1
    assert report["pooled"]["recent_120d"]["trade_count"] == 0
    assert report["evaluation_anchor"]["kind"] == "common_data_end"


def test_random_control_samples_regime_universe_not_signal_events_only():
    frame = _frame(12)
    spec = ExperimentSpec(
        experiment_id="random-control",
        candidate_id="candidate",
        candidate_version="v1",
        sleeve="sideways_long",
        side="LONG",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=("ETHUSDT",),
        execution_profile=ExecutionProfile(timeframe="1h", horizon_bars=2),
        exit_spec=ExitSpec("time", horizon_bars=2),
        data_snapshot_id="data-test",
        random_runs=25,
    )
    control = _random_timing_control(frame, [1, 2], universe_indices=list(range(1, 8)), spec=spec)
    assert control["universe_event_count"] > control["real_event_count"]
    assert control["sampling"].startswith("same_count")


def test_random_control_exact_sampler_handles_sparse_non_overlapping_universe():
    frame = _frame(32)
    universe = [1, 6, 11, 16, 21, 26]
    spec = ExperimentSpec(
        experiment_id="random-control-sparse",
        candidate_id="candidate",
        candidate_version="v1",
        sleeve="sideways_long",
        side="LONG",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=("ETHUSDT",),
        execution_profile=ExecutionProfile(timeframe="1h", horizon_bars=2),
        exit_spec=ExitSpec("time", horizon_bars=2),
        data_snapshot_id="data-test",
        random_runs=5,
    )

    control = _random_timing_control(
        frame,
        [1, 6],
        universe_indices=universe,
        spec=spec,
    )

    assert control["valid_replications"] == spec.random_runs
    assert control["real_event_count"] == control["random_event_count"] == 2
    assert control["status"] != "INSUFFICIENT"

    # Every candidate is already separated beyond the lifecycle horizon.  A
    # sampler that draws a 3x roster and filters it would reject this valid
    # universe because it would retain six events instead of the requested
    # two.  Exact-count sampling must be reproducible and preserve the same
    # first-signal-wins non-overlap contract as the real signal stream.
    first = _sample_exact_non_overlapping_indices(
        frame,
        universe,
        count=2,
        horizon_bars=2,
        rng=np.random.default_rng(spec.random_seed),
        attempts=1,
    )
    second = _sample_exact_non_overlapping_indices(
        frame,
        universe,
        count=2,
        horizon_bars=2,
        rng=np.random.default_rng(spec.random_seed),
        attempts=1,
    )
    assert first is not None
    assert first == second
    assert len(first) == 2
    assert set(first).issubset(universe)
    assert first == _non_overlapping_signal_indices(frame, first, horizon_bars=2)


def test_latency_control_marks_missing_delayed_outcomes_non_comparable(monkeypatch):
    import analysis.strategy_factory.research_experiment as experiment

    def fake_replay(frame, indices, **kwargs):
        values = list(indices) if kwargs["latency_bars"] == 0 else list(indices)[:-1]
        return [{"net_return_bps": float(index + 1)} for index in values]

    monkeypatch.setattr(experiment, "replay_events", fake_replay)
    spec = ExperimentSpec(
        experiment_id="latency-control",
        candidate_id="candidate",
        candidate_version="v1",
        sleeve="test",
        side="LONG",
        timeframe="1h",
        regime_id="SIDEWAYS_LOWVOL",
        symbols=("ETHUSDT",),
        execution_profile=ExecutionProfile(timeframe="1h", horizon_bars=2),
        exit_spec=ExitSpec("time", horizon_bars=2),
        data_snapshot_id="data-test",
        latency_grid=(0, 1),
    )

    result = _latency_control(_frame(8), [1, 2], spec=spec, regime_id="SIDEWAYS_LOWVOL")

    assert result["coverage_valid"] is False
    assert result["by_latency"]["1"]["non_comparable_count"] == 1
    assert result["by_latency"]["1"]["better_than_base"] is False


def test_dynamic_continuation_exit_requires_initial_stop():
    assert "dynamic_exit_requires_initial_stop" in ExitSpec(
        "trail", 10, trailing_activation_rr=2.0, trailing_atr_mult=3.0
    ).validate()
    assert not ExitSpec(
        "trail", 10, stop_atr_mult=6.0, break_even_rr=2.0,
        trailing_activation_rr=3.0, trailing_atr_mult=4.0
    ).validate()
