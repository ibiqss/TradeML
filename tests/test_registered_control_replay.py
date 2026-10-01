from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs, run_engine
from analysis.strategy_factory import registered_control_replay as replay


def _bars(n: int = 24) -> pd.DataFrame:
    index = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    opens = 100.0 + np.arange(n, dtype=float)
    closes = opens + 0.25
    return pd.DataFrame(
        {
            "open": opens,
            "high": closes + 1.0,
            "low": opens - 1.0,
            "close": closes,
            "volume": 100.0 + np.arange(n, dtype=float),
            "setup": 0,
            "oi6": np.linspace(-0.2, 0.2, n),
            "shock": np.linspace(0.1, 1.0, n),
        },
        index=index,
    )


def _config(**overrides):
    config = {"side": "LONG", "delay": 1, "horizon": 3, "exit_mode": "close", "cost_bps": 0.0}
    config.update(overrides)
    return config


def _result(frame: pd.DataFrame, *, seed: int = 71, runs: int = 3, latency: int = 2):
    return replay.replay_registered_controls(
        {"BTC": frame}, _config(), seed, latency, runs
    )


def test_base_and_shifted_entry_are_actual_engine_replays_with_raw_fills():
    frame = _bars()
    frame.loc[frame.index[[1, 10]], "setup"] = 1
    config = _config()

    result = replay.replay_registered_controls(
        {"BTC": frame}, config, 19, extra_latency_bars=2, random_runs=1
    )

    base_direct = run_engine({"BTC": frame}, **config)
    shifted_config = {**config, "delay": config["delay"] + 2}
    shifted_direct = run_engine({"BTC": frame}, **shifted_config)
    base_summary = replay._compact_engine_result(base_direct)
    shifted_summary = replay._compact_engine_result(shifted_direct)
    assert result["base"]["result"] == base_summary
    assert result["shifted_entry"]["result"] == shifted_summary
    assert result["base"]["result"]["trades"][0]["entry_price"] == frame.iloc[3]["open"]
    assert result["shifted_entry"]["result"]["trades"][0]["entry_price"] == frame.iloc[5]["open"]
    assert result["base"]["result"]["trades"][0]["entry_price"] != result["shifted_entry"]["result"]["trades"][0]["entry_price"]
    assert "decisions" not in result["base"]["result"]
    assert result["base"]["result"]["decision_count"] == len(base_direct["decisions"])
    assert result["base"]["result"]["engine_input_hash"] == result["shifted_entry"]["result"]["engine_input_hash"]
    assert result["base"]["setup_mask_hashes"] == result["shifted_entry"]["setup_mask_hashes"]


def test_seeded_masks_reproduce_and_change_with_seed():
    frame = _bars(32)
    frame.loc[frame.index[[0, 3, 8, 15, 22]], "setup"] = 1

    first = _result(frame, seed=20260926, runs=4)
    second = _result(frame, seed=20260926, runs=4)
    other_seed = _result(frame, seed=20260927, runs=4)

    first_hashes = [run["setup_mask_hashes"]["aggregate"] for run in first["random_runs"]]
    assert first_hashes == [run["setup_mask_hashes"]["aggregate"] for run in second["random_runs"]]
    assert [run["result"]["trades"] for run in first["random_runs"]] == [
        run["result"]["trades"] for run in second["random_runs"]
    ]
    assert first_hashes != [run["setup_mask_hashes"]["aggregate"] for run in other_seed["random_runs"]]
    assert first["sampling"]["algorithm"] == "sha256_ranked_raw_bar_clock_without_replacement_v1"
    assert first["plan_seed"] == 20260926


def test_raw_market_hash_is_independent_of_datetime_storage_unit():
    frame = _bars(12)
    microsecond_clock = frame.copy()
    microsecond_clock.index = frame.index.as_unit("us")

    assert replay._raw_price_context_hash({"BTC": frame}) == replay._raw_price_context_hash(
        {"BTC": microsecond_clock}
    )


def test_raw_market_hash_binds_context_availability():
    implicit_available = _bars(12)
    explicit_available = implicit_available.assign(context_available=True)
    blocked = explicit_available.copy()
    blocked.iloc[4, blocked.columns.get_loc("context_available")] = False

    assert replay._raw_price_context_hash({"BTC": implicit_available}) == replay._raw_price_context_hash(
        {"BTC": explicit_available}
    )
    assert replay._raw_price_context_hash({"BTC": explicit_available}) != replay._raw_price_context_hash(
        {"BTC": blocked}
    )


def test_available_setup_count_excludes_context_blocked_opportunities():
    frame = _bars(8)
    frame["context_available"] = True
    frame.loc[frame.index[[1, 3]], "setup"] = 1
    frame.loc[frame.index[3], "context_available"] = False

    assert replay.available_setup_counts_by_symbol({"BTC": frame}) == {"BTC": 1}


def test_registered_control_validator_uses_actionable_setup_count():
    frame = _bars(24)
    frame["context_available"] = True
    frame.loc[frame.index[[1, 5]], "setup"] = 1
    frame.loc[frame.index[5], "context_available"] = False
    config = _config()
    seed = 83
    latency = 1
    runs = 2
    helper_artifact = {
        "path": "analysis/strategy_factory/registered_control_replay.py",
        "sha256": "a" * 64,
    }
    serializer_artifact = {
        "path": "analysis/strategy_factory/registered_control_frames.py",
        "sha256": "b" * 64,
    }
    contract = {
        "seed": seed,
        "extra_latency_bars": latency,
        "random_runs": runs,
        "source_window_id": "full_scope",
        "implementation_artifact": helper_artifact,
        "frames_serializer_artifact": serializer_artifact,
    }
    contract_hash = replay._canonical_hash(contract)
    payload = replay.replay_registered_controls({"BTC": frame}, config, seed, latency, runs)
    payload.update({
        "source_window_id": "full_scope",
        "implementation_artifact": helper_artifact,
        "frames_serializer_artifact": serializer_artifact,
        "trial_seed": seed,
        "plan_contract_hash": contract_hash,
    })

    replay.validate_control_replay_payload(
        payload,
        contract,
        expected_engine_config=config,
        actual_engine_input_hash=payload["base"]["result"]["engine_input_hash"],
        decision_count=len(frame),
        setup_counts_by_symbol=replay.available_setup_counts_by_symbol({"BTC": frame}),
        trusted_eligible_bar_counts_by_symbol=replay._eligible_clock({"BTC": frame}, config)[1],
        trial_seed=seed,
        plan_contract_hash=contract_hash,
    )


def test_random_controls_exclude_unavailable_context_rows(monkeypatch):
    frame = _bars(24)
    frame["context_available"] = True
    frame.loc[frame.index[[0, 8, 19]], "context_available"] = False
    frame.loc[frame.index[[0, 1, 8]], "setup"] = 1

    original_engine = replay.run_engine
    calls = []

    def recording_engine(engine_frames, **config):
        calls.append(engine_frames)
        return original_engine(engine_frames, **config)

    monkeypatch.setattr(replay, "run_engine", recording_engine)
    result = replay.replay_registered_controls(
        {"BTC": frame}, _config(), plan_seed=79, extra_latency_bars=1, random_runs=3
    )

    assert result["status"] == "COMPARABLE", result["reasons"]
    # Index 0 and 8 are candidate setups but unavailable; only index 1
    # contributes to the comparable candidate count.
    assert result["sampling"]["candidate_setup_counts_by_symbol"] == {"BTC": 1}
    assert result["sampling"]["eligible_bar_counts_by_symbol"] == {"BTC": 17}
    assert len(calls) == 2 + 3
    for sampled_frames in calls[2:]:
        sampled = sampled_frames["BTC"]
        selected = sampled["setup"].astype(bool)
        assert selected.sum() == 1
        assert sampled.loc[selected, "context_available"].all()


def test_each_random_mask_is_count_preserving_raw_only_and_executed_by_engine(monkeypatch):
    frames = {"BTC": _bars(30), "ETH": _bars(30)}
    frames["BTC"].loc[frames["BTC"].index[[1, 7, 19]], "setup"] = 1
    frames["ETH"].loc[frames["ETH"].index[[3, 11]], "setup"] = 1
    source_raw = {
        symbol: frame[["open", "high", "low", "close", "volume", "oi6", "shock"]].copy()
        for symbol, frame in frames.items()
    }
    original_engine = replay.run_engine
    calls = []

    def recording_engine(engine_frames, **config):
        output = original_engine(engine_frames, **config)
        calls.append((engine_frames, config, output))
        return output

    monkeypatch.setattr(replay, "run_engine", recording_engine)
    result = replay.replay_registered_controls(frames, _config(), 123, 1, 3)

    assert len(calls) == 2 + 3
    assert result["random_runs_completed"] == 3
    assert result["status"] == "COMPARABLE", result["reasons"]
    assert result["scientific_status"] == "NOT_ASSESSED"
    for called_frames, _called_config, _engine_result in calls:
        for symbol, used in called_frames.items():
            pd.testing.assert_frame_equal(
                used[source_raw[symbol].columns], source_raw[symbol]
            )
    for run_index, run in enumerate(result["random_runs"]):
        called_frames, called_config, engine_result = calls[2 + run_index]
        assert run["run_index"] == run_index
        assert run["result"] == replay._compact_engine_result(engine_result)
        assert engine_result["engine_input_hash"] == hash_engine_inputs(called_frames)
        assert called_config == _config()
        for symbol, sampled in called_frames.items():
            assert int(sampled["setup"].sum()) == int(frames[symbol]["setup"].sum())
            assert len([row for row in engine_result["decisions"] if row["symbol"] == symbol]) == len(sampled)


def test_infeasible_random_placements_fail_closed_without_claiming_comparability():
    frame = _bars(8)
    frame.loc[frame.index[:5], "setup"] = 1
    result = replay.replay_registered_controls(
        {"BTC": frame}, _config(delay=0, horizon=4), 5, extra_latency_bars=1, random_runs=2
    )

    assert result["status"] == "NON_COMPARABLE"
    assert result["random_runs_completed"] == 0
    assert result["random_runs"] == []
    assert any(
        reason["code"] == "NO_FEASIBLE_RANDOM_PLACEMENTS"
        and reason["candidate_setup_count"] == 5
        and reason["eligible_bar_count"] == 3
        for reason in result["reasons"]
    )


def test_random_eligible_clock_uses_the_longest_symbol_extension(monkeypatch):
    frame = _bars(30)
    frame.loc[frame.index[0], "setup"] = 1
    original_engine = replay.run_engine
    calls = []

    def recording_engine(engine_frames, **config):
        output = original_engine(engine_frames, **config)
        calls.append((engine_frames, config, output))
        return output

    monkeypatch.setattr(replay, "run_engine", recording_engine)
    config = _config(horizon=3, extensions={"BTC": {"horizon": 7, "conditions": []}})
    result = replay.replay_registered_controls(
        {"BTC": frame}, config, 31, extra_latency_bars=1, random_runs=4
    )

    # delay 1 + longest horizon 7 + one completion bar leaves 21 eligible bars.
    assert result["sampling"]["eligible_bar_counts_by_symbol"] == {"BTC": 21}
    assert len(calls) == 2 + 4
    for engine_frames, config_used, _output in calls[2:]:
        assert config_used == config
        sampled = np.flatnonzero(engine_frames["BTC"]["setup"].to_numpy())
        assert sampled.size == 1
        assert int(sampled[0]) < 21


def test_next_open_control_replays_finish_within_a_sufficient_raw_window():
    frame = _bars(40)
    frame.loc[frame.index[0], "setup"] = 1

    result = replay.replay_registered_controls(
        {"BTC": frame},
        _config(delay=0, horizon=2, exit_mode="next_open"),
        88,
        extra_latency_bars=1,
        random_runs=3,
    )

    assert result["status"] == "COMPARABLE", result["reasons"]
    assert result["base"]["result"]["unfinished"] == {
        "open": [], "pending": [], "broker_positions": {}
    }
    assert all(
        run["result"]["unfinished"] == {"open": [], "pending": [], "broker_positions": {}}
        for run in result["random_runs"]
    )


def test_control_payload_validator_binds_plan_base_trace_and_signal_counts():
    frame = _bars(40)
    frame.loc[frame.index[[0, 8]], "setup"] = 1
    config = _config(delay=0, horizon=2)
    contract = {
        "schema_version": "registered_raw_control_replay_plan_v1",
        "extra_latency_bars": 1,
        "random_runs": 2,
        "seed": 42,
        "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
        "source_window_id": "full_scope",
        "implementation_artifact": {
            "path": "analysis/strategy_factory/registered_control_replay.py",
            "sha256": "a" * 64,
        },
    }
    base_execution = run_engine({"BTC": frame}, **config)
    payload = replay.replay_registered_controls(
        {"BTC": frame}, config, 42, extra_latency_bars=1, random_runs=2
    )
    payload.update(
        source_window_id="full_scope",
        plan_contract_hash=replay._canonical_hash(contract),
        implementation_artifact=contract["implementation_artifact"],
        trial_seed=17,
    )

    replay.validate_control_replay_payload(
        payload,
        contract,
        expected_engine_config=config,
        actual_engine_input_hash=base_execution["engine_input_hash"],
        decision_count=len(base_execution["decisions"]),
        setup_counts_by_symbol={"BTC": 2},
        trusted_eligible_bar_counts_by_symbol=replay._eligible_clock({"BTC": frame}, config)[1],
        trial_seed=17,
        plan_contract_hash=replay._canonical_hash(contract),
    )

    tampered = copy.deepcopy(payload)
    tampered["random_runs"][0]["setup_counts_by_symbol"]["BTC"] = 3
    with pytest.raises(ValueError, match="per-symbol setup count"):
        replay.validate_control_replay_payload(
            tampered,
            contract,
            expected_engine_config=config,
            actual_engine_input_hash=base_execution["engine_input_hash"],
            decision_count=len(base_execution["decisions"]),
            setup_counts_by_symbol={"BTC": 2},
            trusted_eligible_bar_counts_by_symbol=replay._eligible_clock({"BTC": frame}, config)[1],
            trial_seed=17,
            plan_contract_hash=replay._canonical_hash(contract),
        )


@pytest.mark.parametrize("completed", [0, 1])
def test_comparable_control_payload_rejects_missing_registered_random_runs(completed):
    frame = _bars(40)
    frame.loc[frame.index[0], "setup"] = 1
    config = _config(delay=0, horizon=2)
    contract = {
        "schema_version": "registered_raw_control_replay_plan_v1",
        "extra_latency_bars": 1,
        "random_runs": 2,
        "seed": 42,
        "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
        "source_window_id": "full_scope",
        "implementation_artifact": {
            "path": "analysis/strategy_factory/registered_control_replay.py",
            "sha256": "a" * 64,
        },
    }
    base_execution = run_engine({"BTC": frame}, **config)
    payload = replay.replay_registered_controls(
        {"BTC": frame}, config, 42, extra_latency_bars=1, random_runs=2
    )
    payload.update(
        source_window_id="full_scope",
        plan_contract_hash=replay._canonical_hash(contract),
        implementation_artifact=contract["implementation_artifact"],
        trial_seed=17,
    )
    payload["random_runs"] = payload["random_runs"][:completed]
    payload["random_runs_completed"] = completed

    with pytest.raises(ValueError, match="full preregistered run count"):
        replay.validate_control_replay_payload(
            payload,
            contract,
            expected_engine_config=config,
            actual_engine_input_hash=base_execution["engine_input_hash"],
            decision_count=len(base_execution["decisions"]),
            setup_counts_by_symbol={"BTC": 1},
            trusted_eligible_bar_counts_by_symbol=replay._eligible_clock({"BTC": frame}, config)[1],
            trial_seed=17,
            plan_contract_hash=replay._canonical_hash(contract),
        )


def test_control_payload_rejects_fabricated_infeasible_reason_for_eligible_signal_count():
    frame = _bars(40)
    frame.loc[frame.index[0], "setup"] = 1
    config = _config(delay=0, horizon=2)
    contract = {
        "schema_version": "registered_raw_control_replay_plan_v1",
        "extra_latency_bars": 1,
        "random_runs": 2,
        "seed": 42,
        "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
        "source_window_id": "full_scope",
        "implementation_artifact": {
            "path": "analysis/strategy_factory/registered_control_replay.py",
            "sha256": "a" * 64,
        },
    }
    base_execution = run_engine({"BTC": frame}, **config)
    payload = replay.replay_registered_controls(
        {"BTC": frame}, config, 42, extra_latency_bars=1, random_runs=2
    )
    payload.update(
        source_window_id="full_scope",
        plan_contract_hash=replay._canonical_hash(contract),
        implementation_artifact=contract["implementation_artifact"],
        trial_seed=17,
    )
    payload["status"] = "NON_COMPARABLE"
    payload["reasons"] = [{
        "code": "NO_FEASIBLE_RANDOM_PLACEMENTS",
        "symbol": "BTC",
        "candidate_setup_count": 1,
        "eligible_bar_count": 37,
    }]
    payload["random_runs"] = []
    payload["random_runs_completed"] = 0

    with pytest.raises(ValueError, match="contradicts registered counts"):
        replay.validate_control_replay_payload(
            payload,
            contract,
            expected_engine_config=config,
            actual_engine_input_hash=base_execution["engine_input_hash"],
            decision_count=len(base_execution["decisions"]),
            setup_counts_by_symbol={"BTC": 1},
            trusted_eligible_bar_counts_by_symbol=replay._eligible_clock({"BTC": frame}, config)[1],
            trial_seed=17,
            plan_contract_hash=replay._canonical_hash(contract),
        )


def test_control_payload_accepts_only_a_truthfully_infeasible_random_clock():
    frame = _bars(8)
    frame.loc[frame.index[:5], "setup"] = 1
    config = _config(delay=0, horizon=4)
    contract = {
        "schema_version": "registered_raw_control_replay_plan_v1",
        "extra_latency_bars": 1,
        "random_runs": 2,
        "seed": 5,
        "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
        "source_window_id": "full_scope",
        "implementation_artifact": {
            "path": "analysis/strategy_factory/registered_control_replay.py",
            "sha256": "a" * 64,
        },
    }
    base_execution = run_engine({"BTC": frame}, **config)
    payload = replay.replay_registered_controls(
        {"BTC": frame}, config, 5, extra_latency_bars=1, random_runs=2
    )
    payload.update(
        source_window_id="full_scope",
        plan_contract_hash=replay._canonical_hash(contract),
        implementation_artifact=contract["implementation_artifact"],
        trial_seed=17,
    )

    assert payload["status"] == "NON_COMPARABLE"
    assert payload["random_runs_completed"] == 0
    replay.validate_control_replay_payload(
        payload,
        contract,
        expected_engine_config=config,
        actual_engine_input_hash=base_execution["engine_input_hash"],
        decision_count=len(base_execution["decisions"]),
        setup_counts_by_symbol={"BTC": 5},
        trusted_eligible_bar_counts_by_symbol=replay._eligible_clock({"BTC": frame}, config)[1],
        trial_seed=17,
        plan_contract_hash=replay._canonical_hash(contract),
    )


def test_control_payload_cannot_self_declare_an_infeasible_clock():
    frame = _bars(40)
    frame.loc[frame.index[0], "setup"] = 1
    config = _config(delay=0, horizon=2)
    contract = {
        "schema_version": "registered_raw_control_replay_plan_v1",
        "extra_latency_bars": 1,
        "random_runs": 2,
        "seed": 42,
        "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
        "source_window_id": "full_scope",
        "implementation_artifact": {
            "path": "analysis/strategy_factory/registered_control_replay.py",
            "sha256": "a" * 64,
        },
    }
    base_execution = run_engine({"BTC": frame}, **config)
    payload = replay.replay_registered_controls(
        {"BTC": frame}, config, 42, extra_latency_bars=1, random_runs=2
    )
    payload.update(
        source_window_id="full_scope",
        plan_contract_hash=replay._canonical_hash(contract),
        implementation_artifact=contract["implementation_artifact"],
        trial_seed=17,
    )
    payload["status"] = "NON_COMPARABLE"
    payload["reasons"] = [{
        "code": "NO_FEASIBLE_RANDOM_PLACEMENTS",
        "symbol": "BTC",
        "candidate_setup_count": 1,
        "eligible_bar_count": 0,
    }]
    payload["sampling"]["eligible_bar_counts_by_symbol"]["BTC"] = 0
    payload["random_runs"] = []
    payload["random_runs_completed"] = 0

    with pytest.raises(ValueError, match="verified raw frames"):
        replay.validate_control_replay_payload(
            payload,
            contract,
            expected_engine_config=config,
            actual_engine_input_hash=base_execution["engine_input_hash"],
            decision_count=len(base_execution["decisions"]),
            setup_counts_by_symbol={"BTC": 1},
            trusted_eligible_bar_counts_by_symbol=replay._eligible_clock({"BTC": frame}, config)[1],
            trial_seed=17,
            plan_contract_hash=replay._canonical_hash(contract),
        )


def test_unfinished_engine_lifecycle_marks_all_control_output_non_comparable():
    frame = _bars(14)
    frame.loc[frame.index[-1], "setup"] = 1
    result = replay.replay_registered_controls(
        {"BTC": frame}, _config(delay=0, horizon=2), 31, extra_latency_bars=1, random_runs=1
    )

    assert result["status"] == "NON_COMPARABLE"
    assert result["random_runs_completed"] == 1
    assert any(
        reason["code"] == "UNFINISHED_LIFECYCLE" and reason["scenario"] in {"base", "shifted_entry"}
        for reason in result["reasons"]
    )


def test_missing_engine_lifecycle_status_fails_closed(monkeypatch):
    original_engine = replay.run_engine

    def missing_lifecycle_status(frames, **config):
        result = original_engine(frames, **config)
        result["unfinished"] = {}
        return result

    monkeypatch.setattr(replay, "run_engine", missing_lifecycle_status)
    result = replay.replay_registered_controls(
        {"BTC": _bars(14)}, _config(delay=0, horizon=2), 7, extra_latency_bars=1, random_runs=1
    )

    assert result["status"] == "NON_COMPARABLE"
    assert len([reason for reason in result["reasons"] if reason["code"] == "UNFINISHED_LIFECYCLE"]) == 3


@pytest.mark.parametrize(
    ("seed", "latency", "runs"),
    [
        (True, 1, 1), (1.0, 1, 1), (1, 0, 1), (1, 1, False), (1, 1, 0),
        (1, 25, 1), (1, 1, 1001),
    ],
)
def test_controls_reject_non_exact_or_non_positive_integer_inputs(seed, latency, runs):
    with pytest.raises(ValueError):
        replay.replay_registered_controls({"BTC": _bars()}, _config(), seed, latency, runs)
