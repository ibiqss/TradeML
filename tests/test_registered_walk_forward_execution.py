from __future__ import annotations

import pytest
import pandas as pd

from analysis.pipeline_contracts import EXECUTABLE_SOURCE_ROLES, StrategyIdentity
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_walk_forward_execution import (
    _match_refit,
    replay_registered_walk_forward_folds,
    validate_registered_walk_forward_replay,
)
from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
from analysis.strategy_factory.registered_short_execution import SHORT_REGISTERED_EXECUTION_VERSION
from analysis.strategy_factory.temporal_validation import walk_forward_schedule_hash
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS


def _schedule():
    folds = []
    for number, start_day in enumerate(("04", "06"), start=1):
        end_day = str(int(start_day) + 1).zfill(2)
        folds.append({
            "fold_id": f"fold_{number:03d}",
            "symbol": "SOL",
            "train_start": f"2026-01-01T00:00:00Z",
            "train_end_exclusive": f"2026-01-03T00:00:00Z",
            "test_start": f"2026-01-{start_day}T00:00:00Z",
            "test_end_exclusive": f"2026-01-{end_day}T00:00:00Z",
        })
    schedule = {
        "schema_version": "registered_walk_forward_schedule_v1",
        "method": "purged_rolling_raw_execution_v1",
        "timeframe": "1h",
        "purge_bars": 2,
        "embargo_bars": 1,
        "label_horizon_bars": 2,
        "folds": folds,
    }
    schedule["schedule_sha256"] = walk_forward_schedule_hash(schedule)
    return schedule


def _artifact(kind, binding, content):
    result = {
        "artifact_kind": kind,
        "schema_version": "registered_walk_forward_fold_artifact_v1",
        **binding,
        **content,
    }
    result["artifact_sha256"] = gov.digest(result)
    return result


def _replay():
    schedule = _schedule()
    identity_hash = "a" * 64
    raw_hashes = {"data/sol.csv": "b" * 64}
    plan = {
        "candidate_id": IDS[1],
        "candidate_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "strategy_identity": {"identity_hash": identity_hash},
        "walk_forward_schedule": schedule,
    }
    common = {
        "candidate_id": IDS[1],
        "candidate_version": SHORT_REGISTERED_EXECUTION_VERSION,
        "strategy_identity_hash": identity_hash,
        "registration_hash": "c" * 64,
        "selected_trial_id": "trial_001",
        "selected_receipt_hash": "d" * 64,
        "selected_result_sha256": "e" * 64,
        "fold_schedule_sha256": schedule["schedule_sha256"],
        "raw_input_hashes": raw_hashes,
    }
    fold_rows = []
    for fold in schedule["folds"]:
        binding = {**common, **fold}
        decision = {
            "record": {"symbol": "SOL", "bar_open": fold["test_start"]},
            "setup": False,
            "availability_basis": "bar-close-assumed",
        }
        trace_hash = gov.digest({"decision": decision, "engine": "f" * 64})
        artifacts = {
            "raw_input_manifest": _artifact(
                "registered_walk_forward_raw_input_manifest", binding,
                {"raw_input_hashes": raw_hashes, "registered_raw_inputs": []},
            ),
            "signal_rows": _artifact(
                "registered_walk_forward_signal_rows", binding,
                {"rows": [{"symbol": "SOL", "bar_open": fold["test_start"], "setup": False}]},
            ),
            "decision_trace": _artifact(
                "registered_walk_forward_decision_trace", binding,
                {"strategy_identity": {"identity_hash": identity_hash}, "rows": [decision], "trace_hash": trace_hash,
                 "engine_input_hash": "f" * 64},
            ),
            "shared_engine_execution": _artifact(
                "registered_walk_forward_shared_engine_execution", binding,
                {"engine_input_hash": "f" * 64, "decision_trace_hash": trace_hash,
                 "decision_count": 1, "trade_count": 0},
            ),
            "trade_ledger": _artifact(
                "registered_walk_forward_trade_ledger", binding,
                {"ledger_hash": gov.digest([]), "rows": []},
            ),
        }
        fold_rows.append({**binding, "status": "EXECUTED", "artifacts": artifacts})
    replay = {
        "artifact_kind": "registered_walk_forward_replay",
        "schema_version": "registered_walk_forward_replay_v1",
        "status": "EXECUTED",
        "validation_status": "NOT_VALIDATED",
        **common,
        "folds": fold_rows,
    }
    replay["replay_sha256"] = gov.digest(replay)
    return plan, replay, raw_hashes


def _rehash_artifact(value):
    value.pop("artifact_sha256", None)
    value["artifact_sha256"] = gov.digest(value)


def _rehash_replay(value):
    value.pop("replay_sha256", None)
    value["replay_sha256"] = gov.digest(value)


def test_replay_validator_accepts_complete_schedule_as_not_validated_evidence():
    plan, replay, raw_hashes = _replay()

    validate_registered_walk_forward_replay(replay, plan, raw_input_hashes=raw_hashes)

    assert replay["status"] == "EXECUTED"
    assert replay["validation_status"] == "NOT_VALIDATED"


def test_replay_validator_rejects_a_signal_outside_its_fold_window():
    plan, replay, raw_hashes = _replay()
    signal = replay["folds"][0]["artifacts"]["signal_rows"]
    signal["rows"][0]["bar_open"] = "2026-01-03T23:00:00Z"
    _rehash_artifact(signal)
    _rehash_replay(replay)

    with pytest.raises(ValueError, match="signal row leaks outside its test window"):
        validate_registered_walk_forward_replay(replay, plan, raw_input_hashes=raw_hashes)


def test_replay_validator_rejects_corrupted_fold_artifact_digest():
    plan, replay, raw_hashes = _replay()
    signal = replay["folds"][0]["artifacts"]["signal_rows"]
    signal["rows"][0]["setup"] = True
    _rehash_replay(replay)

    with pytest.raises(ValueError, match="signal_rows artifact hash mismatch"):
        validate_registered_walk_forward_replay(replay, plan, raw_input_hashes=raw_hashes)


def test_replay_validator_rejects_fold_identity_drift():
    plan, replay, raw_hashes = _replay()
    replay["folds"][0]["selected_result_sha256"] = "9" * 64
    _rehash_replay(replay)

    with pytest.raises(ValueError, match="replay identity mismatch: selected_result_sha256"):
        validate_registered_walk_forward_replay(replay, plan, raw_input_hashes=raw_hashes)


def test_replay_validator_rejects_one_omitted_registered_window():
    plan, replay, raw_hashes = _replay()
    replay["folds"].pop()
    _rehash_replay(replay)

    with pytest.raises(ValueError, match="cover every registered fold exactly once"):
        validate_registered_walk_forward_replay(replay, plan, raw_input_hashes=raw_hashes)


def test_short_schedule_must_match_the_registered_refit_calibration_and_inference():
    fold = _schedule()["folds"][0]
    evidence = {
        "symbol": "SOL",
        "training_interval": {
            "start": fold["train_start"],
            "end_exclusive": fold["train_end_exclusive"],
        },
        "calibration_interval": {
            "start": fold["train_end_exclusive"],
            "end_exclusive": fold["test_start"],
        },
        "inference_interval": {
            "start": fold["test_start"],
            "end_exclusive": fold["test_end_exclusive"],
        },
        "training_max_label_available_at_plus_embargo": "2026-01-02T00:00:00Z",
        "calibration_label_uses": "none",
        "fixed_parameters": {
            "horizon_bars": 96,
            "label_available_after_bars": 97,
            "model": "HistGradientBoostingRegressor",
        },
    }

    assert _match_refit(fold, [evidence]) == evidence
    changed = {**fold, "test_end_exclusive": "2026-01-05T01:00:00Z"}
    with pytest.raises(ValueError, match="does not match exactly one registered"):
        _match_refit(changed, [evidence])


def test_long_replay_stays_not_validated_without_registered_refit_semantics():
    identity = StrategyIdentity(
        candidate_id=IDS[0],
        candidate_version=LONG_REGISTERED_EXECUTION_VERSION,
        blueprint_hash="a" * 64,
        execution_profile_hash="b" * 64,
        parameter_hash="c" * 64,
        executable_sources={role: "d" * 64 for role in EXECUTABLE_SOURCE_ROLES},
    )
    plan = {
        "candidate_id": IDS[0],
        "candidate_version": LONG_REGISTERED_EXECUTION_VERSION,
        "strategy_identity": identity.to_dict(),
        "walk_forward_schedule": _schedule(),
    }
    trial_spec = {"trial_id": "trial_001", "trial_config_hash": "f" * 64}
    receipt = {
        "trial_id": "trial_001",
        "parameter_hash": "f" * 64,
        "receipt_hash": "e" * 64,
        "strategy_identity_hash": identity.identity_hash,
    }

    result = replay_registered_walk_forward_folds(
        {"plan": plan, "registration_hash": "9" * 64},
        trial_spec,
        receipt,
        {"path": "result.json", "sha256": "8" * 64},
        inputs=None,
    )

    assert result["status"] == "CAPABILITY_REQUIRED"
    assert result["validation_status"] == "NOT_VALIDATED"
    assert "no training labels, fit policy, or fold refit API" in result["reason"]


def test_short_walk_forward_rejects_mixed_scope_availability_before_running_a_fold(
    monkeypatch,
):
    from test_registered_short_execution import _fixture as short_fixture
    from analysis.strategy_factory import registered_walk_forward_execution as walk_forward
    from analysis.strategy_factory.registered_short_execution import SHORT_EXECUTION_CONTRACT
    from analysis.strategy_factory.three_reference_strategy_backtrader import SYMBOLS

    plan, trial_spec, receipt, inputs, prepared = short_fixture()
    prepared.observed_available_at["ETH"] = pd.Series(
        pd.NaT,
        index=prepared.engine_frames["ETH"].index,
        dtype="datetime64[ns, UTC]",
        name="available_at",
    )
    prepared.observed_available_at["SOL"] = pd.Series(
        pd.NaT,
        index=prepared.engine_frames["SOL"].index,
        dtype="datetime64[ns, UTC]",
        name="available_at",
    )
    plan["input_time_policy"] = {
        "unknown_ohlcv_availability": "bar_close_assumed_diagnostic_only"
    }
    schedule = {
        "schema_version": "registered_walk_forward_schedule_v1",
        "method": "purged_rolling_raw_execution_v1",
        "timeframe": "1h",
        "purge_bars": 100,
        "embargo_bars": 3,
        "label_horizon_bars": 96,
        "folds": [{
            "fold_id": "btc_fold_01",
            "symbol": SYMBOLS[0],
            "train_start": "2025-01-01T00:00:00Z",
            "train_end_exclusive": "2025-01-02T00:00:00Z",
            "test_start": "2025-01-07T00:00:00Z",
            "test_end_exclusive": "2025-01-08T00:00:00Z",
        }],
    }
    schedule["schedule_sha256"] = walk_forward_schedule_hash(schedule)
    plan["walk_forward_schedule"] = schedule

    monkeypatch.setattr(walk_forward, "_verify_trial_claim", lambda *args: None)
    monkeypatch.setattr(walk_forward, "_verify_executable_source_bindings", lambda *args: None)
    monkeypatch.setattr(
        walk_forward,
        "prepare_registered_short_inputs",
        lambda *args: prepared,
    )
    monkeypatch.setattr(
        walk_forward,
        "_validate_prepared_inputs",
        lambda *args, **kwargs: prepared.engine_frames,
    )
    monkeypatch.setattr(walk_forward, "_raw_input_manifest", lambda *args: ({}, []))
    monkeypatch.setattr(
        walk_forward,
        "_execution_contract",
        lambda *args: (SHORT_EXECUTION_CONTRACT, {}),
    )
    monkeypatch.setattr(
        walk_forward,
        "normalize_walk_forward_schedule",
        lambda raw: {
            "timeframe": "1h",
            "label_horizon_bars": 96,
            "embargo_bars": 3,
            "folds": raw["folds"],
        },
    )
    monkeypatch.setattr(
        walk_forward,
        "run_engine",
        lambda *args, **kwargs: pytest.fail("mixed availability must be rejected before fold execution"),
    )

    with pytest.raises(ValueError, match="complete_or_entirely_unknown"):
        replay_registered_walk_forward_folds(
            {"plan": plan, "registration_hash": "a" * 64},
            trial_spec,
            receipt,
            {"path": "result.json", "sha256": "b" * 64},
            inputs,
        )
