from __future__ import annotations

import json
import base64
import copy
import hashlib
import math
import multiprocessing
import os
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_inputs
from analysis.strategy_factory.trial_receipts import (
    ArtifactIntegrityError,
    claim_trial,
    get_trial_execution_state,
    record_trial_outcome,
    seal_trial_receipts,
)
from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
from analysis.strategy_factory.registered_short_execution import SHORT_REGISTERED_EXECUTION_VERSION
from analysis.strategy_factory.three_reference_strategy_backtrader import IDS, SYMBOLS
from tests.research_governance_fixture import write_v1_registration_fixture
from tests.test_research_governance_v2 import _plan, _report, _walk_forward_schedule
from tests.test_registered_long_execution import _execution_fixture


def _registered_plan(root, *, include_trial_specs=True, schema_version="research_plan_v2"):
    plan = _plan(root)
    plan["schema_version"] = schema_version
    if include_trial_specs:
        plan["selection"]["max_trials"] = 1
        parameters = {"entry_threshold": 0.25}
        seed = plan["seed"]
        plan["trial_specs"] = [{
            "trial_id": "registered-trial",
            "parameters": parameters,
            "seed": seed,
            "trial_config_hash": gov.digest({"parameters": parameters, "seed": seed}),
        }]
    return plan


def _registration_reference(root, *, include_trial_specs=True):
    path = gov.register(_registered_plan(root, include_trial_specs=include_trial_specs), root)
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": gov.file_hash(path),
    }, gov.registration(root, path)


def _long_registration_reference(root, *, fee_bps_per_side=5.0, slippage_bps_per_side=5.0):
    path = gov.register(
        _registered_long_plan(
            root,
            fee_bps_per_side=fee_bps_per_side,
            slippage_bps_per_side=slippage_bps_per_side,
        ),
        root,
    )
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": gov.file_hash(path),
    }, gov.registration(root, path)


def _registered_long_plan(root, *, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, scope_bars=100, observed_ohlcv_availability=True):
    long_plan, long_refs, trial_spec, _receipt = _execution_fixture(root, scope_bars=scope_bars,
        observed_ohlcv_availability=observed_ohlcv_availability)
    plan = _plan(root)
    plan["candidate_id"] = IDS[0]
    plan["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    plan["experiment_id"] = "registered_long_raw_execution"
    # The fixture's registered OHLCV inputs intentionally use legacy-naive
    # UTC timestamps. Preserve the explicit compatibility policy from the
    # authoritative LONG plan instead of silently dropping it during the
    # v2 governance fixture composition.
    plan["input_time_policy"] = long_plan["input_time_policy"]
    plan["scope"] = {
        **long_plan["scope"],
        "regimes": ["ALL"],
    }
    start = plan["scope"]["start"]
    plan["split"] = {
        "train_end": "2026-01-12T06:00:00Z",
        "evaluation_start": "2026-01-12T08:00:00Z",
        "holdout_start": "2026-01-13T12:00:00Z",
        "purge_bars": 2,
        "embargo_bars": 1,
        "holdout_previously_seen": True,
    }
    assert start == "2026-01-11T10:00:00+00:00"
    plan["evaluated_periods"] = [{
        "period_id": "synthetic_scope",
        "start": plan["scope"]["start"],
        "end": plan["scope"]["end"],
        "previously_seen": True,
    }]
    base_inputs = [ref for ref in plan["inputs"] if ref["role"] != "code"]
    plan["inputs"] = [*base_inputs, *long_refs]
    plan["executable_source_artifacts"] = long_plan["executable_source_artifacts"]
    plan["strategy_identity"] = {
        "schema_version": long_plan["strategy_identity"]["schema_version"],
        "candidate_id": IDS[0],
        "candidate_version": LONG_REGISTERED_EXECUTION_VERSION,
        "blueprint_hash": gov.digest(gov._read_verified_json(root, plan["blueprint"])),
        "execution_profile_hash": plan["execution"]["profile_hash"],
        "parameter_hash": plan["selection"]["parameter_hash"],
        "executable_sources": long_plan["strategy_identity"]["executable_sources"],
        "definition_inputs": long_plan["strategy_identity"]["definition_inputs"],
    }
    plan["strategy_identity"]["identity_hash"] = canonical_hash(plan["strategy_identity"])
    plan["selection"]["max_trials"] = 1
    trial_spec["parameters"]["execution_contract"]["fee_bps_per_side"] = fee_bps_per_side
    trial_spec["parameters"]["execution_contract"]["slippage_bps_per_side"] = slippage_bps_per_side
    trial_spec["seed"] = plan["seed"]
    trial_spec["trial_config_hash"] = gov.digest({
        "parameters": trial_spec["parameters"],
        "seed": trial_spec["seed"],
    })
    plan["trial_specs"] = [trial_spec]
    plan["candidate_family"] = IDS[0]
    return plan


def _selected_raw_control_trial(root, monkeypatch, *, include_snapshot=True):
    import pandas as pd

    monkeypatch.setattr(gov, "validate_registered_trial_result", lambda *args: None)
    plan = _registered_long_plan(root)
    plan["execution"]["timing_source_window_id"] = "full_scope"
    repository = Path(__file__).resolve().parents[1]
    pinned: dict[str, dict[str, str]] = {}
    for relative in (
        "analysis/strategy_factory/registered_control_replay.py",
        "analysis/strategy_factory/registered_control_frames.py",
    ):
        raw = (repository / relative).read_bytes()
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        pinned[relative] = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}
        plan["inputs"].append({**pinned[relative], "role": "code"})
    plan["raw_control_replay"] = {
        "schema_version": "registered_raw_control_replay_plan_v1",
        "extra_latency_bars": 1,
        "random_runs": 1,
        "seed": 17,
        "sampling_algorithm": "sha256_ranked_raw_bar_clock_without_replacement_v1",
        "source_window_id": "full_scope",
        "implementation_artifact": pinned["analysis/strategy_factory/registered_control_replay.py"],
        "frames_serializer_artifact": pinned["analysis/strategy_factory/registered_control_frames.py"],
    }
    registration_path = gov.register(plan, root)
    registration = gov.registration(root, registration_path)
    registration_reference = {
        "path": registration_path.relative_to(root).as_posix(),
        "sha256": gov.file_hash(registration_path),
    }
    spec = registration["plan"]["trial_specs"][0]
    receipt = claim_trial(
        root,
        registration,
        spec["trial_id"],
        strategy_identity_hash=registration["plan"]["strategy_identity"]["identity_hash"],
        parameter_hash=spec["trial_config_hash"],
        candidate_family=registration["plan"]["candidate_family"],
        evaluated_periods=registration["plan"]["evaluated_periods"],
    )

    from analysis.strategy_factory import registered_control_frames as codec
    from analysis.strategy_factory.registered_long_execution import _execution_contract

    timestamps = pd.date_range("2026-01-01T00:00:00Z", periods=200, freq="h")
    frames = {
        symbol: pd.DataFrame(
            {
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 1.0,
                "setup": 0,
                "oi6": 0.0,
                "shock": 0.0,
            },
            index=timestamps,
        )
        for symbol in ("BTC", "ETH", "SOL")
    }
    parent = Path(runner._result_relative_path(registration, receipt)).parent
    snapshot_ref = None
    if include_snapshot:
        snapshot_ref = runner.publish_root_relative_artifact(
            root, (parent / "engine_frames.zip").as_posix(), codec.serialize_engine_frames(frames)
        )
    trace_ref = runner._publish_json_artifact(root, (parent / "decision_trace.json").as_posix(), {})
    identity = registration["plan"]["strategy_identity"]
    ledger = {
        "artifact_kind": "registered_long_trade_ledger",
        "schema_version": "registered_long_trade_ledger_v1",
        "experiment_id": registration["plan"]["experiment_id"],
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": identity["candidate_id"],
        "candidate_version": identity["candidate_version"],
        "strategy_identity_hash": identity["identity_hash"],
        "rows": [],
    }
    ledger["ledger_hash"] = gov.digest(ledger)
    ledger_ref = runner._publish_json_artifact(root, (parent / "ledger.json").as_posix(), ledger)
    execution_contract, engine_config = _execution_contract(registration["plan"], spec)
    from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs

    execution = {
        "artifact_kind": "registered_long_execution",
        "schema_version": LONG_REGISTERED_EXECUTION_VERSION,
        "experiment_id": registration["plan"]["experiment_id"],
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "candidate_id": registration["plan"]["candidate_id"],
        "candidate_version": registration["plan"]["candidate_version"],
        "strategy_identity_hash": registration["plan"]["strategy_identity"]["identity_hash"],
        "execution_contract": execution_contract,
        "input_artifacts": sorted(
            ({"path": item["path"], "sha256": item["sha256"]}
             for item in registration["plan"]["inputs"]),
            key=lambda item: (item["path"], item["sha256"]),
        ),
        "execution_finished_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "engine_input_hash": hash_engine_inputs(frames),
        "decision_count": sum(len(frame) for frame in frames.values()),
        "decision_trace_artifact": trace_ref,
        "decision_trace_hash": gov.digest({}),
        "ledger_artifact": ledger_ref,
    }
    if snapshot_ref is not None:
        execution["engine_frames_snapshot_artifact"] = snapshot_ref
    execution["execution_hash"] = gov.digest(execution)
    execution_ref = runner._publish_json_artifact(
        root, (parent / "execution.json").as_posix(), execution
    )
    portfolio_ref = runner._publish_portfolio_diagnostic(
        root, registration, receipt, execution_ref, ledger_ref
    )
    execution_artifacts = {
        "execution": execution_ref,
        "decision_trace": trace_ref,
        "ledger": ledger_ref,
        "portfolio_diagnostic": portfolio_ref,
    }
    if snapshot_ref is not None:
        execution_artifacts["engine_frames_snapshot"] = snapshot_ref
    observations_ref = runner._publish_json_artifact(
        root,
        (parent / "train_observations.json").as_posix(),
        {"artifact_kind": "train_observations", "rows": []},
    )
    finish_value = execution["execution_finished_at"]
    result_payload = runner._result_payload(
        registration,
        receipt,
        status="RESEARCH_MORE",
        reason="scientific checks remain unresolved",
        execution_artifacts=execution_artifacts,
        finished_at=finish_value,
        train_score=0.0,
        train_observations_artifact=observations_ref,
    )
    result_ref = runner._publish_result(root, registration, receipt, result_payload)
    record_trial_outcome(root, registration, receipt, result_ref)
    seal = seal_trial_receipts(root, registration)
    report = {
        "schema_version": "research_report_v2",
        "registration": registration_reference,
        "trial_execution_seal_hash": seal["seal_hash"],
        "selected_trial_id": receipt["trial_id"],
        "trials": [{
            "trial_id": receipt["trial_id"],
            "receipt": receipt,
            "status": "RESEARCH_MORE",
            "started_at": receipt["claimed_at"],
            "finished_at": finish_value,
            "train_score": 0.0,
            "train_observations_artifact": observations_ref,
            "reason": result_payload["reason"],
            "artifact": result_ref,
        }],
    }
    return registration_reference, registration, report, frames, engine_config


def _claim(root, registration):
    plan = registration["plan"]
    spec = plan["trial_specs"][0]
    return claim_trial(
        root,
        registration,
        spec["trial_id"],
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        parameter_hash=spec["trial_config_hash"],
        candidate_family=plan["candidate_family"],
        evaluated_periods=plan["evaluated_periods"],
    )


def test_train_observations_use_only_strictly_available_ledger_rows(tmp_path):
    registration = {
        "plan": {
            "experiment_id": "train_observation_test",
            "scope": {"start": "2026-01-01T00:00:00Z"},
            "split": {"train_end": "2026-01-01T04:00:00Z"},
            "strategy_identity": {"identity_hash": "a" * 64},
        }
    }
    receipt = {"trial_id": "trial-1", "receipt_hash": "b" * 64}
    ledger = {"rows": [
        {
            "trade_id": "included-1",
            "signal_time": "2026-01-01T00:00:00Z",
            "outcome_available_at": "2026-01-01T02:00:00Z",
            "gross_return_bps": 5.0,
            "cost_bps": 2.0,
            "net_return_bps": 3.0,
            "funding_status": "NOT_MODELED",
        },
        {
            "trade_id": "included-2",
            "signal_time": "2026-01-01T02:00:00Z",
            "outcome_available_at": "2026-01-01T04:00:00Z",
            "gross_return_bps": -1.0,
            "cost_bps": 1.0,
            "net_return_bps": -2.0,
            "funding_status": "NOT_MODELED",
        },
        {
            "trade_id": "evaluation-only",
            "signal_time": "2026-01-01T04:00:00Z",
            "outcome_available_at": "2026-01-01T05:00:00Z",
            "gross_return_bps": 100.0,
            "cost_bps": 1.0,
            "net_return_bps": 99.0,
            "funding_status": "NOT_MODELED",
        },
    ]}

    payload, score = runner._train_observations_from_ledger(registration, receipt, ledger)

    assert score == 1.0
    assert [row["event_id"] for row in payload["rows"]] == ["included-1", "included-2"]
    assert payload["rows"][0] == {
        "trade_id": "included-1",
        "event_id": "included-1",
        "signal_time": "2026-01-01T00:00:00Z",
        "signal_available_at": "2026-01-01T01:00:00Z",
        "outcome_available_at": "2026-01-01T02:00:00Z",
        "gross_return_bps": 5.0,
        "total_cost_bps": 2.0,
        "funding_pnl_bps": 0.0,
        "funding_status": "NOT_MODELED",
        "net_return_bps": 3.0,
    }


def test_selected_trial_control_replay_rejects_non_winner(tmp_path, monkeypatch):
    reference, _registration, report, _frames, _config = _selected_raw_control_trial(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        gov,
        "_validate_report_v2",
        lambda value, root: {
            "report_hash": gov.digest(dict(value)),
            "selected_trial_id": "different-winner",
        },
    )

    with pytest.raises(ValueError, match="does not match the validated train-only winner"):
        runner.run_selected_trial_control_replay(tmp_path, reference, report)


def test_selected_trial_control_replay_requires_snapshot(tmp_path, monkeypatch):
    reference, _registration, report, _frames, _config = _selected_raw_control_trial(
        tmp_path, monkeypatch, include_snapshot=False
    )
    monkeypatch.setattr(
        gov,
        "_validate_report_v2",
        lambda value, root: {
            "report_hash": gov.digest(dict(value)),
            "selected_trial_id": value["selected_trial_id"],
        },
    )

    with pytest.raises(ValueError, match="missing its engine_frames_snapshot artifact"):
        runner.run_selected_trial_control_replay(tmp_path, reference, report)


def test_selected_trial_control_replay_rejects_fake_infeasible_metadata(tmp_path, monkeypatch):
    reference, _registration, report, _frames, _config = _selected_raw_control_trial(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        gov,
        "_validate_report_v2",
        lambda value, root: {
            "report_hash": gov.digest(dict(value)),
            "selected_trial_id": value["selected_trial_id"],
        },
    )
    original_replay_loader = runner._pinned_code_module

    def load_with_fake_counts(*args, **kwargs):
        module = original_replay_loader(*args, **kwargs)
        if kwargs.get("label") == "registered raw-control helper":
            original = module.replay_registered_controls

            def fake_counts(*replay_args, **replay_kwargs):
                payload = original(*replay_args, **replay_kwargs)
                payload["sampling"]["eligible_bar_counts_by_symbol"]["BTC"] += 1
                return payload

            monkeypatch.setattr(module, "replay_registered_controls", fake_counts)
        return module

    monkeypatch.setattr(runner, "_pinned_code_module", load_with_fake_counts)
    with pytest.raises(ValueError, match="eligible-bar counts disagree with verified raw frames"):
        runner.run_selected_trial_control_replay(tmp_path, reference, report)


def test_selected_trial_control_replay_uses_exact_helper_output_and_is_immutable(
    tmp_path, monkeypatch
):
    reference, registration, report, frames, engine_config = _selected_raw_control_trial(
        tmp_path, monkeypatch
    )
    monkeypatch.setattr(
        gov,
        "_validate_report_v2",
        lambda value, root: {
            "report_hash": gov.digest(dict(value)),
            "selected_trial_id": value["selected_trial_id"],
        },
    )
    original_replay_loader = runner._pinned_code_module
    helper_outputs = []

    def load_with_captured_helper(*args, **kwargs):
        module = original_replay_loader(*args, **kwargs)
        if kwargs.get("label") == "registered raw-control helper":
            original = module.replay_registered_controls

            def capture_helper_output(*replay_args, **replay_kwargs):
                output = original(*replay_args, **replay_kwargs)
                helper_outputs.append(output)
                return output

            monkeypatch.setattr(module, "replay_registered_controls", capture_helper_output)
        return module

    monkeypatch.setattr(runner, "_pinned_code_module", load_with_captured_helper)
    first = runner.run_selected_trial_control_replay(tmp_path, reference, report)
    first_bytes = (tmp_path / first["path"]).read_bytes()
    second = runner.run_selected_trial_control_replay(tmp_path, reference, report)
    second_bytes = (tmp_path / second["path"]).read_bytes()

    plan = registration["plan"]
    contract = plan["raw_control_replay"]
    expected_payload = dict(helper_outputs[0])
    expected_payload.update({
        "implementation_artifact": contract["implementation_artifact"],
        "frames_serializer_artifact": contract["frames_serializer_artifact"],
        "trial_seed": plan["trial_specs"][0]["seed"],
        "plan_contract_hash": gov.digest(contract),
        "source_window_id": contract["source_window_id"],
    })
    wrapper = gov._read_verified_json(tmp_path, first)
    assert wrapper["raw_control_payload"] == expected_payload
    assert wrapper["raw_control_payload"]["engine_config"] == engine_config
    assert first == second
    assert first_bytes == second_bytes
    assert helper_outputs[0] == helper_outputs[1]

    from analysis.strategy_factory import registered_control_frames as codec
    from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs

    receipt = get_trial_execution_state(tmp_path, registration)["claims"][0]
    parent = Path(runner._result_relative_path(registration, receipt)).parent
    encoded = base64.b64encode(codec.serialize_engine_frames(frames)).decode("ascii")
    snapshot_ref = runner._publish_engine_frames_snapshot(
        tmp_path,
        (parent / "engine_frames.zip").as_posix(),
        {"engine_frames_snapshot_base64": encoded},
        plan,
        expected_engine_input_hash=hash_engine_inputs(frames),
    )
    assert snapshot_ref["path"] == (parent / "engine_frames.zip").as_posix()


def test_pinned_code_module_executes_verified_bytes_not_a_cached_module(tmp_path, monkeypatch):
    import types

    source = b'VERIFIED_VALUE = "registered-bytes"\n'
    source_path = tmp_path / "pinned_fixture.py"
    source_path.write_bytes(source)
    reference = {
        "path": "pinned_fixture.py",
        "sha256": hashlib.sha256(source).hexdigest(),
    }
    plan = {"inputs": [{**reference, "role": "code"}]}
    stale = types.ModuleType("analysis.strategy_factory.cached_pinned_fixture")
    stale.__file__ = str(source_path)
    stale.VERIFIED_VALUE = "stale-cached-code"
    monkeypatch.setitem(sys.modules, stale.__name__, stale)

    loaded = runner._pinned_code_module(
        tmp_path,
        plan,
        reference,
        stale.__name__,
        label="cached-module regression fixture",
    )

    assert loaded is not stale
    assert loaded.VERIFIED_VALUE == "registered-bytes"
    assert sys.modules[stale.__name__] is stale


@pytest.mark.skipif(os.name == "nt", reason="POSIX hard-link publication crash state")
def test_control_replay_artifact_publication_recovers_link_unlink_crash(tmp_path):
    import uuid

    relative = (
        "analysis/research_protocol/raw_control_replays_v2/recovery-test/control_replay.json"
    )
    payload = {"artifact_kind": "registered_selected_trial_raw_control_replay", "value": 7}
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(raw)
    staging = target.parent / f".artifact.{uuid.uuid4().hex}.tmp"
    os.link(target, staging)
    assert target.stat().st_nlink == 2

    reference = runner._publish_json_artifact(tmp_path, relative, payload)

    assert reference == {
        "path": relative,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    assert target.stat().st_nlink == 1
    assert not staging.exists()
    assert gov._read_verified_json(tmp_path, reference) == payload


def _run_trial_process(project_root, reference, start_event, output_queue):
    start_event.wait(timeout=20)
    try:
        result = runner.run_registered_trial(project_root, reference, "registered-trial")
        output_queue.put({
            "status": result["status"],
            "already_terminal": result["already_terminal"],
        })
    except BaseException as exc:
        output_queue.put({"error": f"{type(exc).__name__}: {exc}"})


def _rewrite_rehashed_json_artifact(root, reference, payload):
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    (root / reference["path"]).write_bytes(raw)
    return {"path": reference["path"], "sha256": hashlib.sha256(raw).hexdigest()}


def test_missing_static_adapter_claims_then_terminalizes_capability_without_loading_inputs(
    tmp_path, monkeypatch
):
    reference, registration = _registration_reference(tmp_path)

    def forbidden_input_read(*args, **kwargs):
        pytest.fail("adapter-missing path must not read registered strategy/data inputs")

    monkeypatch.setattr(registered_trial_inputs, "verify_registered_inputs", forbidden_input_read)

    result = runner.run_registered_trial(tmp_path, reference, "registered-trial")

    state = get_trial_execution_state(tmp_path, registration)
    assert result["status"] == "CAPABILITY_REQUIRED"
    assert result["already_terminal"] is False
    assert len(state["claims"]) == 1
    assert len(state["outcomes"]) == 1
    assert state["outcomes"][0]["status"] == "CAPABILITY_REQUIRED"
    result_artifact = gov._read_verified_json(tmp_path, result["result_artifact"])
    assert result_artifact["parameter_hash"] == state["claims"][0]["parameter_hash"]
    assert "no statically registered v2 raw-data adapter" in result_artifact["reason"]


def test_registered_long_runner_publishes_bound_trace_and_ledger_after_claim(tmp_path, monkeypatch):
    reference, registration = _long_registration_reference(
        tmp_path,
        fee_bps_per_side=1.1,
        slippage_bps_per_side=2.2,
    )
    import analysis.strategy_factory.registered_long_execution as execution

    original_verify_inputs = runner.verify_registered_inputs
    captured_code_paths_after_claim = []

    def forbidden_in_process_engine(*args, **kwargs):
        pytest.fail("registered LONG execution must use the isolated registered source snapshot")

    def require_claim_before_code_capture(root_arg, refs):
        refs = list(refs)
        assert refs and all(ref.get("role") == "code" for ref in refs)
        state_before_capture = get_trial_execution_state(tmp_path, registration)
        assert len(state_before_capture["claims"]) == 1, (
            "registered code inputs were captured before the durable trial claim"
        )
        captured_code_paths_after_claim.extend(ref.get("path") for ref in refs)
        return original_verify_inputs(root_arg, refs)

    monkeypatch.setattr(execution, "run_engine", forbidden_in_process_engine)
    monkeypatch.setattr(runner, "verify_registered_inputs", require_claim_before_code_capture)
    result = runner.run_registered_trial(tmp_path, reference, "long-raw-integration")

    state = get_trial_execution_state(tmp_path, registration)
    result_payload = gov._read_verified_json(tmp_path, result["result_artifact"])
    assert result["status"] == "RESEARCH_MORE", result_payload.get("reason")
    assert state["claims"][0]["claimed_at"] <= result_payload["started_at"]
    assert state["outcomes"][0]["status"] == "RESEARCH_MORE"
    assert captured_code_paths_after_claim
    assert set(result_payload["execution_artifacts"]) == {
        "execution", "decision_trace", "ledger", "portfolio_diagnostic"
    }
    execution_payload = gov._read_verified_json(tmp_path, result_payload["execution_artifacts"]["execution"])
    trace = gov._read_verified_json(tmp_path, result_payload["execution_artifacts"]["decision_trace"])
    ledger = gov._read_verified_json(tmp_path, result_payload["execution_artifacts"]["ledger"])
    portfolio = gov._read_verified_json(
        tmp_path, result_payload["execution_artifacts"]["portfolio_diagnostic"]
    )
    assert execution_payload["decision_count"] == len(trace["rows"])
    assert execution_payload["trade_count"] == len(ledger["rows"])
    assert execution_payload["point_in_time_status"] == "NOT_VALIDATED"
    assert all(row["funding_status"] == "NOT_MODELED" for row in ledger["rows"])
    assert portfolio["execution_binding"]["execution_hash"] == execution_payload["execution_hash"]
    assert portfolio["execution_binding"]["ledger_hash"] == ledger["ledger_hash"]
    assert portfolio["status"] in {"NOT_VALIDATED", "NON_COMPARABLE"}
    assert portfolio["replay_status"] == "NOT_VALIDATED"

    second = runner.run_registered_trial(tmp_path, reference, "long-raw-integration")
    assert second["already_terminal"] is True


def test_trial_recovery_normalizes_portfolio_and_train_observation_artifacts_before_read(
    tmp_path, monkeypatch
):
    reference, registration = _long_registration_reference(tmp_path)
    trial_id = registration["plan"]["trial_specs"][0]["trial_id"]
    result = runner.run_registered_trial(tmp_path, reference, trial_id)
    receipt = result["receipt"]
    recovered_paths = []
    original_recover = runner.recover_root_relative_artifact_publication

    def record_recovery(root, relative_path):
        recovered_paths.append(relative_path)
        return original_recover(root, relative_path)

    monkeypatch.setattr(runner, "recover_root_relative_artifact_publication", record_recovery)
    recovered = runner._recover_published_execution(tmp_path, registration, receipt)

    parent = Path(runner._result_relative_path(registration, receipt)).parent
    expected_paths = {
        (parent / "execution.json").as_posix(),
        (parent / "decision_trace.json").as_posix(),
        (parent / "ledger.json").as_posix(),
        runner._portfolio_diagnostic_relative_path(registration, receipt),
        runner._train_observations_relative_path(registration, receipt),
    }
    assert recovered is not None
    assert expected_paths.issubset(set(recovered_paths))


def test_decision_trace_gate_replays_registered_long_raw_inputs(tmp_path):
    from analysis.strategy_factory.research_orchestrator import _registered_decision_trace_gate

    reference, registration = _long_registration_reference(tmp_path)
    trial_id = registration["plan"]["trial_specs"][0]["trial_id"]
    result = runner.run_registered_trial(tmp_path, reference, trial_id)
    result_payload = gov._read_verified_json(tmp_path, result["result_artifact"])
    report = {
        "schema_version": "research_report_v2",
        "trials": [{
            "trial_id": trial_id,
            "status": result["status"],
            "receipt": result["receipt"],
            "artifact": result["result_artifact"],
        }],
    }

    gate = _registered_decision_trace_gate(
        tmp_path, report, {"plan": registration["plan"]}
    )

    assert gate["status"] == "PASS"
    assert gate["method"] == "registered_complete_raw_data_execution_ledger_replay_v3"
    assert gate["trials"][0]["raw_input_replay"] == "PASS"
    assert gate["trials"][0]["execution_and_ledger_replay"] == "PASS"
    assert gate["trials"][0]["portfolio_diagnostic_artifact"] == result_payload["execution_artifacts"]["portfolio_diagnostic"]


def test_registered_long_nested_artifact_hash_tampering_is_not_accepted(tmp_path):
    reference, registration = _long_registration_reference(tmp_path)
    result = runner.run_registered_trial(tmp_path, reference, "long-raw-integration")
    payload = gov._read_verified_json(tmp_path, result["result_artifact"])
    ledger_path = tmp_path / payload["execution_artifacts"]["ledger"]["path"]
    ledger_path.write_bytes(ledger_path.read_bytes() + b" ")

    with pytest.raises(ArtifactIntegrityError):
        get_trial_execution_state(tmp_path, registration)


@pytest.mark.parametrize(
    ("tampering", "message"),
    [
        ("impossible_return", "gross return does not match fill prices"),
        ("missing_entry_price", "finite positive entry and exit fill prices"),
        ("zero_exit_price", "finite positive entry and exit fill prices"),
    ],
)
def test_registered_long_rejects_rehashed_inconsistent_fill_economics(tmp_path, tampering, message):
    reference, registration = _long_registration_reference(tmp_path)
    result = runner.run_registered_trial(tmp_path, reference, "long-raw-integration")
    result_payload = gov._read_verified_json(tmp_path, result["result_artifact"])
    receipt = get_trial_execution_state(tmp_path, registration)["claims"][0]
    artifacts = result_payload["execution_artifacts"]
    execution = gov._read_verified_json(tmp_path, artifacts["execution"])
    ledger = gov._read_verified_json(tmp_path, artifacts["ledger"])
    assert ledger["rows"], "registered-runner fixture must execute a trade for the accounting regression"
    engine_trade = execution["engine_trades"][0]
    ledger_row = ledger["rows"][0]

    if tampering == "impossible_return":
        impossible_gross = float(ledger_row["gross_return_bps"]) + 1000.0
        engine_trade["gross_return_bps"] = impossible_gross
        engine_trade["net_return_bps"] = impossible_gross - engine_trade["cost_bps"]
        ledger_row["gross_return_bps"] = impossible_gross
        ledger_row["net_return_bps"] = impossible_gross - ledger_row["fee_bps"] - ledger_row["slippage_bps"]
    elif tampering == "missing_entry_price":
        engine_trade.pop("entry_price")
        ledger_row.pop("entry_price")
    else:
        engine_trade["exit_price"] = 0.0
        ledger_row["exit_price"] = 0.0

    ledger["ledger_hash"] = gov.digest({key: value for key, value in ledger.items() if key != "ledger_hash"})
    artifacts["ledger"] = _rewrite_rehashed_json_artifact(tmp_path, artifacts["ledger"], ledger)
    execution["ledger_artifact"] = artifacts["ledger"]
    execution["execution_hash"] = gov.digest(
        {key: value for key, value in execution.items() if key != "execution_hash"}
    )
    artifacts["execution"] = _rewrite_rehashed_json_artifact(tmp_path, artifacts["execution"], execution)

    from analysis.strategy_factory.registered_long_execution import validate_registered_long_execution_artifacts

    adapter_result = dict(result_payload)
    adapter_result["execution_artifacts"] = {
        key: value
        for key, value in artifacts.items()
        if key != "portfolio_diagnostic"
    }
    with pytest.raises(ValueError, match=message):
        validate_registered_long_execution_artifacts(
            tmp_path,
            adapter_result,
            receipt,
            registration["plan"],
        )


def test_terminal_trial_invocation_is_idempotent_and_never_reclaims(tmp_path, monkeypatch):
    reference, registration = _registration_reference(tmp_path)
    first = runner.run_registered_trial(tmp_path, reference, "registered-trial")

    def forbidden_claim(*args, **kwargs):
        pytest.fail("a terminal receipt must not be claimed or executed a second time")

    monkeypatch.setattr(runner, "claim_trial", forbidden_claim)
    second = runner.run_registered_trial(tmp_path, reference, "registered-trial")

    state = get_trial_execution_state(tmp_path, registration)
    assert second["already_terminal"] is True
    assert second["outcome"] == first["outcome"]
    assert len(state["claims"]) == 1
    assert len(state["outcomes"]) == 1


def test_pending_claim_is_terminalized_as_error_without_reexecution(tmp_path, monkeypatch):
    reference, registration = _registration_reference(tmp_path)
    receipt = _claim(tmp_path, registration)

    def forbidden_claim(*args, **kwargs):
        pytest.fail("a pending receipt must not be claimed or executed again")

    monkeypatch.setattr(runner, "claim_trial", forbidden_claim)
    result = runner.run_registered_trial(tmp_path, reference, "registered-trial")

    state = get_trial_execution_state(tmp_path, registration)
    assert result["status"] == "ERROR"
    assert result["receipt"] == receipt
    error_artifact = gov._read_verified_json(tmp_path, result["result_artifact"])
    assert error_artifact["reason"] == "prior claim has no terminal result; re-execution is forbidden"
    assert len(state["claims"]) == 1
    assert len(state["outcomes"]) == 1
    assert state["outcomes"][0]["status"] == "ERROR"


def test_pending_claim_recovers_already_published_valid_result(tmp_path):
    reference, registration = _registration_reference(tmp_path)
    receipt = _claim(tmp_path, registration)
    payload = runner._result_payload(
        registration,
        receipt,
        status="CAPABILITY_REQUIRED",
        reason="static adapter unavailable before process interruption",
    )
    runner._publish_result(tmp_path, registration, receipt, payload)

    result = runner.run_registered_trial(tmp_path, reference, "registered-trial")

    state = get_trial_execution_state(tmp_path, registration)
    assert result["status"] == "CAPABILITY_REQUIRED"
    assert result["recovered_publication"] is True
    assert len(state["claims"]) == 1
    assert len(state["outcomes"]) == 1


def test_retry_recovers_complete_execution_artifacts_without_rerunning_adapter(tmp_path, monkeypatch):
    reference, registration = _long_registration_reference(tmp_path)
    trial_id = registration["plan"]["trial_specs"][0]["trial_id"]
    adapter_key = (IDS[0], LONG_REGISTERED_EXECUTION_VERSION)
    original_adapter = runner._STATIC_ADAPTERS[adapter_key]
    adapter_calls = 0

    def counted_adapter(*args, **kwargs):
        nonlocal adapter_calls
        adapter_calls += 1
        return original_adapter(*args, **kwargs)

    monkeypatch.setitem(runner._STATIC_ADAPTERS, adapter_key, counted_adapter)
    publish_result = runner._publish_result

    def interrupt_before_result(root, registered, receipt, payload, **kwargs):
        if not kwargs.get("recovery"):
            raise RuntimeError("simulated crash after execution artifact publication")
        return publish_result(root, registered, receipt, payload, **kwargs)

    monkeypatch.setattr(runner, "_publish_result", interrupt_before_result)
    with pytest.raises(RuntimeError, match="after execution artifact publication"):
        runner.run_registered_trial(tmp_path, reference, trial_id)
    assert adapter_calls == 1

    monkeypatch.setattr(runner, "_publish_result", publish_result)

    def forbidden_adapter(*args, **kwargs):
        pytest.fail("recovery must not invoke the adapter a second time")

    monkeypatch.setitem(runner._STATIC_ADAPTERS, adapter_key, forbidden_adapter)
    recovered = runner.run_registered_trial(tmp_path, reference, trial_id)

    state = get_trial_execution_state(tmp_path, registration)
    result_payload = gov._read_verified_json(tmp_path, recovered["result_artifact"])
    assert recovered["status"] == "RESEARCH_MORE"
    assert recovered["recovered_publication"] is True
    assert recovered["receipt"] == state["claims"][0]
    artifacts = result_payload["execution_artifacts"]
    assert set(artifacts) == {
        "execution", "decision_trace", "ledger", "portfolio_diagnostic"
    }
    for artifact_ref in artifacts.values():
        assert gov._read_verified_json(tmp_path, artifact_ref)
    execution_payload = gov._read_verified_json(tmp_path, artifacts["execution"])
    observations = gov._read_verified_json(
        tmp_path, result_payload["train_observations_artifact"]
    )
    assert result_payload["finished_at"] == execution_payload["execution_finished_at"]
    assert result_payload["train_score"] == math.fsum(
        row["net_return_bps"] for row in observations["rows"]
    )
    assert all(row["trade_id"] == row["event_id"] for row in observations["rows"])
    assert all(
        gov._evidence_time(row["signal_available_at"], "test signal_available_at")
        == gov._evidence_time(row["signal_time"], "test signal_time") + timedelta(hours=1)
        for row in observations["rows"]
    )
    assert all(row["funding_status"] == "NOT_MODELED" for row in observations["rows"])
    assert adapter_calls == 1
    assert len(state["claims"]) == 1
    assert len(state["outcomes"]) == 1
    assert state["outcomes"][0]["status"] == "RESEARCH_MORE"
    assert state["outcomes"][0]["result_artifact"] == recovered["result_artifact"]

    seal = seal_trial_receipts(tmp_path, registration)
    assert seal["terminal"] is True
    assert len(seal["receipts"]) == len(seal["outcomes"]) == 1

    support_path = tmp_path / "report_support.json"
    support_path.write_text('{"status":"fixture"}\n', encoding="utf-8")
    support_ref = {
        "path": support_path.relative_to(tmp_path).as_posix(),
        "sha256": gov.file_hash(support_path),
    }
    report_metrics = {
        window: {
            "return_basis": "unlevered_fixed_notional_bps",
            "trade_count": 0,
            "net_bps": 0.0,
            "gross_winner_bps": 0.0,
            "gross_loser_bps": 0.0,
            "max_dd_bps": 0.0,
        }
        for window in ("train_diagnostic", "evaluation", "holdout", "recent_120d")
    }
    report = {
        "schema_version": "research_report_v2",
        "experiment_id": registration["plan"]["experiment_id"],
        "candidate_id": registration["plan"]["candidate_id"],
        "candidate_version": registration["plan"]["candidate_version"],
        "registration": reference,
        "trial_execution_seal_hash": seal["seal_hash"],
        "strategy_identity_hash": registration["plan"]["strategy_identity"]["identity_hash"],
        "candidate_family": registration["plan"]["candidate_family"],
        "evaluated_periods": registration["plan"]["evaluated_periods"],
        "started_at": registration["registered_at"],
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "training_pnl_included_in_headline": False,
        "conclusion": "Registered execution artifacts were recovered and contract validated.",
        "trials": [{
            "trial_id": trial_id,
            "receipt": recovered["receipt"],
            "status": recovered["status"],
            "started_at": result_payload["started_at"],
            "finished_at": result_payload["finished_at"],
            "train_score": result_payload["train_score"],
            "train_observations_artifact": result_payload["train_observations_artifact"],
            "reason": result_payload["reason"],
            "artifact": recovered["result_artifact"],
        }],
        "selected_trial_id": trial_id,
        "artifacts": {
            "ledger": result_payload["execution_artifacts"]["ledger"],
            "baseline_comparison": support_ref,
            "environment": support_ref,
            "human_report": support_ref,
        },
        "metrics": report_metrics,
        "checks": {
            name: {"status": "NOT_VALIDATED", "reason": "not run"}
            for name in gov.CHECKS
        },
    }
    assert gov.validate_report(report, tmp_path)["status"] == "REPORT_CONTRACT_PASS"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX link+unlink crash boundary")
@pytest.mark.parametrize(
    "linked_artifact", ["execution", "portfolio_diagnostic", "train_observations"]
)
def test_retry_recovers_execution_link_then_unlink_crash_without_rerunning_adapter(
    tmp_path, monkeypatch, linked_artifact
):
    reference, registration = _long_registration_reference(tmp_path)
    trial_id = registration["plan"]["trial_specs"][0]["trial_id"]
    adapter_key = (IDS[0], LONG_REGISTERED_EXECUTION_VERSION)
    original_adapter = runner._STATIC_ADAPTERS[adapter_key]
    adapter_calls = 0

    def counted_adapter(*args, **kwargs):
        nonlocal adapter_calls
        adapter_calls += 1
        return original_adapter(*args, **kwargs)

    monkeypatch.setitem(runner._STATIC_ADAPTERS, adapter_key, counted_adapter)
    publish_result = runner._publish_result
    staging_paths = []

    def interrupt_after_execution_publication(root, registered, receipt, payload, **kwargs):
        if not kwargs.get("recovery"):
            parent = Path(runner._result_relative_path(registered, receipt)).parent
            artifact_relative = {
                "execution": (parent / "execution.json").as_posix(),
                "portfolio_diagnostic": runner._portfolio_diagnostic_relative_path(
                    registered, receipt
                ),
                "train_observations": runner._train_observations_relative_path(
                    registered, receipt
                ),
            }[linked_artifact]
            artifact_path = root / artifact_relative
            staging_path = artifact_path.parent / (
                ".artifact.0123456789abcdef0123456789abcdef.tmp"
            )
            os.link(artifact_path, staging_path)
            staging_paths.append(staging_path)
            raise RuntimeError(f"simulated crash after {linked_artifact} link before staging unlink")
        return publish_result(root, registered, receipt, payload, **kwargs)

    monkeypatch.setattr(runner, "_publish_result", interrupt_after_execution_publication)
    with pytest.raises(RuntimeError, match="link before staging unlink"):
        runner.run_registered_trial(tmp_path, reference, trial_id)
    assert adapter_calls == 1

    state = get_trial_execution_state(tmp_path, registration)
    receipt = state["claims"][0]
    artifact_parent = tmp_path / Path(runner._result_relative_path(registration, receipt)).parent
    artifact_paths = {
        key: artifact_parent / filename
        for key, filename in {
            "execution": "execution.json",
            "decision_trace": "decision_trace.json",
            "ledger": "ledger.json",
            "portfolio_diagnostic": "portfolio_diagnostic.json",
        }.items()
    }
    artifact_paths["train_observations"] = tmp_path / runner._train_observations_relative_path(
        registration, receipt
    )
    original_hashes = {key: gov.file_hash(path) for key, path in artifact_paths.items()}
    linked_path = artifact_paths[linked_artifact]
    staging_path = staging_paths[0]
    assert staging_path.exists()
    assert linked_path.stat().st_nlink == 2

    monkeypatch.setattr(runner, "_publish_result", publish_result)

    def forbidden_adapter(*args, **kwargs):
        pytest.fail("recovery must not invoke the adapter a second time")

    monkeypatch.setitem(runner._STATIC_ADAPTERS, adapter_key, forbidden_adapter)
    recovered = runner.run_registered_trial(tmp_path, reference, trial_id)

    result_payload = gov._read_verified_json(tmp_path, recovered["result_artifact"])
    assert recovered["status"] == "RESEARCH_MORE"
    assert recovered["recovered_publication"] is True
    assert adapter_calls == 1
    assert linked_path.stat().st_nlink == 1
    assert not staging_path.exists()
    for key, artifact_ref in result_payload["execution_artifacts"].items():
        assert artifact_ref["sha256"] == original_hashes[key]
        assert gov.file_hash(artifact_paths[key]) == original_hashes[key]
    train_observations_ref = result_payload["train_observations_artifact"]
    assert train_observations_ref["sha256"] == original_hashes["train_observations"]
    assert gov.file_hash(artifact_paths["train_observations"]) == original_hashes["train_observations"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX link+unlink crash boundary")
def test_runner_retry_recovers_process_crash_between_link_and_unlink(tmp_path):
    reference, registration = _registration_reference(tmp_path)
    receipt = _claim(tmp_path, registration)
    payload = runner._result_payload(
        registration,
        receipt,
        status="CAPABILITY_REQUIRED",
        reason=(
            "no statically registered v2 raw-data adapter for "
            f"{registration['plan']['candidate_id']}@{registration['plan']['candidate_version']}"
        ),
    )
    relative = runner._result_relative_path(registration, receipt)
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    script = """
import base64, os, sys
from pathlib import Path
from analysis.strategy_factory import trial_receipts as store
root = Path(sys.argv[1])
parts = tuple(sys.argv[2].split('/'))
payload = base64.b64decode(sys.argv[3])
parent = store._open_root_relative_parent(root, parts[:-1])
unlink = os.unlink
def crash_after_link(path, *args, **kwargs):
    if isinstance(path, str) and path.startswith('.artifact.') and path.endswith('.tmp'):
        os._exit(73)
    return unlink(path, *args, **kwargs)
os.unlink = crash_after_link
store._publish_at_verified_directory(parent, parts[-1], payload)
os._exit(74)
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            str(tmp_path),
            relative,
            base64.b64encode(raw).decode("ascii"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 73, completed.stderr

    result_path = tmp_path / relative
    staging_before_retry = list(result_path.parent.glob(".artifact.*.tmp"))
    assert len(staging_before_retry) == 1
    assert result_path.stat().st_nlink == 2

    result = runner.run_registered_trial(tmp_path, reference, "registered-trial")

    state = get_trial_execution_state(tmp_path, registration)
    assert result["status"] == "CAPABILITY_REQUIRED"
    assert result["recovered_publication"] is True
    assert result_path.stat().st_nlink == 1
    assert list(result_path.parent.glob(".artifact.*.tmp")) == []
    assert state["outcomes"][0]["status"] == "CAPABILITY_REQUIRED"


@pytest.mark.parametrize("corrupt_bytes", [b"{", b"[]"])
def test_pending_claim_with_malformed_or_non_object_result_is_closed_as_error(tmp_path, corrupt_bytes):
    reference, registration = _registration_reference(tmp_path)
    receipt = _claim(tmp_path, registration)
    result_path = tmp_path / runner._result_relative_path(registration, receipt)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_bytes(corrupt_bytes)

    result = runner.run_registered_trial(tmp_path, reference, "registered-trial")

    state = get_trial_execution_state(tmp_path, registration)
    artifact = gov._read_verified_json(tmp_path, result["result_artifact"])
    assert result["status"] == "ERROR"
    assert result["result_artifact"]["path"].endswith("/recovery.json")
    assert artifact["reason"] == "pending claim had an invalid result artifact; re-execution is forbidden"
    assert len(state["claims"]) == 1
    assert state["outcomes"][0]["status"] == "ERROR"


def test_recovery_artifact_is_reused_byte_for_byte_after_interrupted_outcome_write(tmp_path, monkeypatch):
    reference, registration = _registration_reference(tmp_path)
    receipt = _claim(tmp_path, registration)
    result_path = tmp_path / runner._result_relative_path(registration, receipt)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_bytes(b"not-json")
    original_record = runner.record_trial_outcome
    interrupted = False

    def fail_once_after_recovery_publish(root, registered, claimed, artifact_ref):
        nonlocal interrupted
        if artifact_ref["path"].endswith("/recovery.json") and not interrupted:
            interrupted = True
            raise RuntimeError("simulated interruption after immutable recovery publication")
        return original_record(root, registered, claimed, artifact_ref)

    monkeypatch.setattr(runner, "record_trial_outcome", fail_once_after_recovery_publish)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        runner.run_registered_trial(tmp_path, reference, "registered-trial")

    recovery_path = tmp_path / runner._result_relative_path(registration, receipt, recovery=True)
    first_bytes = recovery_path.read_bytes()
    first_hash = gov.file_hash(recovery_path)
    monkeypatch.setattr(runner, "record_trial_outcome", original_record)

    result = runner.run_registered_trial(tmp_path, reference, "registered-trial")

    state = get_trial_execution_state(tmp_path, registration)
    assert result["status"] == "ERROR"
    assert recovery_path.read_bytes() == first_bytes
    assert gov.file_hash(recovery_path) == first_hash
    assert len(state["claims"]) == 1
    assert len(state["outcomes"]) == 1


def test_result_hash_change_during_outcome_commit_is_not_downgraded_to_error(tmp_path, monkeypatch):
    reference, registration = _registration_reference(tmp_path)
    receipt = _claim(tmp_path, registration)
    payload = runner._result_payload(
        registration,
        receipt,
        status="CAPABILITY_REQUIRED",
        reason="registered adapter unavailable",
    )
    result_ref = runner._publish_result(tmp_path, registration, receipt, payload)
    real_record = runner.record_trial_outcome

    def alter_after_runner_read(root, registered, claimed, artifact_ref):
        result_path = root / artifact_ref["path"]
        result_path.write_bytes(b'{"tampered": true}\n')
        return real_record(root, registered, claimed, artifact_ref)

    monkeypatch.setattr(runner, "record_trial_outcome", alter_after_runner_read)
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        runner.run_registered_trial(tmp_path, reference, "registered-trial")

    state = get_trial_execution_state(tmp_path, registration)
    recovery_path = tmp_path / runner._result_relative_path(registration, receipt, recovery=True)
    assert state["claims"] == [receipt]
    assert state["outcomes"] == []
    assert not recovery_path.exists()
    assert result_ref["path"].endswith("/result.json")


def test_concurrent_invocations_do_not_terminalize_active_claim(tmp_path, monkeypatch):
    reference, registration = _registration_reference(tmp_path)
    real_claim = runner.claim_trial
    claimed = threading.Event()
    release_claim = threading.Event()
    second_started = threading.Event()
    second_done = threading.Event()
    results = {}
    errors = {}
    claim_calls = 0

    def pause_after_claim(*args, **kwargs):
        nonlocal claim_calls
        claim_calls += 1
        receipt = real_claim(*args, **kwargs)
        claimed.set()
        if not release_claim.wait(timeout=5):
            raise TimeoutError("test did not release the first trial invocation")
        return receipt

    def invoke(key, done=None):
        try:
            if key == "second":
                second_started.set()
            results[key] = runner.run_registered_trial(tmp_path, reference, "registered-trial")
        except BaseException as exc:  # captured for assertion in the main test thread
            errors[key] = exc
        finally:
            if done is not None:
                done.set()

    monkeypatch.setattr(runner, "claim_trial", pause_after_claim)
    first = threading.Thread(target=invoke, args=("first",), daemon=True)
    first.start()
    assert claimed.wait(timeout=5)
    second = threading.Thread(target=invoke, args=("second", second_done), daemon=True)
    second.start()

    assert second_started.wait(timeout=5)
    assert not second_done.wait(timeout=0.2), "second invocation must wait for dispatch ownership"
    release_claim.set()
    first.join(timeout=5)
    second.join(timeout=5)

    assert not first.is_alive() and not second.is_alive()
    assert errors == {}
    assert claim_calls == 1
    assert results["first"]["already_terminal"] is False
    assert results["second"]["already_terminal"] is True
    state = get_trial_execution_state(tmp_path, registration)
    assert len(state["claims"]) == 1
    assert len(state["outcomes"]) == 1
    assert state["outcomes"][0]["status"] == "CAPABILITY_REQUIRED"


def test_separate_processes_serialize_claim_and_terminal_outcome(tmp_path):
    reference, registration = _registration_reference(tmp_path)
    context = multiprocessing.get_context("spawn")
    start_event = context.Event()
    output_queue = context.Queue()
    processes = [
        context.Process(
            target=_run_trial_process,
            args=(str(tmp_path), reference, start_event, output_queue),
        )
        for _ in range(2)
    ]
    try:
        for process in processes:
            process.start()
        start_event.set()
        results = [output_queue.get(timeout=30) for _ in processes]
        for process in processes:
            process.join(timeout=10)
        assert all(not process.is_alive() for process in processes)
        assert all(process.exitcode == 0 for process in processes)
    finally:
        start_event.set()
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        output_queue.close()

    assert all("error" not in result for result in results), results
    assert [result["status"] for result in results] == ["CAPABILITY_REQUIRED"] * 2
    assert sorted(result["already_terminal"] for result in results) == [False, True]
    state = get_trial_execution_state(tmp_path, registration)
    assert len(state["claims"]) == 1
    assert len(state["outcomes"]) == 1


def test_unregistered_trial_id_does_not_spend_budget(tmp_path):
    reference, registration = _registration_reference(tmp_path)

    with pytest.raises(ValueError, match="not registered in trial_specs"):
        runner.run_registered_trial(tmp_path, reference, "renamed-trial")

    assert get_trial_execution_state(tmp_path, registration)["claims"] == []


def test_runner_requires_registered_trial_spec_roster_before_claim(tmp_path):
    reference, registration = _registration_reference(tmp_path, include_trial_specs=False)

    with pytest.raises(ValueError, match="requires a preregistered trial_specs roster"):
        runner.run_registered_trial(tmp_path, reference, "unregistered-trial")

    assert get_trial_execution_state(tmp_path, registration)["claims"] == []


def test_runner_rejects_v1_registration_before_claim(tmp_path):
    plan = _registered_plan(tmp_path, schema_version="research_plan_v1")
    path = write_v1_registration_fixture(plan, tmp_path)
    reference = {"path": path.relative_to(tmp_path).as_posix(), "sha256": gov.file_hash(path)}

    with pytest.raises(ValueError, match="requires research_registration_v2"):
        runner.run_registered_trial(tmp_path, reference, "registered-trial")


def test_runner_rejects_registration_hash_mismatch_before_claim(tmp_path):
    reference, registration = _registration_reference(tmp_path)
    reference["sha256"] = "0" * 64

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        runner.run_registered_trial(tmp_path, reference, "registered-trial")

    assert get_trial_execution_state(tmp_path, registration)["claims"] == []


def test_governance_execute_cli_uses_registered_v2_runner(tmp_path, monkeypatch, capsys):
    reference, _registration_value = _registration_reference(tmp_path)
    request_path = tmp_path / "execute_request.json"
    request_path.write_text(
        json.dumps({"registration": reference, "trial_id": "registered-trial"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(gov, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["research_governance", "execute", str(request_path)])

    gov.main()

    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "CAPABILITY_REQUIRED"
    assert result["outcome"]["status"] == "CAPABILITY_REQUIRED"


def _selected_walk_forward_report(root, candidate_id, candidate_version):
    plan = _registered_plan(root)
    plan["experiment_id"] = f"selected_walk_forward_{candidate_id.lower()}"
    plan["candidate_id"] = candidate_id
    plan["candidate_version"] = candidate_version
    plan["candidate_family"] = candidate_id
    identity = dict(plan["strategy_identity"])
    identity["candidate_id"] = candidate_id
    identity["candidate_version"] = candidate_version
    if candidate_id == IDS[0] and candidate_version == LONG_REGISTERED_EXECUTION_VERSION:
        from tests.test_research_governance_v2 import _add_supported_long_rule_inputs
        identity["definition_inputs"] = _add_supported_long_rule_inputs(plan, root)
    identity["identity_hash"] = gov.digest(
        {key: value for key, value in identity.items() if key != "identity_hash"}
    )
    plan["strategy_identity"] = identity
    plan["walk_forward_schedule"] = _walk_forward_schedule()
    registration_path = gov.register(plan, root)
    registration = gov.registration(root, registration_path)
    registration_reference = {
        "path": registration_path.relative_to(root).as_posix(),
        "sha256": gov.file_hash(registration_path),
    }
    receipt = _claim(root, registration)
    result_payload = runner._result_payload(
        registration,
        receipt,
        status="CAPABILITY_REQUIRED",
        reason="synthetic selected trial has no execution adapter fixture",
    )
    result_reference = runner._publish_result(root, registration, receipt, result_payload)
    record_trial_outcome(root, registration, receipt, result_reference)
    seal = seal_trial_receipts(root, registration)
    report = {
        "schema_version": "research_report_v2",
        "registration": registration_reference,
        "trial_execution_seal_hash": seal["seal_hash"],
        "selected_trial_id": receipt["trial_id"],
        "trials": [{
            "trial_id": receipt["trial_id"],
            "receipt": receipt,
            "status": result_payload["status"],
            "started_at": result_payload["started_at"],
            "finished_at": result_payload["finished_at"],
            "train_score": result_payload["train_score"],
            "train_observations_artifact": None,
            "reason": result_payload["reason"],
            "artifact": result_reference,
        }],
    }
    return registration_reference, registration, report


def _synthetic_walk_forward_replay(registration, trial_spec, receipt, result_reference):
    plan = registration["plan"]
    schedule = plan["walk_forward_schedule"]
    raw_input_hashes = {
        item["path"]: item["sha256"]
        for item in plan["inputs"]
        if item.get("role") != "code"
    }
    common = {
        "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "registration_hash": registration["registration_hash"],
        "selected_trial_id": receipt["trial_id"],
        "selected_receipt_hash": receipt["receipt_hash"],
        "selected_result_sha256": result_reference["sha256"],
        "fold_schedule_sha256": schedule["schedule_sha256"],
        "raw_input_hashes": raw_input_hashes,
    }
    fold = schedule["folds"][0]
    binding = {**common, **fold}

    def artifact(name):
        payload = {
            "artifact_kind": f"registered_walk_forward_{name}",
            "schema_version": "registered_walk_forward_fold_artifact_v1",
            **binding,
            "synthetic_evidence": name,
        }
        payload["artifact_sha256"] = gov.digest(payload)
        return payload

    artifact_names = (
        "raw_input_manifest", "signal_rows", "decision_trace",
        "shared_engine_execution", "trade_ledger",
    )
    folds = [{
        **binding,
        "status": "EXECUTED",
        "refit_evidence_sha256": gov.digest({"synthetic_refit": True}),
        "artifacts": {name: artifact(name) for name in artifact_names},
    }]
    replay = {
        "artifact_kind": "registered_walk_forward_replay",
        "schema_version": "registered_walk_forward_replay_v1",
        "status": "EXECUTED",
        "validation_status": "NOT_VALIDATED",
        "reason": "Synthetic SHORT fold evidence for runner persistence test.",
        **common,
        "folds": folds,
    }
    replay["replay_sha256"] = gov.digest(replay)
    return replay


def _valid_walk_forward_report(root):
    """Make a real validator-approved, scored winner for the unsupported adapter path."""
    plan = _registered_plan(root)
    plan["walk_forward_schedule"] = _walk_forward_schedule()
    registration_path = gov.register(plan, root)
    registration = gov.registration(root, registration_path)
    reference = {
        "path": registration_path.relative_to(root).as_posix(),
        "sha256": gov.file_hash(registration_path),
    }
    report = _report(root, plan, registration_path, [("registered-trial", 10.0)])
    report["registration"] = reference
    return reference, registration, report


def test_selected_trial_walk_forward_replay_persists_hash_bound_short_fold_evidence(
    tmp_path, monkeypatch
):
    from analysis.strategy_factory import registered_walk_forward_execution as walk_forward

    reference, registration, report = _selected_walk_forward_report(
        tmp_path, IDS[1], SHORT_REGISTERED_EXECUTION_VERSION
    )
    monkeypatch.setattr(
        gov,
        "_validate_report_v2",
        lambda value, root: {
            "report_hash": gov.digest(dict(value)),
            "selected_trial_id": value["selected_trial_id"],
        },
    )
    calls = []

    def synthetic_replay(registered, trial_spec, receipt, result_reference, inputs):
        calls.append((registered, trial_spec, receipt, result_reference, inputs))
        return _synthetic_walk_forward_replay(
            registered, trial_spec, receipt, result_reference
        )

    monkeypatch.setattr(walk_forward, "replay_registered_walk_forward_folds", synthetic_replay)
    monkeypatch.setattr(walk_forward, "validate_registered_walk_forward_replay", lambda *args, **kwargs: None)
    result = runner.run_selected_trial_walk_forward_replay(tmp_path, reference, report)

    assert result["status"] == "EXECUTED"
    assert result["validation_status"] == "NOT_VALIDATED"
    assert len(calls) == 1
    captured_inputs = calls[0][4]
    assert len(captured_inputs.verified_inputs) == len(registration["plan"]["inputs"])
    assert all(
        hashlib.sha256(item.verified_bytes).hexdigest() == item.sha256
        for item in captured_inputs.verified_inputs
    )

    manifest = gov._read_verified_json(tmp_path, result["artifact"])
    source_replay = gov._read_verified_json(tmp_path, manifest["source_replay_artifact"])
    assert manifest["source_replay_sha256"] == gov.digest(source_replay)
    assert source_replay["status"] == "EXECUTED"
    assert manifest["folds"][0]["fold_id"] == source_replay["folds"][0]["fold_id"]
    for name, reference in manifest["folds"][0]["artifacts"].items():
        payload = gov._read_verified_json(tmp_path, reference)
        assert payload == source_replay["folds"][0]["artifacts"][name]
        assert gov.file_hash(tmp_path / reference["path"]) == reference["sha256"]
        assert payload["artifact_sha256"] == manifest["folds"][0]["artifact_payload_sha256"][name]
        assert payload["artifact_sha256"] == gov.digest(
            {key: value for key, value in payload.items() if key != "artifact_sha256"}
        )


def test_selected_walk_forward_real_validated_winner_is_idempotent_and_report_hash_scoped(
    tmp_path,
):
    reference, _registration, report = _valid_walk_forward_report(tmp_path)
    validation = gov.validate_report(report, tmp_path)
    assert validation["status"] == "REPORT_CONTRACT_PASS"
    assert validation["selected_trial_id"] == "registered-trial"

    first = runner.run_selected_trial_walk_forward_replay(tmp_path, reference, report)
    same_report = runner.run_selected_trial_walk_forward_replay(tmp_path, reference, report)

    assert first == same_report
    first_manifest = gov._read_verified_json(tmp_path, first["artifact"])
    assert first_manifest["report_sha256"] == gov.digest(report)
    assert first_manifest["status"] == "CAPABILITY_REQUIRED"
    assert first_manifest["folds"] == []

    changed_report = copy.deepcopy(report)
    changed_report["conclusion"] += " (independent immutable version)"
    changed_validation = gov.validate_report(changed_report, tmp_path)
    assert changed_validation["status"] == "REPORT_CONTRACT_PASS"
    second = runner.run_selected_trial_walk_forward_replay(
        tmp_path, reference, changed_report
    )
    second_manifest = gov._read_verified_json(tmp_path, second["artifact"])
    assert second["artifact"]["path"] != first["artifact"]["path"]
    assert second_manifest["report_sha256"] == gov.digest(changed_report)
    assert second_manifest["selected_trial_id"] == first_manifest["selected_trial_id"]


@pytest.mark.parametrize("drift", ["winner", "receipt", "seal", "result"])
def test_selected_walk_forward_rejects_report_binding_drift_before_input_capture(
    tmp_path, monkeypatch, drift
):
    reference, _registration, report = _valid_walk_forward_report(tmp_path)
    altered = copy.deepcopy(report)
    if drift == "winner":
        altered["selected_trial_id"] = "invented-winner"
    elif drift == "receipt":
        altered["trials"][0]["receipt"]["receipt_hash"] = "0" * 64
    elif drift == "seal":
        altered["trial_execution_seal_hash"] = "0" * 64
    else:
        altered["trials"][0]["artifact"]["sha256"] = "0" * 64

    def forbidden_input_capture(*_args, **_kwargs):
        pytest.fail("invalid selected report reached registered input capture")

    monkeypatch.setattr(runner, "verify_registered_inputs", forbidden_input_capture)
    with pytest.raises((ValueError, ArtifactIntegrityError)):
        runner.run_selected_trial_walk_forward_replay(tmp_path, reference, altered)

    assert not (tmp_path / "analysis/research_protocol/walk_forward_replays_v2").exists()


def test_selected_trial_walk_forward_replay_keeps_long_explicitly_unsupported(
    tmp_path, monkeypatch
):
    reference, _registration, report = _selected_walk_forward_report(
        tmp_path, IDS[0], LONG_REGISTERED_EXECUTION_VERSION
    )
    monkeypatch.setattr(
        gov,
        "_validate_report_v2",
        lambda value, root: {
            "report_hash": gov.digest(dict(value)),
            "selected_trial_id": value["selected_trial_id"],
        },
    )

    result = runner.run_selected_trial_walk_forward_replay(tmp_path, reference, report)

    assert result["status"] == "CAPABILITY_REQUIRED"
    assert result["validation_status"] == "NOT_VALIDATED"
    manifest = gov._read_verified_json(tmp_path, result["artifact"])
    source_replay = gov._read_verified_json(tmp_path, manifest["source_replay_artifact"])
    assert source_replay["status"] == "CAPABILITY_REQUIRED"
    assert source_replay["validation_status"] == "NOT_VALIDATED"
    assert "LONG is a fixed-rule registered adapter" in source_replay["reason"]
    assert manifest["folds"] == []
