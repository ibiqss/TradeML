import hashlib
import json
import multiprocessing
import os
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import pytest

from analysis.pipeline_contracts import TRIAL_RECEIPT_SCHEMA_VERSION, TrialReceipt
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.trial_receipts import (
    MANIFEST_NAME,
    SEAL_NAME,
    STORE_PARTS,
    claim_trial,
    get_sealed_trial_receipt_artifacts,
    get_sealed_trial_receipts,
    get_trial_execution_state,
    list_trial_receipts,
    record_trial_outcome,
    seal_trial_receipts,
    verify_trial_receipt,
)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _write_registration(root, registration):
    directory = root / "analysis" / "research_protocol" / "registrations" / registration["plan"]["experiment_id"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "registration.json").write_text(
        json.dumps(registration, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def _registration(experiment_id="receipt_test", max_trials=3, *, root=None):
    plan = {
        "schema_version": "research_plan_v2",
        "experiment_id": experiment_id,
        "selection": {"max_trials": max_trials, "parameter_hash": "b" * 64},
        "strategy_identity": {"identity_hash": "a" * 64},
        "candidate_family": "test_family",
        "evaluated_periods": [
            {
                "period_id": "evaluation",
                "start": "2025-01-01",
                "end": "2025-06-30",
                "previously_seen": False,
            }
        ],
    }
    registration = {
        "schema_version": "research_registration_v2",
        "registered_at": "2026-09-23T00:00:00Z",
        "plan_hash": _digest(plan),
        "plan": plan,
    }
    registration["registration_hash"] = _digest(registration)
    if root is not None:
        _write_registration(root, registration)
    return registration


def _refresh_registration_hashes(registration):
    registration["plan_hash"] = _digest(registration["plan"])
    registration["registration_hash"] = _digest(
        {key: value for key, value in registration.items() if key != "registration_hash"}
    )
    return registration


def _trial_spec(trial_id, parameters, seed):
    return {
        "trial_id": trial_id,
        "parameters": parameters,
        "seed": seed,
        "trial_config_hash": _digest({"parameters": parameters, "seed": seed}),
    }


def _registration_with_trial_specs(root):
    registration = _registration(root=None)
    registration["plan"]["scope"] = {"start": "2025-01-01T00:00:00Z"}
    registration["plan"]["split"] = {"train_end": "2025-06-30T23:59:59Z"}
    specs = [
        _trial_spec("configured-trial", {"lookback": 5}, 17),
        _trial_spec("other-configured-trial", {"lookback": 8}, 23),
        _trial_spec("third-configured-trial", {"lookback": 13}, 29),
    ]
    registration["plan"]["trial_specs"] = specs
    registration["plan_hash"] = _digest(registration["plan"])
    registration["registration_hash"] = _digest(
        {key: value for key, value in registration.items() if key != "registration_hash"}
    )
    _write_registration(root, registration)
    return registration, specs


def _fixed_registration(
    root,
    *,
    experiment_id="prospective_receipt_test",
    observation_start="2030-01-02T00:00:00Z",
    observation_end_exclusive="2030-01-03T00:00:00Z",
):
    registration = _registration(experiment_id=experiment_id)
    plan = registration["plan"]
    plan["experiment_mode"] = "fixed_candidate_prospective_observation"
    plan["forward_observation_contract"] = {
        "observation_start": observation_start,
        "observation_end_exclusive": observation_end_exclusive,
    }
    registration["plan_hash"] = _digest(plan)
    registration["registration_hash"] = _digest(
        {key: value for key, value in registration.items() if key != "registration_hash"}
    )
    _write_registration(root, registration)
    return registration


def _set_receipt_clock(monkeypatch, instant):
    from analysis.strategy_factory import trial_receipts as store

    class ControlledDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            value = instant
            return value.astimezone(tz) if tz is not None else value.replace(tzinfo=None)

    monkeypatch.setattr(store, "datetime", ControlledDateTime)


def _write_observation_result_artifact(root, receipt, *, started_at, finished_at):
    return _write_result_artifact(
        root,
        receipt,
        status="OBSERVATION_COMPLETE",
        result_updates={"started_at": started_at, "finished_at": finished_at},
    )


def _claim_args(trial_id):
    return {
        "trial_id": trial_id,
        "strategy_identity_hash": "a" * 64,
        "parameter_hash": "b" * 64,
        "candidate_family": "test_family",
        "evaluated_periods": [
            {
                "period_id": "evaluation",
                "start": "2025-01-01",
                "end": "2025-06-30",
                "previously_seen": False,
            }
        ],
    }


def _concurrent_claim(payload):
    root, registration, trial_id = payload
    try:
        receipt = claim_trial(root, registration, **_claim_args(trial_id))
        return {"ok": True, "receipt": receipt}
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}


def _claim_then_exit(root, registration):
    claim_trial(root, registration, **_claim_args("interrupted-trial"))
    os._exit(23)


def _interrupt_before_atomic_publish(root, registration, trial_args, receipt, artifact, target_name, reached, release):
    from analysis.strategy_factory import trial_receipts as store

    durable_move = store._durable_move

    def pause_before_rename(source, target, *, replace_existing):
        if target.name == target_name:
            reached.set()
            release.wait(timeout=120)
        return durable_move(source, target, replace_existing=replace_existing)

    store._durable_move = pause_before_rename
    if target_name == "receipts.json":
        claim_trial(root, registration, **trial_args)
    elif target_name == "outcomes.json":
        record_trial_outcome(root, registration, receipt, artifact)
    else:
        seal_trial_receipts(root, registration)


def _complete_or_seal_at_barrier(root, registration, receipt, artifact, operation, barrier, result_queue):
    barrier.wait(timeout=30)
    try:
        if operation == "complete":
            result = record_trial_outcome(root, registration, receipt, artifact)
            result_queue.put({"operation": operation, "ok": True, "result": result})
        else:
            result = seal_trial_receipts(root, registration)
            result_queue.put({"operation": operation, "ok": True, "result": result})
    except ValueError as exc:
        result_queue.put({"operation": operation, "ok": False, "error": str(exc)})


def _store_path(root, registration):
    return root.joinpath(*STORE_PARTS, registration["plan"]["experiment_id"])


def _registration_path(root, registration):
    return (
        root
        / "analysis"
        / "research_protocol"
        / "registrations"
        / registration["plan"]["experiment_id"]
        / "registration.json"
    )


def _write_result_artifact(root, receipt, *, status="PASS", result_updates=None, artifact_label="result"):
    started_at = receipt["claimed_at"]
    finished_at = started_at if status in {"PASS", "FAIL"} else None
    document = {
        "artifact_kind": "trial_result",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "status": status,
        "started_at": started_at,
        "finished_at": finished_at,
        "train_score": 1.0 if status in {"PASS", "FAIL"} else None,
        "reason": None if status in {"PASS", "FAIL"} else "synthetic terminal diagnostic",
        "score_window": "train_only",
    }
    document.update(result_updates or {})
    result_dir = root / "test_trial_results"
    result_dir.mkdir(exist_ok=True)
    path = result_dir / f"{receipt['trial_id']}-{artifact_label}.json"
    payload = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(payload)
    return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}


def _write_train_observations(root, receipt, registration, *, net_bps=1.0, row_updates=None):
    plan = registration["plan"]
    row = {
        "event_id": f"{receipt['trial_id']}-event",
        "signal_available_at": "2025-02-01T00:00:00Z",
        "outcome_available_at": "2025-02-01T01:00:00Z",
        "gross_return_bps": net_bps,
        "fee_bps": 0.0,
        "slippage_bps": 0.0,
        "funding_pnl_bps": 0.0,
        "net_bps": net_bps,
    }
    row.update(row_updates or {})
    document = {
        "artifact_kind": "train_observations",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "score_formula": "sum_net_bps",
        "window_start": plan["scope"]["start"],
        "window_end": plan["split"]["train_end"],
        "rows": [row],
    }
    path = root / "test_trial_results" / f"{receipt['trial_id']}-train.json"
    path.parent.mkdir(exist_ok=True)
    payload = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(payload)
    return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}


def _claim_registered_trial(root):
    registration, specs = _registration_with_trial_specs(root)
    spec = specs[0]
    args = _claim_args(spec["trial_id"])
    args["parameter_hash"] = spec["trial_config_hash"]
    return registration, spec, claim_trial(root, registration, **args)


def _record_pass(root, registration, receipt):
    return record_trial_outcome(root, registration, receipt, _write_result_artifact(root, receipt))


@pytest.mark.parametrize(
    ("field", "different"),
    [
        ("strategy_identity_hash", "c" * 64),
        ("parameter_hash", "d" * 64),
        ("candidate_family", "renamed_family"),
    ],
)
def test_claim_rejects_identity_drift_before_budget_spend(tmp_path, field, different):
    registration = _registration(max_trials=1, root=tmp_path)
    altered = _claim_args("bad-claim")
    altered[field] = different

    with pytest.raises(ValueError, match="does not match the registered plan"):
        claim_trial(tmp_path, registration, **altered)

    assert list_trial_receipts(tmp_path, registration) == []


def test_claims_are_persisted_ordered_and_verifiable(tmp_path):
    registration = _registration(max_trials=2, root=tmp_path)
    first = claim_trial(tmp_path, registration, **_claim_args("trial-one"))
    second = claim_trial(tmp_path, registration, **_claim_args("trial-two"))

    assert first["ordinal"] == 1
    assert second["ordinal"] == 2
    assert first["schema_version"] == TRIAL_RECEIPT_SCHEMA_VERSION
    assert first["evaluated_periods"] == ["evaluation"]
    assert TrialReceipt.from_dict(first).to_dict() == first
    assert [item["trial_id"] for item in list_trial_receipts(tmp_path, registration)] == [
        "trial-one",
        "trial-two",
    ]
    verification = verify_trial_receipt(tmp_path, registration, first)
    assert verification == {"status": "TRIAL_RECEIPT_VALID", "receipt": first}


def test_missing_canonical_registration_blocks_claim_list_and_verify(tmp_path):
    registration = _registration()

    with pytest.raises(ValueError, match="canonical registration is missing"):
        claim_trial(tmp_path, registration, **_claim_args("before-registration"))
    with pytest.raises(ValueError, match="canonical registration is missing"):
        list_trial_receipts(tmp_path, registration)
    with pytest.raises(ValueError, match="canonical registration is missing"):
        verify_trial_receipt(tmp_path, registration, {})

    assert not _store_path(tmp_path, registration).exists()


def test_rehashed_forged_registration_cannot_poison_budget_or_verify_claim(tmp_path):
    registration = _registration(max_trials=1, root=tmp_path)
    claimed = claim_trial(tmp_path, registration, **_claim_args("canonical-claim"))
    forged = json.loads(json.dumps(registration))
    forged["plan"]["selection"]["max_trials"] = 99
    forged["plan_hash"] = _digest(forged["plan"])
    forged["registration_hash"] = _digest(
        {key: value for key, value in forged.items() if key != "registration_hash"}
    )

    with pytest.raises(ValueError, match="does not match canonical registration"):
        claim_trial(tmp_path, forged, **_claim_args("forged-budget-claim"))
    with pytest.raises(ValueError, match="does not match canonical registration"):
        list_trial_receipts(tmp_path, forged)
    with pytest.raises(ValueError, match="does not match canonical registration"):
        verify_trial_receipt(tmp_path, forged, claimed)

    assert [item["trial_id"] for item in list_trial_receipts(tmp_path, registration)] == [
        "canonical-claim"
    ]


def test_future_registration_and_pre_registration_receipt_are_rejected(tmp_path):
    future_registration = _registration(root=tmp_path)
    future_registration["registered_at"] = "2999-01-01T00:00:00Z"
    future_registration["registration_hash"] = _digest(
        {key: value for key, value in future_registration.items() if key != "registration_hash"}
    )
    _write_registration(tmp_path, future_registration)
    with pytest.raises(ValueError, match="registered_at is in the future"):
        claim_trial(tmp_path, future_registration, **_claim_args("future-registration"))
    assert not _store_path(tmp_path, future_registration).exists()

    registration = _registration(experiment_id="chronology_test", root=tmp_path)
    claim_trial(tmp_path, registration, **_claim_args("receipt-chronology"))
    manifest_path = _store_path(tmp_path, registration) / "receipts.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    receipt = manifest["receipts"][0]
    receipt["claimed_at"] = "2026-09-22T23:59:59Z"
    receipt["receipt_hash"] = _digest(
        {key: value for key, value in receipt.items() if key != "receipt_hash"}
    )
    manifest["manifest_hash"] = _digest(
        {key: value for key, value in manifest.items() if key != "manifest_hash"}
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="precedes registration registered_at"):
        list_trial_receipts(tmp_path, registration)


def test_symlinked_canonical_registration_is_rejected(tmp_path):
    registration = _registration(root=tmp_path)
    path = _registration_path(tmp_path, registration)
    outside = tmp_path / "outside-registration.json"
    outside.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.unlink()
    try:
        path.symlink_to(outside)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"file symlinks unavailable: {exc}")

    with pytest.raises(ValueError, match="symlink or reparse point"):
        claim_trial(tmp_path, registration, **_claim_args("through-registration-link"))


def test_sealed_receipts_are_stable_and_close_claims(tmp_path):
    registration = _registration(max_trials=3, root=tmp_path)
    first = claim_trial(tmp_path, registration, **_claim_args("sealed-one"))
    second = claim_trial(tmp_path, registration, **_claim_args("sealed-two"))
    _record_pass(tmp_path, registration, first)
    _record_pass(tmp_path, registration, second)

    sealed = seal_trial_receipts(tmp_path, registration)
    assert [receipt["trial_id"] for receipt in sealed["receipts"]] == ["sealed-one", "sealed-two"]
    assert len(sealed["seal_hash"]) == 64
    assert sealed["terminal"] is True
    assert [item["trial_id"] for item in sealed["outcomes"]] == ["sealed-one", "sealed-two"]
    assert get_sealed_trial_receipts(tmp_path, registration) == sealed
    assert seal_trial_receipts(tmp_path, registration) == sealed
    assert verify_trial_receipt(tmp_path, registration, first)["receipt"] == first
    with pytest.raises(ValueError, match="claims are closed"):
        claim_trial(tmp_path, registration, **_claim_args("after-seal"))


def test_seal_requires_claims_and_a_terminal_result_for_each(tmp_path):
    registration = _registration(root=tmp_path)
    with pytest.raises(ValueError, match="empty trial receipt set"):
        seal_trial_receipts(tmp_path, registration)

    receipt = claim_trial(tmp_path, registration, **_claim_args("not-finished"))
    with pytest.raises(ValueError, match="without terminal outcomes"):
        seal_trial_receipts(tmp_path, registration)

    result_ref = _write_result_artifact(tmp_path, receipt, status="FAIL")
    record_trial_outcome(tmp_path, registration, receipt, result_ref)
    sealed = seal_trial_receipts(tmp_path, registration)
    assert sealed["terminal"] is True
    assert [item["trial_id"] for item in sealed["outcomes"]] == ["not-finished"]


def test_terminal_outcome_retry_is_idempotent_but_conflict_is_rejected(tmp_path):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("one-terminal"))
    first_ref = _write_result_artifact(tmp_path, receipt)
    first = record_trial_outcome(tmp_path, registration, receipt, first_ref)
    assert record_trial_outcome(tmp_path, registration, receipt, first_ref) == first

    changed_ref = _write_result_artifact(
        tmp_path,
        receipt,
        result_updates={"reason": "different outcome bytes"},
        artifact_label="changed",
    )
    with pytest.raises(ValueError, match="conflicting terminal outcome"):
        record_trial_outcome(tmp_path, registration, receipt, changed_ref)


def test_capability_required_is_a_terminal_non_fitting_outcome(tmp_path):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("unsupported-capability"))
    result_ref = _write_result_artifact(
        tmp_path,
        receipt,
        status="CAPABILITY_REQUIRED",
        result_updates={"train_score": None, "reason": "registered rule language cannot express this mechanism"},
    )

    recorded = record_trial_outcome(tmp_path, registration, receipt, result_ref)
    sealed = seal_trial_receipts(tmp_path, registration)

    assert recorded["status"] == "CAPABILITY_REQUIRED"
    assert sealed["terminal"] is True
    assert sealed["outcomes"][0]["status"] == "CAPABILITY_REQUIRED"


def test_fixed_candidate_claim_at_observation_start_is_rejected(tmp_path, monkeypatch):
    registration = _fixed_registration(
        tmp_path,
        observation_start="2026-09-24T00:00:00Z",
        observation_end_exclusive="2026-09-25T00:00:00Z",
    )
    _set_receipt_clock(monkeypatch, datetime(2026, 9, 24, tzinfo=timezone.utc))

    with pytest.raises(ValueError, match="claimed before observation_start"):
        claim_trial(tmp_path, registration, **_claim_args("late-claim"))

    assert list_trial_receipts(tmp_path, registration) == []


@pytest.mark.parametrize(
    ("started_at", "finished_at", "expected_error"),
    [
        (
            "2030-01-02T00:00:00Z",
            "2030-01-03T00:00:00Z",
            "must start before observation_start",
        ),
        (
            "2030-01-01T23:59:59Z",
            "2030-01-02T23:59:59Z",
            "must finish at or after observation_end_exclusive",
        ),
    ],
)
def test_fixed_candidate_observation_completion_enforces_window_boundaries(
    tmp_path, monkeypatch, started_at, finished_at, expected_error
):
    registration = _fixed_registration(tmp_path)
    _set_receipt_clock(monkeypatch, datetime(2030, 1, 1, tzinfo=timezone.utc))
    receipt = claim_trial(tmp_path, registration, **_claim_args("boundary-case"))
    result_ref = _write_observation_result_artifact(
        tmp_path,
        receipt,
        started_at=started_at,
        finished_at=finished_at,
    )
    _set_receipt_clock(monkeypatch, datetime(2030, 1, 3, tzinfo=timezone.utc))

    with pytest.raises(ValueError, match=expected_error):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)


def test_generic_plan_rejects_observation_complete_status(tmp_path):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("generic-observation"))
    result_ref = _write_observation_result_artifact(
        tmp_path,
        receipt,
        started_at=receipt["claimed_at"],
        finished_at=receipt["claimed_at"],
    )

    with pytest.raises(ValueError, match="status is unsupported"):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)


def _registered_completed_research_more_trial(root, *, candidate_id="LONG_FROZEN_CORE_69K"):
    registration, specs = _registration_with_trial_specs(root)
    plan = registration["plan"]
    plan["candidate_id"] = candidate_id
    plan["candidate_version"] = (
        "long_69k_registered_raw_v1" if candidate_id == "LONG_FROZEN_CORE_69K" else "v2"
    )
    registration = _refresh_registration_hashes(registration)
    _write_registration(root, registration)
    spec = specs[0]
    claim = _claim_args(spec["trial_id"])
    claim.update(
        parameter_hash=spec["trial_config_hash"],
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        candidate_family=plan["candidate_family"],
        evaluated_periods=plan["evaluated_periods"],
    )
    receipt = claim_trial(root, registration, **claim)
    return registration, spec, receipt


def _completed_research_more_result(root, registration, spec, receipt, *, updates=None):
    observation_ref = {"path": "test_trial_results/train.json", "sha256": "a" * 64}
    document = {
        "artifact_kind": "trial_result",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "parameter_hash": receipt["parameter_hash"],
        "status": "RESEARCH_MORE",
        "started_at": receipt["claimed_at"],
        "finished_at": receipt["claimed_at"],
        "train_score": 0.0,
        "reason": "scientific checks remain unresolved",
        "score_window": "train_only",
        "train_observations_artifact": observation_ref,
        "execution_artifacts": {"execution": {"path": "test_trial_results/execution.json", "sha256": "b" * 64}},
    }
    document.update(updates or {})
    path = root / "test_trial_results" / f"{spec['trial_id']}-completed-research-more.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    return {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}


def test_registered_long_research_more_may_have_finished_train_score_and_adapter_evidence(
    tmp_path, monkeypatch
):
    registration, spec, receipt = _registered_completed_research_more_trial(tmp_path)
    adapter_calls = []

    def validate_adapter(root, result, claimed, plan):
        adapter_calls.append((root, result, claimed, plan))

    monkeypatch.setattr(gov, "validate_registered_trial_result", validate_adapter)
    result_ref = _completed_research_more_result(tmp_path, registration, spec, receipt)

    outcome = record_trial_outcome(tmp_path, registration, receipt, result_ref)

    assert outcome["status"] == "RESEARCH_MORE"
    assert outcome["finished_at"] == receipt["claimed_at"]
    assert adapter_calls
    assert all(call[2] == receipt for call in adapter_calls)
    assert all(call[3] == registration["plan"] for call in adapter_calls)


@pytest.mark.parametrize(
    "updates",
    [
        {"train_score": None},
        {"train_observations_artifact": None},
        {"execution_artifacts": None},
        {"score_window": "evaluation"},
    ],
)
def test_completed_research_more_requires_every_registered_completion_field(
    tmp_path, monkeypatch, updates
):
    registration, spec, receipt = _registered_completed_research_more_trial(tmp_path)
    monkeypatch.setattr(gov, "validate_registered_trial_result", lambda *args: None)
    result_ref = _completed_research_more_result(
        tmp_path, registration, spec, receipt, updates=updates
    )

    with pytest.raises(ValueError, match="completed RESEARCH_MORE requires a registered v2 LONG/SHORT result"):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)


@pytest.mark.parametrize("status", ["ERROR", "CAPABILITY_REQUIRED"])
def test_incomplete_registered_status_cannot_claim_finished_at_even_with_train_fields(
    tmp_path, monkeypatch, status
):
    registration, spec, receipt = _registered_completed_research_more_trial(tmp_path)
    monkeypatch.setattr(gov, "validate_registered_trial_result", lambda *args: None)
    result_ref = _completed_research_more_result(
        tmp_path,
        registration,
        spec,
        receipt,
        updates={"status": status},
    )

    with pytest.raises(ValueError, match="incomplete trial outcome must not claim a completed fit"):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)


def test_arbitrary_candidate_cannot_publish_completed_research_more(tmp_path, monkeypatch):
    registration, spec, receipt = _registered_completed_research_more_trial(
        tmp_path, candidate_id="TEST_CANDIDATE"
    )
    monkeypatch.setattr(gov, "validate_registered_trial_result", lambda *args: None)
    result_ref = _completed_research_more_result(tmp_path, registration, spec, receipt)

    with pytest.raises(ValueError, match="completed RESEARCH_MORE requires a registered v2 LONG/SHORT result"):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)


def test_rehashed_malformed_fixed_outcome_is_rejected_by_state_and_seal_reads(
    tmp_path, monkeypatch
):
    registration = _fixed_registration(tmp_path)
    _set_receipt_clock(monkeypatch, datetime(2030, 1, 1, tzinfo=timezone.utc))
    receipt = claim_trial(tmp_path, registration, **_claim_args("tampered-observation"))
    observation_start = registration["plan"]["forward_observation_contract"]["observation_start"]
    observation_end = registration["plan"]["forward_observation_contract"]["observation_end_exclusive"]
    result_ref = _write_observation_result_artifact(
        tmp_path,
        receipt,
        started_at="2030-01-01T23:59:59Z",
        finished_at=observation_end,
    )
    _set_receipt_clock(monkeypatch, datetime(2030, 1, 3, tzinfo=timezone.utc))
    record_trial_outcome(tmp_path, registration, receipt, result_ref)
    seal_trial_receipts(tmp_path, registration)

    store = _store_path(tmp_path, registration)
    result_path = tmp_path / result_ref["path"]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["started_at"] = observation_start
    result_payload = json.dumps(
        result, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    result_path.write_bytes(result_payload)
    malformed_ref = {
        "path": result_ref["path"],
        "sha256": hashlib.sha256(result_payload).hexdigest(),
    }

    outcomes_path = store / "outcomes.json"
    outcomes_document = json.loads(outcomes_path.read_text(encoding="utf-8"))
    malformed_outcome = outcomes_document["outcomes"][0]
    malformed_outcome["started_at"] = observation_start
    malformed_outcome["result_artifact"] = malformed_ref
    malformed_outcome["outcome_hash"] = _digest(
        {key: value for key, value in malformed_outcome.items() if key != "outcome_hash"}
    )
    outcomes_document["outcomes_hash"] = _digest(
        {key: value for key, value in outcomes_document.items() if key != "outcomes_hash"}
    )
    outcomes_path.write_text(
        json.dumps(outcomes_document, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )

    seal_path = store / SEAL_NAME
    seal_document = json.loads(seal_path.read_text(encoding="utf-8"))
    seal_document["outcomes"] = outcomes_document["outcomes"]
    seal_document["seal_hash"] = _digest(
        {key: value for key, value in seal_document.items() if key != "seal_hash"}
    )
    seal_path.write_text(
        json.dumps(seal_document, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must start before observation_start"):
        get_trial_execution_state(tmp_path, registration)
    with pytest.raises(ValueError, match="must start before observation_start"):
        get_sealed_trial_receipts(tmp_path, registration)
    with pytest.raises(ValueError, match="must start before observation_start"):
        get_sealed_trial_receipt_artifacts(tmp_path, registration)


def test_fixed_candidate_observation_can_be_sealed_at_exact_window_boundaries(
    tmp_path, monkeypatch
):
    registration = _fixed_registration(tmp_path)
    _set_receipt_clock(monkeypatch, datetime(2030, 1, 1, tzinfo=timezone.utc))
    receipt = claim_trial(tmp_path, registration, **_claim_args("completed-observation"))
    started_at = "2030-01-01T23:59:59Z"
    finished_at = registration["plan"]["forward_observation_contract"]["observation_end_exclusive"]
    result_ref = _write_observation_result_artifact(
        tmp_path,
        receipt,
        started_at=started_at,
        finished_at=finished_at,
    )
    _set_receipt_clock(monkeypatch, datetime(2030, 1, 3, tzinfo=timezone.utc))

    outcome = record_trial_outcome(tmp_path, registration, receipt, result_ref)
    sealed = seal_trial_receipts(tmp_path, registration)

    assert outcome["status"] == "OBSERVATION_COMPLETE"
    assert outcome["started_at"] == started_at
    assert outcome["finished_at"] == finished_at
    assert sealed["terminal"] is True
    assert sealed["outcomes"] == [outcome]
    assert get_sealed_trial_receipts(tmp_path, registration) == sealed


@pytest.mark.parametrize(
    ("ref_kind", "message"),
    [
        ("escape", "not root-relative"),
        ("bad_hash", "SHA-256 mismatch"),
        ("receipt_mismatch", "disagrees in receipt_hash"),
    ],
)
def test_terminal_outcome_rejects_unbound_or_unsafe_result(tmp_path, ref_kind, message):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args(f"unsafe-{ref_kind}"))
    reference = _write_result_artifact(
        tmp_path,
        receipt,
        result_updates={"receipt_hash": "0" * 64} if ref_kind == "receipt_mismatch" else None,
    )
    if ref_kind == "escape":
        reference = {"path": "../outside.json", "sha256": reference["sha256"]}
    elif ref_kind == "bad_hash":
        reference = {**reference, "sha256": "0" * 64}

    with pytest.raises(ValueError, match=message):
        record_trial_outcome(tmp_path, registration, receipt, reference)


def test_terminal_outcome_artifact_must_not_be_a_symlink(tmp_path):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("symlink-result"))
    target_ref = _write_result_artifact(tmp_path, receipt)
    target = tmp_path / target_ref["path"]
    link = tmp_path / "linked_result.json"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"file symlinks unavailable: {exc}")
    linked_ref = {
        "path": link.relative_to(tmp_path).as_posix(),
        "sha256": target_ref["sha256"],
    }
    with pytest.raises(ValueError, match="symlink or reparse point"):
        record_trial_outcome(tmp_path, registration, receipt, linked_ref)


def test_root_artifact_open_rejects_parent_directory_swap(tmp_path, monkeypatch):
    from analysis.strategy_factory import trial_receipts as store

    payload = b'{"artifact_kind":"trial_result"}'
    evidence = tmp_path / "evidence"
    outside = tmp_path / "outside"
    evidence.mkdir()
    outside.mkdir()
    (evidence / "result.json").write_bytes(payload)
    (outside / "result.json").write_bytes(payload)
    reference = {
        "path": "evidence/result.json",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    safe_open = store._read_root_relative_bytes

    def swap_parent_then_open(root_path, parts, label):
        (root_path / "evidence").rename(root_path / "evidence-original")
        try:
            (root_path / "evidence").symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"directory symlinks unavailable for race test: {exc}")
        return safe_open(root_path, parts, label)

    monkeypatch.setattr(store, "_read_root_relative_bytes", swap_parent_then_open)
    with pytest.raises(ValueError, match="safely|unsafe|changed|escapes"):
        store._root_json_artifact(tmp_path, reference, label="race-test artifact")


@pytest.mark.parametrize("secret_directory", [".env.private", ".ssh"])
def test_terminal_result_reference_rejects_secret_path_components(tmp_path, secret_directory):
    from analysis.strategy_factory import trial_receipts as store

    payload = b'{"artifact_kind":"trial_result"}'
    secret_path = tmp_path / secret_directory
    secret_path.mkdir()
    (secret_path / "evidence.json").write_bytes(payload)
    reference = {
        "path": f"{secret_directory}/evidence.json",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }

    with pytest.raises(ValueError, match="secret path"):
        store._root_json_artifact(tmp_path, reference, label="terminal trial result artifact")


def test_verified_artifact_reader_normalizes_relative_and_short_form_roots(tmp_path):
    from analysis.strategy_factory import trial_receipts as store

    payload = b'{"artifact_kind":"root-normalization"}'
    (tmp_path / "evidence.json").write_bytes(payload)
    reference = {
        "path": "evidence.json",
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    roots = [tmp_path, Path(os.path.relpath(tmp_path, Path.cwd()))]
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        get_short_path = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
        get_short_path.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        get_short_path.restype = wintypes.DWORD
        short_buffer = ctypes.create_unicode_buffer(32768)
        short_length = get_short_path(str(tmp_path), short_buffer, len(short_buffer))
        if short_length and short_length < len(short_buffer):
            roots.append(Path(short_buffer.value))

    for root in roots:
        path, actual = store._root_verified_bytes(root, reference, label="root normalization test")
        assert path.resolve() == (tmp_path / "evidence.json").resolve()
        assert actual == payload


def test_sealed_store_fails_if_bound_result_artifact_changes(tmp_path):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("mutated-result"))
    result_ref = _write_result_artifact(tmp_path, receipt)
    record_trial_outcome(tmp_path, registration, receipt, result_ref)
    seal_trial_receipts(tmp_path, registration)
    (tmp_path / result_ref["path"]).write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        get_sealed_trial_receipts(tmp_path, registration)


def test_historical_claim_only_seal_remains_readable_but_nonterminal(tmp_path):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("legacy-seal"))
    store = _store_path(tmp_path, registration)
    legacy_seal = {
        "schema_version": "trial_receipt_seal_v1",
        "experiment_id": registration["plan"]["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "receipts": [receipt],
    }
    legacy_seal["seal_hash"] = _digest(legacy_seal)
    (store / SEAL_NAME).write_text(json.dumps(legacy_seal), encoding="utf-8")

    result = get_sealed_trial_receipts(tmp_path, registration)
    assert result["terminal"] is False
    assert result["outcomes"] == []
    assert seal_trial_receipts(tmp_path, registration) == result


def test_get_sealed_receipts_fails_without_mutating_an_unsealed_store(tmp_path):
    registration = _registration(root=tmp_path)
    store = _store_path(tmp_path, registration)
    store.mkdir(parents=True)
    before = sorted(entry.name for entry in store.iterdir())

    with pytest.raises(ValueError, match="not been sealed"):
        get_sealed_trial_receipts(tmp_path, registration)

    assert sorted(entry.name for entry in store.iterdir()) == before


def test_get_sealed_receipt_artifacts_returns_file_hashes_without_mutation(tmp_path):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("artifact-claim"))
    _record_pass(tmp_path, registration, receipt)
    seal_trial_receipts(tmp_path, registration)
    store = _store_path(tmp_path, registration)
    manifest_path = store / MANIFEST_NAME
    seal_path = store / SEAL_NAME
    before = {
        entry.name: (entry.read_bytes(), entry.stat().st_mtime_ns)
        for entry in store.iterdir()
        if entry.is_file()
    }

    artifacts = get_sealed_trial_receipt_artifacts(tmp_path, registration)

    assert {key: value for key, value in artifacts.items() if key != "terminal"} == {
        "manifest": {
            "path": manifest_path.relative_to(tmp_path).as_posix(),
            "sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        },
        "outcomes": {
            "path": (store / "outcomes.json").relative_to(tmp_path).as_posix(),
            "sha256": hashlib.sha256((store / "outcomes.json").read_bytes()).hexdigest(),
        },
        "seal": {
            "path": seal_path.relative_to(tmp_path).as_posix(),
            "sha256": hashlib.sha256(seal_path.read_bytes()).hexdigest(),
        },
    }
    after = {
        entry.name: (entry.read_bytes(), entry.stat().st_mtime_ns)
        for entry in store.iterdir()
        if entry.is_file()
    }
    assert after == before


def test_get_sealed_receipt_artifacts_rejects_missing_and_unsealed_stores(tmp_path):
    registration = _registration(root=tmp_path)
    store = _store_path(tmp_path, registration)

    with pytest.raises(ValueError, match="not been sealed"):
        get_sealed_trial_receipt_artifacts(tmp_path, registration)
    assert not store.exists()

    claim_trial(tmp_path, registration, **_claim_args("unsealed-claim"))
    before = {entry.name: entry.read_bytes() for entry in store.iterdir() if entry.is_file()}
    with pytest.raises(ValueError, match="not been sealed"):
        get_sealed_trial_receipt_artifacts(tmp_path, registration)
    after = {entry.name: entry.read_bytes() for entry in store.iterdir() if entry.is_file()}
    assert after == before


def test_get_sealed_receipt_artifacts_rejects_replaced_store_files(tmp_path):
    registration = _registration(experiment_id="artifact_original", root=tmp_path)
    replacement_registration = _registration(experiment_id="artifact_replacement", root=tmp_path)
    for current_registration, trial_id in (
        (registration, "original-claim"),
        (replacement_registration, "replacement-claim"),
    ):
        receipt = claim_trial(tmp_path, current_registration, **_claim_args(trial_id))
        _record_pass(tmp_path, current_registration, receipt)
        seal_trial_receipts(tmp_path, current_registration)

    original_store = _store_path(tmp_path, registration)
    replacement_store = _store_path(tmp_path, replacement_registration)
    for name in (MANIFEST_NAME, SEAL_NAME):
        (original_store / name).write_bytes((replacement_store / name).read_bytes())

    with pytest.raises(ValueError, match="manifest experiment identity mismatch"):
        get_sealed_trial_receipt_artifacts(tmp_path, registration)


def test_get_sealed_receipt_artifacts_rejects_semantically_equivalent_rewrite(tmp_path):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("canonical-store"))
    _record_pass(tmp_path, registration, receipt)
    seal_trial_receipts(tmp_path, registration)
    manifest_path = _store_path(tmp_path, registration) / MANIFEST_NAME
    manifest_path.write_bytes(manifest_path.read_bytes() + b" ")

    with pytest.raises(ValueError, match="not in canonical immutable store format"):
        get_sealed_trial_receipt_artifacts(tmp_path, registration)


@pytest.mark.parametrize(
    ("artifact_name", "tamper", "expected_error"),
    [
        (
            MANIFEST_NAME,
            "binding",
            "receipt manifest does not match the sealed receipt set",
        ),
        (SEAL_NAME, "hash", "trial receipt seal hash mismatch"),
    ],
)
def test_get_sealed_receipt_artifacts_rejects_tampering(
    tmp_path, artifact_name, tamper, expected_error
):
    registration = _registration(root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("tamper-artifact"))
    _record_pass(tmp_path, registration, receipt)
    seal_trial_receipts(tmp_path, registration)
    artifact_path = _store_path(tmp_path, registration) / artifact_name
    document = json.loads(artifact_path.read_text(encoding="utf-8"))
    if tamper == "binding":
        document["receipts"] = []
        document["manifest_hash"] = _digest(
            {key: value for key, value in document.items() if key != "manifest_hash"}
        )
    else:
        document["seal_hash"] = "0" * 64
    artifact_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(ValueError, match=expected_error):
        get_sealed_trial_receipt_artifacts(tmp_path, registration)


def test_duplicate_id_and_budget_are_rejected(tmp_path):
    registration = _registration(max_trials=1, root=tmp_path)
    claim_trial(tmp_path, registration, **_claim_args("same-id"))

    with pytest.raises(ValueError, match="already been claimed"):
        claim_trial(tmp_path, registration, **_claim_args("same-id"))
    with pytest.raises(ValueError, match="budget is exhausted"):
        claim_trial(tmp_path, registration, **_claim_args("another-id"))


def test_trial_spec_claim_uses_registered_trial_configuration(tmp_path):
    registration, specs = _registration_with_trial_specs(tmp_path)
    spec = specs[0]
    args = _claim_args(spec["trial_id"])
    args["parameter_hash"] = spec["trial_config_hash"]

    receipt = claim_trial(tmp_path, registration, **args)

    assert receipt["trial_id"] == spec["trial_id"]
    assert receipt["parameter_hash"] == spec["trial_config_hash"]


def test_trial_spec_claim_rejects_unregistered_trial_id(tmp_path):
    registration, _ = _registration_with_trial_specs(tmp_path)

    with pytest.raises(ValueError, match="trial_id is not registered in trial_specs"):
        claim_trial(tmp_path, registration, **_claim_args("unregistered-trial"))


def test_trial_spec_claim_rejects_wrong_configuration_hash(tmp_path):
    registration, specs = _registration_with_trial_specs(tmp_path)
    args = _claim_args(specs[0]["trial_id"])

    with pytest.raises(ValueError, match="parameter_hash does not match the registered plan"):
        claim_trial(tmp_path, registration, **args)


def test_claim_without_trial_specs_uses_selection_parameter_hash(tmp_path):
    registration = _registration(root=tmp_path)

    receipt = claim_trial(tmp_path, registration, **_claim_args("legacy-selection-hash"))

    assert receipt["parameter_hash"] == registration["plan"]["selection"]["parameter_hash"]


def test_registered_long_rosterless_pass_cannot_be_published_as_a_receipt_outcome(tmp_path):
    from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
    from analysis.strategy_factory.three_reference_strategy_backtrader import IDS

    registration = _registration(max_trials=1, root=tmp_path)
    plan = registration["plan"]
    plan["candidate_id"] = IDS[0]
    plan["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    _refresh_registration_hashes(registration)
    _write_registration(tmp_path, registration)

    receipt = claim_trial(tmp_path, registration, **_claim_args("rosterless-long-trial"))
    result_ref = _write_result_artifact(tmp_path, receipt)

    with pytest.raises(ValueError, match="requires a valid non-empty preregistered trial_specs roster"):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)

    assert get_trial_execution_state(tmp_path, registration)["outcomes"] == []


@pytest.mark.parametrize("status", ["ERROR", "CAPABILITY_REQUIRED"])
def test_registered_long_incomplete_outcomes_terminalize_with_a_valid_roster(tmp_path, status):
    from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION
    from analysis.strategy_factory.three_reference_strategy_backtrader import IDS

    registration, specs = _registration_with_trial_specs(tmp_path)
    plan = registration["plan"]
    plan["candidate_id"] = IDS[0]
    plan["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    _refresh_registration_hashes(registration)
    _write_registration(tmp_path, registration)

    spec = specs[0]
    claim_args = _claim_args(spec["trial_id"])
    claim_args["parameter_hash"] = spec["trial_config_hash"]
    receipt = claim_trial(tmp_path, registration, **claim_args)
    result_ref = _write_result_artifact(
        tmp_path,
        receipt,
        status=status,
        result_updates={"parameter_hash": spec["trial_config_hash"]},
    )

    outcome = record_trial_outcome(tmp_path, registration, receipt, result_ref)

    assert outcome["status"] == status
    assert get_trial_execution_state(tmp_path, registration)["outcomes"] == [outcome]


def test_other_candidate_with_rosterless_plan_still_publishes_pass_outcome(tmp_path):
    from analysis.strategy_factory.registered_long_execution import LONG_REGISTERED_EXECUTION_VERSION

    registration = _registration(root=tmp_path)
    registration["plan"]["candidate_id"] = "OTHER_CANDIDATE"
    registration["plan"]["candidate_version"] = LONG_REGISTERED_EXECUTION_VERSION
    _refresh_registration_hashes(registration)
    _write_registration(tmp_path, registration)

    receipt = claim_trial(tmp_path, registration, **_claim_args("other-rosterless-trial"))
    result_ref = _write_result_artifact(tmp_path, receipt)

    outcome = record_trial_outcome(tmp_path, registration, receipt, result_ref)

    assert outcome["status"] == "PASS"
    assert get_trial_execution_state(tmp_path, registration)["outcomes"] == [outcome]


@pytest.mark.parametrize("status", ["PASS", "FAIL", "ERROR", "RESEARCH_MORE", "CAPABILITY_REQUIRED"])
def test_registered_trial_configuration_mismatch_is_rejected_before_terminal_outcome(tmp_path, status):
    registration, _spec, receipt = _claim_registered_trial(tmp_path)
    result_ref = _write_result_artifact(
        tmp_path,
        receipt,
        status=status,
        result_updates={"parameter_hash": "c" * 64},
    )

    with pytest.raises(ValueError, match="parameter_hash does not match its durable receipt"):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)

    assert get_trial_execution_state(tmp_path, registration)["outcomes"] == []


@pytest.mark.parametrize("status", ["PASS", "FAIL"])
def test_registered_completed_trial_requires_train_observations_before_outcome(tmp_path, status):
    registration, spec, receipt = _claim_registered_trial(tmp_path)
    result_ref = _write_result_artifact(
        tmp_path,
        receipt,
        status=status,
        result_updates={"parameter_hash": spec["trial_config_hash"]},
    )

    with pytest.raises(ValueError, match="requires a train-observations artifact"):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)

    assert get_trial_execution_state(tmp_path, registration)["outcomes"] == []


@pytest.mark.parametrize(
    ("score", "row_updates", "expected_error"),
    [
        (2.0, {}, "train_score disagrees with registered observations"),
        (1.0, {"outcome_available_at": "2025-07-01T00:00:00Z"}, "evaluation/holdout"),
    ],
)
def test_registered_completed_trial_reconciles_train_score_and_window_before_outcome(
    tmp_path, score, row_updates, expected_error
):
    registration, spec, receipt = _claim_registered_trial(tmp_path)
    observations_ref = _write_train_observations(
        tmp_path,
        receipt,
        registration,
        net_bps=1.0,
        row_updates=row_updates,
    )
    result_ref = _write_result_artifact(
        tmp_path,
        receipt,
        result_updates={
            "parameter_hash": spec["trial_config_hash"],
            "train_score": score,
            "train_observations_artifact": observations_ref,
        },
    )

    with pytest.raises(ValueError, match=expected_error):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)

    assert get_trial_execution_state(tmp_path, registration)["outcomes"] == []


@pytest.mark.parametrize("status", ["ERROR", "RESEARCH_MORE", "CAPABILITY_REQUIRED"])
@pytest.mark.parametrize("field", ["train_score", "train_observations_artifact", "reason"])
def test_registered_incomplete_trial_rejects_score_evidence_or_missing_reason_before_outcome(
    tmp_path, status, field
):
    registration, spec, receipt = _claim_registered_trial(tmp_path)
    update = {"parameter_hash": spec["trial_config_hash"]}
    if field == "train_score":
        update["train_score"] = 1.0
    elif field == "train_observations_artifact":
        update[field] = _write_train_observations(tmp_path, receipt, registration)
    else:
        update["reason"] = ""
    result_ref = _write_result_artifact(
        tmp_path,
        receipt,
        status=status,
        result_updates=update,
    )
    expected_error = {
        "train_score": "cannot have a train_score",
        "train_observations_artifact": "cannot have train observations",
        "reason": "requires an explicit reason",
    }[field]

    with pytest.raises(ValueError, match=expected_error):
        record_trial_outcome(tmp_path, registration, receipt, result_ref)

    assert get_trial_execution_state(tmp_path, registration)["outcomes"] == []


def test_claim_periods_must_exactly_match_registered_plan(tmp_path):
    registration = _registration(root=tmp_path)
    args = _claim_args("period-drift")
    args["evaluated_periods"][0]["previously_seen"] = True

    with pytest.raises(ValueError, match="do not exactly match the registered plan"):
        claim_trial(tmp_path, registration, **args)


@pytest.mark.parametrize(
    ("ids", "budget", "expected_successes", "expected_error"),
    [
        (["shared", "shared"], 2, 1, "already been claimed"),
        (["first", "second"], 1, 1, "budget is exhausted"),
    ],
)
def test_cross_process_claims_are_atomic(tmp_path, ids, budget, expected_successes, expected_error):
    registration = _registration(max_trials=budget, root=tmp_path)
    context = multiprocessing.get_context("spawn")
    payloads = [(str(tmp_path), registration, trial_id) for trial_id in ids]

    with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        results = list(pool.map(_concurrent_claim, payloads))

    assert sum(result["ok"] for result in results) == expected_successes
    failures = [result["error"] for result in results if not result["ok"]]
    assert len(failures) == 1
    assert expected_error in failures[0]
    receipts = list_trial_receipts(tmp_path, registration)
    assert len(receipts) == 1
    assert receipts[0]["ordinal"] == 1


def test_cross_process_completion_racing_with_seal_is_linearizable(tmp_path):
    registration = _registration(max_trials=2, root=tmp_path)
    receipt = claim_trial(tmp_path, registration, **_claim_args("racing-trial"))
    artifact = _write_result_artifact(tmp_path, receipt)
    context = multiprocessing.get_context("spawn")
    barrier = context.Barrier(2)
    result_queue = context.Queue()
    processes = [
        context.Process(
            target=_complete_or_seal_at_barrier,
            args=(str(tmp_path), registration, receipt, artifact, operation, barrier, result_queue),
        )
        for operation in ("complete", "seal")
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=45)
        if process.is_alive():
            process.terminate()
            process.join()
            pytest.fail("claim/seal subprocess did not finish")
    assert [process.exitcode for process in processes] == [0, 0]
    results = [result_queue.get(timeout=5) for _ in processes]
    result_queue.close()
    by_operation = {result["operation"]: result for result in results}
    complete_result = by_operation["complete"]
    seal_result = by_operation["seal"]

    assert complete_result["ok"] is True
    if seal_result["ok"]:
        sealed = seal_result["result"]
    else:
        assert "without terminal outcomes" in seal_result["error"]
        sealed = seal_trial_receipts(tmp_path, registration)
    assert [item["trial_id"] for item in sealed["receipts"]] == ["racing-trial"]
    assert get_sealed_trial_receipts(tmp_path, registration) == sealed
    with pytest.raises(ValueError, match="claims are closed"):
        claim_trial(tmp_path, registration, **_claim_args("after-race-seal"))


def test_tampered_manifest_fails_closed(tmp_path):
    registration = _registration(root=tmp_path)
    claim_trial(tmp_path, registration, **_claim_args("tamper-me"))
    manifest_path = _store_path(tmp_path, registration) / "receipts.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["receipts"][0]["candidate_family"] = "changed"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="manifest hash mismatch"):
        list_trial_receipts(tmp_path, registration)


def test_interrupted_run_keeps_its_pre_run_claim_and_budget(tmp_path):
    registration = _registration(max_trials=1, root=tmp_path)
    process = multiprocessing.get_context("spawn").Process(
        target=_claim_then_exit,
        args=(str(tmp_path), registration),
    )
    process.start()
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("claiming subprocess did not finish")

    assert process.exitcode == 23
    persisted = list_trial_receipts(tmp_path, registration)
    assert [receipt["trial_id"] for receipt in persisted] == ["interrupted-trial"]
    with pytest.raises(ValueError, match="budget is exhausted"):
        claim_trial(tmp_path, registration, **_claim_args("retry-after-error"))
    error_ref = _write_result_artifact(tmp_path, persisted[0], status="ERROR")
    record_trial_outcome(tmp_path, registration, persisted[0], error_ref)
    sealed = seal_trial_receipts(tmp_path, registration)
    assert [receipt["trial_id"] for receipt in sealed["receipts"]] == ["interrupted-trial"]


@pytest.mark.parametrize("target_name", ["receipts.json", "outcomes.json", "seal.json"])
def test_crash_during_atomic_publication_recovers_only_its_orphan_stage(tmp_path, target_name):
    registration = _registration(root=tmp_path)
    trial_args = _claim_args(f"crash-{target_name.removesuffix('.json')}")
    receipt = None
    artifact = None
    if target_name != "receipts.json":
        receipt = claim_trial(tmp_path, registration, **trial_args)
        artifact = _write_result_artifact(tmp_path, receipt)
        if target_name == "seal.json":
            record_trial_outcome(tmp_path, registration, receipt, artifact)

    context = multiprocessing.get_context("spawn")
    reached = context.Event()
    release = context.Event()
    process = context.Process(
        target=_interrupt_before_atomic_publish,
        args=(str(tmp_path), registration, trial_args, receipt, artifact, target_name, reached, release),
    )
    process.start()
    assert reached.wait(timeout=30), "child did not reach the atomic publication boundary"
    process.terminate()
    process.join(timeout=10)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("publication subprocess could not be terminated")

    store_path = _store_path(tmp_path, registration)
    assert len(list(store_path.glob(".*.tmp"))) == 1
    # Reads remain available after a crash, and committed state is unchanged.
    before = list_trial_receipts(tmp_path, registration)
    expected_count = 0 if target_name == "receipts.json" else 1
    assert len(before) == expected_count

    if target_name == "receipts.json":
        receipt = claim_trial(tmp_path, registration, **trial_args)
        artifact = _write_result_artifact(tmp_path, receipt, status="ERROR")
        record_trial_outcome(tmp_path, registration, receipt, artifact)
    elif target_name == "outcomes.json":
        assert receipt is not None and artifact is not None
        record_trial_outcome(tmp_path, registration, receipt, artifact)

    sealed = seal_trial_receipts(tmp_path, registration)
    assert sealed["terminal"] is True
    assert [item["trial_id"] for item in sealed["receipts"]] == [trial_args["trial_id"]]
    assert list(store_path.glob(".*.tmp")) == []


def test_v1_registration_and_path_traversal_are_rejected(tmp_path):
    v1 = _registration(root=tmp_path)
    v1["schema_version"] = "research_registration_v1"
    v1.pop("registration_hash")
    v1["registration_hash"] = _digest({key: value for key, value in v1.items() if key != "registration_hash"})
    with pytest.raises(ValueError, match="research_registration_v2 required"):
        list_trial_receipts(tmp_path, v1)

    traversal = _registration(experiment_id="../outside")
    with pytest.raises(ValueError, match="invalid experiment_id"):
        claim_trial(tmp_path, traversal, **_claim_args("unsafe"))


def test_symlinked_store_directory_is_rejected(tmp_path):
    registration = _registration(root=tmp_path)
    store_parent = tmp_path.joinpath(*STORE_PARTS[:-1])
    store_parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_store = store_parent / STORE_PARTS[-1]
    try:
        linked_store.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"directory symlinks unavailable: {exc}")

    with pytest.raises(ValueError, match="symlink or reparse point"):
        claim_trial(tmp_path, registration, **_claim_args("through-link"))
