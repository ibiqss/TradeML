import hashlib
import json

import pytest

from analysis.strategy_factory.trial_receipts import (
    LOCK_NAME,
    MANIFEST_NAME,
    OUTCOMES_NAME,
    OUTCOME_STORE_SCHEMA,
    SEAL_NAME,
    SEAL_SCHEMA,
    STORE_PARTS,
    STORE_SCHEMA,
    claim_trial,
    get_trial_execution_state,
    recover_trial_execution_state,
    record_trial_outcome,
    seal_trial_receipts,
)


def _digest(value):
    payload = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _registration(root, experiment_id="execution_state_test", max_trials=3):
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
    directory = root / "analysis" / "research_protocol" / "registrations" / experiment_id
    directory.mkdir(parents=True)
    (directory / "registration.json").write_text(
        json.dumps(registration, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return registration


def _claim(root, registration, trial_id):
    return claim_trial(
        root,
        registration,
        trial_id,
        strategy_identity_hash="a" * 64,
        parameter_hash="b" * 64,
        candidate_family="test_family",
        evaluated_periods=[
            {
                "period_id": "evaluation",
                "start": "2025-01-01",
                "end": "2025-06-30",
                "previously_seen": False,
            }
        ],
    )


def _complete(root, registration, receipt):
    result = {
        "artifact_kind": "trial_result",
        "trial_id": receipt["trial_id"],
        "receipt_hash": receipt["receipt_hash"],
        "status": "PASS",
        "started_at": receipt["claimed_at"],
        "finished_at": receipt["claimed_at"],
        "train_score": 1.0,
        "reason": None,
        "score_window": "train_only",
    }
    directory = root / "trial_results"
    directory.mkdir(exist_ok=True)
    path = directory / f"{receipt['trial_id']}.json"
    payload = json.dumps(result, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    path.write_bytes(payload)
    reference = {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return record_trial_outcome(root, registration, receipt, reference)


def _store(root, registration):
    return root.joinpath(*STORE_PARTS, registration["plan"]["experiment_id"])


def _store_bytes(directory):
    return {
        path.name: path.read_bytes()
        for path in directory.iterdir()
        if path.is_file()
    }


def test_missing_store_returns_empty_state_without_creating_it(tmp_path):
    registration = _registration(tmp_path)
    store = _store(tmp_path, registration)

    state = get_trial_execution_state(tmp_path, registration)

    assert state == {
        "claims": [],
        "outcomes": [],
        "seal_status": "UNSEALED",
        "seal_hash": None,
    }
    assert not store.exists()


def test_unsealed_partial_execution_state_returns_claims_and_completed_outcomes(tmp_path):
    registration = _registration(tmp_path, max_trials=3)
    first = _claim(tmp_path, registration, "partial-one")
    second = _claim(tmp_path, registration, "partial-two")
    _complete(tmp_path, registration, first)

    state = get_trial_execution_state(tmp_path, registration)

    assert [claim["trial_id"] for claim in state["claims"]] == ["partial-one", "partial-two"]
    assert [outcome["trial_id"] for outcome in state["outcomes"]] == ["partial-one"]
    assert state["seal_status"] == "UNSEALED"
    assert state["seal_hash"] is None
    assert second["ordinal"] == 2


def test_sealed_state_returns_terminal_outcomes_and_seal_status(tmp_path):
    registration = _registration(tmp_path)
    receipt = _claim(tmp_path, registration, "sealed-trial")
    _complete(tmp_path, registration, receipt)
    sealed = seal_trial_receipts(tmp_path, registration)

    state = get_trial_execution_state(tmp_path, registration)

    assert [claim["trial_id"] for claim in state["claims"]] == ["sealed-trial"]
    assert [outcome["trial_id"] for outcome in state["outcomes"]] == ["sealed-trial"]
    assert state["seal_status"] == "SEALED"
    assert state["seal_hash"] == sealed["seal_hash"]


@pytest.mark.parametrize("lock_state", ["missing", "malformed", "zero_byte"])
def test_invalid_lock_is_rejected_without_mutating_store(tmp_path, lock_state):
    registration = _registration(tmp_path)
    _claim(tmp_path, registration, "lock-check")
    store = _store(tmp_path, registration)
    lock_path = store / LOCK_NAME
    if lock_state == "missing":
        lock_path.unlink()
    elif lock_state == "malformed":
        lock_path.write_bytes(b"bad-lock")
    else:
        lock_path.write_bytes(b"")
    before = _store_bytes(store)

    with pytest.raises(ValueError, match="lock|sealed"):
        get_trial_execution_state(tmp_path, registration)

    assert _store_bytes(store) == before


def test_orphan_staging_reports_recovery_required_without_mutation(tmp_path):
    registration = _registration(tmp_path)
    _claim(tmp_path, registration, "staging-check")
    store = _store(tmp_path, registration)
    staging = store / ".receipts.json.0123456789abcdef0123456789abcdef.tmp"
    staging.write_bytes(b"interrupted write")
    before = _store_bytes(store)

    with pytest.raises(ValueError, match="recovery required"):
        get_trial_execution_state(tmp_path, registration)

    assert _store_bytes(store) == before


def test_explicit_recovery_removes_only_recognized_orphan_stage_and_keeps_committed_claim(tmp_path):
    registration = _registration(tmp_path)
    receipt = _claim(tmp_path, registration, "recover-staging")
    store = _store(tmp_path, registration)
    stage = store / ".outcomes.json.0123456789abcdef0123456789abcdef.tmp"
    stage.write_bytes(b"interrupted write")

    recovered = recover_trial_execution_state(tmp_path, registration)

    assert not stage.exists()
    assert recovered["claims"] == [receipt]
    assert recovered["outcomes"] == []
    assert recovered["seal_status"] == "UNSEALED"


@pytest.mark.parametrize("inconsistent_file", [MANIFEST_NAME, OUTCOMES_NAME])
def test_sealed_claim_or_outcome_mismatch_is_rejected(tmp_path, inconsistent_file):
    registration = _registration(tmp_path)
    receipt = _claim(tmp_path, registration, "inconsistency-check")
    _complete(tmp_path, registration, receipt)
    seal_trial_receipts(tmp_path, registration)
    store = _store(tmp_path, registration)

    if inconsistent_file == MANIFEST_NAME:
        path = store / MANIFEST_NAME
        document = json.loads(path.read_text(encoding="utf-8"))
        document["receipts"] = []
        document["manifest_hash"] = _digest(
            {key: value for key, value in document.items() if key != "manifest_hash"}
        )
    else:
        path = store / OUTCOMES_NAME
        document = json.loads(path.read_text(encoding="utf-8"))
        document["outcomes"] = []
        document["outcomes_hash"] = _digest(
            {key: value for key, value in document.items() if key != "outcomes_hash"}
        )
    path.write_text(
        json.dumps(document, sort_keys=True, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="sealed|sealed receipt|sealed result|exactly one outcome"):
        get_trial_execution_state(tmp_path, registration)


@pytest.mark.parametrize("claim_count", [0, 1])
def test_terminal_seal_rejects_empty_or_incomplete_outcome_set(tmp_path, claim_count):
    registration = _registration(tmp_path)
    claims = []
    if claim_count:
        claims.append(_claim(tmp_path, registration, "missing-outcome"))

    store = _store(tmp_path, registration)
    store.mkdir(parents=True, exist_ok=True)
    (store / LOCK_NAME).write_bytes(b"\0")
    if not claim_count:
        manifest = {
            "schema_version": STORE_SCHEMA,
            "experiment_id": registration["plan"]["experiment_id"],
            "registration_hash": registration["registration_hash"],
            "receipts": [],
        }
        manifest["manifest_hash"] = _digest(manifest)
        (store / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    outcome_store = {
        "schema_version": OUTCOME_STORE_SCHEMA,
        "experiment_id": registration["plan"]["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "outcomes": [],
    }
    outcome_store["outcomes_hash"] = _digest(outcome_store)
    (store / OUTCOMES_NAME).write_text(json.dumps(outcome_store), encoding="utf-8")

    seal = {
        "schema_version": SEAL_SCHEMA,
        "experiment_id": registration["plan"]["experiment_id"],
        "registration_hash": registration["registration_hash"],
        "receipts": claims,
        "outcomes": [],
    }
    seal["seal_hash"] = _digest(seal)
    (store / SEAL_NAME).write_text(json.dumps(seal), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one outcome for every claim|empty claim set"):
        get_trial_execution_state(tmp_path, registration)
