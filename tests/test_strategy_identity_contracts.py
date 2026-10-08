import json
from dataclasses import FrozenInstanceError

import pytest

from analysis.pipeline_contracts import (
    DECISION_RECORD_SCHEMA_VERSION,
    EXECUTABLE_SOURCE_ROLES,
    STRATEGY_IDENTITY_SCHEMA_VERSION,
    TRIAL_RECEIPT_SCHEMA_VERSION,
    DecisionRecord,
    StrategyIdentity,
    TrialReceipt,
    canonical_hash,
)


def _identity(**overrides):
    values = {
        "candidate_id": "candidate_alpha",
        "candidate_version": "v3",
        "blueprint_hash": "a" * 64,
        "execution_profile_hash": "b" * 64,
        "parameter_hash": "c" * 64,
        "executable_sources": {role: f"{index:x}" * 64 for index, role in enumerate(EXECUTABLE_SOURCE_ROLES, 1)},
    }
    values.update(overrides)
    return StrategyIdentity(**values)


def _decision(**overrides):
    values = {
        "candidate_id": "candidate_alpha",
        "symbol": "BTCUSDT",
        "timeframe": "1h",
        "decision": "SIGNAL",
        "reason": "setup_and_trigger_confirmed",
        "bar_open": "2026-09-20T10:00:00Z",
        "bar_close": "2026-09-20T11:00:00Z",
        "available_at": "2026-09-20T11:00:02+00:00",
        "decision_at": "2026-09-20T11:00:03Z",
        "strategy_identity_hash": "d" * 64,
    }
    values.update(overrides)
    return DecisionRecord(**values)


def _receipt(**overrides):
    values = {
        "experiment_id": "exp_20260920_a",
        "registration_hash": "a" * 64,
        "trial_id": "trial_001",
        "ordinal": 1,
        "strategy_identity_hash": "b" * 64,
        "parameter_hash": "c" * 64,
        "candidate_family": "trend_continuation",
        "evaluated_periods": ["development", "holdout"],
        "claimed_at": "2026-09-20T10:00:00-04:00",
    }
    values.update(overrides)
    return TrialReceipt(**values)


def test_strategy_identity_serializes_fixed_executable_lineage_and_round_trips():
    raw_sources = {role: f"{index:x}" * 64 for index, role in enumerate(EXECUTABLE_SOURCE_ROLES, 1)}
    identity = _identity(executable_sources=raw_sources)
    raw_sources["signal"] = "f" * 64

    payload = identity.to_dict()
    assert payload["schema_version"] == STRATEGY_IDENTITY_SCHEMA_VERSION
    assert payload["candidate_id"] == "candidate_alpha"
    assert payload["candidate_version"] == "v3"
    assert payload["blueprint_hash"] == "a" * 64
    assert payload["execution_profile_hash"] == "b" * 64
    assert payload["parameter_hash"] == "c" * 64
    assert set(payload["executable_sources"]) == set(EXECUTABLE_SOURCE_ROLES)
    assert payload["executable_sources"]["signal"] == "1" * 64
    assert payload["identity_hash"] == canonical_hash(
        {key: value for key, value in payload.items() if key != "identity_hash"}
    )
    assert StrategyIdentity.from_dict(payload).to_dict() == payload
    json.dumps(payload)


@pytest.mark.parametrize(
    "sources, missing_or_extra",
    [
        ({role: "a" * 64 for role in EXECUTABLE_SOURCE_ROLES[:-1]}, "risk"),
        ({**{role: "a" * 64 for role in EXECUTABLE_SOURCE_ROLES}, "portfolio": "b" * 64}, "portfolio"),
    ],
)
def test_strategy_identity_requires_exact_executable_source_roles(sources, missing_or_extra):
    with pytest.raises(ValueError, match=missing_or_extra):
        _identity(executable_sources=sources)


@pytest.mark.parametrize("field", ["blueprint_hash", "execution_profile_hash", "parameter_hash"])
def test_strategy_identity_rejects_non_sha256_hashes(field):
    with pytest.raises(ValueError, match="lowercase_sha256"):
        _identity(**{field: "not-a-hash"})


def test_strategy_identity_detects_tampering_and_hashes_canonical_payload():
    payload = _identity().to_dict()
    changed = dict(payload)
    changed["candidate_version"] = "v4"
    with pytest.raises(ValueError, match="identity_hash_mismatch"):
        StrategyIdentity.from_dict(changed)

    changed["identity_hash"] = canonical_hash(
        {key: value for key, value in changed.items() if key != "identity_hash"}
    )
    reparsed = StrategyIdentity.from_dict(changed)
    assert reparsed.identity_hash != payload["identity_hash"]

    changed["unexpected"] = True
    with pytest.raises(ValueError, match="fields_invalid"):
        StrategyIdentity.from_dict(changed)


def test_strategy_definition_inputs_are_immutable_and_required_in_v2_payload():
    definitions = {"long_signal_source": "e" * 64, "long_exit_gates": "f" * 64}
    identity = _identity(definition_inputs=definitions)
    definitions["long_signal_source"] = "a" * 64
    assert identity.definition_inputs["long_signal_source"] == "e" * 64
    with pytest.raises(TypeError):
        identity.definition_inputs["long_signal_source"] = "b" * 64
    payload = identity.to_dict()
    assert StrategyIdentity.from_dict(payload).to_dict() == payload
    payload.pop("definition_inputs")
    with pytest.raises(ValueError, match="fields_invalid"):
        StrategyIdentity.from_dict(payload)


@pytest.mark.parametrize("decision", ["SIGNAL", "NO_SIGNAL", "BLOCKED"])
def test_decision_record_serializes_outcome_and_normalizes_utc_times(decision):
    record = _decision(
        decision=decision,
        bar_open="2026-09-20T13:00:00+03:00",
        bar_close="2026-09-20T14:00:00+03:00",
        available_at="2026-09-20T11:00:02Z",
        decision_at="2026-09-20T14:00:03+03:00",
    )
    payload = record.to_dict()
    assert payload["schema_version"] == DECISION_RECORD_SCHEMA_VERSION
    assert payload["decision"] == decision
    assert payload["bar_open"] == "2026-09-20T10:00:00+00:00"
    assert payload["bar_close"] == "2026-09-20T11:00:00+00:00"
    assert payload["available_at"] == "2026-09-20T11:00:02+00:00"
    assert payload["decision_at"] == "2026-09-20T11:00:03+00:00"
    assert payload["decision_hash"] == canonical_hash(
        {key: value for key, value in payload.items() if key != "decision_hash"}
    )
    assert DecisionRecord.from_dict(payload).to_dict() == payload


def test_decision_record_allows_nullable_availability_and_detects_tampering():
    payload = _decision(available_at=None).to_dict()
    assert payload["available_at"] is None
    tampered = dict(payload)
    tampered["reason"] = "changed_after_recording"
    with pytest.raises(ValueError, match="decision_record_hash_mismatch"):
        DecisionRecord.from_dict(tampered)


def test_decision_record_rejects_unknown_decisions_naive_clocks_and_time_inversion():
    with pytest.raises(ValueError, match="decision_must_be"):
        _decision(decision="WAIT")
    with pytest.raises(ValueError, match="bar_open.*utc_aware"):
        _decision(bar_open="2026-09-20T10:00:00")
    with pytest.raises(ValueError, match="decision_at_must_not_precede_available_at"):
        _decision(decision_at="2026-09-20T11:00:01Z")
    with pytest.raises(ValueError, match="bar_close_must_follow_bar_open"):
        _decision(bar_close="2026-09-20T10:00:00Z")


def test_trial_receipt_serializes_immutable_pre_run_claim_and_round_trips():
    periods = ["development", "holdout"]
    receipt = _receipt(evaluated_periods=periods)
    periods.append("later_mutation")

    payload = receipt.to_dict()
    assert payload["schema_version"] == TRIAL_RECEIPT_SCHEMA_VERSION
    assert payload["evaluated_periods"] == ["development", "holdout"]
    assert payload["claimed_at"] == "2026-09-20T14:00:00+00:00"
    assert payload["receipt_hash"] == canonical_hash(
        {key: value for key, value in payload.items() if key != "receipt_hash"}
    )
    assert TrialReceipt.from_dict(payload).to_dict() == payload
    with pytest.raises(FrozenInstanceError):
        receipt.ordinal = 2


def test_trial_receipt_rejects_tampering_and_invalid_required_fields():
    payload = _receipt().to_dict()
    tampered = dict(payload)
    tampered["ordinal"] = 2
    with pytest.raises(ValueError, match="trial_receipt_hash_mismatch"):
        TrialReceipt.from_dict(tampered)
    with pytest.raises(ValueError, match="ordinal_must_be_positive_integer"):
        _receipt(ordinal=0)
    with pytest.raises(ValueError, match="evaluated_periods_must_not_be_empty"):
        _receipt(evaluated_periods=[])
    with pytest.raises(ValueError, match="evaluated_periods_must_be_unique"):
        _receipt(evaluated_periods=["holdout", "holdout"])
    with pytest.raises(ValueError, match="claimed_at.*utc_aware"):
        _receipt(claimed_at="2026-09-20T10:00:00")
