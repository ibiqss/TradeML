"""Canonical governance dispatch for the registered SHORT execution lanes."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from analysis.strategy_factory import research_governance as gov
from tests.test_research_governance_v2 import _plan


SHORT_CANDIDATES = (
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96",
)
SHORT_VERSION = "short_h96_rolling_raw_v1"


def _registered_short_plan(root, candidate_id=SHORT_CANDIDATES[0]):
    plan = _plan(root)
    plan["candidate_id"] = candidate_id
    plan["candidate_version"] = SHORT_VERSION
    identity = dict(plan["strategy_identity"])
    identity["candidate_id"] = candidate_id
    identity["candidate_version"] = SHORT_VERSION
    identity.pop("identity_hash")
    identity["identity_hash"] = gov.digest(identity)
    plan["strategy_identity"] = identity
    return plan


def _add_trial_specs(plan):
    parameters = {"threshold": 0.5}
    seed = plan["seed"]
    plan["selection"]["max_trials"] = 1
    plan["trial_specs"] = [{
        "trial_id": "registered-short-terminal",
        "parameters": parameters,
        "seed": seed,
        "trial_config_hash": gov.digest({"parameters": parameters, "seed": seed}),
    }]


def _result_context(plan, *, status="RESEARCH_MORE"):
    spec = plan["trial_specs"][0]
    receipt = {
        "trial_id": spec["trial_id"],
        "parameter_hash": spec["trial_config_hash"],
        "receipt_hash": "c" * 64,
    }
    result = {
        "trial_id": spec["trial_id"],
        "parameter_hash": spec["trial_config_hash"],
        "score_window": "train_only",
        "status": status,
        "train_score": None,
        "reason": "raw short execution requires review",
    }
    return result, receipt


@pytest.mark.parametrize("candidate_id", SHORT_CANDIDATES)
def test_registered_short_predicate_matches_only_exact_identity(candidate_id):
    assert gov._is_registered_short_execution_plan({
        "candidate_id": candidate_id,
        "candidate_version": SHORT_VERSION,
    })

    assert not gov._is_registered_short_execution_plan({
        "candidate_id": candidate_id,
        "candidate_version": "short_h96_rolling_raw_v0",
    })
    assert not gov._is_registered_short_execution_plan({
        "candidate_id": "UNREGISTERED_SHORT_CANDIDATE",
        "candidate_version": SHORT_VERSION,
    })
    assert not gov._is_registered_short_execution_plan({
        "candidate_id": [],
        "candidate_version": SHORT_VERSION,
    })


@pytest.mark.parametrize("candidate_id", SHORT_CANDIDATES)
def test_registered_short_v2_plan_requires_valid_nonempty_trial_specs(tmp_path, candidate_id):
    plan = _registered_short_plan(tmp_path, candidate_id)
    with pytest.raises(ValueError, match="registered SHORT plan requires a valid non-empty"):
        gov.validate_plan(plan, tmp_path)

    plan["selection"]["max_trials"] = 1
    plan["trial_specs"] = []
    with pytest.raises(ValueError, match="trial_specs must contain exactly selection.max_trials rows"):
        gov.validate_plan(plan, tmp_path)

    _add_trial_specs(plan)
    gov.validate_plan(plan, tmp_path)


def test_registered_short_result_dispatches_exact_artifacts_to_lazy_validator(tmp_path, monkeypatch):
    # This test isolates the lazy SHORT-adapter dispatch contract; portfolio
    # evidence validity has its own end-to-end tests.
    monkeypatch.setattr(gov, "_validate_registered_portfolio_diagnostic", lambda *_args: None)
    plan = _registered_short_plan(tmp_path)
    _add_trial_specs(plan)
    result, receipt = _result_context(plan)
    result["execution_artifacts"] = {
        "execution": {"path": "execution.json"},
        "decision_trace": {"path": "trace.json"},
        "ledger": {"path": "ledger.json"},
        "portfolio_diagnostic": {"path": "portfolio.json"},
    }
    calls = []

    module = ModuleType("analysis.strategy_factory.registered_short_execution")

    def validate(root_arg, result_arg, receipt_arg, plan_arg):
        calls.append((root_arg, result_arg, receipt_arg, plan_arg))

    module.validate_registered_short_execution_artifacts = validate
    monkeypatch.setitem(
        sys.modules,
        "analysis.strategy_factory.registered_short_execution",
        module,
    )

    assert gov.validate_registered_trial_result(tmp_path, result, receipt, plan) is None
    assert len(calls) == 1
    assert calls[0][0] is tmp_path
    assert calls[0][1] == {
        **result,
        "execution_artifacts": {
            "execution": {"path": "execution.json"},
            "decision_trace": {"path": "trace.json"},
            "ledger": {"path": "ledger.json"},
        },
    }
    assert calls[0][1] is not result
    assert calls[0][2] is receipt
    assert calls[0][3] is plan


@pytest.mark.parametrize("status", ["PASS", "FAIL"])
def test_registered_short_dispatch_rejects_pass_fail_before_artifact_validation(
    tmp_path, monkeypatch, status
):
    plan = _registered_short_plan(tmp_path)
    _add_trial_specs(plan)
    result, receipt = _result_context(plan, status=status)
    called = []
    module = ModuleType("analysis.strategy_factory.registered_short_execution")
    module.validate_registered_short_execution_artifacts = lambda *args: called.append(args)
    monkeypatch.setitem(
        sys.modules,
        "analysis.strategy_factory.registered_short_execution",
        module,
    )

    with pytest.raises(ValueError, match="cannot have PASS/FAIL status"):
        gov.validate_registered_trial_result(tmp_path, result, receipt, plan)
    assert called == []


@pytest.mark.parametrize("artifact_state", ["missing", "invalid"])
def test_registered_short_dispatch_does_not_accept_missing_or_invalid_execution_artifacts(
    tmp_path, monkeypatch, artifact_state
):
    # Exercise the execution-artifact dispatcher independently of the
    # mandatory portfolio-diagnostic validator.
    monkeypatch.setattr(gov, "_validate_registered_portfolio_diagnostic", lambda *_args: None)
    plan = _registered_short_plan(tmp_path)
    _add_trial_specs(plan)
    result, receipt = _result_context(plan)
    if artifact_state == "missing":
        result["execution_artifacts"] = {
            "execution": {"path": "execution.json"},
            "decision_trace": {"path": "trace.json"},
        }
    else:
        result["execution_artifacts"] = {}
    called = []
    module = ModuleType("analysis.strategy_factory.registered_short_execution")

    def validate(_root, dispatched_result, _receipt, _plan):
        called.append(dispatched_result)
        expected = {
            "execution": {"path": "execution.json"},
            "decision_trace": {"path": "trace.json"},
            "ledger": {"path": "ledger.json"},
        }
        if dispatched_result.get("execution_artifacts") != expected:
            raise ValueError("invalid or missing short execution artifacts")

    module.validate_registered_short_execution_artifacts = validate
    monkeypatch.setitem(
        sys.modules,
        "analysis.strategy_factory.registered_short_execution",
        module,
    )

    with pytest.raises(ValueError, match="invalid or missing short execution artifacts"):
        gov.validate_registered_trial_result(tmp_path, result, receipt, plan)
    assert called == [result]


@pytest.mark.parametrize("status", ["ERROR", "CAPABILITY_REQUIRED"])
def test_registered_short_incomplete_result_has_no_score_or_execution_artifacts(
    tmp_path, status
):
    plan = _registered_short_plan(tmp_path)
    _add_trial_specs(plan)
    result, receipt = _result_context(plan, status=status)
    assert gov.validate_registered_trial_result(tmp_path, result, receipt, plan) is None

    result_with_artifacts = {**result, "execution_artifacts": {}}
    with pytest.raises(ValueError, match="cannot have execution artifacts"):
        gov.validate_registered_trial_result(tmp_path, result_with_artifacts, receipt, plan)

    result_with_score = {**result, "train_score": 1.0}
    with pytest.raises(ValueError, match="cannot have a train_score"):
        gov.validate_registered_trial_result(tmp_path, result_with_score, receipt, plan)


def test_short_execution_artifacts_are_rejected_on_other_candidates(tmp_path):
    with pytest.raises(ValueError, match="execution artifacts cannot be attached to another candidate"):
        gov.validate_registered_trial_result(
            tmp_path,
            {"status": "RESEARCH_MORE", "execution_artifacts": {}},
            {},
            {"candidate_id": "OTHER_CANDIDATE", "candidate_version": SHORT_VERSION},
        )
