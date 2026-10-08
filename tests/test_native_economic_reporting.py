from __future__ import annotations

import copy

import pytest

from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory import research_governance as gov
from research.validation import economic_reporting as economic


def _diagnostic():
    return {"status": "NON_COMPARABLE", "replay_status": "NOT_VALIDATED",
        "coverage_defects": ["marks_snapshot_incomplete"],
        "sizing_stop_cost_maintenance_funding_contract": {"missing_fields": ["quantity", "stop_price"]},
        "replay": {"replay_status": "NOT_VALIDATED", "reasons": ["funding_snapshot"]}}


@pytest.mark.parametrize("gate", ["portfolio_risk", "monte_carlo"])
def test_native_prerequisites_do_not_apply_draft_risk_parameters(gate):
    plan = {"candidate_id": "LONG_FROZEN_CORE_69K", "candidate_version": "long_69k_registered_raw_v1",
        "execution": {}}
    requested = {"candidate_id": plan["candidate_id"], "parent_candidate_version": plan["candidate_version"],
        "sizing": {"initial_equity_usdt": 200}, "validation": {"monte_carlo_runs": 1000}}
    before = copy.deepcopy(plan)
    blockers = economic.economic_blockers(plan, _diagnostic(), gate=gate, requested_profile=requested)
    assert "requested_risk_profile_not_executed_in_selected_trial" in blockers
    assert {"quantity", "stop_price", "funding_snapshot"} <= set(blockers)
    assert plan == before
    if gate == "monte_carlo":
        assert "registered_plan.execution.portfolio_initial_equity_usd:missing_or_invalid" in blockers
        assert "registered_plan.execution.monte_carlo_runs:missing_or_invalid" in blockers


@pytest.mark.parametrize("key", ["candidate_id", "parent_candidate_version"])
def test_requested_profile_for_another_strategy_is_rejected(key):
    plan = {"candidate_id": "LONG", "candidate_version": "v1"}
    request = {"candidate_id": "LONG", "parent_candidate_version": "v1", key: "wrong"}
    with pytest.raises(ValueError, match="parent candidate"):
        economic.economic_blockers(plan, _diagnostic(), gate="portfolio_risk", requested_profile=request)


@pytest.mark.parametrize("value", [None, 0, -1, True, float("inf"), float("nan")])
def test_missing_or_invalid_registered_mc_capital_is_not_filled_from_request(value):
    plan = {"execution": {"portfolio_initial_equity_usd": value}}
    assert "registered_plan.execution.portfolio_initial_equity_usd:missing_or_invalid" in (
        economic.economic_blockers(plan, _diagnostic(), gate="monte_carlo"))


@pytest.fixture
def native_parent(tmp_path, monkeypatch):
    def publish(path, payload):
        return runner._publish_json_artifact(tmp_path, path, payload)

    diagnostic = _diagnostic()
    refs = {key: publish("inputs/" + key + ".json", value) for key, value in {
        "execution": {}, "ledger": {"rows": []}, "portfolio_diagnostic": diagnostic,
        "decision_trace": {},
    }.items()}
    receipt = {"trial_id": "one", "receipt_hash": "d" * 64}
    result_ref = publish("inputs/result.json", {"execution_artifacts": refs})
    plan = {"candidate_id": "LONG_FROZEN_CORE_69K", "candidate_version": "long_69k_registered_raw_v1",
        "experiment_id": "economic_test", "execution": {}, "strategy_identity": {"identity_hash": "a" * 64}}
    registration = {"plan": plan, "registration_hash": "b" * 64}
    source = {"experiment_id": plan["experiment_id"], "candidate_id": plan["candidate_id"],
        "candidate_version": plan["candidate_version"], "registration": {"path": "registration", "sha256": "c" * 64},
        "trial_execution_seal_hash": "e" * 64, "selected_trial_id": "one",
        "trials": [{"trial_id": "one", "receipt": receipt, "artifact": result_ref}],
        "metrics": {"evaluation": {"net_bps": 123}},
        "artifacts": {"ledger": refs["ledger"]},
        "checks": {"portfolio_risk": {"status": "NOT_VALIDATED", "reason": "unexecuted"},
                   "monte_carlo": {"status": "NOT_VALIDATED", "reason": "unexecuted"},
                   "walk_forward": {"status": "PASS", "evidence": {"path": "WF", "sha256": "f" * 64}}}}
    source_ref = publish("inputs/report.json", source)
    monkeypatch.setattr(gov, "validate_report", lambda obj, root: {
        "report_hash": gov.digest(obj), "selected_trial_id": "one", "status": "REPORT_CONTRACT_PASS"})
    monkeypatch.setattr(runner, "_canonical_registration", lambda *args: registration)
    monkeypatch.setattr(gov, "validate_registered_trial_result", lambda *args: None)
    monkeypatch.setattr(gov, "_registered_portfolio_snapshot_inputs", lambda *args: {})
    calls = []

    def calculate(*args, **kwargs):
        calls.append((args, kwargs))
        return copy.deepcopy(diagnostic)

    monkeypatch.setattr(economic, "build_registered_portfolio_execution_evidence", calculate)
    return source_ref, source, refs, calls


@pytest.mark.parametrize("gate", ["portfolio_risk", "monte_carlo"])
def test_native_attempt_calls_existing_calculation_and_preserves_other_gates(tmp_path, native_parent, gate):
    ref, parent, refs, calls = native_parent
    before = (tmp_path / ref["path"]).read_bytes()
    output = economic.publish_native_economic_attempt(tmp_path, ref, gate=gate)
    report = gov._read_verified_json(tmp_path, output["report_artifact"])
    evidence = gov._read_verified_json(tmp_path, report["checks"][gate]["evidence"])
    assert len(calls) == 1
    assert calls[0][1]["ledger_artifact_ref"] == refs["ledger"]
    assert (tmp_path / ref["path"]).read_bytes() == before
    assert report["metrics"] == parent["metrics"]
    assert report["gate_evidence_update"]["parent_report"] == ref
    assert {k: v for k, v in report["checks"].items() if k != gate} == {
        k: v for k, v in parent["checks"].items() if k != gate}
    assert evidence["status"] == "NOT_VALIDATED"
    assert evidence["portfolio_prerequisite_calculation_executed"] is True
    assert evidence["economic_metrics"] is None
    assert evidence["requested_profile_applied"] is False
    if gate == "monte_carlo":
        assert evidence["simulation_runs_completed"] == 0
    assert economic.publish_native_economic_attempt(tmp_path, ref, gate=gate) == output


def test_native_attempt_rejects_recomputed_diagnostic_mismatch(tmp_path, native_parent, monkeypatch):
    ref, _, _, _ = native_parent
    monkeypatch.setattr(economic, "build_registered_portfolio_execution_evidence", lambda *a, **k: {
        **_diagnostic(), "status": "PASS"})
    with pytest.raises(ValueError, match="differs from selected"):
        economic.publish_native_economic_attempt(tmp_path, ref, gate="portfolio_risk")


def test_unresolved_profile_reference_must_still_have_valid_content_hash(tmp_path, native_parent):
    ref, _, _, _ = native_parent
    request_ref = runner._publish_json_artifact(tmp_path, "inputs/request.json", {
        "scope": "local_historical_validation_only", "candidate_id": "LONG_FROZEN_CORE_69K",
        "parent_candidate_version": "long_69k_registered_raw_v1"})
    (tmp_path / request_ref["path"]).write_bytes(b'{"sizing": "fabricated"}')
    with pytest.raises(ValueError):
        economic.publish_native_economic_attempt(tmp_path, ref, gate="portfolio_risk", requested_profile_ref=request_ref)


@pytest.mark.parametrize("gate_status", ["PASS", "FAIL"])
def test_diagnostic_cannot_downgrade_measured_gate(tmp_path, native_parent, gate_status):
    _, parent, _, _ = native_parent
    modified = copy.deepcopy(parent)
    modified["checks"]["portfolio_risk"]["status"] = gate_status
    ref = runner._publish_json_artifact(tmp_path, "inputs/measured.json", modified)
    with pytest.raises(ValueError, match="already measured"):
        economic.publish_native_economic_attempt(tmp_path, ref, gate="portfolio_risk")


def test_cli_has_mutually_exclusive_economic_modes(monkeypatch):
    import sys
    from analysis.strategy_factory.registered_trial_reporting import main
    monkeypatch.setattr(sys, "argv", ["reporting", "--portfolio", "--monte-carlo", "request.json"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


@pytest.mark.parametrize("flag,gate", [("--portfolio", "portfolio_risk"), ("--monte-carlo", "monte_carlo")])
def test_cli_routes_hash_bound_request_without_applying_profile(monkeypatch, capsys, flag, gate):
    import sys
    from analysis.strategy_factory import registered_trial_reporting as reporting
    request = {"source_report": {"path": "reports/parent.json", "sha256": "a" * 64},
               "requested_profile": {"path": "plans/draft.json", "sha256": "b" * 64}}
    calls = []
    monkeypatch.setattr(reporting.gov, "read", lambda path: request)
    monkeypatch.setattr(economic, "publish_native_economic_attempt", lambda root, ref, **kw:
        calls.append((root, ref, kw)) or {"status": "NOT_VALIDATED"})
    monkeypatch.setattr(sys, "argv", ["reporting", flag, "request.json"])
    assert reporting.main() == 0
    assert calls == [(reporting.gov.ROOT, request["source_report"],
                      {"gate": gate, "requested_profile_ref": request["requested_profile"]})]
    assert '"status": "NOT_VALIDATED"' in capsys.readouterr().out
