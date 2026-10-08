"""Content/provenance regressions from the full pipeline closure review.

Synthetic fixtures are diagnostic only; none of these tests approves alpha.
"""
from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
from analysis.strategy_factory.discovery_contracts import proposal_signature
from analysis.strategy_factory.discovery_controller import run_proposal_only_campaign
from tests.test_discovery_controller import _campaign, _proposal
from tests.test_registered_trial_runner import _registered_long_plan
from tests.test_research_governance_v2 import _plan


@pytest.fixture(scope="module")
def native_trial(tmp_path_factory):
    root = tmp_path_factory.mktemp("native_closure")
    plan = _registered_long_plan(root)
    path = gov.register(plan, root)
    ref = {"path": path.relative_to(root).as_posix(), "sha256": gov.file_hash(path)}
    trial = runner.run_registered_trial(root, ref, plan["trial_specs"][0]["trial_id"])
    assert trial["status"] == "RESEARCH_MORE", trial
    result = gov._read_verified_json(root, trial["result_artifact"])
    gov.validate_registered_trial_result(root, result, trial["receipt"], plan)
    return root, plan, ref, trial, result


@pytest.mark.parametrize("candidate_index", [1, 2])
def test_short_causal_prefix_rebuilds_raw_no_model_warmup_without_fabricating_folds(tmp_path, candidate_index):
    import pandas as pd
    from research.execution.registered_inputs import verify_registered_inputs
    from research.execution.short_inputs import (
        prepare_registered_short_inputs, prepare_registered_short_prefix_inputs,
        SHORT_CANDIDATE_VERSION,
    )
    from research.strategies.identities import IDS
    from research.validation.causality import _PrefixInputs
    from analysis.strategy_factory.backtrader_reference_strategy import run_engine
    from tests.test_registered_short_input_adapter import _fixture

    plan, refs, index, _, _ = _fixture(tmp_path,
        (IDS[candidate_index], SHORT_CANDIDATE_VERSION),
        history_bars=400, scope_start_bar=0, scope_bars=200)
    captured = verify_registered_inputs(tmp_path, refs)
    with pytest.raises(ValueError, match="preregistered score_observed_prefix"):
        prepare_registered_short_prefix_inputs(plan, captured)
    plan["execution"] = {"rolling_final_inference_policy": "score_observed_prefix"}
    # Prefix replay cannot make an undersized normal native trial executable.
    with pytest.raises(ValueError, match="no complete rolling"):
        prepare_registered_short_inputs(plan, captured)
    previous = None
    for length in (50, 100, 200):
        local = copy.deepcopy(plan)
        cutoff = index[length - 1] + pd.Timedelta(hours=1)
        local["scope"]["end"] = cutoff.isoformat()
        prepared = prepare_registered_short_prefix_inputs(local, _PrefixInputs(captured._entries, cutoff))
        assert prepared.rolling_evidence == ()
        assert all(len(frame) == length and not frame["setup"].any()
                   for frame in prepared.engine_frames.values())
        actual = run_engine(prepared.engine_frames, **prepared.engine_config)
        assert actual["trades"] == []
        assert len(actual["decisions"]) == length * 3
        if previous is not None:
            for symbol, frame in previous.engine_frames.items():
                assert frame.equals(prepared.engine_frames[symbol].iloc[:len(frame)])
        previous = prepared


def test_native_training_schema_cannot_downgrade_to_unbound_generic_rows(native_trial):
    root, plan, _, trial, result = native_trial
    forged = copy.deepcopy(result)
    observations = gov._read_verified_json(root, result["train_observations_artifact"])
    start = gov.instant(plan["scope"]["start"])
    observations["rows"] = [{
        "event_id": "not-in-engine-ledger", "gross_return_bps": 1e6,
        "fee_bps": 0.0, "slippage_bps": 0.0, "funding_pnl_bps": 0.0,
        "net_bps": 1e6, "signal_available_at": (start + gov.timedelta(hours=1)).isoformat(),
        "outcome_available_at": (start + gov.timedelta(hours=2)).isoformat(),
    }]
    path = root / "generic_downgrade.json"
    path.write_text(json.dumps(observations), encoding="utf-8")
    forged["train_score"] = 1e6
    forged["train_observations_artifact"] = {"path": path.name, "sha256": gov.file_hash(path)}
    with pytest.raises(ValueError, match="native train observations require.*aggregate-cost schema"):
        gov.validate_registered_trial_result(root, forged, trial["receipt"], plan)


def test_empty_train_observations_cannot_hide_eligible_native_engine_trades(tmp_path):
    start = gov.instant("2024-01-01T00:00:00Z")
    end = start + gov.timedelta(days=1)
    payload = {"artifact_kind": "train_observations", "trial_id": "trial", "receipt_hash": "receipt",
               "strategy_identity_hash": "identity", "score_formula": "sum_net_bps",
               "window_start": start.isoformat(), "window_end": end.isoformat(), "rows": []}
    path = tmp_path / "observations.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    ref = {"path": path.name, "sha256": gov.file_hash(path)}
    args = dict(trial_id="trial", receipt_hash="receipt", strategy_identity_hash="identity",
                train_start=start, train_end=end)
    assert gov._validated_train_score(tmp_path, ref, engine_trade_rows=[], **args) == 0.0
    row = {"trade_id": "trade", "signal_time": start.isoformat(),
           "outcome_available_at": (start + gov.timedelta(hours=3)).isoformat(),
           "gross_return_bps": 10.0, "cost_bps": 1.0, "net_return_bps": 9.0,
           "funding_status": "NOT_MODELED"}
    with pytest.raises(ValueError, match="cover the eligible engine trades exactly"):
        gov._validated_train_score(tmp_path, ref, engine_trade_rows=[row], **args)


def test_completed_execution_status_is_not_a_second_scientific_admission_gate(native_trial, monkeypatch):
    root, _, ref, _, _ = native_trial
    published = publish_terminal_report(root, ref)
    report = gov._read_verified_json(root, published["report_artifact"])
    actual = gov.validate_report(report, root)
    assert actual["research_status"] == "RESEARCH_MORE"
    assert "selected_trial_execution_research_more" not in actual["unresolved"]
    assert any(name in actual["unresolved"] for name in gov.CHECKS)
    # Isolate execution/science state separation; this stub is NOT gate proof.
    monkeypatch.setattr(gov, "_validate_report_v1", lambda *a, **k: {
        "status": "REPORT_CONTRACT_PASS", "research_status": "EVIDENCE_REVIEW_REQUIRED", "unresolved": []})
    isolated = gov.validate_report(report, root)
    assert isolated["unresolved"] == []


def test_registration_serialization_failure_leaves_no_partial_immutable_file(tmp_path, monkeypatch):
    plan = _plan(tmp_path)
    target = tmp_path / gov.STORE / plan["experiment_id"] / "registration.json"
    original = gov.json.dumps
    def broken(value, **kwargs):
        if isinstance(value, dict) and value.get("schema_version") == "research_registration_v2":
            raise OSError("injected serialization interruption")
        return original(value, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(gov.json, "dumps", broken)
        with pytest.raises(OSError, match="injected serialization"):
            gov.register(plan, tmp_path)
    assert not target.exists()
    assert gov.register(plan, tmp_path) == target
    before = target.read_bytes()
    assert gov.register(plan, tmp_path) == target
    assert target.read_bytes() == before


def test_concurrent_registration_publishes_one_valid_immutable_identity(tmp_path):
    plan = _plan(tmp_path)
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda _: gov.register(copy.deepcopy(plan), tmp_path), range(4)))
    assert len(set(paths)) == 1
    assert gov.registration(tmp_path, paths[0])["plan"] == plan


def test_duplicate_graph_order_and_names_do_not_consume_new_mechanism_budget(tmp_path):
    first = _proposal()
    first["mechanism_graph"]["nodes"].append({"id": "pressure2", "kind": "feature", "ref": "residual-v1"})
    changed = copy.deepcopy(first)
    changed["mechanism_graph"]["nodes"].reverse()
    changed["proposal_id"] = "proposal-2"
    assert proposal_signature(first) == proposal_signature(changed)
    renamed = copy.deepcopy(changed)
    mapping = {item["id"]: f"renamed-{i}" for i, item in enumerate(renamed["mechanism_graph"]["nodes"])}
    for node in renamed["mechanism_graph"]["nodes"]:
        node["id"] = mapping[node["id"]]
    for edge in renamed["mechanism_graph"]["edges"]:
        edge["from"], edge["to"] = mapping[edge["from"]], mapping[edge["to"]]
    assert proposal_signature(first) == proposal_signature(renamed)
    campaign = _campaign(tmp_path)
    campaign.proposal_root.mkdir(parents=True)
    paths = []
    for proposal in (first, changed):
        path = campaign.proposal_root / (proposal["proposal_id"] + ".json")
        path.write_text(json.dumps(proposal), encoding="utf-8")
        paths.append(path)
    assert run_proposal_only_campaign(paths, campaign, allow_test_root=True)["accepted_count"] == 1


@pytest.fixture(scope="module")
def causality_proof(native_trial):
    from research.validation.causality import recompute_selected_causality
    root, plan, ref, trial, result = native_trial
    selected = {"registration": gov.registration(root, root / ref["path"]),
        "selected_result": result, "selected_result_ref": trial["result_artifact"],
        "selected_result_sha256": trial["result_artifact"]["sha256"], "selected_receipt": trial["receipt"]}
    context = {"plan": plan, "v2_selected_context": selected,
               "registered_ledger_ref": result["execution_artifacts"]["ledger"]}
    return root, context, recompute_selected_causality(root, context)


def test_causality_executes_all_real_prefixes_and_preserves_no_signal_and_blocked_bars(causality_proof):
    _, context, proof = causality_proof
    prefixes = proof["replay"]["prefixes"]
    start, end = context["plan"]["scope"]["start"], context["plan"]["scope"]["end"]
    bars = int((gov.instant(end) - gov.instant(start)).total_seconds() / 3600)
    assert [row["prefix_bars"] for row in prefixes] == list(range(1, bars + 1))
    assert prefixes[-1]["decision_count"] == bars * len(context["plan"]["scope"]["symbols"])


def test_causality_rejects_fabricated_consistent_prefix_masks(causality_proof, monkeypatch):
    from research.validation import causality
    root, context, proof = causality_proof
    path = root / "causality_proof.json"
    path.write_text(json.dumps(proof), encoding="utf-8")
    ref = {"path": path.name, "sha256": gov.file_hash(path)}
    evidence = {key: proof[key] for key in ("candidate_id", "candidate_version", "experiment_id",
        "registration_hash", "strategy_identity_hash", "selected_trial_id", "selected_receipt_hash", "selected_result_sha256")}
    evidence.update(raw_prefix_replay_artifact=ref,
        real_prefix_decisions_checked=sum(row["decision_count"] for row in proof["replay"]["prefixes"]))
    # The exhaustive real replay above supplies this test's fixed calculation
    # oracle; isolate artifact comparison without paying for a third replay.
    monkeypatch.setattr(causality, "recompute_selected_causality", lambda *_: proof)
    causality.validate_raw_causality(evidence, root, context)
    forged = copy.deepcopy(proof)
    forged["replay"]["prefixes"][0]["decision_sha256"] = "0" * 64
    path.write_text(json.dumps(forged), encoding="utf-8")
    evidence["raw_prefix_replay_artifact"] = {"path": path.name, "sha256": gov.file_hash(path)}
    with pytest.raises(ValueError, match="differs from exhaustive trusted"):
        causality.validate_raw_causality(evidence, root, context)


def test_native_profile_hash_and_parameter_domain_reach_research_run_without_admission(tmp_path):
    from analysis.pipeline_contracts import NativeDiagnosticExecutionProfile
    from analysis.strategy_factory.research_orchestrator import build_research_run, build_validation_snapshot, build_shadow_bundle, write_run_outputs
    plan = _registered_long_plan(tmp_path)
    parameters = plan["trial_specs"][0]["parameters"]
    profile = NativeDiagnosticExecutionProfile.from_contract(plan["execution"]["profile_id"], parameters["execution_contract"])
    assert profile.validate() == (True, [])
    assert profile.exit_index_rule == profile.to_dict()["exit_index_rule"] == "entry_index_plus_horizon"
    assert profile.expected_exit_index(0) == 1 + parameters["execution_contract"]["delay"] + parameters["execution_contract"]["horizon"]
    with pytest.raises(TypeError, match="immutable JSON"):
        profile.native_execution_contract["horizon"] = 1000
    path = tmp_path / "native_profile.json"
    path.write_text(json.dumps(profile.to_dict()), encoding="utf-8")
    profile_ref = {"path": path.name, "sha256": gov.file_hash(path), "role": "execution"}
    plan["inputs"].append(profile_ref)
    plan["execution"].update(profile_encoding="registered_native_diagnostic_profile_v1",
        profile_artifact=profile_ref, profile_hash=gov.digest(profile.to_dict()))
    plan["selection"]["parameter_hash"] = gov.digest(parameters)
    plan["strategy_identity"].update(execution_profile_hash=plan["execution"]["profile_hash"], parameter_hash=plan["selection"]["parameter_hash"])
    identity = plan["strategy_identity"]
    identity["identity_hash"] = gov.digest({key: value for key, value in identity.items() if key != "identity_hash"})
    plan["shadow_admission_policy"] = dict(gov.SHADOW_FORWARD_POLICY)
    registered = gov.register(plan, tmp_path)
    ref = {"path": registered.relative_to(tmp_path).as_posix(), "sha256": gov.file_hash(registered)}
    trial = runner.run_registered_trial(tmp_path, ref, plan["trial_specs"][0]["trial_id"])
    assert trial["status"] == "RESEARCH_MORE", trial
    published = publish_terminal_report(tmp_path, ref)
    report_ref = published["report_artifact"]
    report = gov._read_verified_json(tmp_path, report_ref)
    validation = gov.validate_report(report, tmp_path)
    assert "fresh_untouched_holdout_missing" in validation["caveats"]
    assert "fresh_untouched_holdout_missing" not in validation["unresolved"]
    assert "full_strategy_risk_policy_missing" in validation["unresolved"]
    run, manifest = build_research_run(root=tmp_path, candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
        blueprint_path=plan["blueprint"]["path"], report_paths=[], ledger_paths=[report["artifacts"]["ledger"]["path"]],
        data_snapshot_id="synthetic-market", context_snapshot_id="synthetic-context", execution_profile=profile,
        parameters=parameters, scope=plan["scope"], protocol_report_path=report_ref["path"])
    snapshot = build_validation_snapshot(run, {}, {}, contract_ok=True, safety_ok=True)
    assert snapshot.shadow_observation_allowed is False
    assert snapshot.gates["full_strategy_risk_policy_missing"]["status"] == "NOT_VALIDATED"
    bundle = build_shadow_bundle(run, snapshot, execution_profile=profile,
        symbols=plan["scope"]["symbols"], sleeve="test", side="LONG", timeframe="1h", strategy_parameters=parameters)
    assert bundle.status == "SHADOW_PAUSED"
    outputs = write_run_outputs(tmp_path, run, manifest, snapshot, bundle)
    assert not (tmp_path / "analysis/runs/latest_shadow_bundle.json").exists()
    assert write_run_outputs(tmp_path, run, manifest, snapshot, bundle) == outputs
    from live_trading.core.shadow_bundle import load_shadow_bundle, ShadowBundleError
    with pytest.raises(ShadowBundleError, match="native diagnostic profile cannot be consumed by runtime"):
        load_shadow_bundle(outputs["bundle"], root=tmp_path, require_unfrozen=False)


def test_shadow_forward_policy_cannot_relax_historical_checks(tmp_path):
    plan = _plan(tmp_path)
    plan["shadow_admission_policy"] = dict(gov.SHADOW_FORWARD_POLICY, historical_checks="contract_only")
    with pytest.raises(ValueError, match="unsupported preregistered shadow admission policy"):
        gov.register(plan, tmp_path)


def test_native_profile_json_roundtrip_and_cost_binding():
    from dataclasses import replace
    from analysis.pipeline_contracts import NativeDiagnosticExecutionProfile
    contract = {"side": "LONG", "horizon": 10, "delay": 0, "exit_mode": "next_open",
        "funding_model": "excluded_raw_diagnostic", "fee_bps_per_side": 5.0,
        "slippage_bps_per_side": 5.0, "extensions": {"conditions": [{"field": "close", "op": "lt", "value": 1.0}]}}
    profile = NativeDiagnosticExecutionProfile.from_contract("native", contract)
    assert profile.to_dict() == json.loads(json.dumps(profile.to_dict()))
    assert profile.to_dict()["native_execution_contract"] == contract
    assert profile.validate() == (True, [])
    assert "native_diagnostic_execution_contract_mismatch" in replace(profile, fee_bps_per_side=4).validate()[1]
    assert "native_exit_index_rule_not_supported" in replace(profile, exit_index_rule="entry_index_plus_horizon_minus_1").validate()[1]


def test_graph_capability_budget_does_not_abort_other_intake(tmp_path):
    first = _proposal()
    unsupported = copy.deepcopy(first)
    unsupported["proposal_id"] = "oversized"
    unsupported["mechanism_graph"]["nodes"] += [
        {"id": f"copy-{i}", "kind": "feature", "ref": "residual-v1"} for i in range(9)]
    campaign = _campaign(tmp_path)
    campaign.proposal_root.mkdir(parents=True)
    paths = []
    for proposal in (unsupported, first):
        path = campaign.proposal_root / (proposal["proposal_id"] + ".json")
        path.write_text(json.dumps(proposal), encoding="utf-8")
        paths.append(path)
    result = run_proposal_only_campaign(paths, campaign, allow_test_root=True)
    assert result["accepted_count"] == 1
    assert any("CAPABILITY_REQUIRED" in error for error in result["results"][0]["errors"])


@pytest.mark.parametrize("change,reason", [
    ("duplicate", "mechanism_graph_node_ids_not_unique"),
    ("unknown_edge", "mechanism_graph_edge_endpoints_invalid"),
])
def test_graph_signature_cannot_hide_invalid_node_identity(change, reason):
    from analysis.strategy_factory.discovery_contracts import validate_discovery_proposal
    proposal = _proposal()
    assert validate_discovery_proposal(proposal).valid
    if change == "duplicate":
        proposal["mechanism_graph"]["nodes"][1]["id"] = proposal["mechanism_graph"]["nodes"][0]["id"]
    else:
        proposal["mechanism_graph"]["edges"][0]["from"] = "unknown"
    assert reason in validate_discovery_proposal(proposal).errors


def test_cost_stress_binds_actual_native_output_without_preregistering_future_ledger(native_trial):
    from research.validation.costs import _selected_native_cost_rows
    root, plan, _, trial, result = native_trial
    ledger_ref = result["execution_artifacts"]["ledger"]
    assert not any(ref["path"] == ledger_ref["path"] for ref in plan["inputs"])
    selected = {"selected_result": result, "selected_result_ref": trial["result_artifact"],
        "selected_result_sha256": trial["result_artifact"]["sha256"], "selected_receipt": trial["receipt"]}
    rows = _selected_native_cost_rows(root, plan, selected, ledger_ref, {"format": "registered_native_ledger_v1"})
    assert rows == gov._read_verified_json(root, ledger_ref)["rows"]
    with pytest.raises(ValueError, match="not the selected execution output ledger"):
        _selected_native_cost_rows(root, plan, selected, plan["baseline"], {"format": "registered_native_ledger_v1"})
    with pytest.raises(ValueError, match="requires the native output-ledger selector"):
        _selected_native_cost_rows(root, plan, selected, ledger_ref, {"format": "canonical_validation"})
    with pytest.raises(ValueError, match="selected result provenance mismatch"):
        _selected_native_cost_rows(root, plan, dict(selected, selected_result_sha256="0" * 64), ledger_ref,
            {"format": "registered_native_ledger_v1"})


def test_causality_unknown_source_clock_cannot_be_promoted_by_successor(tmp_path):
    from research.validation.causality import publish_causality_successor
    plan = _registered_long_plan(tmp_path, observed_ohlcv_availability=False)
    plan["input_time_policy"]["unknown_ohlcv_availability"] = "bar_close_assumed_diagnostic_only"
    path = gov.register(plan, tmp_path)
    ref = {"path": path.relative_to(tmp_path).as_posix(), "sha256": gov.file_hash(path)}
    trial = runner.run_registered_trial(tmp_path, ref, plan["trial_specs"][0]["trial_id"])
    assert trial["status"] == "RESEARCH_MORE", trial
    parent_ref = publish_terminal_report(tmp_path, ref)["report_artifact"]
    original = (tmp_path / parent_ref["path"]).read_bytes()
    parent = gov._read_verified_json(tmp_path, parent_ref)
    published = publish_causality_successor(tmp_path, parent_ref)
    child = gov._read_verified_json(tmp_path, published["report_artifact"])
    assert published["causality_status"] == "NOT_VALIDATED"
    assert "observed source availability" in child["checks"]["causality"]["reason"]
    assert child["gate_evidence_update"]["parent_report"] == parent_ref
    assert {k: v for k, v in child["checks"].items() if k != "causality"} == {
        k: v for k, v in parent["checks"].items() if k != "causality"}
    assert (tmp_path / parent_ref["path"]).read_bytes() == original
    assert published["validation"]["status"] == "REPORT_CONTRACT_PASS"


@pytest.mark.parametrize("capital", [100.0, 1000.0])
def test_drawdown_bps_does_not_treat_dollars_as_basis_points(capital):
    points = [{"equity": capital}, {"equity": capital - 5.0}, {"equity": capital}]
    assert gov._drawdown_in_initial_equity_bps(points, capital) == pytest.approx(5 / capital * 10000)
    basis_points = [{"equity_bps": 0.0}, {"equity_bps": -5 / capital * 10000}, {"equity_bps": 0.0}]
    assert gov._drawdown_in_initial_equity_bps(basis_points, capital) == pytest.approx(5 / capital * 10000)

