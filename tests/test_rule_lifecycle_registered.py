"""Synthetic v8 central registration/report lineage, not a CORE market trial."""
import copy
import json

import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.rule_plan import bind_rule_plan
from research.execution.rule_execution import LIFECYCLE_SOURCES, validate_rule_plan
from tests.test_rule_program_pipeline import ROOT, rule_plan, frame
from tests.test_rule_lifecycle_program import staged_program
from tests.test_rule_lifecycle import policy
from analysis.pipeline_contracts import canonical_hash


def single_wallet_portfolio_plan(root, *, opt_in=True):
    plan = fixture_plan(root)
    child = json.loads((root/"program_v3.json").read_text(encoding="utf-8"))
    basket = {key:copy.deepcopy(child[key]) for key in ("timeframe","fields","context","entry","exit","lifecycle")}
    basket["lifecycle"]["checkpoint_extension"] = None
    basket["lifecycle"]["checkpoint_features"] = {}
    basket.update(schema_version="tradebotu_rule_portfolio_v3",side="MIXED",
        components=[dict(component_id="sol",candidate_id="SYNTHETIC_SINGLE_SOL",candidate_version="v1",symbols=["SOL"],
            program=child,program_hash=canonical_hash(child))],component_priority=["sol"],
        conflict_policy="registered_component_priority_one_net_position")
    path = root/"basket_v3.json"
    path.write_text(json.dumps(basket),encoding="utf-8")
    if opt_in: plan["execution"]["portfolio_wallet_policy"] = "explicit_single_position_v1_compatibility"
    return bind_rule_plan(plan,root,dict(path=path.name,sha256=gov.file_hash(path)),plan["execution"]["profile_artifact"])


def test_single_wallet_portfolio_requires_explicit_policy_and_hash_bound_ownership(tmp_path):
    from analysis.strategy_factory.rule_plan import preflight
    from research.execution.rule_execution import prepare, run_raw
    from research.execution.registered_inputs import verify_registered_inputs
    plan = single_wallet_portfolio_plan(tmp_path)
    validate_rule_plan(plan,tmp_path)
    bound = plan["trial_specs"][0]["parameters"]["portfolio_wallet_contract"]
    assert bound["max_positions"] == bound["max_positions_per_symbol"] == 1
    assert bound["aggregate_open_stop_risk"] == "not_in_v1_profile"
    assert bound["economic_profile_hash"] == canonical_hash(plan["trial_specs"][0]["parameters"]["economic_profile"])
    summary = preflight(plan,tmp_path)
    assert not summary["conditional_funded_runtime_replay"]
    assert summary["exchange_fill_execution_capability"] == "HOURLY_ADVERSE_RANGE_DIAGNOSTIC_ONLY"
    program,raw,clocks,marks,events,rules,_ = prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))
    result,_,_ = run_raw(program,raw,clocks,marks,events,plan["trial_specs"][0]["parameters"]["economic_profile"],rules,
        portfolio_wallet_policy=plan["execution"]["portfolio_wallet_policy"])
    assert result["trades"]
    assert max(row["positions"] for row in result["wallet_timeline"]) <= 1
    for policy_value in (None,"implicit_v2_upgrade","explicit_single_position_v1_compatibility_typo"):
        bad = copy.deepcopy(plan)
        if policy_value is None: bad["execution"].pop("portfolio_wallet_policy")
        else: bad["execution"]["portfolio_wallet_policy"] = policy_value
        with pytest.raises(ValueError): validate_rule_plan(bad,tmp_path)


def test_scalar_cannot_use_portfolio_compatibility_flag(tmp_path):
    plan = fixture_plan(tmp_path)
    plan["execution"]["portfolio_wallet_policy"] = "explicit_single_position_v1_compatibility"
    with pytest.raises(ValueError,match="scalar program"): validate_rule_plan(plan,tmp_path)


def test_explicit_single_wallet_worker_report_and_raw_controls_keep_same_contract(tmp_path):
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    from research.validation.rule_controls import protocol,run_case
    from research.validation.rule_evidence import publish as independent
    plan = single_wallet_portfolio_plan(tmp_path)
    path = gov.register(plan,tmp_path)
    registration = dict(path=path.relative_to(tmp_path).as_posix(),sha256=gov.file_hash(path))
    outcome = runner.run_registered_trial(tmp_path,registration,"fixed_rules")
    native = gov._read_verified_json(tmp_path,outcome["result_artifact"])
    assert outcome["status"] == "RESEARCH_MORE",native["reason"]
    gov.validate_registered_trial_result(tmp_path,native,outcome["receipt"],plan)
    report = publish_terminal_report(tmp_path,registration)
    assert report["validation"]["status"] == "REPORT_CONTRACT_PASS"
    evidence = independent(tmp_path,report["report_artifact"])
    assert evidence["status"] == "PASS",evidence
    # Software-only counterfactual fixtures: no real control claims/results,
    # and reduced synthetic runs can never establish MC/random gate success.
    controls = copy.deepcopy(plan)
    controls["rule_gate_protocol"] = protocol(controls,random_runs=1,monte_carlo_runs=1)
    prepared = prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))
    kinds = set()
    for case in controls["rule_gate_protocol"]["cases"]:
        if case["kind"] in kinds: continue
        kinds.add(case["kind"])
        result = run_case(controls,prepared,case)
        assert result["scientific_status"] == "NOT_VALIDATED"
        assert result["metrics"]["lifecycle_status"] == "COMPARABLE"
    assert kinds == {"baseline","forward","timing","stress","random","monte_carlo"}


def fixture_plan(root):
    plan = rule_plan(root,name="SYNTHETIC_REGISTERED_LIFECYCLE")
    for path in LIFECYCLE_SOURCES:
        target = root/path
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/path).read_bytes())
    selected = staged_program()
    selected["lifecycle"].update(loss_pause=policy(),checkpoint_extension=dict(
        schema_version="closed_checkpoint_extension_v1",checkpoint_bars=3,horizon_bars=6,
        conditions=[dict(feature="rank",op="ge",threshold=.5)]),checkpoint_features=dict(rank=dict(feature="rank")))
    path = root/"program_v3.json"
    path.write_text(json.dumps(selected,allow_nan=False),encoding="utf-8")
    plan["candidate_version"] = "registered_lifecycle_software_v1"
    plan["split"]["purge_bars"] = 7
    plan["execution"]["study_window"] = dict(schema_version="closed_lifecycle_study_v1",signal_end=frame(216).index[180].isoformat())
    return bind_rule_plan(plan,root,dict(path=path.name,sha256=gov.file_hash(path)),plan["execution"]["profile_artifact"])


def test_v8_claim_worker_codec_independent_and_causality_share_one_registered_report(tmp_path):
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.rule_evidence import publish as independent
    from research.validation.rule_gates import publish as gates
    plan = fixture_plan(tmp_path)
    assert plan["execution"]["adapter_version"] == "rule_program_economic_v8"
    assert plan["execution"]["max_label_horizon_bars"] == 7
    assert set(plan["trial_specs"][0]["parameters"]["lifecycle_source_hashes"]) == LIFECYCLE_SOURCES
    registration_path = gov.register(plan,tmp_path)
    registration = dict(path=registration_path.relative_to(tmp_path).as_posix(),sha256=gov.file_hash(registration_path))
    outcome = runner.run_registered_trial(tmp_path,registration,"fixed_rules")
    result = gov._read_verified_json(tmp_path,outcome["result_artifact"])
    assert outcome["status"] == "RESEARCH_MORE",result["reason"]
    gov.validate_registered_trial_result(tmp_path,result,outcome["receipt"],plan)
    execution = gov._read_verified_json(tmp_path,result["execution_artifacts"]["execution"])
    engine = execution["economic_engine_result"]
    assert engine["checkpoint_decisions"] and engine["closed_outcomes"]
    assert all(row["bars_held"] == 6 for row in engine["trades"])
    assert not any(engine["unfinished"].values())
    report = publish_terminal_report(tmp_path,registration)
    proof = independent(tmp_path,report["report_artifact"])
    assert proof["status"] == "PASS",proof
    report_data = gov._read_verified_json(tmp_path,proof["report_artifact"])
    evidence = gov._read_verified_json(tmp_path,report_data["checks"]["independent_signal"]["evidence"])
    comparison = gov._read_verified_json(tmp_path,evidence["comparison_artifact"])
    assert comparison["compared_checkpoint_bars"] == 216 and comparison["mismatches"] == 0
    final = gates(tmp_path,proof["report_artifact"])
    assert final["validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert final["checks"]["causality"]["status"] == "PASS"
    assert final["checks"]["causality"]["evidence"]
    causal = gov._read_verified_json(tmp_path,final["checks"]["causality"]["evidence"])
    assert causal["measurements"]["funded_lifecycle"]["mismatches"] == 0
    assert final["checks"]["data_coverage"]["status"] == "NOT_VALIDATED"
    assert final["checks"]["portfolio_risk"]["status"] != "PASS"
    assert final["validation"]["research_status"] != "PASS"
    assert runner.run_registered_trial(tmp_path,registration,"fixed_rules")["receipt"] == outcome["receipt"]


@pytest.mark.parametrize("defect",["closure","parameter_sources","runoff"])
def test_v8_missing_source_binding_or_extended_runoff_rejected_before_registration(tmp_path,defect):
    plan = fixture_plan(tmp_path)
    bad = copy.deepcopy(plan)
    if defect == "closure":
        bad["inputs"] = [ref for ref in bad["inputs"] if ref["path"] != "research/execution/rule_lifecycle.py"]
    elif defect == "parameter_sources":
        bad["trial_specs"][0]["parameters"]["lifecycle_source_hashes"]["research/execution/rule_lifecycle.py"] = "f"*64
    else: bad["execution"]["max_label_horizon_bars"] = 4
    with pytest.raises(ValueError): validate_rule_plan(bad,tmp_path)
