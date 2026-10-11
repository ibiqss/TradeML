"""Controls v3 end to end on the small registered rule fixture: sequential random null + MTM bootstrap."""
import json

import pytest

from tests.test_rule_program_pipeline import ROOT, rule_plan

V3_CODE = ("research/validation/rule_controls.py", "research/validation/financial_portfolio_blocks.py",
           "research/validation/economic_assessment.py", "analysis/strategy_factory/registered_control_replay.py",
           "research/validation/rule_controls_v3.py", "research/validation/portfolio_hypothesis.py")


def _registered(root, **lock):
    from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner
    from analysis.strategy_factory.rule_plan import lock_rule_controls
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    plan = rule_plan(root)
    for relative in V3_CODE:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / relative).read_bytes())
    plan = lock_rule_controls(plan, root, controls_version=3, **lock)
    path = gov.register(plan, root)
    reference = dict(path=path.relative_to(root).as_posix(), sha256=gov.file_hash(path))
    assert runner.run_registered_trial(root, reference, "fixed_rules")["status"] == "RESEARCH_MORE"
    return plan, publish_terminal_report(root, reference)["report_artifact"]


def test_v3_protocol_is_exact_and_has_no_price_path_mc(tmp_path):
    from analysis.strategy_factory.rule_plan import lock_rule_controls
    from research.validation.rule_controls import validate_protocol
    plan = rule_plan(tmp_path)
    for relative in V3_CODE:
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_bytes((ROOT / relative).read_bytes())
    locked = lock_rule_controls(plan, tmp_path, controls_version=3, random_runs=6, batch_runs=3, bootstrap_runs=1000)
    settings = validate_protocol(locked)
    assert settings["schema_version"] == "registered_rule_controls_v3"
    assert not any(case["kind"] == "monte_carlo" for case in settings["cases"])
    assert sum(case["kind"] == "random" for case in settings["cases"]) == 6
    assert {"research/validation/rule_controls_v3.py", "research/validation/portfolio_hypothesis.py"} <= {
        ref["path"] for ref in locked["inputs"] if ref.get("role") == "code"}
    tampered = json.loads(json.dumps(locked))
    tampered["rule_gate_protocol"]["sequential"]["threshold"] = 0.2
    with pytest.raises(ValueError):
        validate_protocol(tampered)


def test_v3_controls_stop_at_a_boundary_and_gates_verify_the_stopping_point(tmp_path):
    from analysis.strategy_factory import research_governance as gov
    from research.validation.rule_controls import execute
    from research.validation.rule_gates import publish as publish_gates
    from research.validation import rule_controls_v3 as v3
    plan, report = _registered(tmp_path, random_runs=6, batch_runs=3, bootstrap_runs=1000)
    assessment = execute(tmp_path, report, workers=1)
    summary = gov._read_verified_json(tmp_path, assessment)
    settings = plan["rule_gate_protocol"]
    fixed = [case for case in settings["cases"] if case["kind"] != "random"]
    runs = summary["random_control"]["runs"]
    assert runs in v3.boundaries(settings["sequential"]) or summary["random_control"]["status"] == "NON_COMPARABLE"
    assert summary["claimed_cases"] == len(fixed) + runs
    base = tmp_path / "analysis/research_protocol/rule_controls" / plan["experiment_id"]
    claims = list(base.rglob("claim.json"))
    assert len(claims) == summary["claimed_cases"]  # nothing beyond the stopping point was claimed
    gated = publish_gates(tmp_path, report, controls_ref=assessment)
    assert gated["validation"]["status"] == "REPORT_CONTRACT_PASS"
    measured = gov._read_verified_json(tmp_path, gated["checks"]["random_p90_beaten"]["evidence"])
    assert measured["measurements"]["decision"]["runs"] == runs
    assert execute(tmp_path, report, workers=1) == assessment  # idempotent restart re-validates


def test_v3_gates_reject_a_claim_beyond_the_stopping_point(tmp_path):
    from analysis.strategy_factory import research_governance as gov
    from research.validation.rule_controls import execute
    from research.validation.rule_gates import publish as publish_gates
    plan, report = _registered(tmp_path, random_runs=6, batch_runs=3, bootstrap_runs=1000)
    assessment = execute(tmp_path, report, workers=1)
    summary = gov._read_verified_json(tmp_path, assessment)
    randoms = [case for case in plan["rule_gate_protocol"]["cases"] if case["kind"] == "random"]
    runs = summary["random_control"]["runs"]
    if runs >= len(randoms):
        pytest.skip("fixture reached the run cap; no unclaimed slot to forge")
    selected = gov._read_verified_json(tmp_path, summary["source_report"])
    forged = (tmp_path / "analysis/research_protocol/rule_controls" / plan["experiment_id"] / summary["binding"]["selected_result"]["sha256"]
              / randoms[runs]["case_id"] / "claim.json")
    forged.parent.mkdir(parents=True, exist_ok=True)
    forged.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="beyond the sequential stopping point"):
        publish_gates(tmp_path, report, controls_ref=assessment)
    assert selected  # parent report stayed authentic


def test_v3_parallel_pool_matches_sequential_run(tmp_path):
    """One persistent pool across sequential batches yields the same outcomes and decision as workers=1."""
    from analysis.strategy_factory import research_governance as gov
    from research.validation.rule_controls import execute
    summaries, results = {}, {}
    for name, workers in (("sequential", 1), ("parallel", 2)):
        root = tmp_path / name
        root.mkdir()
        plan, report = _registered(root, random_runs=6, batch_runs=3, bootstrap_runs=1000)
        summary = gov._read_verified_json(root, execute(root, report, workers=workers))
        summaries[name] = {k: summary[k] for k in ("claimed_cases", "completed_cases", "errors", "random_control", "bootstrap")}
        results[name] = [{k: v for k, v in gov._read_verified_json(root, ref).items() if k in ("status", "case", "result", "reason")}
                         for ref in summary["outcomes"]]
    assert summaries["parallel"] == summaries["sequential"]
    assert results["parallel"] == results["sequential"]
