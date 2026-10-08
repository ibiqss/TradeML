"""Regression for the AS9 portfolio NaN/null defect. No market trial retry."""
import json
import sqlite3
from hashlib import sha256

import pandas as pd
import pytest

from analysis.pipeline_contracts import canonical_hash
from research.strategies.rule_program import evaluate_program, component_records
from tests.test_rule_mixed_portfolio import mixed_program, raw_inputs, registered_mixed


def no_signal_definition(*, blocked=False):
    selected = mixed_program()
    for child in selected["components"]:
        if blocked:
            child["program"]["confirmation"] = dict(left=dict(op="lag", arg=dict(field="close"), bars=100),
                op="gt", right=dict(value=99.))
        else:
            child["program"]["setup"]["right"]["value"] = 1000.
        child["program_hash"] = canonical_hash(child["program"])
    return selected


@pytest.mark.parametrize("blocked", [False, True])
def test_full_no_selection_mask_is_explicit_none_in_strict_json_and_components(blocked):
    raw, clocks, _, _, _ = raw_inputs()
    selected = no_signal_definition(blocked=blocked)
    for symbol, frame in raw.items():
        result = evaluate_program(selected, frame, observed_available_at=clocks[symbol], symbol=symbol)
        assert not result.setup.any()
        assert all(value is None for value in result.selected_component)
        assert bool(result.eligible.all()) != blocked
        rows = [dict(bar_open=stamp.isoformat(), selected_component=result.selected_component.loc[stamp],
                     component_decisions=component_records(result, stamp)) for stamp in frame.index]
        json.dumps(rows, allow_nan=False)
        canonical_hash(rows)
        assert not any(child["selected"] for row in rows for child in row["component_decisions"])


def test_runtime_no_signal_does_not_index_a_nan_component(tmp_path):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from live_trading.strategies.declarative import RuleProgramAdapter
    plan = registered_mixed(tmp_path)
    selected = no_signal_definition()
    target = tmp_path / "no_selection_program.json"
    target.write_text(json.dumps(selected, allow_nan=False), encoding="utf-8")
    plan = bind_rule_plan(plan, tmp_path, dict(path=target.name, sha256=gov.file_hash(target)), plan["execution"]["profile_artifact"])
    parameters = plan["trial_specs"][0]["parameters"]
    bundle = dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"], side="MIXED",
        timeframe="1h", symbols=plan["scope"]["symbols"], component="synthetic_null_regression",
        blueprint_hash=plan["strategy_identity"]["blueprint_hash"], execution_profile=parameters["economic_profile"],
        strategy_parameters=parameters)
    adapter = RuleProgramAdapter(tmp_path, bundle)
    raw, _, _, _, _ = raw_inputs()
    values = raw["ETH"]
    values.attrs["rule_receipt_records"] = tuple(dict(bar_open=t.isoformat(),
        available_at=(t+pd.Timedelta(3600, unit="s")).isoformat(),
        source_hash=sha256(json.dumps([float(row[k]) for k in ("open", "high", "low", "close", "volume")],
                                     separators=(",", ":")).encode()).hexdigest()) for t, row in values.iterrows())
    decision = adapter.analyze_closed(values, "ETHUSDT", decision_at=values.index[-1]+pd.Timedelta(3600, unit="s"))
    assert decision.signal is None
    assert "rule_component" not in decision.metadata
    json.dumps(decision.metadata, allow_nan=False)


@pytest.mark.parametrize("blocked", [False, True])
def test_native_registered_trace_and_separate_oracle_keep_every_null_row(tmp_path, blocked):
    from analysis.strategy_factory import research_governance as gov, registered_trial_runner as runner
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.rule_evidence import publish as independent
    plan = registered_mixed(tmp_path)
    selected = no_signal_definition(blocked=blocked)
    if blocked:
        # No row reaches the rolling warmup in the full 216-bar fixture.
        for child in selected["components"]:
            child["program"]["confirmation"]["left"]["bars"] = 1000
            child["program_hash"] = canonical_hash(child["program"])
    target = tmp_path/"native_no_selection_program.json"
    target.write_text(json.dumps(selected, allow_nan=False), encoding="utf-8")
    plan = bind_rule_plan(plan, tmp_path, dict(path=target.name, sha256=gov.file_hash(target)), plan["execution"]["profile_artifact"])
    registration_path = gov.register(plan, tmp_path)
    registration = dict(path=registration_path.relative_to(tmp_path).as_posix(), sha256=gov.file_hash(registration_path))
    outcome = runner.run_registered_trial(tmp_path, registration, "fixed_rules")
    result = gov._read_verified_json(tmp_path, outcome["result_artifact"])
    assert outcome["status"] == "RESEARCH_MORE", result["reason"]
    trace = gov._read_verified_json(tmp_path, result["execution_artifacts"]["decision_trace"])
    assert len(trace["rows"]) == 648
    assert all(row["selected_component"] is None and not row["source_setup"] for row in trace["rows"])
    assert all(row["record"]["decision"] == ("BLOCKED" if blocked else "NO_SIGNAL") for row in trace["rows"])
    json.dumps(trace, allow_nan=False)
    assert not gov._read_verified_json(tmp_path, result["execution_artifacts"]["ledger"])["rows"]
    report = publish_terminal_report(tmp_path, registration)
    proof = independent(tmp_path, report["report_artifact"])
    assert proof["status"] == "PASS"
    repeated = runner.run_registered_trial(tmp_path, registration, "fixed_rules")
    assert repeated["receipt"]["receipt_hash"] == outcome["receipt"]["receipt_hash"]


@pytest.mark.parametrize("blocked", [False, True])
def test_observer_restart_persists_full_null_decisions_without_duplicate_events(tmp_path, blocked):
    from live_trading.core.rule_observer import RuleEconomicObserver
    raw, clocks, marks, profile, rules = raw_inputs(observed=True)
    observer = RuleEconomicObserver(tmp_path/"observer", program=no_signal_definition(blocked=blocked), profile=profile,
        strategy_identity_hash="e"*64, history_origin=raw["SOL"].index[0].isoformat(),
        observation_start=raw["SOL"].index[0].isoformat())
    boundary = raw["SOL"].index[-1]+pd.Timedelta(3600, unit="s")
    first = observer.advance(raw, clocks, marks, [], decision_at=boundary, exchange_rules=rules)
    repeated = observer.advance(raw, clocks, marks, [], decision_at=boundary, exchange_rules=rules)
    assert first["closed_trades"] == 0 and repeated["newly_published_trades"] == 0
    snapshot = observer.snapshot(tmp_path/"snapshot.sqlite3")
    with sqlite3.connect(snapshot) as db:
        rows = [json.loads(record[0]) for record in db.execute("SELECT body FROM lifecycle_events WHERE kind='decision'")]
    assert len(rows) == sum(len(frame) for frame in raw.values())
    assert all(row["selected_component"] is None for row in rows)
    json.dumps(rows, allow_nan=False)
