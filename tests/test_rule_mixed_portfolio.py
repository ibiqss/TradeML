"""Independent raw programs, mixed direction and one funded wallet."""
import copy
import json
import sqlite3

import pandas as pd
import pytest

from analysis.pipeline_contracts import canonical_hash
from research.strategies.rule_program import PORTFOLIO_SCHEMA, validate_program, execution_frames, evaluate_program, component_records
from research.execution.rule_execution import run_raw, engine_config
from research.execution.economic_backtrader import run_economic_engine
from tests.test_rule_multi_position import basket, SYMBOLS, registered_basket
from tests.test_rule_program_pipeline import program


def mixed_program(*, opposing=False):
    definitions = [("sol_long","SOL","LONG"),("eth_short","ETH","SHORT"),("btc_long","BTC","LONG")]
    if opposing: definitions.insert(0,("sol_short","SOL","SHORT"))
    components = []
    for identifier,symbol,side in definitions:
        child = program(side)
        components.append(dict(component_id=identifier,candidate_id="SYNTHETIC_"+identifier,candidate_version="rules_v1",
            symbols=[symbol],program=child,program_hash=canonical_hash(child)))
    first = components[0]["program"]
    return dict(schema_version=PORTFOLIO_SCHEMA,side="MIXED",timeframe="1h",fields=first["fields"],
        entry=copy.deepcopy(first["entry"]),exit=copy.deepcopy(first["exit"]),components=components,
        component_priority=[c["component_id"] for c in components],conflict_policy="registered_component_priority_one_net_position")


def raw_inputs(observed=False,n=16):
    frames,marks,profile,rules = basket(observed=observed,n=n)
    raw = {s:f[["open","high","low","close","volume"]].copy() for s,f in frames.items()}
    clocks = {s:pd.Series(f.index+pd.Timedelta(hours=1),index=f.index) for s,f in raw.items()}
    return raw,clocks,marks,profile,rules


@pytest.mark.parametrize("observed",[False,True])
def test_mixed_raw_rules_reconcile_signed_pnl_and_funding(observed):
    raw,clocks,marks,p,rules = raw_inputs(observed)
    t = raw["SOL"].index[2]+pd.Timedelta(milliseconds=3)
    events = [dict(symbol=s,timestamp=t,funding_rate=.001,mark_price=100.) for s in SYMBOLS]
    result,_,_ = run_raw(mixed_program(),raw,clocks,marks,events,p,rules,signal_end=raw["SOL"].index[2])
    assert len(result["trades"]) == 3
    for row in result["trades"]:
        assert row["side"] == ("SHORT" if row["symbol"] == "ETH" else "LONG")
        assert row["component_id"] == row["symbol"].lower()+"_"+row["side"].lower()
        assert row["component_program_hash"] == canonical_hash(program(row["side"]))
        expected = (1 if row["side"] == "LONG" else -1)*(row["exit_price"]/row["entry_price"]-1)*10000
        assert row["gross_return_bps"] == pytest.approx(expected)
        assert (row["funding_pnl_usdt"] > 0) == (row["side"] == "SHORT")
    assert result["final_cash_usdt"] == pytest.approx(200+sum(r["net_pnl_usdt"] for r in result["trades"]))
    assert max(r["positions"] for r in result["wallet_timeline"]) == 3
    assert not any(result["unfinished"].values())
    if observed:
        assert all("component_id" in row for row in result["execution_realism"]["fill_events"])


def test_same_symbol_conflict_retains_both_masks_and_only_executes_priority_winner():
    raw,clocks,marks,p,rules = raw_inputs()
    definition = mixed_program(opposing=True)
    result,frames,decisions = run_raw(definition,raw,clocks,marks,[],p,rules,signal_end=raw["SOL"].index[2])
    records = component_records(decisions["SOL"],raw["SOL"].index[0])
    assert [r["source_setup"] for r in records] == [True,True]
    assert records[1]["suppression"] == "component_priority_conflict"
    assert next(r for r in result["trades"] if r["symbol"] == "SOL")["side"] == "SHORT"
    definition["components"].reverse()
    again,_,_ = run_raw(definition,dict(reversed(list(raw.items()))),clocks,marks,[],p,rules,signal_end=raw["SOL"].index[2])
    def strip(value):
        value = copy.deepcopy(value)
        # Different serialized program bytes have a different identity even
        # when their explicitly locked priority yields identical execution.
        value.pop("economic_input_hash")
        for row in value["trades"]: row.pop("entry_ref",None)
        return value
    assert strip(again) == strip(result)


@pytest.mark.parametrize("change",[
    lambda p:p["components"][0]["program"].update(side="SHORT"),
    lambda p:p["component_priority"].append(p["component_priority"][0]),
    lambda p:p["components"].append(copy.deepcopy(p["components"][0])),
    lambda p:p.update(conflict_policy="choose_best_future_pnl"),
])
def test_malformed_identity_hash_priority_or_future_selection_rejected(change):
    definition=mixed_program()
    change(definition)
    with pytest.raises(ValueError): validate_program(definition)


def test_clock_change_is_not_silently_applied_to_existing_component():
    definition=mixed_program()
    definition["components"][0]["program"]["exit"]["horizon_bars"] += 1
    definition["components"][0]["program_hash"] = canonical_hash(definition["components"][0]["program"])
    with pytest.raises(ValueError,match="clock/exit"): validate_program(definition)


def test_missing_component_data_blocks_portfolio_without_hiding_other_signal():
    raw,clocks,_,_,_ = raw_inputs()
    definition=mixed_program(opposing=True)
    child=definition["components"][0]["program"]
    child["confirmation"] = dict(left=dict(op="lag",arg=dict(field="close"),bars=2),op="gt",right=dict(value=99.))
    definition["components"][0]["program_hash"]=canonical_hash(child)
    decision=evaluate_program(definition,raw["SOL"],observed_available_at=clocks["SOL"],symbol="SOL")
    records=component_records(decision,raw["SOL"].index[0])
    assert not decision.eligible.iloc[0]
    assert records[1]["source_setup"]
    assert records[1]["suppression"] == "portfolio_required_data_unavailable"


@pytest.mark.parametrize("observed",[False,True])
def test_mixed_funding_stress_increases_debits_never_credits(observed):
    raw,clocks,marks,p,rules=raw_inputs(observed)
    frames,_=execution_frames(mixed_program(),raw,observed_clocks=clocks)
    for frame in frames.values(): frame.loc[frame.index[1:],"setup"]=False
    events=[dict(symbol=s,timestamp=raw[s].index[2]+pd.Timedelta(milliseconds=3),funding_rate=.001,mark_price=100.) for s in SYMBOLS]
    config=engine_config(mixed_program(),p)
    base=run_economic_engine(frames,marks,events,p,exchange_rules=rules,**config)
    stressed=run_economic_engine(frames,marks,events,p,exchange_rules=rules,funding_debit_multiplier=2.,**config)
    first={r["symbol"]:r["amount_usdt"] for r in base["funding_cash_events"]}
    second={r["symbol"]:r["amount_usdt"] for r in stressed["funding_cash_events"]}
    assert second["ETH"] == pytest.approx(first["ETH"])
    assert second["SOL"] == pytest.approx(2*first["SOL"])


def test_mixed_engine_requires_direction_owner_and_hashes_it():
    raw,clocks,marks,p,rules=raw_inputs()
    definition=mixed_program()
    frames,_=execution_frames(definition,raw,observed_clocks=clocks)
    for f in frames.values(): f.loc[f.index[1:],"setup"]=False
    baseline=run_economic_engine(frames,marks,[],p,**engine_config(definition,p))
    changed=copy.deepcopy(frames)
    changed["ETH"].attrs["signal_policies"][changed["ETH"].index[0].isoformat()]["side"]="LONG"
    again=run_economic_engine(changed,marks,[],p,**engine_config(definition,p))
    assert baseline["economic_input_hash"] != again["economic_input_hash"]
    frames["SOL"].attrs["signal_policies"].clear()
    with pytest.raises(ValueError,match="component owner"):
        run_economic_engine(frames,marks,[],p,**engine_config(definition,p))


@pytest.mark.parametrize("observed",[False,True])
def test_same_symbol_can_switch_direction_only_after_previous_lifecycle_closes(observed):
    raw,clocks,marks,p,rules=raw_inputs(observed)
    definition=mixed_program(opposing=True)
    raw["SOL"]["volume"]=3.
    raw["SOL"].loc[raw["SOL"].index[0],"volume"]=1.
    raw["SOL"].loc[raw["SOL"].index[8],"volume"]=2.
    for component in definition["components"]:
        if component["symbols"] != ["SOL"]: continue
        component["program"]["trigger"]=dict(left=dict(field="volume"),op="eq",right=dict(value=1 if component["program"]["side"] == "LONG" else 2))
        component["program_hash"]=canonical_hash(component["program"])
    result,_,_=run_raw(definition,raw,clocks,marks,[],p,rules,signal_end=raw["SOL"].index[10])
    trades=[r for r in result["trades"] if r["symbol"] == "SOL"]
    assert [r["side"] for r in trades] == ["LONG","SHORT"]
    assert pd.Timestamp(trades[0]["exit_time"]) < pd.Timestamp(trades[1]["entry_time"])
    assert result["broker_cash_match"]


def test_runtime_adapter_selects_actual_direction_and_rejects_component_binding_drift(tmp_path):
    from live_trading.strategies.declarative import RuleProgramAdapter
    from analysis.strategy_factory import research_governance as gov
    from hashlib import sha256
    plan=registered_mixed(tmp_path)
    parameters=plan["trial_specs"][0]["parameters"]
    bundle=dict(candidate_id=plan["candidate_id"],candidate_version=plan["candidate_version"],side="MIXED",timeframe="1h",symbols=SYMBOLS,
        component="synthetic_portfolio",blueprint_hash=plan["strategy_identity"]["blueprint_hash"],execution_profile=parameters["economic_profile"],strategy_parameters=parameters)
    adapter=RuleProgramAdapter(tmp_path,bundle)
    raw,_,_,_,_=raw_inputs()
    values=raw["ETH"]
    values.attrs["rule_receipt_records"]=tuple(dict(bar_open=t.isoformat(),available_at=(t+pd.Timedelta(hours=1)).isoformat(),
        source_hash=sha256(json.dumps([float(row[k]) for k in ("open","high","low","close","volume")],separators=(",",":")).encode()).hexdigest())
        for t,row in values.iterrows())
    decision=adapter.analyze_closed(values,"ETHUSDT",decision_at=values.index[-1]+pd.Timedelta(hours=1))
    assert decision.signal == "SHORT"
    assert decision.metadata["rule_component"]["component_id"] == "eth_short"
    changed=copy.deepcopy(bundle)
    changed["strategy_parameters"]["rule_portfolio"]["components"][0]["side"]="LONG"
    with pytest.raises(ValueError,match="component binding"):
        RuleProgramAdapter(tmp_path,changed)


def test_mixed_portfolio_symbol_scope_cannot_be_silently_widened(tmp_path):
    from analysis.strategy_factory import research_governance as gov
    from research.execution.rule_execution import validate_rule_plan
    plan=registered_mixed(tmp_path)
    plan["scope"]["symbols"].append("XRP")
    with pytest.raises(ValueError,match="symbol coverage"):
        validate_rule_plan(plan,tmp_path)


def registered_mixed(root):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from research.execution.rule_release import create_profile
    plan=registered_basket(root,"LONG")
    definition=mixed_program(opposing=True)
    path=root/"mixed_program.json"
    path.write_text(json.dumps(definition),encoding="utf-8")
    _,_,p,_=basket()
    release=create_profile(p,definition,"mixed_synthetic_v2")
    release_path=root/"mixed_profile.json"
    release_path.write_text(json.dumps(release),encoding="utf-8")
    plan["execution"]["profile_id"]=release["profile_id"]
    plan["candidate_id"]="SYNTHETIC_REGISTERED_PORTFOLIO"
    return bind_rule_plan(plan,root,dict(path=path.name,sha256=gov.file_hash(path)),dict(path=release_path.name,sha256=gov.file_hash(release_path)))


def test_registered_mixed_trial_full_components_independent_evidence_and_gates(tmp_path):
    from analysis.strategy_factory import research_governance as gov,registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.rule_evidence import publish as independent
    from research.validation.rule_gates import publish as gates
    plan=registered_mixed(tmp_path)
    path=gov.register(plan,tmp_path)
    ref=dict(path=path.relative_to(tmp_path).as_posix(),sha256=gov.file_hash(path))
    outcome=runner.run_registered_trial(tmp_path,ref,"fixed_rules")
    result=gov._read_verified_json(tmp_path,outcome["result_artifact"])
    assert outcome["status"] == "RESEARCH_MORE",result["reason"]
    trace=gov._read_verified_json(tmp_path,result["execution_artifacts"]["decision_trace"])
    assert len(trace["rows"]) == 648
    assert sum(len(r["component_decisions"]) for r in trace["rows"]) == 216*4
    report=publish_terminal_report(tmp_path,ref)
    proof=independent(tmp_path,report["report_artifact"])
    assert proof["status"] == "PASS"
    final=gates(tmp_path,proof["report_artifact"])
    assert final["validation"]["status"] == "REPORT_CONTRACT_PASS"
    assert final["checks"]["portfolio_risk"]["status"] != "PASS"


def test_mixed_controls_reexecute_every_component_and_one_wallet(tmp_path):
    from research.validation.rule_controls import protocol,run_case
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    plan=registered_mixed(tmp_path)
    plan["rule_gate_protocol"]=protocol(plan,random_runs=1,monte_carlo_runs=1)
    prepared=prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))
    results=[run_case(plan,prepared,case) for case in plan["rule_gate_protocol"]["cases"]]
    assert {r["case"]["kind"] for r in results} == {"baseline","forward","timing","stress","random","monte_carlo"}
    assert all(r["metrics"]["lifecycle_status"] == "COMPARABLE" for r in results)
    assert all(r["scientific_status"] == "NOT_VALIDATED" for r in results)


def test_mixed_observer_restart_snapshot_retains_component_decisions(tmp_path):
    from live_trading.core.rule_observer import RuleEconomicObserver
    from research.validation.rule_forward import recompute
    raw,clocks,marks,p,rules=raw_inputs(observed=True)
    observer=RuleEconomicObserver(tmp_path/"observer",program=mixed_program(opposing=True),profile=p,
        strategy_identity_hash="e"*64,history_origin=raw["SOL"].index[0].isoformat(),observation_start=raw["SOL"].index[0].isoformat())
    boundary=raw["SOL"].index[-1]+pd.Timedelta(hours=1)
    first=observer.advance(raw,clocks,marks,[],decision_at=boundary,exchange_rules=rules)
    repeated=observer.advance(raw,clocks,marks,[],decision_at=boundary,exchange_rules=rules)
    assert repeated["newly_published_trades"] == 0
    snapshot=observer.snapshot(tmp_path/"snapshot.sqlite3")
    result=recompute(snapshot.read_bytes(),dict(identity="e"*64))
    assert result["closed_trades"] == first["closed_trades"]
    with sqlite3.connect(snapshot) as db:
        decisions=[json.loads(r[0]) for r in db.execute("SELECT body FROM lifecycle_events WHERE kind='decision'")]
    assert all("component_decisions" in row for row in decisions)
