"""Actual funded v8 opt-in regression, not CORE alpha/admission evidence."""
import copy
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.backtrader_reference_strategy import hash_engine_inputs, run_engine
from analysis.strategy_factory.registered_control_frames import serialize_engine_frames, deserialize_engine_frames
from research.execution.economic_backtrader import run_economic_engine
from research.execution.rule_lifecycle import ClosedLossPause
from research.execution.rule_lifecycle_inputs import ATTR, SCHEMA, CONTRACT_SCHEMA, SINGLE_OWNER, canonical_bytes
from research.validation.rule_lifecycle_reference import reference_checkpoint, reference_loss_pause
from tests.test_economic_backtrader import inputs, profile
from tests.test_rule_lifecycle import checkpoint, policy


def contract(extension=None, pause=None, horizon=48):
    return dict(schema_version=CONTRACT_SCHEMA, base_horizon=horizon,
                loss_pause=pause, checkpoints={SINGLE_OWNER: extension})


def attach(frames, definition):
    for frame in frames.values():
        owners = {}
        for owner, extension in definition["checkpoints"].items():
            names = {c["feature"] for c in extension["conditions"]} - {"position_return_bps"} if extension else set()
            owners[owner] = {stamp.isoformat(): {name: dict(value=float(frame.loc[stamp, name]),
                available_at=(stamp+pd.Timedelta(hours=1)).isoformat()) for name in names}
                for stamp in frame.index} if extension else {}
        frame.attrs[ATTR] = dict(schema_version=SCHEMA, contract=copy.deepcopy(definition), measurements=owners)
    return frames


def execute(frames, marks, definition, *, side="LONG", events=(), settings=None, delay=0, exit_mode="next_open"):
    return run_economic_engine(frames, marks, list(events), settings or profile(), side=side,
        delay=delay, horizon=definition["base_horizon"], extensions=None, loss_pause=False,
        legacy_reservations=False, exit_mode=exit_mode, cost_bps=20., rule_lifecycle=definition)


@pytest.mark.parametrize("feature,value,extends", [
    ("oi6", .0010801461861917883, True),
    ("oi6", float(np.nextafter(.0010801461861917883, -np.inf)), False),
    ("shock", .7290683712425301, True),
    ("shock", float(np.nextafter(.7290683712425301, -np.inf)), False),
])
def test_actual_funded_checkpoint_matches_scalar_and_preserved_recipe(feature, value, extends):
    frames, marks = inputs(104)
    frame = frames["SOL"]
    frame["oi6"], frame["shock"] = .002, 1.
    frame.loc[frame.index[48], feature] = value
    extension = checkpoint()
    legacy = dict(SOL=dict(horizon=96, conditions=[dict(feature=c["feature"] if c["feature"] != "position_return_bps" else "close_ret_bps",
        operator=c["op"], threshold=c["threshold"]) for c in extension["conditions"]]))
    event = dict(symbol="SOL", timestamp=frame.index[50], funding_rate=.001, mark_price=100.)
    old = run_economic_engine(frames, marks, [event], profile(), side="LONG", delay=0, horizon=48,
        extensions=legacy, loss_pause=False, legacy_reservations=False, exit_mode="next_open", cost_bps=20.)
    definition = contract(extension)
    result = execute(attach(frames, definition), marks, definition, events=[event])
    row, previous = result["trades"][0], old["trades"][0]
    for key in ("entry_time", "exit_time", "bars_held", "exit_reason", "net_pnl_usdt", "funding_pnl_usdt"):
        assert row[key] == previous[key]
    decision = result["checkpoint_decisions"][0]
    oracle = reference_checkpoint(extension, age=48, decision_at=decision["decision_at"],
        measurements={key: {k:v for k,v in value.items() if k != "status"} for key,value in decision["measurements"].items()})
    assert (decision["status"], decision["horizon_bars"]) == oracle
    assert (row["bars_held"] == 96) == extends
    assert result["broker_cash_match"] and result["lifecycle_violations"] == []
    assert not any(result["unfinished"].values())


@pytest.mark.parametrize("missing", ["late", "null"])
def test_unavailable_checkpoint_exits_at_base_never_backfills(missing):
    frames, marks = inputs(104)
    frames["SOL"]["oi6"], frames["SOL"]["shock"] = .002, 1.
    definition = contract(checkpoint())
    attach(frames, definition)
    stamp = frames["SOL"].index[48]
    measurement = frames["SOL"].attrs[ATTR]["measurements"][SINGLE_OWNER][stamp.isoformat()]["shock"]
    if missing == "late": measurement["available_at"] = (stamp+pd.Timedelta(hours=1,milliseconds=1)).isoformat()
    else: measurement["value"] = None
    result = execute(frames, marks, definition)
    assert result["checkpoint_decisions"][0]["status"] == "BLOCKED"
    assert result["trades"][0]["bars_held"] == 48
    assert result["trades"][0]["exit_reason"] == "MAX_TIME"


def test_real_entry_bar_stop_precedes_checkpoint_and_pause_uses_cash_net():
    frames, marks = inputs(104)
    frame = frames["SOL"]
    frame["oi6"], frame["shock"] = .1, 10.
    marks["SOL"].loc[frame.index[1], "low"] = 97
    frame.loc[frame.index[1], "low"] = 94
    definition = contract(checkpoint(), policy())
    result = execute(attach(frames, definition), marks, definition)
    assert result["checkpoint_decisions"] == []
    assert result["trades"][0]["exit_reason"] == "PROTECTIVE_MARK_STOP"
    assert result["closed_outcomes"][0]["net_return_bps"] == result["trades"][0]["net_return_bps"]
    assert result["loss_pause_state"]["events"] == result["closed_outcomes"]


def test_closed_funded_losses_drive_every_bar_pause_and_restart():
    frames, marks = inputs(145)
    frame = frames["SOL"]
    frame["setup"] = 1
    frame.loc[frame.index[-8:], "setup"] = 0
    definition = contract(pause=policy(), horizon=3)
    events = [dict(symbol="SOL", timestamp=frame.index[i]+pd.Timedelta(milliseconds=1),
        funding_rate=.001, mark_price=100.) for i in range(2,145,8)]
    result = execute(attach(frames, definition), marks, definition, events=events)
    assert len(result["trades"]) >= 4 and result["risk_breaches"] == []
    oracle = reference_loss_pause(policy(), result["closed_outcomes"], [d["decision_at"] for d in result["decisions"]])
    assert any(d["reason"] == "loss_pause" for d in result["decisions"])
    for decision, expected in zip(result["decisions"], oracle):
        assert decision["loss_pause_blocked"] == expected["blocked"]
        assert decision["loss_pause_until"] == expected["pause_until"]
        if decision["reason"] == "loss_pause": assert expected["blocked"]
        if decision["decision"] == "SIGNAL": assert not expected["blocked"]
    state = ClosedLossPause.restore(json.loads(json.dumps(result["loss_pause_state"], allow_nan=False)), expected_policy=policy())
    assert state.snapshot() == result["loss_pause_state"]
    # Global Backtrader order refs change, but immutable closed outcome IDs do not.
    again = execute(frames, marks, definition, events=events)
    assert again["closed_outcomes"] == result["closed_outcomes"]
    assert again["loss_pause_state"] == result["loss_pause_state"]
    assert result["final_cash_usdt"] == pytest.approx(200+sum(row["net_pnl_usdt"] for row in result["trades"]))


@pytest.mark.parametrize("side,close,extended", [("SHORT",99.,True),("SHORT",101.,False),("LONG",101.,True)])
def test_position_return_is_engine_owned_signed_actual_entry_return(side, close, extended):
    frames, marks = inputs(16)
    extension = dict(schema_version="closed_checkpoint_extension_v1", checkpoint_bars=3, horizon_bars=6,
        conditions=[dict(feature="position_return_bps",op="ge",threshold=0.)])
    definition = contract(extension,horizon=3)
    for values in (frames["SOL"], marks["SOL"]):
        values.loc[values.index[3], "close"] = close
    result = execute(attach(frames, definition), marks, definition, side=side)
    assert (result["trades"][0]["bars_held"] == 6) == extended
    assert result["checkpoint_decisions"][0]["measurements"]["position_return_bps"]["value"] == pytest.approx(
        (1 if side == "LONG" else -1)*(close/100.-1)*10000)


@pytest.mark.parametrize("change", ["unregistered", "contract", "clock", "field", "rows", "future_value", "legacy", "unfunded"])
def test_lifecycle_inputs_cannot_be_ignored_or_substituted(change):
    frames, marks = inputs(104)
    definition = contract(checkpoint(),policy())
    frames["SOL"]["oi6"], frames["SOL"]["shock"] = .002,1.
    attach(frames, definition)
    metadata = frames["SOL"].attrs[ATTR]
    first = next(iter(metadata["measurements"][SINGLE_OWNER]))
    if change == "contract": metadata["contract"]["loss_pause"]["pause_hours"] += 1
    if change == "clock": metadata["measurements"][SINGLE_OWNER][first]["shock"]["available_at"] = first
    if change == "field": metadata["measurements"][SINGLE_OWNER][first]["position_return_bps"] = dict(value=100,available_at=first)
    if change == "rows": del metadata["measurements"][SINGLE_OWNER][first]
    if change == "future_value": metadata["measurements"][SINGLE_OWNER][first]["shock"]["value"] = float("inf")
    with pytest.raises(ValueError):
        if change == "unregistered": run_economic_engine(frames,marks,[],profile(),side="LONG",horizon=48)
        elif change == "legacy": run_economic_engine(frames,marks,[],profile(),side="LONG",horizon=48,rule_lifecycle=definition,loss_pause=True)
        elif change == "unfunded": run_engine(frames,side="LONG",horizon=48)
        else: execute(frames,marks,definition)


def test_v3_safe_codec_roundtrip_binds_policy_values_clocks_and_cash_replay():
    frames, marks = inputs(104)
    frames["SOL"]["oi6"], frames["SOL"]["shock"] = .002,1.
    definition = contract(checkpoint(),policy())
    attach(frames,definition)
    encoded = serialize_engine_frames(frames)
    restored = deserialize_engine_frames(encoded)
    assert serialize_engine_frames(restored) == encoded
    assert restored["SOL"].attrs == frames["SOL"].attrs
    assert hash_engine_inputs(restored) == hash_engine_inputs(frames)
    original = execute(frames,marks,definition)
    replay = execute(restored,marks,definition)
    assert original["economic_input_hash"] == replay["economic_input_hash"]
    assert original["checkpoint_decisions"] == replay["checkpoint_decisions"]
    assert original["closed_outcomes"] == replay["closed_outcomes"]
    assert original["final_cash_usdt"] == replay["final_cash_usdt"]
    changed = copy.deepcopy(frames)
    key = frames["SOL"].index[48].isoformat()
    changed["SOL"].attrs[ATTR]["measurements"][SINGLE_OWNER][key]["shock"]["value"] = .5
    assert hash_engine_inputs(changed) != hash_engine_inputs(frames)
    changed = copy.deepcopy(frames)
    changed["SOL"].attrs[ATTR]["contract"]["loss_pause"]["pause_hours"] += 1
    assert hash_engine_inputs(changed) != hash_engine_inputs(frames)


def test_rechecksummed_metadata_tampering_still_fails_registered_frame_hash():
    frames,_ = inputs(104)
    definition = contract(checkpoint())
    attach(frames,definition)
    with zipfile.ZipFile(io.BytesIO(serialize_engine_frames(frames))) as archive:
        entries = {info.filename:archive.read(info) for info in archive.infolist()}
    manifest = json.loads(entries["manifest.json"])
    member = manifest["symbols"][0]["metadata_member"]
    value = json.loads(entries[member])
    key = frames["SOL"].index[48].isoformat()
    value[ATTR]["measurements"][SINGLE_OWNER][key]["shock"]["value"] = 9.
    entries[member] = canonical_bytes(value)
    manifest["symbols"][0]["metadata_sha256"] = hashlib.sha256(entries[member]).hexdigest()
    entries["manifest.json"] = canonical_bytes(manifest)
    output = io.BytesIO()
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name,content in entries.items(): archive.writestr(name,content)
    with pytest.raises(ValueError,match="engine input hash"):
        deserialize_engine_frames(output.getvalue())


def test_central_raw_program_compiles_original_checkpoint_clock_not_shifted_signal():
    from tests.test_rule_lifecycle_program import staged_program
    from research.execution.rule_execution import run_raw
    from research.validation.rule_reference import reference_checkpoints
    selected = staged_program()
    selected["exit"]["horizon_bars"] = 3
    selected["lifecycle"].update(loss_pause=policy(), checkpoint_extension=dict(
        schema_version="closed_checkpoint_extension_v1",checkpoint_bars=3,horizon_bars=6,
        conditions=[dict(feature="shock",op="ge",threshold=.5)]), checkpoint_features=dict(shock=dict(feature="rank")))
    frames, marks = inputs(50)
    raw = {"SOL":frames["SOL"][["open","high","low","close","volume"]].copy()}
    t = raw["SOL"].index
    clocks = {"SOL":pd.Series(t+pd.Timedelta(hours=1),index=t)}
    clocks["SOL"].iloc[2] += pd.Timedelta(seconds=5)
    result,compiled,decisions = run_raw(selected,raw,clocks,marks,[],profile(),signal_end=t[12])
    actual = compiled["SOL"].attrs[ATTR]["measurements"][SINGLE_OWNER]
    expected = reference_checkpoints(selected,raw["SOL"],clocks["SOL"])
    assert actual == expected
    assert actual[t[2].isoformat()]["shock"]["available_at"] == clocks["SOL"].iloc[2].isoformat()
    assert compiled["SOL"].attrs["signal_origins"][t[3].isoformat()] == t[2].isoformat()
    assert result["checkpoint_decisions"] and result["broker_cash_match"]
    assert not any(result["unfinished"].values())
    from research.validation.rule_lifecycle_reference import compare_funded_lifecycle
    compared = compare_funded_lifecycle(selected,raw,clocks,result,profile())
    assert compared["mismatches"] == 0, compared
    assert compared["compared_checkpoints"] == len(result["checkpoint_decisions"])
    for defect in ("checkpoint_status","closed_net","future_outcome","pause_mask","missing_checkpoint"):
        bad = copy.deepcopy(result)
        if defect == "checkpoint_status": bad["checkpoint_decisions"][0]["status"] = "KEPT"
        elif defect == "closed_net": bad["closed_outcomes"][0]["net_return_bps"] += 1
        elif defect == "future_outcome": bad["closed_outcomes"][0]["observed_at"] = t[0].isoformat()
        elif defect == "pause_mask": bad["decisions"][0]["loss_pause_blocked"] = True
        else: bad["checkpoint_decisions"].pop()
        assert compare_funded_lifecycle(selected,raw,clocks,bad,profile())["mismatches"] > 0, defect


def test_v3_every_control_uses_actual_lifecycle_and_full_extension_runoff():
    from tests.test_rule_lifecycle_program import staged_program
    from research.validation.rule_controls import protocol, run_case
    selected = staged_program()
    selected["lifecycle"].update(loss_pause=policy(), checkpoint_extension=dict(
        schema_version="closed_checkpoint_extension_v1",checkpoint_bars=3,horizon_bars=12,
        conditions=[dict(feature="position_return_bps",op="ge",threshold=-100.)]))
    frames, marks = inputs(504)
    raw = {"SOL":frames["SOL"][["open","high","low","close","volume"]].copy()}
    t = raw["SOL"].index
    clocks = {"SOL":pd.Series(t+pd.Timedelta(hours=1),index=t)}
    plan = dict(seed=17,scope=dict(end=(t[-1]+pd.Timedelta(hours=1)).isoformat()),
        split=dict(evaluation_start=t[48].isoformat(),holdout_start=t[400].isoformat()),
        execution=dict(entry_latency_bars=0,max_label_horizon_bars=13),
        trial_specs=[dict(parameters=dict(economic_profile=profile()))])
    plan["rule_gate_protocol"] = protocol(plan,random_runs=1,monte_carlo_runs=1)
    prepared = (selected,raw,clocks,marks,[],None,False)
    results = [run_case(plan,prepared,case) for case in plan["rule_gate_protocol"]["cases"]]
    assert len(results) == 12
    for result in results:
        assert result["signal_window"]["end"] == t[466].isoformat()
        assert result["metrics"]["lifecycle_status"] == "COMPARABLE"
        assert result["scientific_status"] == "NOT_VALIDATED"


@pytest.mark.parametrize("v8",[False,True])
def test_timed_close_uses_actual_base_candle_close_and_exact_funding_boundary(v8):
    frames,marks = inputs(12)
    t = frames["SOL"].index
    frames["SOL"].loc[t[3],["high","close"]] = [104.,103.]
    events = [dict(symbol="SOL",timestamp=stamp,funding_rate=.001,mark_price=100.)
              for stamp in (t[3]+pd.Timedelta(milliseconds=1),t[4],t[4]+pd.Timedelta(milliseconds=1))]
    if v8:
        definition = contract(horizon=3)
        result = execute(attach(frames,definition),marks,definition,events=events,exit_mode="close")
    else:
        result = run_economic_engine(frames,marks,events,profile(),side="LONG",delay=0,horizon=3,
            exit_mode="close",extensions=None,loss_pause=False,legacy_reservations=False,cost_bps=20.)
    row = result["trades"][0]
    assert row["entry_time"] == t[1].isoformat() and row["entry_price"] == 100.
    assert row["exit_time"] == t[4].isoformat() and row["exit_price"] == 103.
    assert row["bars_held"] == 3 and row["funding_pnl_usdt"] == pytest.approx(-.1)
    assert len(result["funding_cash_events"]) == 2
    assert result["lifecycle_violations"] == [] and result["broker_cash_match"]


def test_components_extend_own_actual_positions_and_share_closed_loss_pause():
    from tests.test_rule_multi_position import basket
    from tests.test_rule_mixed_portfolio import mixed_program
    from research.strategies.rule_program import LIFECYCLE_PROGRAM_SCHEMA,LIFECYCLE_PORTFOLIO_SCHEMA
    from research.strategies.rule_lifecycle_contract import empty_lifecycle
    from research.execution.rule_execution import run_raw
    from analysis.pipeline_contracts import canonical_hash
    frames,marks,settings,_ = basket(n=96)
    raw = {s:f[["open","high","low","close","volume"]].copy() for s,f in frames.items()}
    clocks = {s:pd.Series(f.index+pd.Timedelta(hours=1),index=f.index) for s,f in raw.items()}
    selected = mixed_program()
    selected.update(schema_version=LIFECYCLE_PORTFOLIO_SCHEMA,context={},lifecycle=empty_lifecycle())
    selected["lifecycle"]["loss_pause"] = policy()
    for i,component in enumerate(selected["components"]):
        child = component["program"]
        child.update(schema_version=LIFECYCLE_PROGRAM_SCHEMA,context={},lifecycle=empty_lifecycle())
        child["lifecycle"]["loss_pause"] = policy()
        if i != 2:
            child["lifecycle"]["checkpoint_extension"] = dict(schema_version="closed_checkpoint_extension_v1",
                checkpoint_bars=3,horizon_bars=6+3*i,conditions=[dict(feature="position_return_bps",op="ge",threshold=-100.)])
        component["program_hash"] = canonical_hash(child)
    t = raw["SOL"].index
    result,compiled,_ = run_raw(selected,raw,clocks,marks,[],settings,signal_end=t[2])
    assert sorted(row["bars_held"] for row in result["trades"]) == [3,6,9]
    assert result["broker_cash_match"] and not any(result["unfinished"].values())
    assert len(result["checkpoint_decisions"]) == 2
    oracle = reference_loss_pause(policy(),result["closed_outcomes"],[d["decision_at"] for d in result["decisions"]])
    for actual,expected in zip(result["decisions"],oracle):
        assert actual["loss_pause_blocked"] == expected["blocked"]
    restored = deserialize_engine_frames(serialize_engine_frames(compiled))
    assert hash_engine_inputs(restored) == hash_engine_inputs(compiled)
    assert all(restored[s].attrs == {key:compiled[s].attrs[key] for key in
        (ATTR,"signal_policies","portfolio_program_hash")} for s in compiled)
    from research.execution.rule_execution import engine_config
    replay = run_economic_engine(restored,marks,[],settings,**engine_config(selected,settings))
    assert replay["checkpoint_decisions"] == result["checkpoint_decisions"]
    assert replay["closed_outcomes"] == result["closed_outcomes"]
    from research.validation.rule_lifecycle_reference import compare_funded_lifecycle
    compared = compare_funded_lifecycle(selected,raw,clocks,result,settings)
    assert compared["mismatches"] == 0, compared
