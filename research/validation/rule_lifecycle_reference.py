"""Independent lifecycle oracle over actual closed outcome envelopes.

No production lifecycle/feature imports. This does not manufacture fills or
outcomes: a caller must bind these envelopes to the real engine/cash ledger.
"""
from __future__ import annotations

import math
import hashlib
import json
from datetime import timedelta

import pandas as pd


def _time(value):
    if not isinstance(value, str):
        raise ValueError("oracle clock must be an explicit UTC string")
    when = pd.Timestamp(value)
    if pd.isna(when) or when.tzinfo is None or when.utcoffset() != timedelta(0):
        raise ValueError("oracle clock must be explicitly UTC")
    return when


def reference_loss_pause(policy, closed_outcomes, decision_times):
    """Recompute a known-at-that-decision pause independently for every row."""
    if (not isinstance(policy, dict) or set(policy) != {"schema_version", "loss_count", "window_hours", "pause_hours"}
            or policy["schema_version"] != "closed_trade_loss_pause_v1"
            or type(policy["loss_count"]) is not int or not 1 <= policy["loss_count"] <= 100
            or any(type(policy[k]) is not int or not 1 <= policy[k] <= 10_000 for k in ("window_hours", "pause_hours"))):
        raise ValueError("unsupported closed loss oracle policy")
    events, identifiers = [], set()
    for row in closed_outcomes:
        if not isinstance(row, dict) or set(row) != {"trade_id", "net_return_bps", "outcome_available_at", "observed_at"}:
            raise ValueError("oracle requires exact closed outcome envelopes")
        key, net = row["trade_id"], row["net_return_bps"]
        if not isinstance(key, str) or not key.strip() or key != key.strip() or key in identifiers:
            raise ValueError("oracle outcomes must have unique immutable IDs")
        if type(net) not in (int, float) or not math.isfinite(net):
            raise ValueError("oracle outcome must be finite cash-net return")
        outcome, observed = _time(row["outcome_available_at"]), _time(row["observed_at"])
        if observed < outcome:
            raise ValueError("oracle cannot consume an unclosed future result")
        identifiers.add(key)
        events.append((outcome, observed, net))
    span = pd.Timedelta(policy["window_hours"] * 3600, unit="s")
    pause = pd.Timedelta(policy["pause_hours"] * 3600, unit="s")
    output = []
    for stamp in decision_times:
        now = _time(stamp)
        known_losses = sorted(outcome for outcome, observed, net in events
                              if net < 0 and outcome <= now and observed <= now)
        until = None
        for endpoint in known_losses:
            count = sum(endpoint-span <= loss <= endpoint for loss in known_losses)
            if count >= policy["loss_count"]:
                expiry = endpoint + pause
                until = expiry if until is None else max(until, expiry)
        output.append(dict(decision_at=now.isoformat(), blocked=until is not None and now < until,
                           pause_until=None if until is None else until.isoformat()))
    return output


def reference_checkpoint(policy, *, age, decision_at, measurements):
    """Independent condition calculation at the one registered checkpoint."""
    now = _time(decision_at)
    if age != policy["checkpoint_bars"]:
        return "NOT_DUE", None
    truth, known = [], []
    for condition in policy["conditions"]:
        item = measurements.get(condition["feature"])
        if item is None:
            known.append(False)
            continue
        value = item["value"]
        valid = type(value) in (int, float) and math.isfinite(value) and _time(item["available_at"]) <= now
        known.append(valid)
        if valid:
            truth.append(value >= condition["threshold"] if condition["op"] == "ge" else value <= condition["threshold"])
    if not all(known): return "BLOCKED", policy["checkpoint_bars"]
    if all(truth): return "EXTENDED", policy["horizon_bars"]
    return "KEPT", policy["checkpoint_bars"]


def compare_funded_lifecycle(program, frames, clocks, engine, profile):
    """Independent policy/cash/closed-state checks over actual broker fills.

This validates policy application, not an independent exchange fill simulator.
It never imports the production lifecycle or manufactures a future trade.
"""
    from research.validation.rule_reference import reference_checkpoints
    if profile["stop_fill_model"] != "mark_cross_adverse_trade_range_v1":
        raise ValueError("CAPABILITY_REQUIRED: lifecycle oracle requires maintained hourly funded fills")
    base = program["exit"]["horizon_bars"]
    policies = {c["component_id"]:c["program"]["lifecycle"]["checkpoint_extension"] for c in program["components"]} if "components" in program else {
        "__strategy__":program["lifecycle"]["checkpoint_extension"]}
    contract = dict(schema_version="rule_engine_lifecycle_contract_v1",base_horizon=base,
                    loss_pause=program["lifecycle"]["loss_pause"],checkpoints=policies)
    issues = []
    if engine.get("rule_lifecycle") != contract: issues.append("registered_policy_binding")
    canonical = lambda value: json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    close = lambda left,right: type(left) in (int,float) and type(right) in (int,float) and math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-8)
    outcomes = engine.get("closed_outcomes",[])
    if not isinstance(outcomes,list): outcomes=[]; issues.append("closed_outcome_roster")
    by_id = {event.get("trade_id"):event for event in outcomes if isinstance(event,dict)}
    if len(by_id) != len(outcomes) or len(outcomes) != len(engine["trades"]): issues.append("unique_closed_outcome_roster")
    for row in engine["trades"]:
        identifier = hashlib.sha256(canonical(dict(symbol=row["symbol"],entry_time=row["entry_time"],
            side=row["side"],component_id=row.get("component_id"),lifecycle=contract))).hexdigest()
        event = by_id.get(identifier)
        if event is None or row.get("lifecycle_trade_id") != identifier:
            issues.append("closed_trade_identity"); continue
        sign = 1 if row["side"] == "LONG" else -1
        gross = sign*row["quantity"]*(row["exit_price"]-row["entry_price"])
        cost = row["quantity"]*(row["entry_price"]+row["exit_price"])*(profile["fee_bps_per_side"]+profile["slippage_bps_per_side"])/10000
        funding = math.fsum(value["amount_usdt"] for value in engine["funding_cash_events"] if value["entry_ref"] == row["entry_ref"])
        net = gross-cost+funding
        normalized = net/(row["quantity"]*row["entry_price"])*10000
        if (not close(net,row["net_pnl_usdt"]) or not close(normalized,row["net_return_bps"])
                or not close(normalized,event.get("net_return_bps")) or not close(funding,row["funding_pnl_usdt"])):
            issues.append("actual_closed_cash_net")
        if event.get("outcome_available_at") != row["outcome_available_at"]:
            issues.append("closed_outcome_availability")
        # Hourly stops are notified in the crossing bar; open/close market
        # exits and gap stops are notified in the next completed bar.
        observed = _time(row["outcome_available_at"])
        if row["exit_reason"] != "PROTECTIVE_MARK_STOP" or row["stop_gap"]:
            observed += pd.Timedelta(hours=1)
        if event.get("observed_at") != observed.isoformat(): issues.append("closed_outcome_observation")
    loss = contract["loss_pause"]
    if loss is None:
        expected = [dict(blocked=False,pause_until=None) for _ in engine["decisions"]]
        if engine.get("loss_pause_state") is not None: issues.append("unexpected_loss_state")
    else:
        try:
            expected = reference_loss_pause(loss,outcomes,[row["decision_at"] for row in engine["decisions"]])
        except (ValueError,TypeError,KeyError):
            expected=[]; issues.append("noncausal_closed_outcomes")
        state = engine.get("loss_pause_state")
        if (not isinstance(state,dict) or state.get("schema_version") != "closed_trade_loss_pause_state_v1"
                or state.get("policy") != loss or state.get("events") != outcomes
                or (expected and (state.get("pause_until") != expected[-1]["pause_until"]
                    or state.get("clock") != engine["decisions"][-1]["decision_at"]))):
            issues.append("restart_closed_state_binding")
    for row,known in zip(engine["decisions"],expected):
        if (row.get("loss_pause_blocked") is not known["blocked"] or row.get("loss_pause_until") != known["pause_until"]
                or (row["decision"] == "SIGNAL" and known["blocked"])):
            issues.append("whole_bar_loss_pause")
    values, entries, owner_sides = {}, {}, {}
    for symbol,frame in frames.items():
        children = [(c["component_id"],c["program"]) for c in program["components"] if symbol in c["symbols"]] if "components" in program else [("__strategy__",program)]
        for owner,child in children:
            owner_sides[symbol,owner] = child["side"]
            if policies[owner] is not None:
                values[symbol,owner] = reference_checkpoints(child,frame,clocks[symbol])
    for symbol,row in [(row["symbol"],row) for row in engine["trades"]] + list(engine.get("lifecycle_open_positions",{}).items()):
        owner = row.get("component_id","__strategy__")
        if (symbol,owner) not in owner_sides or row.get("side",program["side"]) != owner_sides.get((symbol,owner)):
            issues.append("entry_component_side_binding")
        entries[symbol,row["entry_time"]] = row
    expected_keys = set()
    for (symbol,opened),row in entries.items():
        owner = row.get("component_id","__strategy__")
        if (symbol,owner) not in values: continue
        due = _time(opened)+pd.Timedelta(hours=base)
        outcome = _time(row["outcome_available_at"]) if "outcome_available_at" in row else frames[symbol].index[-1]+pd.Timedelta(hours=1)
        if due < outcome or (due == outcome and ("exit_reason" not in row or row["exit_reason"] in {"MAX_TIME","MAX_TIME_EXTENDED"})):
            expected_keys.add((symbol,opened))
    actual_keys = set()
    for event in engine.get("checkpoint_decisions",[]):
        key = (event["symbol"],event["entry_time"])
        if key in actual_keys or key not in expected_keys:
            issues.append("checkpoint_position_ownership"); continue
        actual_keys.add(key)
        row = entries[key]
        owner = row.get("component_id","__strategy__")
        when = _time(row["entry_time"])+pd.Timedelta(hours=base)
        opened = when-pd.Timedelta(hours=1)
        measurements = dict(values[key[0],owner][opened.isoformat()])
        measurements["position_return_bps"] = dict(value=(1 if row.get("side",program["side"]) == "LONG" else -1)*(
            float(frames[key[0]].loc[opened,"close"])/row["entry_price"]-1)*10000,available_at=when.isoformat())
        status,horizon = reference_checkpoint(policies[owner],age=base,decision_at=when.isoformat(),measurements=measurements)
        if (event.get("owner") != owner or event.get("age") != base or event.get("decision_at") != when.isoformat()
                or event.get("status") != status or event.get("horizon_bars") != horizon):
            issues.append("checkpoint_policy_application")
        expected_names = {c["feature"] for c in policies[owner]["conditions"]}
        if set(event.get("measurements",{})) != expected_names: issues.append("checkpoint_measurement_roster")
        for name in expected_names:
            actual = event.get("measurements",{}).get(name,{})
            reference = measurements[name]
            valid = reference["value"] is not None and _time(reference["available_at"]) <= when
            if (actual.get("available_at") != reference["available_at"] or actual.get("status") != ("AVAILABLE" if valid else "UNAVAILABLE")
                    or (reference["value"] is None and actual.get("value") is not None)
                    or (reference["value"] is not None and not close(actual.get("value"),reference["value"]))):
                issues.append("checkpoint_measurement_value_or_clock")
    if actual_keys != expected_keys: issues.append("complete_checkpoint_roster")
    return dict(compared_closed_outcomes=len(outcomes),compared_loss_decisions=len(expected),
                compared_checkpoints=len(actual_keys),mismatches=len(issues),issue_kinds=sorted(set(issues)))
