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


def _signal_value(envelope, when):
    if envelope is None:
        return None
    if envelope["value"] is not None and type(envelope["value"]) is not bool:
        raise ValueError("oracle signal value must be boolean or null")
    return envelope["value"] if _time(envelope["available_at"]) <= when else None


def reference_signal_lifecycle(exit_policy, continuation, *, base, index, entry_bar, exits, continues,
                               checkpoint_horizon=None, last_bar=None):
    """Replay one actual position bar by bar from independent envelopes.

    Same-bar order: exit (min hold..horizon) wins, then continuation at the
    horizon, then a registered checkpoint at the base horizon, then the timed
    exit. Returns (exit age, reason, exit decisions, continuation decisions);
    age/reason are None when no lifecycle exit is due within the replay.
    """
    horizon, decided_exit, decided_continue = base, [], []
    stop = len(index) - 1 if last_bar is None else last_bar
    for j in range(entry_bar, stop + 1):
        age, opened = j - entry_bar + 1, index[j]
        when = opened + pd.Timedelta(hours=1)
        if exit_policy is not None and exit_policy["min_hold_bars"] <= age <= horizon:
            value = _signal_value(exits[opened.isoformat()], when)
            decided_exit.append((when.isoformat(), age, "BLOCKED" if value is None else "EXIT" if value else "HOLD", value))
            if value:
                return age, "SIGNAL_EXIT", decided_exit, decided_continue
        if continuation is not None and age == horizon:
            value = _signal_value(continues[opened.isoformat()], when)
            extended = min(horizon + base, continuation["max_horizon_bars"])
            status = "BLOCKED" if value is None else "KEPT" if not value else "CAPPED" if extended <= horizon else "CONTINUED"
            if status == "CONTINUED":
                horizon = extended
            decided_continue.append((when.isoformat(), age, status, horizon, value))
        if checkpoint_horizon is not None and age == base:
            horizon = checkpoint_horizon
        if age == horizon:
            return age, "MAX_TIME" if age == base else "MAX_TIME_EXTENDED", decided_exit, decided_continue
    return None, None, decided_exit, decided_continue


def _signal_engine_policies(child):
    """Independent derivation of the engine half of v2 signal policies."""
    lifecycle = child["lifecycle"]
    if lifecycle.get("schema_version") != "registered_rule_lifecycle_v2":
        return None, None
    exit_rule = lifecycle["signal_exit"]
    exit_policy = None if exit_rule is None else dict(schema_version=exit_rule["schema_version"], min_hold_bars=exit_rule["min_hold_bars"])
    return exit_policy, (None if lifecycle["continuation"] is None else dict(lifecycle["continuation"]))


def _risk_engine_policy(child):
    lifecycle = child["lifecycle"]
    risk = lifecycle.get("position_risk") if lifecycle.get("schema_version") == "registered_rule_lifecycle_v2" else None
    return None if risk is None else {key: value for key, value in risk.items() if key != "volatility"}


def reference_position_size(policy, *, volatility, equity, base_notional):
    """Separate arithmetic for the registered stop/sizing rule."""
    if type(volatility) not in (int, float) or not math.isfinite(volatility) or volatility <= 0 or not equity > 0:
        return None
    fraction = policy["stop_multiple"] * volatility
    fraction = policy["min_stop_fraction"] if fraction < policy["min_stop_fraction"] else fraction
    fraction = policy["max_stop_fraction"] if fraction > policy["max_stop_fraction"] else fraction
    budget = equity * policy["risk_per_trade_pct"] / 100
    return fraction, min(budget / fraction, policy["max_notional_multiple"] * base_notional), budget


def _compare_position_risk(program, frames, clocks, engine, profile, children_of, entries, issues):
    from research.validation.rule_reference import reference_lifecycle_signals
    close = lambda a, b, rel=1e-10: type(a) in (int, float) and type(b) in (int, float) and math.isclose(a, b, rel_tol=rel, abs_tol=1e-12)
    rounded = profile["exchange_rules_mode"] == "dated_rules_required"
    base_notional = profile["margin_per_trade_usdt"] * profile["leverage"]
    volatilities, compared = {}, 0
    for (symbol, opened), row in entries.items():
        owner = row.get("component_id", "__strategy__")
        child = children_of.get((symbol, owner))
        policy = _risk_engine_policy(child) if child is not None else None
        if policy is None:
            if "stop_fraction" in row:
                issues.append("unregistered_position_risk_sizing")
            continue
        if (symbol, owner) not in volatilities:
            volatilities[symbol, owner] = reference_lifecycle_signals(child, frames[symbol], clocks[symbol])["volatility"]
        envelope = volatilities[symbol, owner].get(row["signal_time"])
        if envelope is None or envelope["value"] is None or _time(envelope["available_at"]) > _time(opened):
            issues.append("entry_without_available_volatility")
            continue
        compared += 1
        expected = reference_position_size(policy, volatility=envelope["value"], equity=row.get("sizing_equity_usdt", 0.0), base_notional=base_notional)
        if expected is None:
            issues.append("position_risk_inputs")
            continue
        fraction, notional, budget = expected
        sign = 1 if row.get("side", program["side"]) == "LONG" else -1
        stop = row["entry_price"] * (1 - sign * fraction)
        tolerance = 1e-4 if rounded else 1e-10  # dated tick/step rounding moves the exact values slightly
        if (not close(row.get("entry_volatility"), envelope["value"]) or not close(row.get("stop_fraction"), fraction)
                or not close(row.get("risk_budget_usdt"), budget) or not close(row.get("sized_notional_usdt"), notional)
                or not close(row["stop_price"], stop, tolerance) or not close(row["size"] * row["entry_price"], notional, tolerance)
                or sign * (row["entry_price"] - row["stop_price"]) <= 0):
            issues.append("position_risk_sizing")
    return compared


def _shape_policy(child):
    """Independent (take-profit r, size multiplier) for an owner's program."""
    lifecycle = child["lifecycle"]
    if lifecycle.get("schema_version") != "registered_rule_lifecycle_v2":
        return None, 1.0
    scale = lifecycle.get("scale_out")
    if scale is not None:
        return (scale["take_profit_r"] if scale["part"] == "A" else None), (scale["fraction"] if scale["part"] == "A" else 1 - scale["fraction"])
    target = lifecycle.get("take_profit")
    return (None if target is None else target["take_profit_r"]), 1.0


def _compare_position_shape(program, profile, children_of, entries, issues):
    rounded = profile["exchange_rules_mode"] == "dated_rules_required"
    tol = 1e-4 if rounded else 1e-10
    base_notional = profile["margin_per_trade_usdt"] * profile["leverage"]
    compared = 0
    for (symbol, _), row in entries.items():
        child = children_of.get((symbol, row.get("component_id", "__strategy__")))
        if child is None:
            continue
        target_r, multiple = _shape_policy(child)
        if target_r is None and multiple == 1.0:
            if "take_profit_price" in row or row.get("exit_reason") == "TAKE_PROFIT":
                issues.append("unregistered_take_profit")
            continue
        compared += 1
        sign = 1 if row.get("side", program["side"]) == "LONG" else -1
        fraction = row.get("stop_fraction", profile["stop_fraction"])
        if target_r is not None:
            level = row["entry_price"] * (1 + sign * target_r * fraction)
            if not math.isclose(row.get("take_profit_price", math.nan), level, rel_tol=tol, abs_tol=1e-12):
                issues.append("take_profit_level")
            if row.get("exit_reason") == "TAKE_PROFIT" and sign * (row["exit_price"] - row["take_profit_price"]) < -abs(level) * 1e-12:
                issues.append("take_profit_fill_worse_than_target")
        elif "take_profit_price" in row or row.get("exit_reason") == "TAKE_PROFIT":
            issues.append("unregistered_take_profit")
        sized = row.get("sized_notional_usdt", base_notional)
        if not math.isclose(row["size"] * row["entry_price"], sized * multiple, rel_tol=tol, abs_tol=1e-9):
            issues.append("scale_out_part_size")
    return compared


def _compare_maker_entries(program, children_of, entries, issues):
    """A passive entry fills at or better than its limit, within its life,
    and pays the maker fee on its own notional."""
    compared = 0
    for (symbol, _), row in entries.items():
        child = children_of.get((symbol, row.get("component_id", "__strategy__")))
        lifecycle = child["lifecycle"] if child is not None else {}
        policy = lifecycle.get("maker_entry") if lifecycle.get("schema_version") == "registered_rule_lifecycle_v2" else None
        if policy is None:
            if row.get("maker_entry"):
                issues.append("unregistered_maker_entry")
            continue
        compared += 1
        sign = 1 if row.get("side", program["side"]) == "LONG" else -1
        limit = row.get("maker_limit_price")
        if limit is None or sign * (row["entry_price"] - limit) > abs(limit) * 1e-12:
            issues.append("maker_fill_worse_than_limit")
        if not math.isclose(row["entry_cost_usdt"], row["size"] * row["entry_price"] * policy["maker_fee_bps_per_side"] / 10000,
                            rel_tol=1e-9, abs_tol=1e-12):
            issues.append("maker_entry_cost")
        latest = _time(row["signal_time"]) + pd.Timedelta(hours=1 + program["entry"]["latency_bars"] + policy["ttl_bars"])
        if _time(row["entry_time"]) >= latest:
            issues.append("maker_fill_after_expiry")
    return compared


def _compare_links(links, entries, issues):
    """All legs of a linked group enter at the same open; a LINKED_EXIT leg
    closes at the open that follows its first-exiting sibling's outcome."""
    members = {}
    for owner, group in links.items():
        if group is not None:
            members.setdefault(group, set()).add(owner)
    if not members:
        return 0
    opened = {}
    for (symbol, entry_time), row in entries.items():
        group = links.get(row.get("component_id", "__strategy__"))
        if group is not None:
            opened.setdefault((group, entry_time), []).append(row)
    for (group, _), rows in opened.items():
        if {r.get("component_id", "__strategy__") for r in rows} != members[group]:
            issues.append("linked_entry_incomplete")
            continue
        closed = [r for r in rows if "exit_reason" in r]
        leaders = [r for r in closed if r["exit_reason"] != "LINKED_EXIT"]
        followers = [r for r in closed if r["exit_reason"] == "LINKED_EXIT"]
        if followers and not leaders:
            issues.append("linked_exit_without_leader")
            continue
        if leaders:
            first = min(_time(r["outcome_available_at"]) for r in leaders)
            for row in followers:
                if not first <= _time(row["exit_time"]) <= first + pd.Timedelta(hours=1):
                    issues.append("linked_exit_timing")
    return len(opened)


def _compare_wallet_limits(program, frames, engine, profile, children_of, entries, issues, marks=None):
    """Recompute each entry's owner budget usage and wallet net exposure from
    the ledger (open legs at the entry open, earlier same-open legs in symbol
    priority, and the candidate) and check them against the registered caps."""
    owners = {c["component_id"]: c["program"] for c in program["components"]} if "components" in program else {"__strategy__": program}
    budgets = {owner: (child["lifecycle"].get("risk_budget") if child["lifecycle"].get("schema_version") == "registered_rule_lifecycle_v2" else None)
               for owner, child in owners.items()}
    lifecycle = program["lifecycle"]
    limit = lifecycle.get("exposure_limit") if lifecycle.get("schema_version") == "registered_rule_lifecycle_v2" else None
    if limit is None and all(b is None for b in budgets.values()):
        return 0
    rate = (profile["fee_bps_per_side"] + profile["slippage_bps_per_side"]) / 10000
    reserve, priority = profile["cost_reserve_usdt"], {s: i for i, s in enumerate(profile["symbol_priority"])}
    rows = [(symbol, row) for (symbol, _), row in entries.items()]
    # Unfilled passive orders leave no trade row; the broker's expiry record carries them.
    expired = [(e["symbol"], dict(component_id=e["component_id"], side=e["side"], size=e["size"], entry_price=e["limit_price"],
                                  stop_fraction=e["stop_fraction"], maker_submitted_at=e["submitted_at"], expired_at=e["time"], maker_entry=True))
               for e in engine.get("events", []) if e.get("event") == "maker_entry_expired"]
    compared = 0
    for symbol, row in rows:
        owner = row.get("component_id", "__strategy__")
        if budgets.get(owner) is None and limit is None:
            continue
        keys = ("limit_equity_usdt", "owner_gross_exposure_pct", "owner_open_stop_risk_pct", "net_exposure_pct")
        if any(key not in row for key in keys):
            issues.append("wallet_limit_snapshot_missing")
            continue
        # The engine checks limits when the order is placed; a passive order may fill later.
        when = _time(row.get("limit_snapshot_at", row["entry_time"]))
        equity = row["limit_equity_usdt"]
        side = lambda r: 1 if r.get("side", program["side"]) == "LONG" else -1
        net = gross = risk = 0.0
        for other_symbol, other in [*rows, *expired]:
            filled = _time(other["entry_time"]) if "entry_time" in other else None
            placed = _time(other.get("limit_snapshot_at") or other.get("maker_submitted_at") or other["entry_time"])
            if "exit_time" in other:
                ended = _time(other["exit_time"])
                closed = ended <= when if other["exit_reason"] in {"PROTECTIVE_MARK_STOP", "TAKE_PROFIT"} else ended < when
            else:
                closed = False
            # A resting order is an entry the broker has not filled by this open
            # (an expired one never fills); it is valued at its own limit price.
            resting = bool(other.get("maker_entry")) and placed < when and (filled is None or when <= filled) and (
                filled is not None or when < _time(other["expired_at"]))
            open_before = filled is not None and filled < when and not closed
            same_open_earlier = placed == when and priority[other_symbol] < priority[symbol]
            if other is row or not (open_before or same_open_earlier or resting):
                continue
            # The engine values open legs at the mark open; without marks the raw open stands in.
            opens = frames[other_symbol] if marks is None else marks[other_symbol]
            price = float(opens.loc[when, "open"]) if open_before else other["entry_price"]
            value = other["size"] * price
            net += side(other) * value
            if other.get("component_id", "__strategy__") == owner:
                gross += value
                if open_before:
                    # A leg exiting at this very open (timed/signal/forced) has already cancelled its stop.
                    exiting = "exit_time" in other and _time(other["exit_time"]) == when
                    distance = 0. if exiting else other["size"] * max(0., side(other) * (price - other["stop_price"]))
                    risk += distance + value * rate + reserve
                else:
                    fraction = other.get("stop_fraction", profile["stop_fraction"])
                    risk += value * (fraction + 2 * rate) + reserve
        value = row["size"] * row["entry_price"]
        fraction = row.get("stop_fraction", profile["stop_fraction"])
        net += side(row) * value
        gross += value
        risk += value * (fraction + 2 * rate) + reserve
        expected = dict(owner_gross_exposure_pct=100 * gross / equity, owner_open_stop_risk_pct=100 * risk / equity,
                        net_exposure_pct=100 * abs(net) / equity)
        compared += 1
        tol = 1e-8 if profile["exchange_rules_mode"] != "dated_rules_required" else 5e-3
        if any(not math.isclose(row[key], expected[key], rel_tol=tol, abs_tol=1e-9) for key in expected):
            issues.append("wallet_limit_usage")
        budget = budgets.get(owner)
        if budget is not None and (row["owner_gross_exposure_pct"] > budget["max_gross_exposure_pct"]
                                   or row["owner_open_stop_risk_pct"] > budget["max_open_stop_risk_pct"]):
            issues.append("component_risk_budget_exceeded")
        if limit is not None and row["net_exposure_pct"] > limit["max_net_exposure_pct"]:
            issues.append("net_exposure_limit_exceeded")
    return compared


def _compare_signal_lifecycle(program, frames, clocks, engine, base, children_of, entries, issues):
    from research.validation.rule_reference import reference_lifecycle_signals
    actual_exit = {(e["symbol"], e["entry_time"], e["decision_at"]): e for e in engine.get("signal_exit_decisions", [])}
    actual_continue = {(e["symbol"], e["entry_time"], e["decision_at"]): e for e in engine.get("continuation_decisions", [])}
    if len(actual_exit) != len(engine.get("signal_exit_decisions", [])) or len(actual_continue) != len(engine.get("continuation_decisions", [])):
        issues.append("duplicate_signal_lifecycle_decision")
    checkpoint_horizon = {(e["symbol"], e["entry_time"]): e["horizon_bars"] for e in engine.get("checkpoint_decisions", [])}
    signals, seen_exit, seen_continue, compared = {}, set(), set(), 0
    for (symbol, opened), row in entries.items():
        owner = row.get("component_id", "__strategy__")
        child = children_of.get((symbol, owner))
        exit_policy, continuation = _signal_engine_policies(child) if child is not None else (None, None)
        if exit_policy is None and continuation is None:
            continue
        if (symbol, owner) not in signals:
            signals[symbol, owner] = reference_lifecycle_signals(child, frames[symbol], clocks[symbol])
        index = frames[symbol].index
        entry_bar = index.get_loc(_time(opened))
        last = None
        reason = row.get("exit_reason")
        if reason is not None:
            exit_at = _time(row["exit_time"])
            if reason in {"PROTECTIVE_MARK_STOP", "TAKE_PROFIT"}:
                # Stop/target fills happen inside their bar before that bar's close decision.
                stop_bar = exit_at.floor("h") if row.get("stop_gap") else (exit_at - pd.Timedelta(1, unit="ns")).floor("h")
                last = index.get_loc(stop_bar) - 1
            elif reason in {"WALLET_RISK_HALT", "LINKED_EXIT"}:
                # Forced exits are decided at the same close and pre-empt that close's lifecycle decision.
                last = index.get_loc(exit_at - pd.Timedelta(hours=1)) - 1
            else:
                last = index.get_loc(exit_at - pd.Timedelta(hours=1))
        age, expected, exits, continues = reference_signal_lifecycle(exit_policy, continuation, base=child["exit"]["horizon_bars"], index=index,
            entry_bar=entry_bar, exits=signals[symbol, owner]["signal_exit"], continues=signals[symbol, owner]["continuation"],
            checkpoint_horizon=checkpoint_horizon.get((symbol, row["entry_time"])), last_bar=last)
        compared += 1
        if reason in {"SIGNAL_EXIT", "MAX_TIME", "MAX_TIME_EXTENDED"}:
            if (age, expected) != (row["bars_held"], reason):
                issues.append("signal_lifecycle_exit")
        elif reason is not None:
            if age is not None:
                issues.append("missed_signal_lifecycle_exit")
        elif age is not None and entry_bar + age - 1 < len(index) - 1:
            issues.append("open_position_missed_signal_lifecycle_exit")
        for when, a, status, value in exits:
            key = (symbol, row["entry_time"], when)
            seen_exit.add(key)
            event = actual_exit.get(key)
            if event is None or (event["owner"], event["age"], event["status"], event["signal"]) != (owner, a, status, value):
                issues.append("signal_exit_decision")
        for when, a, status, horizon, value in continues:
            key = (symbol, row["entry_time"], when)
            seen_continue.add(key)
            event = actual_continue.get(key)
            if event is None or (event["owner"], event["age"], event["status"], event["horizon_bars"], event["signal"]) != (owner, a, status, horizon, value):
                issues.append("continuation_decision")
    if set(actual_exit) != seen_exit:
        issues.append("signal_exit_decision_roster")
    if set(actual_continue) != seen_continue:
        issues.append("continuation_decision_roster")
    return compared


def _maker_fee(children_of, row):
    """Registered maker fee of the row's owner when its entry was passive."""
    if not row.get("maker_entry"):
        return None
    child = children_of.get((row["symbol"], row.get("component_id", "__strategy__")))
    lifecycle = child["lifecycle"] if child is not None else {}
    policy = lifecycle.get("maker_entry") if lifecycle.get("schema_version") == "registered_rule_lifecycle_v2" else None
    return None if policy is None else policy["maker_fee_bps_per_side"]


def compare_funded_lifecycle(program, frames, clocks, engine, profile, marks=None):
    """Independent policy/cash/closed-state checks over actual broker fills.

This validates policy application, not an independent exchange fill simulator.
It never imports the production lifecycle or manufactures a future trade.
"""
    from research.validation.rule_expression_reference import shared_graphs
    with shared_graphs():
        return _compare_funded_lifecycle(program, frames, clocks, engine, profile, marks)


def _compare_funded_lifecycle(program, frames, clocks, engine, profile, marks):
    from research.validation.rule_reference import reference_checkpoints
    subbar = profile["stop_fill_model"] == "mark_cross_first_5m_close_diagnostic_v1"
    if profile["stop_fill_model"] != "mark_cross_adverse_trade_range_v1" and not subbar:
        raise ValueError("CAPABILITY_REQUIRED: lifecycle oracle requires maintained hourly or 5m funded fills")
    base = program["exit"]["horizon_bars"]
    owners = {c["component_id"]: c["program"] for c in program["components"]} if "components" in program else {"__strategy__": program}
    policies = {owner: child["lifecycle"]["checkpoint_extension"] for owner, child in owners.items()}
    contract = dict(schema_version="rule_engine_lifecycle_contract_v1",base_horizon=base,
                    loss_pause=program["lifecycle"]["loss_pause"],checkpoints=policies)
    signal_policies = {owner: _signal_engine_policies(child) for owner, child in owners.items()}
    risk_policies = {owner: _risk_engine_policy(child) for owner, child in owners.items()}
    bases = {owner: child["exit"]["horizon_bars"] for owner, child in owners.items()}
    v2_of = lambda life: life.get("schema_version") == "registered_rule_lifecycle_v2"
    budgets = {owner: (dict(child["lifecycle"]["risk_budget"]) if v2_of(child["lifecycle"]) and child["lifecycle"]["risk_budget"] else None)
               for owner, child in owners.items()}
    wallet_limit = dict(program["lifecycle"]["exposure_limit"]) if v2_of(program["lifecycle"]) and program["lifecycle"]["exposure_limit"] else None
    shapes = {owner: _shape_policy(child) for owner, child in owners.items()}
    links = {owner: (child["lifecycle"]["link_group"]["group"] if v2_of(child["lifecycle"]) and child["lifecycle"].get("link_group") else None)
             for owner, child in owners.items()}
    v2 = (any(policy != (None, None) for policy in signal_policies.values()) or any(p is not None for p in risk_policies.values())
          or any(b is not None for b in budgets.values()) or wallet_limit is not None or len(set(bases.values())) > 1
          or any(shape != (None, 1.0) for shape in shapes.values()) or any(g is not None for g in links.values())
          or any(v2_of(child["lifecycle"]) and child["lifecycle"].get("maker_entry") for child in owners.values()))
    if v2:
        contract.update(schema_version="rule_engine_lifecycle_contract_v2", base_horizons=bases,
                        risk_budgets=budgets, exposure_limit=wallet_limit,
                        take_profits={owner: None if r is None else dict(schema_version="closed_take_profit_v1", take_profit_r=r)
                                      for owner, (r, _) in shapes.items()},
                        size_multipliers={owner: float(m) for owner, (_, m) in shapes.items()}, link_groups=links,
                        maker_entries={owner: (dict(child["lifecycle"]["maker_entry"]) if v2_of(child["lifecycle"]) and child["lifecycle"].get("maker_entry") else None)
                                       for owner, child in owners.items()},
                        signal_exits={owner: value[0] for owner, value in signal_policies.items()},
                        continuations={owner: value[1] for owner, value in signal_policies.items()},
                        position_risks=risk_policies)
    issues = []
    if engine.get("rule_lifecycle") != contract: issues.append("registered_policy_binding")
    canonical = lambda value: json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    close = lambda left,right: type(left) in (int,float) and type(right) in (int,float) and math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-8)
    outcomes = engine.get("closed_outcomes",[])
    if not isinstance(outcomes,list): outcomes=[]; issues.append("closed_outcome_roster")
    by_id = {event.get("trade_id"):event for event in outcomes if isinstance(event,dict)}
    if len(by_id) != len(outcomes) or len(outcomes) != len(engine["trades"]): issues.append("unique_closed_outcome_roster")
    children_of_all = {}
    for symbol in frames:
        for owner, child in owners.items():
            if "components" not in program or symbol in next(c["symbols"] for c in program["components"] if c["component_id"] == owner):
                children_of_all[symbol, owner] = child
    for row in engine["trades"]:
        identifier = hashlib.sha256(canonical(dict(symbol=row["symbol"],entry_time=row["entry_time"],
            side=row["side"],component_id=row.get("component_id"),lifecycle=contract))).hexdigest()
        event = by_id.get(identifier)
        if event is None or row.get("lifecycle_trade_id") != identifier:
            issues.append("closed_trade_identity"); continue
        sign = 1 if row["side"] == "LONG" else -1
        gross = sign*row["quantity"]*(row["exit_price"]-row["entry_price"])
        taker = (profile["fee_bps_per_side"]+profile["slippage_bps_per_side"])/10000
        maker_fee = _maker_fee(children_of_all, row)
        entry_rate = taker if maker_fee is None else maker_fee/10000
        cost = row["quantity"]*(row["entry_price"]*entry_rate+row["exit_price"]*taker)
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
        if subbar and row["exit_reason"] == "PROTECTIVE_MARK_STOP":
            # A 5m stop fills inside its hour and is observed at that hour's close.
            observed = observed.floor("h") + pd.Timedelta(hours=1) if row["stop_gap"] else observed.ceil("h")
        elif row["exit_reason"] not in {"PROTECTIVE_MARK_STOP", "TAKE_PROFIT"} or (row["exit_reason"] == "PROTECTIVE_MARK_STOP" and row["stop_gap"]):
            # Bar-internal stop/target fills are notified in their own bar.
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
    values, entries, owner_sides, children_of = {}, {}, {}, {}
    for symbol,frame in frames.items():
        children = [(c["component_id"],c["program"]) for c in program["components"] if symbol in c["symbols"]] if "components" in program else [("__strategy__",program)]
        for owner,child in children:
            owner_sides[symbol,owner] = child["side"]
            children_of[symbol,owner] = child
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
        due = _time(opened)+pd.Timedelta(hours=bases[owner])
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
        when = _time(row["entry_time"])+pd.Timedelta(hours=bases[owner])
        opened = when-pd.Timedelta(hours=1)
        measurements = dict(values[key[0],owner][opened.isoformat()])
        measurements["position_return_bps"] = dict(value=(1 if row.get("side",program["side"]) == "LONG" else -1)*(
            float(frames[key[0]].loc[opened,"close"])/row["entry_price"]-1)*10000,available_at=when.isoformat())
        status,horizon = reference_checkpoint(policies[owner],age=bases[owner],decision_at=when.isoformat(),measurements=measurements)
        if (event.get("owner") != owner or event.get("age") != bases[owner] or event.get("decision_at") != when.isoformat()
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
    compared_signal_positions = _compare_signal_lifecycle(program, frames, clocks, engine, base, children_of, entries, issues) if v2 else 0
    compared_sized = _compare_position_risk(program, frames, clocks, engine, profile, children_of, entries, issues) if v2 else 0
    compared_limits = _compare_wallet_limits(program, frames, engine, profile, children_of, entries, issues, marks) if v2 else 0
    compared_shapes = _compare_position_shape(program, profile, children_of, entries, issues) if v2 else 0
    compared_links = _compare_links(links, entries, issues) if v2 else 0
    compared_makers = _compare_maker_entries(program, children_of, entries, issues) if v2 else 0
    if not v2 and (engine.get("signal_exit_decisions") or engine.get("continuation_decisions")):
        issues.append("unregistered_signal_lifecycle_decisions")
    if not v2 and any("stop_fraction" in row for _, row in entries.items()):
        issues.append("unregistered_position_risk_sizing")
    return dict(compared_closed_outcomes=len(outcomes),compared_loss_decisions=len(expected),
                compared_checkpoints=len(actual_keys),compared_signal_lifecycle_positions=compared_signal_positions,
                compared_sized_positions=compared_sized, compared_limited_entries=compared_limits, compared_shaped_positions=compared_shapes, compared_linked_entries=compared_links, compared_maker_entries=compared_makers, mismatches=len(issues),issue_kinds=sorted(set(issues)))
