"""Program-v3 lifecycle contract helpers, not an alternate admission system.

The central rule interpreter must explicitly opt in. Existing v1/v2 programs
do not acquire these policies by importing this module.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd

from research.execution.rule_lifecycle import (
    POSITION_RISK_FIELDS, SIGNAL_EXIT_SCHEMA, validate_checkpoint_policy, validate_continuation_policy,
    validate_exposure_limit_policy, validate_loss_policy, validate_position_risk_policy, validate_risk_budget_policy,
    validate_scale_out_policy, validate_signal_exit_policy, validate_take_profit_policy,
    SCALE_PART_SCHEMA, TAKE_PROFIT_SCHEMA, validate_link_policy, validate_maker_policy,
)

SCHEMA = "registered_rule_lifecycle_v1"
# v2 adds a closed-signal exit rule and signal continuation; v1 is unchanged.
SCHEMA_V2 = "registered_rule_lifecycle_v2"
POSITION_RETURN = "position_return_bps"
MAX_MEASUREMENTS = 16
V1_FIELDS = {"schema_version", "loss_pause", "checkpoint_extension", "checkpoint_features"}
V2_FIELDS = V1_FIELDS | {"signal_exit", "continuation", "position_risk", "risk_budget", "exposure_limit",
                         "take_profit", "scale_out", "link_group", "maker_entry"}
# Only the wallet-level net exposure limit may live in a portfolio-level lifecycle.
COMPONENT_ONLY = ("signal_exit", "continuation", "position_risk", "risk_budget", "take_profit", "scale_out", "link_group", "maker_entry")


def empty_lifecycle():
    return dict(schema_version=SCHEMA, loss_pause=None, checkpoint_extension=None, checkpoint_features={})


def is_v2(lifecycle):
    return isinstance(lifecycle, dict) and lifecycle.get("schema_version") == SCHEMA_V2


def signal_exit_engine_policy(lifecycle):
    """The engine receives only the hold bound; the rule stays in the program."""
    exit_rule = lifecycle.get("signal_exit") if is_v2(lifecycle) else None
    return None if exit_rule is None else dict(schema_version=exit_rule["schema_version"], min_hold_bars=exit_rule["min_hold_bars"])


def continuation_engine_policy(lifecycle):
    return copy.deepcopy(lifecycle.get("continuation")) if is_v2(lifecycle) else None


def take_profit_engine_policy(lifecycle):
    """Explicit target, or the target part of an expanded scale-out."""
    if not is_v2(lifecycle):
        return None
    scale = lifecycle.get("scale_out")
    if scale is not None:
        if scale["schema_version"] != SCALE_PART_SCHEMA:
            raise ValueError("CAPABILITY_REQUIRED: scale-out must be expanded into target/runner books before execution")
        return dict(schema_version=TAKE_PROFIT_SCHEMA, take_profit_r=scale["take_profit_r"]) if scale["part"] == "A" else None
    return copy.deepcopy(lifecycle.get("take_profit"))


def size_multiplier(lifecycle):
    scale = lifecycle.get("scale_out") if is_v2(lifecycle) else None
    if scale is None or scale["schema_version"] != SCALE_PART_SCHEMA:
        return 1.0
    return float(scale["fraction"]) if scale["part"] == "A" else 1.0 - float(scale["fraction"])


def position_risk_engine_policy(lifecycle):
    """The engine receives the numeric policy; the volatility expression stays in the program."""
    risk = lifecycle.get("position_risk") if is_v2(lifecycle) else None
    return None if risk is None else {key: risk[key] for key in POSITION_RISK_FIELDS}


def validate_lifecycle(value, *, base_horizon, visit_expression, visit_rule=None):
    """The parent visitor enforces declared fields, recursion and graph budget."""
    v2 = is_v2(value)
    if (not isinstance(value, dict) or set(value) != (V2_FIELDS if v2 else V1_FIELDS)
            or value["schema_version"] not in {SCHEMA, SCHEMA_V2}):
        raise ValueError("exact explicitly versioned rule lifecycle required")
    if v2:
        exit_rule, continuation, risk = value["signal_exit"], value["continuation"], value["position_risk"]
        if all(value[key] is None for key in COMPONENT_ONLY + ("exposure_limit",)):
            raise ValueError("v2 lifecycle requires at least one v2 policy; use v1 otherwise")
        if value["risk_budget"] is not None:
            validate_risk_budget_policy(value["risk_budget"])
        if value["link_group"] is not None:
            validate_link_policy(value["link_group"])
        if value["maker_entry"] is not None:
            validate_maker_policy(value["maker_entry"], base_horizon=base_horizon)
        if value["take_profit"] is not None:
            validate_take_profit_policy(value["take_profit"])
        if value["scale_out"] is not None:
            validate_scale_out_policy(value["scale_out"])
            if value["take_profit"] is not None:
                raise ValueError("scale-out carries its own take profit; do not combine it with take_profit")
        if value["exposure_limit"] is not None:
            validate_exposure_limit_policy(value["exposure_limit"])
        if risk is not None:
            if not isinstance(risk, dict) or set(risk) != POSITION_RISK_FIELDS | {"volatility"}:
                raise ValueError("position risk requires its numeric policy and a volatility expression")
            validate_position_risk_policy(position_risk_engine_policy(value))
            visit_expression(risk["volatility"])
        if exit_rule is not None:
            if not isinstance(exit_rule, dict) or set(exit_rule) != {"schema_version", "min_hold_bars", "condition"}:
                raise ValueError("signal exit requires schema, minimum hold and a closed-bar rule")
            if exit_rule["schema_version"] != SIGNAL_EXIT_SCHEMA:
                raise ValueError("CAPABILITY_REQUIRED: unsupported signal exit policy")
            validate_signal_exit_policy(signal_exit_engine_policy(value), base_horizon=base_horizon)
            if visit_rule is None:
                raise ValueError("signal exit rules belong to individual programs")
            visit_rule(exit_rule["condition"])
        if continuation is not None:
            validate_continuation_policy(continuation, base_horizon=base_horizon)
            if value["checkpoint_extension"] is not None:
                raise ValueError("CAPABILITY_REQUIRED: continuation and checkpoint extension cannot be combined")
    if value["loss_pause"] is not None:
        validate_loss_policy(value["loss_pause"])
    features = value["checkpoint_features"]
    if (not isinstance(features, dict) or len(features) > MAX_MEASUREMENTS
            or any(not isinstance(key, str) or not key.isidentifier() or key == POSITION_RETURN
                   or any(token in key.lower() for token in ("future", "target", "outcome", "pnl", "label")) for key in features)):
        raise ValueError("bounded contemporaneous checkpoint feature graph required")
    extension = value["checkpoint_extension"]
    if extension is None:
        if features:
            raise ValueError("checkpoint features require an explicit checkpoint policy")
        return
    validate_checkpoint_policy(extension, base_horizon=base_horizon, features={*features, POSITION_RETURN})
    used = {condition["feature"] for condition in extension["conditions"]} - {POSITION_RETURN}
    if used != set(features):
        raise ValueError("checkpoint measurements must exactly cover consumed features")
    for node in features.values():
        visit_expression(node)


def maximum_horizon(program):
    """Planning/runoff must reserve extended exposure, not just the base exit.

    Bars from the planned entry open to the last possible exit: a resting maker
    entry may fill up to its TTL later, and the hold counts from that fill.
    """
    base = program["exit"]["horizon_bars"]
    if "components" in program:
        return max([base] + [maximum_horizon(component["program"]) for component in program["components"]])
    lifecycle = program.get("lifecycle", {})
    extension = lifecycle.get("checkpoint_extension")
    continuation = continuation_engine_policy(lifecycle)
    maker = lifecycle.get("maker_entry") if is_v2(lifecycle) else None
    held = max([base] + ([extension["horizon_bars"]] if extension else []) + ([continuation["max_horizon_bars"]] if continuation else []))
    return held + (maker["ttl_bars"] if maker else 0)


def _owners(program):
    from research.execution.rule_lifecycle_inputs import SINGLE_OWNER
    if "components" in program:
        return {component["component_id"]: component["program"]["lifecycle"] for component in program["components"]}
    return {SINGLE_OWNER: program["lifecycle"]}


def engine_contract(program):
    """Registered policies for the same funded engine, not expression code."""
    from research.execution.rule_lifecycle_inputs import CONTRACT_SCHEMA, CONTRACT_SCHEMA_V2, validate_contract
    owners = _owners(program)
    if "components" not in program and is_v2(program["lifecycle"]) and program["lifecycle"]["scale_out"] is not None:
        raise ValueError("CAPABILITY_REQUIRED: scale-out splits a component into books; use a v3 portfolio")
    value = dict(schema_version=CONTRACT_SCHEMA, base_horizon=program["exit"]["horizon_bars"],
                 loss_pause=program["lifecycle"]["loss_pause"],
                 checkpoints={owner: lifecycle["checkpoint_extension"] for owner, lifecycle in owners.items()})
    from research.execution.rule_lifecycle_inputs import SINGLE_OWNER
    horizons = ({c["component_id"]: c["program"]["exit"]["horizon_bars"] for c in program["components"]}
                if "components" in program else {SINGLE_OWNER: program["exit"]["horizon_bars"]})
    wallet = program["lifecycle"]  # portfolio-level (or the single program's) lifecycle
    if any(is_v2(lifecycle) for lifecycle in owners.values()) or is_v2(wallet) or len(set(horizons.values())) > 1:
        value.update(schema_version=CONTRACT_SCHEMA_V2, base_horizons=horizons,
                     signal_exits={owner: signal_exit_engine_policy(lifecycle) for owner, lifecycle in owners.items()},
                     continuations={owner: continuation_engine_policy(lifecycle) for owner, lifecycle in owners.items()},
                     position_risks={owner: position_risk_engine_policy(lifecycle) for owner, lifecycle in owners.items()},
                     risk_budgets={owner: copy.deepcopy(lifecycle.get("risk_budget")) if is_v2(lifecycle) else None
                                   for owner, lifecycle in owners.items()},
                     exposure_limit=copy.deepcopy(wallet.get("exposure_limit")) if is_v2(wallet) else None,
                     take_profits={owner: take_profit_engine_policy(lifecycle) for owner, lifecycle in owners.items()},
                     size_multipliers={owner: size_multiplier(lifecycle) for owner, lifecycle in owners.items()},
                     link_groups={owner: (lifecycle["link_group"]["group"] if is_v2(lifecycle) and lifecycle["link_group"] else None)
                                  for owner, lifecycle in owners.items()},
                     maker_entries={owner: (copy.deepcopy(lifecycle["maker_entry"]) if is_v2(lifecycle) else None)
                                    for owner, lifecycle in owners.items()})
    return validate_contract(value)


def numeric_inputs(*, index, decision_clock, eligible, values):
    """Closed numeric envelopes; non-finite or ineligible values are None."""
    for series in (decision_clock, eligible, values):
        if not isinstance(series, pd.Series) or not series.index.equals(index):
            raise ValueError("numeric inputs must cover every exact raw bar")
    clock = pd.to_datetime(decision_clock, utc=True)
    output = {}
    for stamp, value, ok, available in zip(_iso_strings(index), values.tolist(), eligible.tolist(), _iso_strings(clock)):
        value = None if pd.isna(value) else float(value)
        ready = bool(ok) and value is not None and math.isfinite(value)
        output[stamp] = dict(value=value if ready else None, available_at=available)
    return output


def _iso_strings(stamps):
    """Timestamp.isoformat() for every element; whole seconds take the vectorised path."""
    index = pd.DatetimeIndex(stamps)
    index = index.as_unit("ns")  # asi8 below is read as epoch nanoseconds
    if index.tz is not None and str(index.tz) == "UTC" and (index.asi8 % 10**9 == 0).all():
        return [text + "+00:00" for text in np.datetime_as_string(index.asi8.astype("datetime64[ns]"), unit="s").tolist()]
    return [stamp.isoformat() for stamp in index]


def signal_inputs(*, index, decision_clock, eligible, values, known):
    """Closed boolean envelopes on the decision's own receipt clock.

    A value exists only when the bar's data were eligible and the rule was
    computable; otherwise it is None and can neither exit nor continue.
    """
    for series in (decision_clock, eligible, values, known):
        if not isinstance(series, pd.Series) or not series.index.equals(index):
            raise ValueError("signal inputs must cover every exact raw bar")
    clock = pd.to_datetime(decision_clock, utc=True)
    output = {}
    for stamp, value, ok, computable, available in zip(_iso_strings(index), values.tolist(), eligible.tolist(), known.tolist(), _iso_strings(clock)):
        ready = bool(ok) and bool(computable)
        output[stamp] = dict(value=bool(value) if ready else None, available_at=available)
    return output


def engine_inputs(program, decision, *, index):
    """Keep every checkpoint's original receipt clock, even with shifted entries."""
    from research.execution.rule_lifecycle_inputs import SCHEMA as INPUT_SCHEMA, SCHEMA_V2, SINGLE_OWNER, signal_policies_present
    contract = engine_contract(program)
    available = decision.checkpoint_inputs if decision.components is not None else {SINGLE_OWNER: decision.checkpoint_inputs}
    measurements = {}
    for owner, policy in contract["checkpoints"].items():
        if policy is None:
            measurements[owner] = {}
        elif owner in available:
            measurements[owner] = copy.deepcopy(available[owner])
        else:
            # An owner outside this symbol's scope cannot supply observations
            # or extend a position. It never wins this symbol's arbitration.
            names = {row["feature"] for row in policy["conditions"]} - {POSITION_RETURN}
            measurements[owner] = {stamp.isoformat(): {name: dict(value=None,
                available_at=(stamp+pd.Timedelta(hours=1)).isoformat()) for name in names} for stamp in index}
    if not signal_policies_present(contract):
        return dict(schema_version=INPUT_SCHEMA, contract=contract, measurements=measurements)
    signals = decision.lifecycle_signals if decision.components is not None else {SINGLE_OWNER: decision.lifecycle_signals}
    rosters = {}
    for roster, name, field in (("signal_exits", "signal_exit_inputs", "signal_exit"),
                                ("continuations", "continuation_inputs", "continuation"),
                                ("position_risks", "volatility_inputs", "volatility")):
        rosters[name] = {}
        for owner, policy in contract[roster].items():
            if policy is None:
                rosters[name][owner] = {}
            elif owner in signals and (signals[owner] or {}).get(field) is not None:
                rosters[name][owner] = copy.deepcopy(signals[owner][field])
            else:
                # Out-of-scope owner: unknown signals never exit or continue.
                rosters[name][owner] = {stamp.isoformat(): dict(value=None,
                    available_at=(stamp+pd.Timedelta(hours=1)).isoformat()) for stamp in index}
    return dict(schema_version=SCHEMA_V2, contract=contract, measurements=measurements, **rosters)


def portfolio_loss_policy(components):
    """A wallet's closed outcomes have one policy, not order-dependent policies."""
    if not isinstance(components, list) or not components:
        raise ValueError("nonempty component roster required")
    policies = [child["program"]["lifecycle"]["loss_pause"] for child in components]
    for policy in policies:
        if policy is not None:
            validate_loss_policy(policy)
    if any(policy != policies[0] for policy in policies[1:]):
        raise ValueError("CAPABILITY_REQUIRED: portfolio components must share one closed-loss policy")
    return copy.deepcopy(policies[0])


def checkpoint_inputs(lifecycle, *, index, decision_clock, eligible, expressions):
    """Exact-clock measurement envelopes for the funded strategy/runtime.

Position return is deliberately absent: the engine must derive it from its
actual entry and current close. Cached trade outcomes are not accepted here.
"""
    if (not isinstance(index, pd.DatetimeIndex) or index.tz is None or str(index.tz) != "UTC"
            or index.hasnans or not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError("checkpoint inputs require an ordered exact UTC clock")
    for series in (decision_clock, eligible):
        if not isinstance(series, pd.Series) or not series.index.equals(index):
            raise ValueError("checkpoint clock/eligibility must cover every exact raw bar")
    if any(not isinstance(value, (bool, np.bool_)) for value in eligible):
        raise ValueError("checkpoint availability must be explicitly boolean")
    if any(pd.isna(value) or pd.Timestamp(value).tzinfo is None or pd.Timestamp(value).utcoffset().total_seconds() != 0
           for value in decision_clock):
        raise ValueError("checkpoint receipt timestamps must be explicitly UTC")
    clock = pd.to_datetime(decision_clock, utc=True)
    closes = pd.Series(index + pd.Timedelta(3600, unit="s"), index=index)
    if (clock < closes).any() or not clock.is_monotonic_increasing:
        raise ValueError("checkpoint clock cannot precede closed bars or move backwards")
    expected = set(lifecycle["checkpoint_features"])
    if not isinstance(expressions, dict) or set(expressions) != expected:
        raise ValueError("checkpoint values differ from the declared feature roster")
    for series in expressions.values():
        if (not isinstance(series, pd.Series) or not series.index.equals(index)
                or not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)):
            raise ValueError("checkpoint numeric features must cover every exact raw bar")
    output = {}
    for i, stamp in enumerate(index):
        measurements = {}
        for name, series in expressions.items():
            value = np.nan if pd.isna(series.iloc[i]) else float(series.iloc[i])
            valid = bool(eligible.iloc[i]) and math.isfinite(value)
            measurements[name] = dict(value=value if valid else None, available_at=clock.iloc[i].isoformat())
        output[stamp.isoformat()] = measurements
    return output
