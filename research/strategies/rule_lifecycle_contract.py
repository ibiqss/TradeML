"""Program-v3 lifecycle contract helpers, not an alternate admission system.

The central rule interpreter must explicitly opt in. Existing v1/v2 programs
do not acquire these policies by importing this module.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd

from research.execution.rule_lifecycle import validate_checkpoint_policy, validate_loss_policy

SCHEMA = "registered_rule_lifecycle_v1"
POSITION_RETURN = "position_return_bps"
MAX_MEASUREMENTS = 16


def empty_lifecycle():
    return dict(schema_version=SCHEMA, loss_pause=None, checkpoint_extension=None, checkpoint_features={})


def validate_lifecycle(value, *, base_horizon, visit_expression):
    """The parent visitor enforces declared fields, recursion and graph budget."""
    if (not isinstance(value, dict) or set(value) != {"schema_version", "loss_pause", "checkpoint_extension", "checkpoint_features"}
            or value["schema_version"] != SCHEMA):
        raise ValueError("exact explicitly versioned rule lifecycle required")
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
    """Planning/runoff must reserve extended exposure, not just the base exit."""
    base = program["exit"]["horizon_bars"]
    if "components" in program:
        return max([base] + [maximum_horizon(component["program"]) for component in program["components"]])
    extension = program.get("lifecycle", {}).get("checkpoint_extension")
    return base if extension is None else max(base, extension["horizon_bars"])


def engine_contract(program):
    """Registered policies for the same funded engine, not expression code."""
    from research.execution.rule_lifecycle_inputs import CONTRACT_SCHEMA, SINGLE_OWNER, validate_contract
    if "components" in program:
        policies = {component["component_id"]: component["program"]["lifecycle"]["checkpoint_extension"]
                    for component in program["components"]}
    else:
        policies = {SINGLE_OWNER: program["lifecycle"]["checkpoint_extension"]}
    return validate_contract(dict(schema_version=CONTRACT_SCHEMA,
        base_horizon=program["exit"]["horizon_bars"], loss_pause=program["lifecycle"]["loss_pause"], checkpoints=policies))


def engine_inputs(program, decision, *, index):
    """Keep every checkpoint's original receipt clock, even with shifted entries."""
    from research.execution.rule_lifecycle_inputs import SCHEMA as INPUT_SCHEMA, SINGLE_OWNER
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
    return dict(schema_version=INPUT_SCHEMA, contract=contract, measurements=measurements)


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
