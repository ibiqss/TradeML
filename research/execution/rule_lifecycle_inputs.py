"""Opt-in, hashable checkpoint inputs for the existing funded engine.

No trades or future outcomes are inputs. Old frames acquire no new semantics.
The caller must separately supply the registered contract to execute a frame.
"""
from __future__ import annotations

import copy
import json

import pandas as pd

from research.execution.rule_lifecycle import (
    _number, _utc, validate_checkpoint_policy, validate_loss_policy,
)

ATTR = "rule_lifecycle_inputs"
SCHEMA = "rule_engine_lifecycle_inputs_v1"
CONTRACT_SCHEMA = "rule_engine_lifecycle_contract_v1"
SINGLE_OWNER = "__strategy__"
POSITION_RETURN = "position_return_bps"


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def validate_contract(value):
    if (not isinstance(value, dict)
            or set(value) != {"schema_version", "base_horizon", "loss_pause", "checkpoints"}
            or value["schema_version"] != CONTRACT_SCHEMA
            or type(value["base_horizon"]) is not int or not 1 <= value["base_horizon"] <= 10_000):
        raise ValueError("exact registered funded lifecycle contract required")
    if value["loss_pause"] is not None:
        validate_loss_policy(value["loss_pause"])
    policies = value["checkpoints"]
    if (not isinstance(policies, dict) or not 1 <= len(policies) <= 24
            or any(not isinstance(key, str) or not key or key != key.strip() or len(key) > 256 for key in policies)):
        raise ValueError("bounded checkpoint owner roster required")
    for policy in policies.values():
        if policy is None:
            continue
        if not isinstance(policy, dict) or not isinstance(policy.get("conditions"), list):
            raise ValueError("explicit checkpoint conditions required")
        names = [row.get("feature") for row in policy["conditions"] if isinstance(row, dict)]
        validate_checkpoint_policy(policy, base_horizon=value["base_horizon"], features=names)
    return copy.deepcopy(value)


def validate_frame_inputs(frame, *, expected_contract=None):
    value = frame.attrs.get(ATTR)
    if (not isinstance(value, dict) or set(value) != {"schema_version", "contract", "measurements"}
            or value["schema_version"] != SCHEMA):
        raise ValueError("exact funded lifecycle measurement input required")
    contract = validate_contract(value["contract"])
    if expected_contract is not None and contract != expected_contract:
        raise ValueError("checkpoint inputs differ from the registered lifecycle contract")
    index = frame.index
    if (not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC" or index.hasnans
            or not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError("checkpoint inputs require the exact UTC engine clock")
    owners = value["measurements"]
    if not isinstance(owners, dict) or set(owners) != set(contract["checkpoints"]):
        raise ValueError("checkpoint measurements differ from their owner roster")
    keys = {stamp.isoformat() for stamp in index}
    for owner, policy in contract["checkpoints"].items():
        rows = owners[owner]
        if policy is None:
            if rows != {}:
                raise ValueError("absent checkpoint cannot consume measurement inputs")
            continue
        if not isinstance(rows, dict) or set(rows) != keys:
            raise ValueError("checkpoint measurements must cover every exact engine bar")
        names = {row["feature"] for row in policy["conditions"]} - {POSITION_RETURN}
        previous = {}
        for opened in index:
            envelope = rows[opened.isoformat()]
            if not isinstance(envelope, dict) or set(envelope) != names:
                raise ValueError("checkpoint measurement fields differ from consumed features")
            for name, item in envelope.items():
                if not isinstance(item, dict) or set(item) != {"value", "available_at"}:
                    raise ValueError("exact checkpoint value/availability envelope required")
                if item["value"] is not None:
                    _number(item["value"], "checkpoint value")
                available = _utc(item["available_at"], "checkpoint receipt")
                if available < opened + pd.Timedelta(hours=1) or available < previous.get(name, available):
                    raise ValueError("checkpoint receipt precedes close or moves backwards")
                previous[name] = available
    return copy.deepcopy(value)


def engine_metadata(frame):
    """Metadata consumed by v8 only, included in both hash and safe codec.

Component ownership is included so changing direction/owner cannot silently
reuse a lifecycle input hash. Ordinary legacy attrs remain non-authoritative.
"""
    if ATTR not in frame.attrs:
        return None
    value = {ATTR: validate_frame_inputs(frame)}
    if ("signal_policies" in frame.attrs) != ("portfolio_program_hash" in frame.attrs):
        raise ValueError("checkpoint component ownership must include its portfolio hash")
    for key in ("signal_policies", "portfolio_program_hash"):
        if key in frame.attrs:
            value[key] = copy.deepcopy(frame.attrs[key])
    canonical_bytes(value)
    return value
