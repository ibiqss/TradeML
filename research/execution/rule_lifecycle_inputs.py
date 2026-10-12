"""Opt-in, hashable checkpoint inputs for the existing funded engine.

No trades or future outcomes are inputs. Old frames acquire no new semantics.
The caller must separately supply the registered contract to execute a frame.
"""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pandas as pd

from research.execution.rule_lifecycle import (
    _number, _utc, validate_checkpoint_policy, validate_continuation_policy, validate_loss_policy,
    validate_exposure_limit_policy, validate_position_risk_policy, validate_risk_budget_policy,
    validate_signal_exit_policy, validate_take_profit_policy, validate_maker_policy,
)

ATTR = "rule_lifecycle_inputs"
SCHEMA = "rule_engine_lifecycle_inputs_v1"
CONTRACT_SCHEMA = "rule_engine_lifecycle_contract_v1"
# v2 adds closed-signal exits and continuation; v1 contracts/inputs are unchanged.
SCHEMA_V2 = "rule_engine_lifecycle_inputs_v2"
CONTRACT_SCHEMA_V2 = "rule_engine_lifecycle_contract_v2"
SIGNAL_ROSTERS = {"signal_exits": "signal_exit_inputs", "continuations": "continuation_inputs"}
# Numeric closed-bar volatility feeding volatility-scaled stop/sizing.
RISK_ROSTERS = {"position_risks": "volatility_inputs"}
V2_ROSTERS = {**SIGNAL_ROSTERS, **RISK_ROSTERS}
SINGLE_OWNER = "__strategy__"
POSITION_RETURN = "position_return_bps"


def signal_policies_present(contract):
    return contract["schema_version"] == CONTRACT_SCHEMA_V2


_CANONICAL = dict(ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
_FROZEN_JSON = {}  # id(frozen tree) -> (tree, canonical text); the tree is kept alive so its id stays unique


def _frozen(value):
    from research.strategies.rule_program import _FrozenDict, _FrozenList
    return type(value) in (_FrozenDict, _FrozenList)


def _frozen_json(value):
    entry = _FROZEN_JSON.get(id(value))
    if entry is None or entry[0] is not value:
        if len(_FROZEN_JSON) >= 16:
            _FROZEN_JSON.clear()
        entry = _FROZEN_JSON[id(value)] = (value, json.dumps(value, **_CANONICAL))
    return entry[1]


def canonical_bytes(value):
    """Canonical JSON bytes; immutable (frozen) sub-trees are encoded once and reused verbatim."""
    if isinstance(value, dict) and all(isinstance(key, str) for key in value) and any(_frozen(item) for item in value.values()):
        # Same bytes as json.dumps(sort_keys=True, separators=(",", ":")) of the whole mapping.
        return ("{" + ",".join(json.dumps(key, **_CANONICAL) + ":" + (_frozen_json(item) if _frozen(item) else json.dumps(item, **_CANONICAL))
                               for key, item in sorted(value.items())) + "}").encode("utf-8")
    if _frozen(value):
        return _frozen_json(value).encode("utf-8")
    return json.dumps(value, **_CANONICAL).encode("utf-8")


def validate_contract(value):
    v2 = isinstance(value, dict) and value.get("schema_version") == CONTRACT_SCHEMA_V2
    keys = {"schema_version", "base_horizon", "loss_pause", "checkpoints"} | ({*V2_ROSTERS, "base_horizons", "risk_budgets", "exposure_limit", "take_profits", "size_multipliers", "link_groups", "maker_entries"} if v2 else set())
    if (not isinstance(value, dict) or set(value) != keys
            or value["schema_version"] not in {CONTRACT_SCHEMA, CONTRACT_SCHEMA_V2}
            or type(value["base_horizon"]) is not int or not 1 <= value["base_horizon"] <= 10_000):
        raise ValueError("exact registered funded lifecycle contract required")
    if value["loss_pause"] is not None:
        validate_loss_policy(value["loss_pause"])
    policies = value["checkpoints"]
    if (not isinstance(policies, dict) or not 1 <= len(policies) <= 24
            or any(not isinstance(key, str) or not key or key != key.strip() or len(key) > 256 for key in policies)):
        raise ValueError("bounded checkpoint owner roster required")
    bases = owner_horizons(value)
    for owner, policy in policies.items():
        if policy is None:
            continue
        if not isinstance(policy, dict) or not isinstance(policy.get("conditions"), list):
            raise ValueError("explicit checkpoint conditions required")
        names = [row.get("feature") for row in policy["conditions"] if isinstance(row, dict)]
        validate_checkpoint_policy(policy, base_horizon=bases[owner], features=names)
    if v2:
        validators = dict(signal_exits=lambda p, base: validate_signal_exit_policy(p, base_horizon=base),
                          continuations=lambda p, base: validate_continuation_policy(p, base_horizon=base),
                          position_risks=lambda p, base: validate_position_risk_policy(p),
                          risk_budgets=lambda p, base: validate_risk_budget_policy(p),
                          take_profits=lambda p, base: validate_take_profit_policy(p),
                          maker_entries=lambda p, base: validate_maker_policy(p, base_horizon=base))
        for roster, check in validators.items():
            if not isinstance(value[roster], dict) or set(value[roster]) != set(policies):
                raise ValueError("v2 policy owners must match the checkpoint owner roster")
            for owner, policy in value[roster].items():
                if policy is not None:
                    check(policy, bases[owner])
                    if roster == "continuations" and policies[owner] is not None:
                        raise ValueError("CAPABILITY_REQUIRED: continuation and checkpoint extension cannot share an owner")
        if value["exposure_limit"] is not None:
            validate_exposure_limit_policy(value["exposure_limit"])
        sizes = value["size_multipliers"]
        if (not isinstance(sizes, dict) or set(sizes) != set(policies)
                or any(type(v) is not float or not 0 < v <= 1 for v in sizes.values())):
            raise ValueError("per-owner size multipliers must be floats in (0, 1]")
        links = value["link_groups"]
        if (not isinstance(links, dict) or set(links) != set(policies)
                or any(v is not None and (not isinstance(v, str) or not v) for v in links.values())):
            raise ValueError("per-owner link groups must be explicit names or null")
        named = [v for v in links.values() if v is not None]
        if any(named.count(group) < 2 for group in named):
            raise ValueError("a linked group needs at least two legs")
        if (not any(p is not None for roster in (*V2_ROSTERS, "risk_budgets", "take_profits", "maker_entries") for p in value[roster].values())
                and value["exposure_limit"] is None and len(set(bases.values())) == 1 and set(sizes.values()) == {1.0}
                and not named):
            raise ValueError("v2 lifecycle contract requires a v2 policy or per-component horizons; use v1 otherwise")
    return copy.deepcopy(value)


def owner_horizons(contract):
    """Per-owner base horizon; v1 contracts share the single base horizon.

    The contract's base horizon is the longest owner horizon (the portfolio's
    registered exit), so runoff and maximum-horizon checks stay conservative.
    """
    owners = contract["checkpoints"]
    if contract.get("schema_version") != CONTRACT_SCHEMA_V2:
        return {owner: contract["base_horizon"] for owner in owners}
    bases = contract["base_horizons"]
    if (not isinstance(bases, dict) or set(bases) != set(owners)
            or any(type(v) is not int or not 1 <= v <= 10_000 for v in bases.values())
            or max(bases.values()) != contract["base_horizon"]):
        raise ValueError("per-owner base horizons must cover every owner and peak at the registered base horizon")
    return dict(bases)


_ENVELOPE = frozenset({"value", "available_at"})


def _validate_signal_rows(rows, index, label, *, numeric=False, keys=None, key_set=None, closes=None):
    """Every bar carries a boolean-or-null (or finite-or-null numeric) envelope
    received at/after its close."""
    keys = [stamp.isoformat() for stamp in index] if keys is None else keys
    key_set = set(keys) if key_set is None else key_set
    if not isinstance(rows, dict) or rows.keys() != key_set:
        raise ValueError(f"{label} must cover every exact engine bar")
    receipts = []
    for key in keys:
        envelope = rows[key]
        if not isinstance(envelope, dict) or envelope.keys() != _ENVELOPE:
            raise ValueError(f"exact {label} value/availability envelope required")
        if envelope["value"] is not None:
            if numeric:
                _number(envelope["value"], label)
            elif type(envelope["value"]) is not bool:
                raise ValueError(f"{label} value must be boolean or null")
        receipts.append(envelope["available_at"])
    available = _utc_nanoseconds(receipts, f"{label} receipt")
    closes = _close_nanoseconds(index) if closes is None else closes
    if len(available) and ((available < closes).any() or (np.diff(available) < 0).any()):
        raise ValueError(f"{label} receipt precedes close or moves backwards")


def _close_nanoseconds(index):
    """Bar closes as UTC epoch NANOseconds (receipts are parsed to ns; a us/ms clock must not shrink them)."""
    return pd.DatetimeIndex(index).tz_convert("UTC").as_unit("ns").asi8 + 3_600_000_000_000


def _utc_nanoseconds(values, label):
    """``_utc`` for a whole column: one vectorised parse; any doubtful value takes the exact scalar path."""
    if values and all(isinstance(v, str) and v.endswith("+00:00") for v in values):
        try:
            parsed = pd.DatetimeIndex(pd.to_datetime(values, format="ISO8601"))
        except (ValueError, TypeError, OverflowError):
            parsed = None
        if parsed is not None and parsed.tz is not None and not parsed.isna().any():
            return parsed.tz_convert("UTC").asi8
    return np.array([_utc(v, label).value for v in values], dtype=np.int64)


_VALIDATED = {}  # (id(frozen inputs), engine clock fingerprint, contract digest) -> frozen inputs (kept alive)


def _validation_key(value, index, expected_contract):
    """Validation is a pure function of (immutable inputs, exact clock, contract): key it on exactly those."""
    if not _frozen(value) or not isinstance(index, pd.DatetimeIndex):
        return None
    clock = hashlib.sha256(np.asarray(index.asi8, dtype="<i8").tobytes()).hexdigest()
    contract = None if expected_contract is None else hashlib.sha256(json.dumps(expected_contract, **_CANONICAL).encode()).hexdigest()
    return (id(value), str(index.dtype), clock, contract)


def validate_frame_inputs(frame, *, expected_contract=None, detach=True):
    """Validate (and, for mutable inputs, detach) a frame's lifecycle inputs.

    Frozen inputs cannot change, so a successful validation for the same
    object, clock and contract is remembered; a detached copy of an immutable
    tree is the tree itself.
    """
    key = _validation_key(frame.attrs.get(ATTR), frame.index, expected_contract)
    if key is not None:
        entry = _VALIDATED.get(key)
        if entry is not None and entry is frame.attrs.get(ATTR):
            return entry
    result = _validate_frame_inputs(frame, expected_contract=expected_contract, detach=detach)
    if key is not None:
        if len(_VALIDATED) >= 16:
            _VALIDATED.clear()
        _VALIDATED[key] = frame.attrs.get(ATTR)
        # Checking against a contract runs every contract-free check too.
        _VALIDATED[(*key[:3], None)] = frame.attrs.get(ATTR)
    return result


def _validate_frame_inputs(frame, *, expected_contract=None, detach=True):
    value = frame.attrs.get(ATTR)
    v2 = isinstance(value, dict) and value.get("schema_version") == SCHEMA_V2
    keys = {"schema_version", "contract", "measurements"} | (set(V2_ROSTERS.values()) if v2 else set())
    if (not isinstance(value, dict) or set(value) != keys
            or value["schema_version"] not in {SCHEMA, SCHEMA_V2}):
        raise ValueError("exact funded lifecycle measurement input required")
    contract = validate_contract(value["contract"])
    if v2 != signal_policies_present(contract):
        raise ValueError("lifecycle input and contract versions differ")
    if expected_contract is not None and contract != expected_contract:
        raise ValueError("checkpoint inputs differ from the registered lifecycle contract")
    index = frame.index
    if (not isinstance(index, pd.DatetimeIndex) or str(index.tz) != "UTC" or index.hasnans
            or not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError("checkpoint inputs require the exact UTC engine clock")
    owners = value["measurements"]
    if not isinstance(owners, dict) or set(owners) != set(contract["checkpoints"]):
        raise ValueError("checkpoint measurements differ from their owner roster")
    iso = [stamp.isoformat() for stamp in index]
    keys = set(iso)
    closes = _close_nanoseconds(index)
    for owner, policy in contract["checkpoints"].items():
        rows = owners[owner]
        if policy is None:
            if rows != {}:
                raise ValueError("absent checkpoint cannot consume measurement inputs")
            continue
        if not isinstance(rows, dict) or rows.keys() != keys:
            raise ValueError("checkpoint measurements must cover every exact engine bar")
        names = {row["feature"] for row in policy["conditions"]} - {POSITION_RETURN}
        receipts = {name: [] for name in names}
        for key in iso:
            envelope = rows[key]
            if not isinstance(envelope, dict) or envelope.keys() != names:
                raise ValueError("checkpoint measurement fields differ from consumed features")
            for name, item in envelope.items():
                if not isinstance(item, dict) or item.keys() != _ENVELOPE:
                    raise ValueError("exact checkpoint value/availability envelope required")
                if item["value"] is not None:
                    _number(item["value"], "checkpoint value")
                receipts[name].append(item["available_at"])
        # Receipts per feature: one vectorised parse (exact scalar path for any doubtful value),
        # at/after each bar's close and never moving backwards.
        for name in sorted(receipts):
            available = _utc_nanoseconds(receipts[name], "checkpoint receipt")
            if len(available) and ((available < closes).any() or (np.diff(available) < 0).any()):
                raise ValueError("checkpoint receipt precedes close or moves backwards")
    if v2:
        for roster, inputs in V2_ROSTERS.items():
            owners = value[inputs]
            if not isinstance(owners, dict) or set(owners) != set(contract[roster]):
                raise ValueError(f"{inputs} differ from their owner roster")
            for owner, policy in contract[roster].items():
                if policy is None:
                    if owners[owner] != {}:
                        raise ValueError(f"absent {roster} policy cannot consume inputs")
                    continue
                _validate_signal_rows(owners[owner], index, inputs, numeric=roster in RISK_ROSTERS,
                                      keys=iso, key_set=keys, closes=closes)
    # Callers that only read (hash/codec) skip the full defensive copy of every bar's envelopes.
    return copy.deepcopy(value) if detach else value


def engine_metadata(frame):
    """Metadata consumed by v8 only, included in both hash and safe codec.

Component ownership is included so changing direction/owner cannot silently
reuse a lifecycle input hash. Ordinary legacy attrs remain non-authoritative.
"""
    if ATTR not in frame.attrs:
        return None
    # Read-only consumers (input hash, safe codec): validated, not copied.
    value = {ATTR: validate_frame_inputs(frame, detach=False)}
    if ("signal_policies" in frame.attrs) != ("portfolio_program_hash" in frame.attrs):
        raise ValueError("checkpoint component ownership must include its portfolio hash")
    for key in ("signal_policies", "portfolio_program_hash"):
        if key in frame.attrs:
            value[key] = copy.deepcopy(frame.attrs[key])
    return value
