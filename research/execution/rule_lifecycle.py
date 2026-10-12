"""Versioned closed-observation lifecycle primitives, independent of alpha.

Opt-in contracts only: importing this module cannot change an old registered
engine or program. Checkpoints see closed, available observations. Loss pauses
see completed cash outcomes, never unrealized PnL or labels from a future exit.
"""
from __future__ import annotations

import copy
import functools
import math
from bisect import bisect_left, bisect_right, insort
from datetime import timedelta

import pandas as pd

LOSS_SCHEMA = "closed_trade_loss_pause_v1"
CHECKPOINT_SCHEMA = "closed_checkpoint_extension_v1"
STATE_SCHEMA = "closed_trade_loss_pause_state_v1"
SIGNAL_EXIT_SCHEMA = "closed_signal_exit_v1"
CONTINUATION_SCHEMA = "closed_signal_continuation_v1"
POSITION_RISK_SCHEMA = "closed_volatility_position_risk_v1"
POSITION_RISK_FIELDS = {"schema_version", "stop_multiple", "min_stop_fraction", "max_stop_fraction",
                        "risk_per_trade_pct", "max_notional_multiple"}


TAKE_PROFIT_SCHEMA = "closed_take_profit_v1"
SCALE_OUT_SCHEMA = "closed_scale_out_v1"
SCALE_PART_SCHEMA = "closed_scale_out_part_v1"


def validate_take_profit_policy(policy):
    """Target distance = take_profit_r x the position's stop distance."""
    _exact(policy, {"schema_version", "take_profit_r"}, "take profit policy")
    if policy["schema_version"] != TAKE_PROFIT_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported take profit policy")
    _number(policy["take_profit_r"], "take_profit_r")
    if not 0 < policy["take_profit_r"] <= 100:
        raise ValueError("take profit must be a positive bounded multiple of the stop distance")


def validate_scale_out_policy(policy):
    """Split one signal into a take-profit part (fraction) and a runner."""
    part = isinstance(policy, dict) and policy.get("schema_version") == SCALE_PART_SCHEMA
    _exact(policy, {"schema_version", "fraction", "take_profit_r"} | ({"part"} if part else set()), "scale-out policy")
    if policy["schema_version"] not in {SCALE_OUT_SCHEMA, SCALE_PART_SCHEMA}:
        raise ValueError("CAPABILITY_REQUIRED: unsupported scale-out policy")
    _number(policy["fraction"], "scale-out fraction")
    if not 0 < policy["fraction"] < 1:
        raise ValueError("scale-out fraction must be strictly between 0 and 1")
    validate_take_profit_policy(dict(schema_version=TAKE_PROFIT_SCHEMA, take_profit_r=policy["take_profit_r"]))
    if part and policy["part"] not in {"A", "B"}:
        raise ValueError("scale-out part must be A (target) or B (runner)")


MAKER_SCHEMA = "maker_limit_entry_v1"


def validate_maker_policy(policy, *, base_horizon):
    """Passive limit entry: offset from the open, bounded life, maker fee."""
    _exact(policy, {"schema_version", "offset_bps", "ttl_bars", "maker_fee_bps_per_side"}, "maker entry policy")
    if policy["schema_version"] != MAKER_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported maker entry policy")
    for key in ("offset_bps", "maker_fee_bps_per_side"):
        _number(policy[key], key)
    if not 0 <= policy["offset_bps"] <= 500 or not 0 <= policy["maker_fee_bps_per_side"] <= 100:
        raise ValueError("maker offset/fee out of bounds")
    _int(policy["ttl_bars"], "maker ttl")
    if policy["ttl_bars"] >= base_horizon:
        raise ValueError("an unfilled maker entry must expire before the holding horizon")


LINK_SCHEMA = "linked_legs_v1"


def validate_link_policy(policy):
    """Components sharing a group enter together (all or none) and exit together."""
    _exact(policy, {"schema_version", "group"}, "linked legs policy")
    if policy["schema_version"] != LINK_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported linked legs policy")
    if not isinstance(policy["group"], str) or not policy["group"].strip() or policy["group"] != policy["group"].strip() or len(policy["group"]) > 128:
        raise ValueError("linked legs need an explicit group name")


RISK_BUDGET_SCHEMA = "component_risk_budget_v1"
EXPOSURE_LIMIT_SCHEMA = "net_directional_exposure_v1"


def validate_risk_budget_policy(policy):
    """Per-owner caps on that owner's own open + pending legs (% of equity)."""
    _exact(policy, {"schema_version", "max_gross_exposure_pct", "max_open_stop_risk_pct"}, "component risk budget")
    if policy["schema_version"] != RISK_BUDGET_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported component risk budget")
    for key in ("max_gross_exposure_pct", "max_open_stop_risk_pct"):
        _number(policy[key], key)
        if not 0 < policy[key] <= 1000:
            raise ValueError(f"{key} must be a positive bounded percentage")


def validate_exposure_limit_policy(policy):
    """Wallet cap on |long notional - short notional| as % of equity."""
    _exact(policy, {"schema_version", "max_net_exposure_pct"}, "net exposure limit")
    if policy["schema_version"] != EXPOSURE_LIMIT_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported net exposure limit")
    _number(policy["max_net_exposure_pct"], "max_net_exposure_pct")
    if not 0 < policy["max_net_exposure_pct"] <= 1000:
        raise ValueError("net exposure limit must be a positive bounded percentage")


def validate_position_risk_policy(policy):
    """Engine half of volatility-scaled stop and risk-budget sizing."""
    _exact(policy, POSITION_RISK_FIELDS, "position risk policy")
    if policy["schema_version"] != POSITION_RISK_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported position risk policy")
    for key in POSITION_RISK_FIELDS - {"schema_version"}:
        _number(policy[key], key)
    if not 0 < policy["stop_multiple"] <= 100:
        raise ValueError("stop multiple must be positive and bounded")
    if not 0 < policy["min_stop_fraction"] <= policy["max_stop_fraction"] < 1:
        raise ValueError("stop fraction bounds must satisfy 0 < min <= max < 1")
    if not 0 < policy["risk_per_trade_pct"] <= 100:
        raise ValueError("risk per trade must be a positive percentage of equity")
    if not 0 < policy["max_notional_multiple"] <= 1000:
        raise ValueError("notional cap must be a positive multiple of the fixed-margin notional")


def position_risk_sizing(policy, *, volatility, equity, base_notional):
    """Stop fraction = clamp(k * volatility); notional loses ~risk% of equity
    at the stop, capped at a multiple of the profile's fixed-margin notional.

    ``volatility`` is a closed-bar return-fraction estimate. Unknown or
    non-positive values return None and must block the entry.
    """
    validate_position_risk_policy(policy)
    try:
        valid = type(volatility) in (int, float) and math.isfinite(volatility) and volatility > 0
    except OverflowError:
        valid = False
    if not valid or not (math.isfinite(equity) and equity > 0) or not base_notional > 0:
        return None
    stop_fraction = min(max(policy["stop_multiple"] * volatility, policy["min_stop_fraction"]), policy["max_stop_fraction"])
    notional = min(equity * policy["risk_per_trade_pct"] / 100 / stop_fraction, policy["max_notional_multiple"] * base_notional)
    return dict(stop_fraction=stop_fraction, notional=notional, entry_volatility=float(volatility),
                sizing_equity_usdt=float(equity), risk_budget_usdt=equity * policy["risk_per_trade_pct"] / 100)


def _exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{label}: exact fields required")


def _int(value, label, minimum=1, maximum=10_000):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{label}: bounded integer required")


def _number(value, label):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{label}: finite numeric value required")


def _utc(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label}: explicit UTC timestamp string required")
    return _utc_text(value, label)


@functools.lru_cache(maxsize=1 << 16)
def _utc_text(value, label):
    """Parsed once per (text, label): the engine re-reads the same receipt/decision instants every bar."""
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label}: invalid UTC timestamp") from exc
    if pd.isna(stamp) or stamp.tzinfo is None or stamp.utcoffset() != timedelta(0):
        raise ValueError(f"{label}: explicit UTC timestamp required")
    return stamp.tz_convert("UTC")


def validate_loss_policy(policy):
    _exact(policy, {"schema_version", "loss_count", "window_hours", "pause_hours"}, "loss pause policy")
    if policy["schema_version"] != LOSS_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported loss pause policy")
    _int(policy["loss_count"], "loss count", maximum=100)
    for key in ("window_hours", "pause_hours"):
        _int(policy[key], key)


class ClosedLossPause:
    """Deterministic replay/restart state; equality at pause expiry permits entry.

Trade IDs and their exact outcome envelopes are retained for idempotence.
Records may arrive late, but may not change an earlier decision or be consumed
before availability. Observation time must be monotonic across notifications.
"""

    def __init__(self, policy):
        validate_loss_policy(policy)
        self._policy = copy.deepcopy(policy)
        self._events = {}
        self._loss_times = []
        self._pause_until = None
        self._clock = None

    @property
    def policy(self):
        return copy.deepcopy(self._policy)

    @property
    def pause_until(self):
        return None if self._pause_until is None else self._pause_until.isoformat()

    def record(self, *, trade_id, net_return_bps, outcome_available_at, observed_at):
        if not isinstance(trade_id, str) or not trade_id.strip() or trade_id != trade_id.strip():
            raise ValueError("immutable closed trade ID required")
        _number(net_return_bps, "closed net return")
        outcome = _utc(outcome_available_at, "outcome availability")
        observed = _utc(observed_at, "outcome observation")
        if outcome > observed:
            raise ValueError("future/unclosed outcome cannot update loss pause")
        if self._clock is not None and observed < self._clock:
            raise ValueError("outcome observation clock moved backwards")
        event = dict(trade_id=trade_id, net_return_bps=float(net_return_bps),
                     outcome_available_at=outcome.isoformat(), observed_at=observed.isoformat())
        if trade_id in self._events:
            old = self._events[trade_id]
            # A restart may redeliver the same outcome at a later receipt time.
            if any(old[key] != event[key] for key in ("trade_id", "net_return_bps", "outcome_available_at")):
                raise ValueError("closed trade outcome changed for the same ID")
            if observed < _utc(old["observed_at"], "previous observation"):
                raise ValueError("duplicate outcome precedes its first observation")
            self._clock = observed
            return False
        self._events[trade_id] = event
        self._clock = observed
        if net_return_bps < 0:
            # Late outcomes count at their availability, not as a newly closed
            # loss. Re-evaluate each observed loss endpoint so out-of-order
            # deliveries cannot miss a qualifying window or extend it forever.
            insort(self._loss_times, outcome)
            span = pd.Timedelta(self._policy["window_hours"] * 3600, unit="s")
            # Only windows containing the newly observed loss can change.
            first = bisect_left(self._loss_times, outcome)
            last = bisect_right(self._loss_times, outcome + span)
            for right in range(first, last):
                endpoint = self._loss_times[right]
                left = bisect_left(self._loss_times, endpoint - span)
                if right-left+1 >= self._policy["loss_count"]:
                    until = endpoint + pd.Timedelta(self._policy["pause_hours"] * 3600, unit="s")
                    self._pause_until = until if self._pause_until is None else max(self._pause_until, until)
        return True

    def blocked(self, decision_at):
        when = _utc(decision_at, "entry decision")
        if self._clock is not None and when < self._clock:
            raise ValueError("cannot query a historical decision with future loss state")
        self._clock = when
        return self._pause_until is not None and when < self._pause_until

    def snapshot(self):
        return dict(schema_version=STATE_SCHEMA, policy=self.policy,
                    events=copy.deepcopy(list(self._events.values())),
                    pause_until=self.pause_until,
                    clock=None if self._clock is None else self._clock.isoformat())

    @classmethod
    def restore(cls, snapshot, *, expected_policy):
        _exact(snapshot, {"schema_version", "policy", "events", "pause_until", "clock"}, "loss pause state")
        if snapshot["schema_version"] != STATE_SCHEMA or not isinstance(snapshot["events"], list):
            raise ValueError("unsupported loss pause state")
        validate_loss_policy(expected_policy)
        if snapshot["policy"] != expected_policy:
            raise ValueError("loss pause snapshot differs from the registered policy")
        result = cls(snapshot["policy"])
        for row in snapshot["events"]:
            _exact(row, {"trade_id", "net_return_bps", "outcome_available_at", "observed_at"}, "closed outcome")
            if not result.record(**row):
                raise ValueError("duplicate closed outcome in snapshot")
        if result.pause_until != snapshot["pause_until"]:
            raise ValueError("loss pause snapshot does not reconcile with closed outcomes")
        if snapshot["clock"] is not None:
            clock = _utc(snapshot["clock"], "state clock")
            if result._clock is not None and clock < result._clock:
                raise ValueError("state clock precedes consumed outcome")
            result._clock = clock
        elif result._clock is not None:
            raise ValueError("consumed outcome requires a state clock")
        return result


def validate_checkpoint_policy(policy, *, base_horizon, features):
    _int(base_horizon, "base horizon")
    if not isinstance(features, (set, frozenset, list, tuple)) or any(
        not isinstance(name, str) or not name.isidentifier()
        or any(token in name.lower() for token in ("future", "target", "outcome", "pnl", "label"))
        for name in features
    ):
        raise ValueError("checkpoint requires declared contemporaneous market/position measurements")
    _exact(policy, {"schema_version", "checkpoint_bars", "horizon_bars", "conditions"}, "checkpoint policy")
    if policy["schema_version"] != CHECKPOINT_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported checkpoint policy")
    _int(policy["checkpoint_bars"], "checkpoint")
    _int(policy["horizon_bars"], "extended horizon")
    if policy["checkpoint_bars"] != base_horizon or policy["horizon_bars"] <= base_horizon:
        raise ValueError("extension must be decided exactly at the base exit and lengthen it")
    conditions = policy["conditions"]
    if not isinstance(conditions, list) or not 1 <= len(conditions) <= 16:
        raise ValueError("bounded nonempty checkpoint conditions required")
    for condition in conditions:
        _exact(condition, {"feature", "op", "threshold"}, "checkpoint condition")
        if not isinstance(condition["feature"], str) or condition["feature"] not in features:
            raise ValueError("CAPABILITY_REQUIRED: undeclared checkpoint measurement")
        if not isinstance(condition["op"], str) or condition["op"] not in {"ge", "le"}:
            raise ValueError("unsupported checkpoint comparison")
        _number(condition["threshold"], "checkpoint threshold")


def validate_signal_exit_policy(policy, *, base_horizon):
    """Engine half of a signal exit; the condition itself is a program rule."""
    _int(base_horizon, "base horizon")
    _exact(policy, {"schema_version", "min_hold_bars"}, "signal exit policy")
    if policy["schema_version"] != SIGNAL_EXIT_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported signal exit policy")
    _int(policy["min_hold_bars"], "signal exit minimum hold")
    if policy["min_hold_bars"] > base_horizon:
        raise ValueError("signal exit minimum hold cannot exceed the base horizon")


def validate_continuation_policy(policy, *, base_horizon):
    _int(base_horizon, "base horizon")
    _exact(policy, {"schema_version", "max_horizon_bars"}, "continuation policy")
    if policy["schema_version"] != CONTINUATION_SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: unsupported continuation policy")
    _int(policy["max_horizon_bars"], "continuation maximum horizon")
    if policy["max_horizon_bars"] <= base_horizon:
        raise ValueError("continuation must allow holding beyond the base horizon")


def _signal(envelope, when):
    """Closed boolean signal envelope; absent, late or unknown is None."""
    if envelope is None:
        return None, None
    _exact(envelope, {"value", "available_at"}, "signal envelope")
    available = _utc(envelope["available_at"], "signal availability")
    value = envelope["value"]
    if value is not None and type(value) is not bool:
        raise ValueError("signal value must be an explicit boolean or null")
    return (value if available <= when else None), available


def signal_exit_decision(policy, *, base_horizon, age, horizon, decision_at, envelope):
    """Exit at the next open when the closed exit rule is true.

    Evaluated from the minimum hold up to and including the current horizon;
    unknown or late signals never exit (the timed exit still applies).
    """
    validate_signal_exit_policy(policy, base_horizon=base_horizon)
    _int(age, "position age")
    _int(horizon, "current horizon")
    when = _utc(decision_at, "signal exit decision")
    result = dict(decision_at=when.isoformat(), age=age, status="NOT_DUE", signal=None, available_at=None)
    if not policy["min_hold_bars"] <= age <= horizon:
        return result
    value, available = _signal(envelope, when)
    result.update(signal=value, available_at=None if available is None else available.isoformat())
    result["status"] = "BLOCKED" if value is None else "EXIT" if value else "HOLD"
    return result


def continuation_decision(policy, *, base_horizon, age, horizon, decision_at, envelope):
    """At the current horizon, keep holding for another base horizon while the
    program's own closed entry signal is still true, capped at the maximum."""
    validate_continuation_policy(policy, base_horizon=base_horizon)
    _int(age, "position age")
    _int(horizon, "current horizon")
    when = _utc(decision_at, "continuation decision")
    result = dict(decision_at=when.isoformat(), age=age, status="NOT_DUE", horizon_bars=horizon,
                  signal=None, available_at=None)
    if age != horizon:
        return result
    value, available = _signal(envelope, when)
    result.update(signal=value, available_at=None if available is None else available.isoformat())
    extended = min(horizon + base_horizon, policy["max_horizon_bars"])
    if value is None:
        result["status"] = "BLOCKED"
    elif not value:
        result["status"] = "KEPT"
    elif extended <= horizon:
        result["status"] = "CAPPED"
    else:
        result.update(status="CONTINUED", horizon_bars=extended)
    return result


def checkpoint_decision(policy, *, base_horizon, age, decision_at, measurements):
    """Measurements carry value/available_at; absent/late values never extend."""
    if not isinstance(policy, dict) or not isinstance(policy.get("conditions"), list):
        raise ValueError("checkpoint policy with explicit conditions required")
    declared = {condition["feature"] for condition in policy["conditions"]
                if isinstance(condition, dict) and isinstance(condition.get("feature"), str)}
    validate_checkpoint_policy(policy, base_horizon=base_horizon, features=declared)
    _int(age, "position age")
    when = _utc(decision_at, "checkpoint decision")
    result = dict(decision_at=when.isoformat(), age=age, horizon_bars=None,
                  status="NOT_DUE", reason="outside_fixed_checkpoint", measurements={})
    if age != policy["checkpoint_bars"]:
        return result
    result["horizon_bars"] = base_horizon
    if not isinstance(measurements, dict):
        raise ValueError("checkpoint measurement mapping required")
    passed, unknown = True, False
    for condition in policy["conditions"]:
        name = condition["feature"]
        item = measurements.get(name)
        if item is None:
            unknown = True
            result["measurements"][name] = dict(status="MISSING")
            continue
        _exact(item, {"value", "available_at"}, "checkpoint measurement")
        available = _utc(item["available_at"], "measurement availability")
        value = item["value"]
        try:
            finite = type(value) in (int, float) and math.isfinite(value)
        except OverflowError:
            finite = False
        valid = finite and available <= when
        unknown |= not valid
        result["measurements"][name] = dict(status="AVAILABLE" if valid else "UNAVAILABLE",
            value=float(value) if finite else None, available_at=available.isoformat())
        if valid:
            passed &= value >= condition["threshold"] if condition["op"] == "ge" else value <= condition["threshold"]
    if unknown:
        result.update(status="BLOCKED", reason="checkpoint_measurement_unavailable")
    elif passed:
        result.update(status="EXTENDED", reason="checkpoint_conditions_met", horizon_bars=policy["horizon_bars"])
    else:
        result.update(status="KEPT", reason="checkpoint_conditions_not_met")
    return result
