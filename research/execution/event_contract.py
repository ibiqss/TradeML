"""Versioned observed-book execution facts; never manufacture a quote path.

This validates captured content, not provider authenticity or real exchange fills.
All clocks are UTC, snapshots are full books (not unsequenced depth deltas).
"""
import copy
import math
import pandas as pd

MODEL = "observed_depth_mark_events_v1"
SCHEMA = "registered_observed_execution_v1"
POLICY_FIELDS = {"latency_ms", "entry_ttl_ms", "exit_ttl_ms", "max_quote_age_ms",
                 "max_mark_age_ms", "max_observation_gap_ms", "liquidation_fee_bps"}


def stamp(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None or t.utcoffset().total_seconds() != 0:
        raise ValueError("execution fact requires an explicit UTC timestamp")
    return t


def number(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError("execution fact requires a finite nonnegative number")
    return float(value)


def validate_policy(policy):
    if not isinstance(policy, dict) or set(policy) != POLICY_FIELDS:
        raise ValueError("exact observed execution policy required")
    for name, value in policy.items():
        number(value, positive=name != "latency_ms" and name != "liquidation_fee_bps")
        if name.endswith("_ms") and (type(value) is not int or value > 3600000):
            raise ValueError("execution timing must be bounded integer milliseconds")
    if policy["entry_ttl_ms"] <= policy["latency_ms"] or policy["exit_ttl_ms"] <= policy["latency_ms"]:
        raise ValueError("execution TTL must leave time after transport latency")
    if policy["liquidation_fee_bps"] > 10000: raise ValueError("liquidation fee must be bounded to notional")


def validate_capture(capture, symbols, left, right, policy):
    validate_policy(policy)
    left, right = stamp(left), stamp(right)
    if (not isinstance(capture, dict) or set(capture) != {"schema_version", "start", "end", "streams"}
            or capture["schema_version"] != SCHEMA or stamp(capture["start"]) != left or stamp(capture["end"]) != right
            or not isinstance(capture["streams"], dict) or set(capture["streams"]) != set(symbols)):
        raise ValueError("observed execution capture identity/scope mismatch")
    result = copy.deepcopy(capture)
    for symbol, rows in result["streams"].items():
        if not isinstance(rows, list) or not rows:
            raise ValueError("NON_COMPARABLE: observed book stream is empty")
        previous = None
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"sequence", "exchange_at", "available_at", "mark_at", "mark_price", "bids", "asks"}:
                raise ValueError("exact full-book/mark event fields required")
            when, exchange, mark = (stamp(row[k]) for k in ("available_at", "exchange_at", "mark_at"))
            if not left <= when < right or exchange > when or mark > when:
                raise ValueError("future/out-of-scope quote or mark")
            if type(row["sequence"]) is not int or row["sequence"] < 0:
                raise ValueError("integer capture sequence required")
            if previous and (when <= previous[0] or row["sequence"] != previous[1] + 1):
                raise ValueError("duplicate/out-of-order/gapped capture sequence")
            number(row["mark_price"], positive=True)
            for side in ("bids", "asks"):
                levels = row[side]
                if not isinstance(levels, list) or not levels:
                    raise ValueError("full-book levels required")
                prices = []
                for level in levels:
                    if not isinstance(level, list) or len(level) != 2:
                        raise ValueError("book level must be [price, quantity]")
                    prices.append(number(level[0], positive=True))
                    number(level[1], positive=True)
                if prices != sorted(set(prices), reverse=side == "bids"):
                    raise ValueError("book levels must be unique and price sorted")
            if row["bids"][0][0] >= row["asks"][0][0]:
                raise ValueError("crossed full book")
            previous = (when, row["sequence"])
    return result


def validate_tiers(tiers, symbols):
    if not isinstance(tiers, dict) or set(tiers) != set(symbols):
        raise ValueError("dated maintenance tiers require the exact universe")
    for rows in tiers.values():
        if not isinstance(rows, list) or not rows:
            raise ValueError("maintenance tiers missing")
        periods = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"valid_from", "valid_until", "tiers"}:
                raise ValueError("exact dated tier fields required")
            left, right = stamp(row["valid_from"]), stamp(row["valid_until"])
            if left >= right: raise ValueError("nonpositive tier validity interval")
            periods.append((left, right))
            floor = 0.0
            prior_requirement = 0.0
            if not isinstance(row["tiers"], list) or not row["tiers"]:
                raise ValueError("nonempty maintenance tiers required")
            for tier in row["tiers"]:
                if not isinstance(tier, dict) or set(tier) != {"notional_floor", "notional_cap", "maintenance_rate", "maintenance_deduction"}:
                    raise ValueError("exact tier fields required")
                values = {k:number(v) for k,v in tier.items()}
                if (values["notional_floor"] != floor or values["notional_cap"] <= floor
                        or not 0 < values["maintenance_rate"] < 1):
                    raise ValueError("maintenance tiers must be contiguous with positive rates")
                requirement = floor * values["maintenance_rate"] - values["maintenance_deduction"]
                if requirement < -1e-8 or abs(requirement - prior_requirement) > 1e-8:
                    raise ValueError("maintenance deduction must preserve continuity at tier boundary")
                floor = values["notional_cap"]
                prior_requirement = floor * values["maintenance_rate"] - values["maintenance_deduction"]
        periods.sort()
        if any(b[0] < a[1] for a,b in zip(periods, periods[1:])):
            raise ValueError("overlapping dated maintenance tiers")


def maintenance(tiers, symbol, now, notional):
    rows = [r for r in tiers[symbol] if stamp(r["valid_from"]) <= now < stamp(r["valid_until"])]
    if len(rows) != 1: raise ValueError("NON_COMPARABLE: dated maintenance interval missing")
    for tier in rows[0]["tiers"]:
        if tier["notional_floor"] <= notional <= tier["notional_cap"]:
            return max(0.0, notional * tier["maintenance_rate"] - tier["maintenance_deduction"])
    raise ValueError("NON_COMPARABLE: notional outside captured maintenance tiers")


def coverage(capture, policy):
    left, right = stamp(capture["start"]), stamp(capture["end"])
    limit = pd.Timedelta(milliseconds=policy["max_observation_gap_ms"])
    gaps = {}
    stale = {}
    for symbol, rows in capture["streams"].items():
        times = [left, *[stamp(r["available_at"]) for r in rows], right]
        gaps[symbol] = sum(b-a > limit for a,b in zip(times, times[1:]))
        stale[symbol] = sum(stamp(r["available_at"])-stamp(r["exchange_at"]) > pd.Timedelta(milliseconds=policy["max_quote_age_ms"])
            or stamp(r["available_at"])-stamp(r["mark_at"]) > pd.Timedelta(milliseconds=policy["max_mark_age_ms"]) for r in rows)
    return dict(complete=not any(gaps.values()) and not any(stale.values()), gaps=gaps, stale_snapshots=stale)
