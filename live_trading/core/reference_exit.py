"""Closed-bar horizon checkpoint decisions; no fitting or price prediction."""
import math
from copy import deepcopy
from .entry_schedule import entry_due_at

VERSION = "reference_checkpoint_next_open_v1"


def resolve_policy(policy, *, candidate_id, symbol):
    """Resolve an immutable per-symbol policy before it enters pending state."""
    if policy is None:
        return None
    if not isinstance(policy, dict) or policy.get("version") != VERSION:
        raise ValueError("unsupported reference exit version")
    resolved = deepcopy(policy)
    symbol = symbol.replace("/", "").replace(":USDT", "").removesuffix("USDT")
    if symbol not in {"BTC", "ETH", "SOL"}:
        raise ValueError("unsupported reference exit symbol")
    mapping = resolved.pop("extensions", None)
    if mapping is not None:
        if "extension" in resolved or not isinstance(mapping, dict) or set(mapping) - {"BTC", "SOL"}:
            raise ValueError("invalid per-symbol extension map")
        resolved["extension"] = deepcopy(mapping.get(symbol))
    if resolved.get("extension") and (candidate_id != "LONG_FROZEN_CORE_69K" or symbol == "ETH"):
        raise ValueError("extension forbidden for this reference/symbol")
    return resolved


def checkpoint(position, bar):
    """Mutate only position state already owned by the broker transaction."""
    age = position["bars_held"]
    policy = position["reference_exit"]
    if policy.get("version") != VERSION:
        raise ValueError("unsupported reference exit version")
    if age < position["exit_bars"]:
        return None
    rule = policy.get("extension")
    if rule and not position.get("extension_checked"):
        horizon = rule.get("horizon")
        if type(horizon) is not int or horizon <= position["exit_bars"]:
            raise ValueError("invalid extended horizon")
        conditions = rule.get("conditions")
        if not isinstance(conditions, list) or not conditions:
            raise ValueError("extension requires explicit conditions")
        context = dict(oi6=bar.get("oi_pct_6"), shock=bar.get("shock_ratio"),
                       close_ret_bps=(bar["close"] / position["entry_price"] - 1) * 10000)
        passed = True
        for condition in conditions:
            value = context.get(condition["feature"])
            threshold = condition.get("threshold")
            if value is None or not math.isfinite(float(value)):
                raise RuntimeError("INCOMPLETE_RECOVERY: extension context missing")
            if type(threshold) not in (int, float) or not math.isfinite(threshold):
                raise ValueError("invalid extension threshold")
            op = condition.get("operator")
            if op not in {"ge", "le"}:
                raise ValueError("invalid extension operator")
            passed &= value >= threshold if op == "ge" else value <= threshold
        position["extension_checked"] = True
        position["extension_context"] = context
        position["extension_passed"] = bool(passed)
        if passed:
            position["exit_bars"] = horizon
            return "extension"
    position["deferred_exit_reason"] = "MAX_TIME_EXTENDED" if position.get("extension_passed") else "MAX_TIME"
    position["exit_decision_candle"] = bar["timestamp"]
    position["planned_exit_time"] = entry_due_at(bar["timestamp"], position.get("entry_timeframe", "1h"), 0)
    return "exit_scheduled"
