"""Strict mechanism language and maintainer-owned policy; never eval/import user text."""
from __future__ import annotations

import math
import re

FEATURES = {
    "return_1", "return_3", "return_6", "return_12", "return_24", "return_48",
    "range_position_48", "close_location", "upper_wick", "lower_wick",
    "volume_ratio_24", "atr_pct", "atr_rank_240", "efficiency_96", "shock_ratio",
    "ema_gap_24", "ema_slope_12", "compression_24_96", "vwap_gap_24",
    "flow_delta", "flow_mean_6", "oi_change_6", "oi_change_24", "funding_rate",
    "peer_return_24", "relative_return_24", "breadth_24",
}
REGIMES = {"SIDEWAYS_LOWVOL", "TRANSITION"}
ID = re.compile(r"[a-z][a-z0-9_]{2,63}\Z")
PROPOSAL_KEYS = {"schema_version", "proposal_id", "regime", "title", "hypothesis", "expected_path",
                 "falsification", "setup", "trigger", "confirmation", "invalidation", "horizon_bars"}


def exact(value, keys, name):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError(f"{name}: exact fields required: {sorted(keys)}; executable/config/gate fields forbidden")


def number(value, lo, hi):
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ValueError(f"finite number in [{lo}, {hi}] required")


def operand(value, *, threshold=False):
    if type(value) in (float, int):
        number(value, -1e9, 1e9)
        return
    if not isinstance(value, dict):
        raise ValueError("numeric literal or approved feature operand required")
    if "quantile" in value:
        exact(value, {"quantile", "feature", "lag"}, "quantile")
        if not threshold:
            raise ValueError("train quantile permitted only as comparison threshold")
        number(value["quantile"], .05, .95)
    else:
        exact(value, {"feature", "lag"}, "feature")
    if value["feature"] not in FEATURES:
        raise ValueError(f"CAPABILITY_REQUIRED: unknown feature {value['feature']!r}; do not write code")
    if type(value["lag"]) is not int or not 0 <= value["lag"] <= 168:
        raise ValueError("lag must be integer 0..168; future access forbidden")


def rule(node, depth=0, count=None):
    count = count if count is not None else [0]
    count[0] += 1
    if depth > 5 or count[0] > 40 or not isinstance(node, dict):
        raise ValueError("bounded declarative rule required (depth<=5, nodes<=40)")
    if "all" in node or "any" in node:
        key = "all" if "all" in node else "any"
        exact(node, {key}, "boolean rule")
        if not isinstance(node[key], list) or not 1 <= len(node[key]) <= 8:
            raise ValueError("1..8 child conditions required")
        for child in node[key]: rule(child, depth+1, count)
    elif "within" in node:
        exact(node, {"within", "rule"}, "past-window rule")
        if type(node["within"]) is not int or not 1 <= node["within"] <= 48:
            raise ValueError("past window must be 1..48 bars")
        rule(node["rule"], depth+1, count)
    else:
        exact(node, {"left", "op", "right"}, "comparison")
        if node["op"] not in {"gt", "ge", "lt", "le", "cross_above", "cross_below"}:
            raise ValueError("unsupported comparison")
        operand(node["left"])
        operand(node["right"], threshold=True)


def validate(proposal, policy):
    exact(proposal, PROPOSAL_KEYS, "mechanism")
    if proposal["schema_version"] != "mechanism_proposal_v1" or not isinstance(proposal["proposal_id"], str) or not ID.fullmatch(proposal["proposal_id"]):
        raise ValueError("valid mechanism_proposal_v1/proposal_id required")
    if proposal["regime"] not in REGIMES:
        raise ValueError("only the two approved LONG regimes are in scope")
    for key in ("title", "hypothesis", "expected_path", "falsification"):
        if not isinstance(proposal[key], str) or not 8 <= len(proposal[key].strip()) <= 4000:
            raise ValueError(f"written {key} required (8..4000 characters)")
    if type(proposal["horizon_bars"]) is not int or proposal["horizon_bars"] not in policy["allowed_horizons"]:
        raise ValueError("horizon outside maintainer-approved menu")
    for key in ("setup", "trigger", "confirmation", "invalidation"):
        rule(proposal[key])
    return proposal


def feature_names(node):
    result=set()
    if isinstance(node,dict):
        if "feature" in node: result.add(node["feature"])
        for value in node.values(): result.update(feature_names(value))
    elif isinstance(node,list):
        for value in node: result.update(feature_names(value))
    return result
