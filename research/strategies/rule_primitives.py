"""Past-only expression primitives for an explicit future rule schema.

These helpers do not extend v1/v2 admission by themselves. The maintained
interpreter must opt in via a new schema/source identity. No market files,
candidate names, execution results or historical search modules are inputs.
"""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

ROLLING = frozenset({"rolling_mean", "rolling_std", "rolling_min", "rolling_max",
                     "rolling_sum", "rolling_median", "rolling_rank"})
ROWS = frozenset({"row_min", "row_max", "row_median"})
MAX_WINDOW = 10_000
MAX_ARGS = 16


def _exact(node, keys, label):
    if not isinstance(node, dict) or set(node) != set(keys):
        raise ValueError(f"{label}: exact fields required")


def _integer(value, label, maximum=MAX_WINDOW):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{label}: bounded positive integer required")


def handles(node):
    """Existing rolling ops opt in only when min_periods is explicit."""
    return isinstance(node, dict) and isinstance(node.get("op"), str) and (
        node.get("op") in ROWS | {"coalesce", "clip", "rolling_rank", "rolling_median"}
        or node.get("op") in ROLLING and "min_periods" in node)


def validate_node(node, visit: Callable[[dict], None]):
    """Validate this node and delegate children to the bounded parent graph."""
    if not handles(node):
        raise ValueError("unsupported extended expression")
    op = node["op"]
    if op in ROLLING:
        _exact(node, {"op", "arg", "bars", "min_periods"}, "rolling feature")
        _integer(node["bars"], "rolling bars")
        _integer(node["min_periods"], "rolling min_periods", node["bars"])
        visit(node["arg"])
    elif op in ROWS | {"coalesce"}:
        _exact(node, {"op", "args"} if op == "coalesce" else {"op", "args", "min_count"}, "row feature")
        if not isinstance(node["args"], list) or not 1 <= len(node["args"]) <= MAX_ARGS:
            raise ValueError("bounded nonempty row operands required")
        if op != "coalesce": _integer(node["min_count"], "row min_count", len(node["args"]))
        for child in node["args"]:
            visit(child)
    else:
        _exact(node, {"op", "arg", "lower", "upper"}, "clip feature")
        for name in ("lower", "upper"):
            value = node[name]
            try:
                finite = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError("clip bounds must be finite numeric constants")
        if node["lower"] > node["upper"]:
            raise ValueError("clip bounds are inverted")
        visit(node["arg"])


def evaluate_node(node, expression: Callable[[dict], pd.Series]):
    """Pandas implementation. Missing values are counted, never fabricated."""
    op = node["op"]
    if op in ROWS | {"coalesce"}:
        operands = []
        for child in node["args"]:
            value = expression(child).replace([np.inf, -np.inf], np.nan).copy()
            value.attrs = {}
            operands.append(value)
        if any(not operand.index.equals(operands[0].index) for operand in operands):
            raise ValueError("row operands must share the exact decision clock")
        values = pd.concat(operands, axis=1)
        if op == "coalesce":
            # Ordered same-row fallbacks, never time-axis backfill.
            result = values.iloc[:,0].copy()
            for position in range(1,len(operands)):
                result = result.where(result.notna(),values.iloc[:,position])
        else:
            method = op.removeprefix("row_")
            result = getattr(values, method)(axis=1, skipna=True)
            result = result.where(values.notna().sum(axis=1).ge(node["min_count"]))
    else:
        arg = expression(node["arg"]).replace([np.inf, -np.inf], np.nan)
        if op == "clip":
            result = arg.clip(node["lower"], node["upper"])
        else:
            window = arg.rolling(node["bars"], min_periods=node["min_periods"])
            if op == "rolling_rank":
                # Current observation's average-tie rank / finite window size.
                # This is not a rank of the full series or a future window.
                result = window.rank(method="average", ascending=True, pct=True)
            else:
                result = getattr(window, op.removeprefix("rolling_"))()
    return result.replace([np.inf, -np.inf], np.nan)


def history_requirement(node, history: Callable[[dict], int | None]):
    """Full window length, not the shorter warmup, determines live history."""
    if node["op"] in ROWS | {"coalesce"}:
        requirements = [history(child) for child in node["args"]]
        return None if None in requirements else max(requirements)
    prior = history(node["arg"])
    return None if prior is None else prior + (0 if node["op"] == "clip" else node["bars"] - 1)
