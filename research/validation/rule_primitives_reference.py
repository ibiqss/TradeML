"""Independent scalar implementations of extended past-only expressions.

Do not import the production primitive/interpreter. Shared schema validation
is a boundary, not a substitute for independently recomputing each value.
"""
from __future__ import annotations

import math
import numpy as np


def reference_node(node, expression):
    op = node["op"]
    if op in {"row_min", "row_max", "row_median", "coalesce"}:
        operands = [np.asarray(expression(child), dtype=float) for child in node["args"]]
        if any(value.shape != operands[0].shape or value.ndim != 1 for value in operands):
            raise ValueError("row oracle requires aligned one-dimensional operands")
        out = np.full(len(operands[0]), np.nan)
        for i in range(len(out)):
            if op == "coalesce":
                out[i] = next((value[i] for value in operands if math.isfinite(value[i])), np.nan)
                continue
            values = sorted(value[i] for value in operands if math.isfinite(value[i]))
            if len(values) < node["min_count"]:
                continue
            if op == "row_min": out[i] = values[0]
            elif op == "row_max": out[i] = values[-1]
            else:
                middle = len(values) // 2
                out[i] = values[middle] if len(values) % 2 else values[middle-1] / 2 + values[middle] / 2
        return out
    arg = np.asarray(expression(node["arg"]), dtype=float)
    if arg.ndim != 1:
        raise ValueError("oracle requires a one-dimensional series")
    out = np.full(len(arg), np.nan)
    for i in range(len(arg)):
        if op == "clip":
            if math.isfinite(arg[i]): out[i] = min(node["upper"], max(node["lower"], arg[i]))
            continue
        values = [value for value in arg[max(0, i + 1 - node["bars"]):i+1] if math.isfinite(value)]
        count = len(values)
        if count < node["min_periods"]:
            continue
        if op == "rolling_rank":
            if math.isfinite(arg[i]):
                less = sum(value < arg[i] for value in values)
                equal = sum(value == arg[i] for value in values)
                out[i] = (less + (equal + 1) / 2) / count
        elif op == "rolling_sum": out[i] = math.fsum(values)
        elif op == "rolling_mean": out[i] = math.fsum(values) / count
        elif op == "rolling_min": out[i] = min(values)
        elif op == "rolling_max": out[i] = max(values)
        elif op == "rolling_std" and count > 1:
            mean = math.fsum(values) / count
            out[i] = math.sqrt(math.fsum((value-mean)**2 for value in values)/(count-1))
        elif op == "rolling_median":
            ordered = sorted(values)
            middle = count // 2
            out[i] = ordered[middle] if count % 2 else ordered[middle-1] / 2 + ordered[middle] / 2
    out[~np.isfinite(out)] = np.nan
    return out
