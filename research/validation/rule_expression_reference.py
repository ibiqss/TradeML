"""Scalar/numpy v3 expression oracle; no production expression imports."""
from __future__ import annotations

import math
import contextlib
import contextvars
import copy
import json
import numpy as np
import pandas as pd

from research.validation.rule_primitives_reference import reference_node


_SHARED_GRAPHS = contextvars.ContextVar("shared_reference_graphs", default=None)


@contextlib.contextmanager
def shared_graphs():
    """Within one oracle comparison, build each (features, frame) graph once.

    The graph is still this module's independent scalar evaluator; sharing only
    stops identical feature recomputation across exit/continuation/volatility/
    sizing checks. ``evaluate`` returns copies, so callers cannot alter the cache.
    """
    token = _SHARED_GRAPHS.set({})
    try:
        yield
    finally:
        _SHARED_GRAPHS.reset(token)


def reference_graph(features, frame):
    store = _SHARED_GRAPHS.get()
    if store is None:
        return ReferenceExpressions(features, frame)
    key = (id(frame), json.dumps(features, sort_keys=True, default=str))
    if key not in store:
        store[key] = (frame, ReferenceExpressions(features, frame))  # keep the frame alive: ids stay unique
    return store[key][1]


class ReferenceExpressions:
    def __init__(self, features, frame):
        # Copy WITHOUT attrs (the DataFrame constructor drops them): frame.copy() would deep-copy the
        # per-bar context trace first, only to discard it on the next line.
        self._features, self._frame, self._cache = copy.deepcopy(features), pd.DataFrame(frame, copy=True), {}
        self._frame.attrs = {}

    def evaluate(self, node):
        return self._evaluate(node).copy()

    def _evaluate(self, node):
        n = len(self._frame)
        if "value" in node: return np.full(n, float(node["value"]))
        if "field" in node:
            result = self._frame[node["field"]].to_numpy(dtype=float, na_value=np.nan).copy()
            result[~np.isfinite(result)] = np.nan
            return result
        if "feature" in node:
            name = node["feature"]
            if name not in self._cache: self._cache[name] = self._evaluate(self._features[name])
            return self._cache[name]
        op = node["op"]
        if op in {"row_min", "row_max", "row_median", "coalesce", "clip", "rolling_rank", "rolling_median", "rolling_ridge"} or "min_periods" in node:
            return reference_node(node, self._evaluate)
        out = np.full(n, np.nan)
        if op in {"add", "subtract", "multiply", "divide"}:
            a, b = self._evaluate(node["left"]), self._evaluate(node["right"])
            for i in range(n):
                if not math.isfinite(a[i]) or not math.isfinite(b[i]): continue
                if op == "add": out[i] = a[i]+b[i]
                elif op == "subtract": out[i] = a[i]-b[i]
                elif op == "multiply": out[i] = a[i]*b[i]
                elif b[i] != 0: out[i] = a[i]/b[i]
        else:
            a, bars = self._evaluate(node["arg"]), node.get("bars", 1)
            state, weight, count = np.nan, 1., 0
            for i in range(n):
                if op == "ema":
                    alpha = 2./(bars+1)
                    if math.isfinite(state):
                        weight *= 1-alpha
                        if math.isfinite(a[i]):
                            state = (weight*state+alpha*a[i])/(weight+alpha)
                            weight = 1.
                    elif math.isfinite(a[i]): state = a[i]
                    if math.isfinite(a[i]): count += 1
                    if count >= bars and i+1 >= bars and np.isfinite(a[i+1-bars:i+1]).all(): out[i] = state
                elif op == "abs": out[i] = abs(a[i])
                elif op == "lag":
                    if i >= bars: out[i] = a[i-bars]
                elif op in {"difference", "pct_change"}:
                    if i >= bars and math.isfinite(a[i]) and math.isfinite(a[i-bars]):
                        if op == "difference": out[i] = a[i]-a[i-bars]
                        elif a[i-bars] != 0: out[i] = a[i]/a[i-bars]-1
                elif i+1 >= bars:
                    values = a[i+1-bars:i+1]
                    if np.isfinite(values).all():
                        if op == "rolling_sum": out[i] = math.fsum(values)
                        elif op == "rolling_mean": out[i] = math.fsum(values)/bars
                        elif op == "rolling_min": out[i] = min(values)
                        elif op == "rolling_max": out[i] = max(values)
                        elif op == "rolling_std" and bars > 1: out[i] = np.std(values, ddof=1)
        out[~np.isfinite(out)] = np.nan
        return out
