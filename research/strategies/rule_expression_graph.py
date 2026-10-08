"""Bounded v3 expression graph for the central rule interpreter's opt-in path.

No program, experiment or gate is admitted here. Availability/receipt validation
belongs to the maintained interpreter; these equations never fabricate it.
"""
from __future__ import annotations

import math
import copy

import numpy as np
import pandas as pd

from research.strategies import rule_primitives as extended

MAX_NODES = 4096
MAX_DEPTH = 32
MAX_FEATURES = 64
BINARY = frozenset({"add", "subtract", "multiply", "divide"})
UNARY = frozenset({"lag", "difference", "pct_change", "rolling_mean", "rolling_std",
                   "rolling_min", "rolling_max", "rolling_sum", "ema", "abs"})


class ExpressionGraph:
    def __init__(self, features, frame, fields):
        if (not isinstance(features, dict) or len(features) > MAX_FEATURES
                or not isinstance(fields, (list, tuple, set, frozenset))
                or any(not isinstance(key, str) or not key.isidentifier() for key in fields)
                or any(not isinstance(key, str) or not key.isidentifier() or key in fields for key in features)):
            raise ValueError("bounded declared feature graph required")
        if any(any(token in key.lower() for token in ("future", "target", "outcome", "pnl", "label"))
               for key in fields):
            raise ValueError("outcomes/targets cannot be raw expression fields")
        if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or not set(fields).issubset(frame):
            raise ValueError("declared uniquely named raw columns required")
        if any(not pd.api.types.is_numeric_dtype(frame[key]) or pd.api.types.is_bool_dtype(frame[key]) for key in fields):
            raise ValueError("raw expression fields must be numeric")
        self._features, self.fields = copy.deepcopy(features), frozenset(fields)
        self.frame = frame.copy()
        self.frame.attrs = {}
        self._cache = {}
        count = [0]
        for name in features:
            self._validate({"feature": name}, depth=0, stack=(), count=count)

    @property
    def features(self):
        return copy.deepcopy(self._features)

    def _validate(self, node, *, depth, stack, count):
        count[0] += 1
        if count[0] > MAX_NODES or depth > MAX_DEPTH or not isinstance(node, dict):
            raise ValueError("bounded expanded expression graph required")
        def visit(child):
            self._validate(child, depth=depth+1, stack=stack, count=count)
        if set(node) == {"field"}:
            if not isinstance(node["field"], str) or node["field"] not in self.fields:
                raise ValueError("undeclared raw expression field")
        elif set(node) == {"value"}:
            try:
                finite = type(node["value"]) in (int, float) and math.isfinite(node["value"])
            except OverflowError:
                finite = False
            if not finite: raise ValueError("finite numeric expression constant required")
        elif set(node) == {"feature"}:
            name = node["feature"]
            if not isinstance(name, str) or name not in self._features or name in stack:
                raise ValueError("unknown/cyclic expression feature")
            self._validate(self._features[name], depth=depth+1, stack=(*stack, name), count=count)
        elif extended.handles(node):
            extended.validate_node(node, visit)
        elif isinstance(node.get("op"), str) and node["op"] in BINARY:
            if set(node) != {"op", "left", "right"}: raise ValueError("exact binary expression required")
            visit(node["left"])
            visit(node["right"])
        elif isinstance(node.get("op"), str) and node["op"] in UNARY:
            op = node["op"]
            if set(node) != ({"op", "arg"} if op == "abs" else {"op", "arg", "bars"}):
                raise ValueError("exact past-only expression required")
            if op != "abs" and (type(node["bars"]) is not int or not (0 if op == "lag" else 1) <= node["bars"] <= 10_000):
                raise ValueError("bounded nonnegative lag/positive window required")
            visit(node["arg"])
        else:
            raise ValueError("CAPABILITY_REQUIRED: unsupported expression")

    def validate_expression(self, node):
        self._validate(node, depth=0, stack=(), count=[0])

    def evaluate(self, node):
        self.validate_expression(node)
        return self._evaluate(node).copy()

    def _evaluate(self, node):
        if "value" in node:
            return pd.Series(float(node["value"]), index=self.frame.index)
        if "field" in node:
            return self.frame[node["field"]].astype(float).replace([np.inf, -np.inf], np.nan)
        if "feature" in node:
            name = node["feature"]
            if name not in self._cache: self._cache[name] = self._evaluate(self._features[name])
            return self._cache[name]
        op = node["op"]
        if extended.handles(node):
            return extended.evaluate_node(node, self._evaluate)
        if op in BINARY:
            left, right = self._evaluate(node["left"]), self._evaluate(node["right"])
            result = {"add": left.add, "subtract": left.sub, "multiply": left.mul, "divide": left.div}[op](
                right.mask(right.eq(0)) if op == "divide" else right)
        else:
            arg, bars = self._evaluate(node["arg"]), node.get("bars")
            if op == "abs": result = arg.abs()
            elif op == "lag": result = arg.shift(bars)
            elif op == "difference": result = arg.diff(bars)
            elif op == "pct_change": result = arg.div(arg.shift(bars).mask(arg.shift(bars).eq(0))).sub(1)
            elif op == "ema":
                result = arg.ewm(span=bars, adjust=False, min_periods=bars).mean().where(
                    arg.rolling(bars, min_periods=bars).count().eq(bars))
            else: result = getattr(arg.rolling(bars, min_periods=bars), op.removeprefix("rolling_"))()
        return result.replace([np.inf, -np.inf], np.nan)

    def history(self, node):
        self.validate_expression(node)
        return self._history(node)

    def _history(self, node):
        if "feature" in node: return self._history(self._features[node["feature"]])
        if "field" in node or "value" in node: return 0
        if extended.handles(node): return extended.history_requirement(node, self._history)
        op = node["op"]
        if op == "ema": return None
        if op in BINARY:
            left, right = self._history(node["left"]), self._history(node["right"])
            return None if left is None or right is None else max(left, right)
        prior = self._history(node["arg"])
        extra = 0 if op == "abs" else node["bars"] if op in {"lag", "difference", "pct_change"} else node["bars"]-1
        return None if prior is None else prior + extra
