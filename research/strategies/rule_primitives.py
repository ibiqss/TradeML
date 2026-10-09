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
RIDGE_FIELDS = {"op", "inputs", "target", "horizon_bars", "train_bars", "refit_bars", "min_train", "ridge"}


def rolling_ridge(features, target, *, horizon, train, refit, min_train, ridge):
    """Causal rolling ridge forecast of the h-bar forward return of ``target``.

    At bar t (refit when t % refit == 0) the model uses rows i with
    t-h-train+1 <= i <= t-h, i.e. only labels target[i+h]/target[i]-1 that
    are already closed at t. The intercept is not penalised. The prediction
    at t uses that bar's inputs and the latest fitted coefficients.
    """
    n, k = features.shape
    label = np.full(n, np.nan)
    if n > horizon:
        head, tail = target[:n - horizon], target[horizon:]
        valid = np.isfinite(head) & np.isfinite(tail) & (head != 0)
        label[:n - horizon][valid] = tail[valid] / head[valid] - 1
    design = np.column_stack([np.ones(n), features])
    penalty = np.diag([0.0] + [ridge] * k)
    out, beta = np.full(n, np.nan), None
    for t in range(n):
        if t % refit == 0:
            lo, hi = max(0, t - horizon - train + 1), t - horizon
            beta = None
            if hi >= lo:
                x, y = design[lo:hi + 1], label[lo:hi + 1]
                rows = np.isfinite(x).all(axis=1) & np.isfinite(y)
                if rows.sum() >= min_train:
                    x, y = x[rows], y[rows]
                    try:
                        beta = np.linalg.solve(x.T @ x + penalty, x.T @ y)
                    except np.linalg.LinAlgError:
                        beta = None
        if beta is not None and np.isfinite(design[t]).all():
            out[t] = float(design[t] @ beta)
    out[~np.isfinite(out)] = np.nan
    return out


def _exact(node, keys, label):
    if not isinstance(node, dict) or set(node) != set(keys):
        raise ValueError(f"{label}: exact fields required")


def _integer(value, label, maximum=MAX_WINDOW):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{label}: bounded positive integer required")


def handles(node):
    """Existing rolling ops opt in only when min_periods is explicit."""
    return isinstance(node, dict) and isinstance(node.get("op"), str) and (
        node.get("op") in ROWS | {"coalesce", "clip", "rolling_rank", "rolling_median", "rolling_ridge"}
        or node.get("op") in ROLLING and "min_periods" in node)


def validate_node(node, visit: Callable[[dict], None]):
    """Validate this node and delegate children to the bounded parent graph."""
    if not handles(node):
        raise ValueError("unsupported extended expression")
    op = node["op"]
    if op == "rolling_ridge":
        _exact(node, RIDGE_FIELDS, "rolling ridge model")
        if not isinstance(node["inputs"], list) or not 1 <= len(node["inputs"]) <= 8:
            raise ValueError("rolling ridge needs 1..8 input expressions")
        for key in ("horizon_bars", "train_bars", "refit_bars"):
            _integer(node[key], key)
        _integer(node["min_train"], "min_train", node["train_bars"])
        if node["min_train"] <= len(node["inputs"]) + 1:
            raise ValueError("rolling ridge needs more training rows than coefficients")
        try:
            finite = type(node["ridge"]) in (int, float) and math.isfinite(node["ridge"]) and node["ridge"] >= 0
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("ridge penalty must be a finite nonnegative constant")
        for child in node["inputs"] + [node["target"]]:
            visit(child)
        return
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
    if op == "rolling_ridge":
        inputs = [expression(child).replace([np.inf, -np.inf], np.nan) for child in node["inputs"]]
        target = expression(node["target"]).replace([np.inf, -np.inf], np.nan)
        values = rolling_ridge(np.column_stack([v.to_numpy(dtype=float) for v in inputs]), target.to_numpy(dtype=float),
                               horizon=node["horizon_bars"], train=node["train_bars"], refit=node["refit_bars"],
                               min_train=node["min_train"], ridge=float(node["ridge"]))
        return pd.Series(values, index=target.index)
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
    if node["op"] == "rolling_ridge":
        return None  # refit dates depend on the absolute bar position: anchored prefix, like EMA
    if node["op"] in ROWS | {"coalesce"}:
        requirements = [history(child) for child in node["args"]]
        return None if None in requirements else max(requirements)
    prior = history(node["arg"])
    return None if prior is None else prior + (0 if node["op"] == "clip" else node["bars"] - 1)
