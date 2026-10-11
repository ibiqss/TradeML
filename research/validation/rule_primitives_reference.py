"""Independent scalar implementations of extended past-only expressions.

Do not import the production primitive/interpreter. Shared schema validation
is a boundary, not a substitute for independently recomputing each value.
"""
from __future__ import annotations

import math
import numpy as np


_EXACT_SCALE = 1 << 1074


def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting (independent of numpy.linalg)."""
    size = len(vector)
    a = [list(map(float, matrix[r])) + [float(vector[r])] for r in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-300:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, size):
            factor = a[r][col] / a[col][col]
            for c in range(col, size + 1):
                a[r][c] -= factor * a[col][c]
    beta = [0.0] * size
    for r in range(size - 1, -1, -1):
        beta[r] = (a[r][size] - math.fsum(a[r][c] * beta[c] for c in range(r + 1, size))) / a[r][r]
    return beta


def reference_ridge(node, expression):
    """Scalar re-implementation of the causal rolling ridge forecast."""
    inputs = [np.asarray(expression(child), dtype=float) for child in node["inputs"]]
    target = np.asarray(expression(node["target"]), dtype=float)
    n, h, k = len(target), node["horizon_bars"], len(inputs)
    labels = [math.nan] * n
    for i in range(n - h):
        if math.isfinite(target[i]) and math.isfinite(target[i + h]) and target[i] != 0:
            labels[i] = target[i + h] / target[i] - 1
    out, beta = np.full(n, np.nan), None
    for t in range(n):
        if t % node["refit_bars"] == 0:
            beta = None
            rows = []
            for i in range(max(0, t - h - node["train_bars"] + 1), t - h + 1):
                x = [1.0] + [value[i] for value in inputs]
                if all(math.isfinite(v) for v in x) and math.isfinite(labels[i]):
                    rows.append((x, labels[i]))
            if len(rows) >= node["min_train"]:
                size = k + 1
                gram = [[math.fsum(x[a] * x[b] for x, _ in rows) + (node["ridge"] if a == b and a > 0 else 0.0)
                         for b in range(size)] for a in range(size)]
                moment = [math.fsum(x[a] * y for x, y in rows) for a in range(size)]
                beta = _solve(gram, moment)
        if beta is not None:
            x = [1.0] + [value[t] for value in inputs]
            if all(math.isfinite(v) for v in x):
                out[t] = math.fsum(b * v for b, v in zip(beta, x))
    out[~np.isfinite(out)] = np.nan
    return out


def reference_node(node, expression):
    op = node["op"]
    if op == "rolling_ridge":
        return reference_ridge(node, expression)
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
    finite = np.isfinite(arg)
    # A window's finite values are one contiguous slice of the finite values (same values, same order).
    finite_values = arg[finite]
    finite_before = np.concatenate([[0], np.cumsum(finite)]).tolist()
    exact_prefix = None
    if op in {"rolling_sum", "rolling_mean"}:
        # Every finite double is an integer multiple of 2**-1074, so exact window sums are integer
        # prefix differences; int / int true division rounds correctly, exactly like math.fsum.
        exact_prefix, running = [0], 0
        for value in finite_values.tolist():
            numerator, denominator = value.as_integer_ratio()
            running += numerator * (_EXACT_SCALE // denominator)
            exact_prefix.append(running)
    for i in range(len(arg)):
        if op == "clip":
            if math.isfinite(arg[i]): out[i] = min(node["upper"], max(node["lower"], arg[i]))
            continue
        first, last = finite_before[max(0, i + 1 - node["bars"])], finite_before[i + 1]
        count = last - first
        if count < node["min_periods"]:
            continue
        if exact_prefix is not None:
            total = exact_prefix[last] - exact_prefix[first]
            # A zero exact sum keeps math.fsum's signed zero.
            value = total / _EXACT_SCALE if total else math.fsum(finite_values[first:last])
            out[i] = value if op == "rolling_sum" else value / count
            continue
        values = finite_values[first:last]
        if op == "rolling_rank":
            if math.isfinite(arg[i]):
                less = int(np.count_nonzero(values < arg[i]))
                equal = int(np.count_nonzero(values == arg[i]))
                out[i] = (less + (equal + 1) / 2) / count
        elif op == "rolling_sum": out[i] = math.fsum(values)
        elif op == "rolling_mean": out[i] = math.fsum(values) / count
        elif op == "rolling_min": out[i] = float(values.min())
        elif op == "rolling_max": out[i] = float(values.max())
        elif op == "rolling_std" and count > 1:
            mean = math.fsum(values) / count
            deviation = values - mean
            out[i] = math.sqrt(math.fsum(deviation * deviation)/(count-1))
        elif op == "rolling_median":
            ordered = np.sort(values)
            middle = count // 2
            out[i] = float(ordered[middle]) if count % 2 else float(ordered[middle-1] / 2 + ordered[middle] / 2)
    out[~np.isfinite(out)] = np.nan
    return out
