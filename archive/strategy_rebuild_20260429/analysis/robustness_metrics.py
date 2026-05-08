# -*- coding: utf-8 -*-
"""Reusable robustness metrics for research-only strategy probes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _round(value: Any, digits: int = 4) -> float:
    try:
        numeric = float(value)
    except Exception:
        return 0.0
    if not np.isfinite(numeric):
        return 999.0 if numeric > 0 else 0.0
    return round(numeric, digits)


def _returns(events: pd.DataFrame, column: str = "stress_outcome_r_48") -> pd.Series:
    if events.empty or column not in events.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(events[column], errors="coerce").dropna()


def max_drawdown_from_returns(returns_r: pd.Series | np.ndarray, risk_pct: float = 1.0) -> float:
    equity = 100.0
    peak = equity
    worst = 0.0
    for value in np.asarray(returns_r, dtype=float):
        if not np.isfinite(value):
            continue
        equity *= 1.0 + float(value) * float(risk_pct) / 100.0
        peak = max(peak, equity)
        if peak > 0:
            worst = max(worst, (peak - equity) / peak * 100.0)
    return _round(worst)


def cliff_edge_score(events: pd.DataFrame, horizon: int = 48) -> dict[str, Any]:
    """Score whether returns depend on stop-adjacent paths or clustered losers."""

    if events.empty:
        return {"sample": 0, "score": 1.0, "decision": "INSUFFICIENT_SAMPLE"}
    mae = pd.to_numeric(events.get(f"mae_r_{horizon}", pd.Series(dtype=float)), errors="coerce").dropna()
    outcome = pd.to_numeric(events.get(f"outcome_r_{horizon}", pd.Series(dtype=float)), errors="coerce").dropna()
    winners = events.loc[outcome[outcome > 0].index] if not outcome.empty else pd.DataFrame()
    winner_mae = pd.to_numeric(winners.get(f"mae_r_{horizon}", pd.Series(dtype=float)), errors="coerce").dropna()
    near_stop_rate = float((mae >= 0.80).mean()) if not mae.empty else 0.0
    winner_near_stop_rate = float((winner_mae >= 0.80).mean()) if not winner_mae.empty else 0.0
    p75_mae = float(np.percentile(mae, 75)) if not mae.empty else 0.0
    score = min(1.0, 0.45 * near_stop_rate + 0.35 * winner_near_stop_rate + 0.20 * min(1.0, p75_mae))
    decision = "PASS" if score < 0.55 and p75_mae < 1.0 else "FAIL"
    return {
        "sample": int(len(events)),
        "score": _round(score),
        "near_stop_rate": _round(near_stop_rate * 100.0),
        "winner_near_stop_rate": _round(winner_near_stop_rate * 100.0),
        "p75_mae_r": _round(p75_mae),
        "decision": decision,
    }


def monte_carlo_ruin_score(
    events: pd.DataFrame,
    *,
    n_sims: int = 1000,
    seed: int = 42,
    risk_pct: float = 1.0,
    ruin_drawdown_pct: float = 50.0,
) -> dict[str, Any]:
    """Bootstrap trade returns and estimate ruin/drawdown pressure."""

    values = _returns(events).to_numpy(dtype=float)
    if len(values) == 0:
        return {"sample": 0, "score": 1.0, "decision": "INSUFFICIENT_SAMPLE"}
    rng = np.random.default_rng(int(seed))
    final_r = np.empty(int(n_sims), dtype=float)
    max_dd = np.empty(int(n_sims), dtype=float)
    for i in range(int(n_sims)):
        sample = rng.choice(values, size=len(values), replace=True)
        final_r[i] = float(np.sum(sample))
        max_dd[i] = max_drawdown_from_returns(sample, risk_pct=risk_pct)
    ruin_rate = float(np.mean(max_dd >= float(ruin_drawdown_pct)))
    profitable_rate = float(np.mean(final_r > 0.0))
    p95_dd = float(np.percentile(max_dd, 95))
    p5_total_r = float(np.percentile(final_r, 5))
    score = min(1.0, 0.50 * ruin_rate + 0.30 * max(0.0, p95_dd / ruin_drawdown_pct) + 0.20 * max(0.0, 1.0 - profitable_rate))
    decision = "PASS" if p95_dd < ruin_drawdown_pct and p5_total_r > 0 and profitable_rate >= 0.75 else "FAIL"
    return {
        "sample": int(len(values)),
        "simulations": int(n_sims),
        "seed": int(seed),
        "score": _round(score),
        "p5_total_r": _round(p5_total_r),
        "median_total_r": _round(np.percentile(final_r, 50)),
        "p95_max_drawdown_pct": _round(p95_dd),
        "ruin_rate": _round(ruin_rate * 100.0),
        "profitable_rate": _round(profitable_rate * 100.0),
        "decision": decision,
    }


def walk_forward_decay_score(events: pd.DataFrame, windows: int = 6, horizon: int = 48) -> dict[str, Any]:
    """Measure chronological decay using expanding train and next-window OOS."""

    if events.empty or len(events) < 2:
        return {"sample": int(len(events)), "score": 1.0, "decision": "INSUFFICIENT_SAMPLE", "windows": []}
    ordered = events.sort_values("signal_time").reset_index(drop=True)
    chunks = [chunk for chunk in np.array_split(ordered.index, max(2, int(windows))) if len(chunk)]
    rows: list[dict[str, Any]] = []
    retentions: list[float] = []
    for idx in range(1, len(chunks)):
        train_idx = np.concatenate([np.asarray(chunk) for chunk in chunks[:idx]])
        test_idx = np.asarray(chunks[idx])
        train_ret = pd.to_numeric(ordered.loc[train_idx, f"stress_outcome_r_{horizon}"], errors="coerce").dropna()
        test_ret = pd.to_numeric(ordered.loc[test_idx, f"stress_outcome_r_{horizon}"], errors="coerce").dropna()
        train_exp = float(train_ret.mean()) if not train_ret.empty else 0.0
        test_exp = float(test_ret.mean()) if not test_ret.empty else 0.0
        retention = test_exp / train_exp if train_exp > 0 else 0.0
        retentions.append(retention)
        rows.append(
            {
                "window": idx,
                "train_sample": int(len(train_ret)),
                "oos_sample": int(len(test_ret)),
                "train_stress_expectancy_r": _round(train_exp),
                "oos_stress_expectancy_r": _round(test_exp),
                "retention": _round(retention),
            }
        )
    median_retention = float(np.median(retentions)) if retentions else 0.0
    final_retention = float(retentions[-1]) if retentions else 0.0
    positive_oos = sum(1 for row in rows if float(row["oos_stress_expectancy_r"]) > 0.0)
    score = min(1.0, 0.55 * max(0.0, 1.0 - median_retention) + 0.30 * max(0.0, 1.0 - final_retention) + 0.15 * max(0.0, 1.0 - positive_oos / max(1, len(rows))))
    decision = "PASS" if median_retention >= 0.50 and final_retention >= 0.50 and positive_oos >= max(1, int(np.ceil(len(rows) * 0.60))) else "FAIL"
    return {
        "sample": int(len(events)),
        "score": _round(score),
        "median_retention": _round(median_retention),
        "final_retention": _round(final_retention),
        "positive_oos_windows": int(positive_oos),
        "windows": rows,
        "decision": decision,
    }


def parameter_neighborhood_score(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize edge stability across neighboring risk/path guards."""

    if not rows:
        return {"variants": 0, "decision": "INSUFFICIENT_SAMPLE"}
    expectancies = np.array([float(row.get("stress_expectancy_r", 0.0) or 0.0) for row in rows], dtype=float)
    samples = np.array([int(row.get("sample", 0) or 0) for row in rows], dtype=int)
    positive = float(np.mean(expectancies > 0.0)) if len(expectancies) else 0.0
    median = float(np.median(expectancies)) if len(expectancies) else 0.0
    worst_decile = float(np.percentile(expectancies, 10)) if len(expectancies) else 0.0
    min_sample = int(samples.min()) if len(samples) else 0
    decision = "PASS" if median > 0 and worst_decile > 0 and positive >= 0.70 and min_sample >= 80 else "FAIL"
    return {
        "variants": int(len(rows)),
        "median_stress_expectancy_r": _round(median),
        "worst_decile_stress_expectancy_r": _round(worst_decile),
        "positive_variant_rate": _round(positive * 100.0),
        "min_sample": min_sample,
        "decision": decision,
    }
