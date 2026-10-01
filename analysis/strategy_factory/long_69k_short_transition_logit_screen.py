# -*- coding: utf-8 -*-
"""Interpretable causal logit screen for true LONG-to-SHORT transitions.

Models are fitted only on the first 150 chronological parent trades, thresholds
are chosen with the following 50, and the last 50 remain a sealed lockbox until
one configuration is selected.  Late-profit-collapse and other path families
are excluded from classifier fitting but remain in the economic exit ledger.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402


VERSION = "long_69k_short_transition_logit_screen_v1"
REPORTS = ROOT / "analysis/reports"
TRADES = REPORTS / "long_69k_raw_parent_trade_autopsy_20260831.csv"
FEATURES = REPORTS / "long_69k_late_maturity_short_transition_features_v1_20260901.csv"
REPORT = REPORTS / "long_69k_short_transition_logit_screen_v1_20260901.json"
CSV = REPORTS / "long_69k_short_transition_logit_screen_v1_20260901.csv"

HOURS = (12, 18)
CS = (0.03, 0.10, 0.30, 1.0, 3.0)
THRESHOLDS = (0.50, 0.60, 0.70, 0.80, 0.90)
FEATURE_COLUMNS = (
    "close_return_bps", "return_1h_bps", "return_3h_bps", "return_6h_bps",
    "close_vs_avwap_bps", "below_entry_fraction_6h", "downside_efficiency_6h",
    "range_position_6h", "lower_high_count_6h", "lower_low_count_6h",
    "bars_5m_since_high", "relative_strength_6h_bps", "peer_positive_count_6h",
    "delta_ratio_1h", "delta_ratio_3h", "delta_ratio_6h",
    "sum_open_interest_1h_change", "sum_open_interest_3h_change", "sum_open_interest_6h_change",
    "count_long_short_ratio_1h_last", "sum_taker_long_short_vol_ratio_1h_last",
    "sum_toptrader_long_short_ratio_1h_change", "realized_vol_3h", "range_3h_bps",
)


def _summary(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    winners, losers = values[values > 0.0], values[values < 0.0]
    equity = np.cumsum(values)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])
    return {
        "n": int(len(values)), "net_bps": float(values.sum()),
        "pf": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "dd_bps": float(np.max(peaks[1:] - equity)) if len(values) else 0.0,
    }


def _period(frame: pd.DataFrame) -> dict[str, Any]:
    delta = frame["alt_bps"] - frame["base_bps"]
    win, loss, fired = frame["outcome"].eq("WIN"), frame["outcome"].eq("LOSS"), frame["fired"]
    target = frame["transition_group"].eq("TRUE_DIRECTIONAL_FAILURE")
    late = frame["transition_group"].eq("LATE_MATURE")
    saved = float(delta.loc[loss & (delta > 0.0)].sum())
    sacrificed = float(delta.loc[win & (delta < 0.0)].sum())
    return {
        "base": _summary(frame["base_bps"]), "alternative": _summary(frame["alt_bps"]),
        "delta_bps": float(delta.sum()), "triggers": int(fired.sum()),
        "true_failure_triggered": int((fired & target).sum()), "late_mature_triggered": int((fired & late).sum()),
        "loser_saved_bps": saved, "winner_sacrificed_bps": sacrificed,
        "saved_to_sacrificed": saved / abs(sacrificed) if sacrificed < 0.0 else None,
        "winner_improved_bps": float(delta.loc[win & (delta > 0.0)].sum()),
        "loser_harmed_bps": float(delta.loc[loss & (delta < 0.0)].sum()),
    }


def _auc(frame: pd.DataFrame, lo: int, hi: int) -> float | None:
    subset = frame.iloc[lo:hi]
    subset = subset[subset["transition_group"].isin(["LATE_MATURE", "TRUE_DIRECTIONAL_FAILURE"])]
    if subset["is_failure"].nunique() < 2:
        return None
    return float(roc_auc_score(subset["is_failure"], subset["failure_probability"]))


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values("trade_order", kind="stable").reset_index(drop=True)
    folds = [_period(ordered.iloc[index]) for index in np.array_split(np.arange(len(ordered)), 5)]
    return {
        "full": _period(ordered), "train": _period(ordered.iloc[:150]),
        "tune": _period(ordered.iloc[150:200]), "lockbox": _period(ordered.iloc[200:250]),
        "auc": {"train": _auc(ordered, 0, 150), "tune": _auc(ordered, 150, 200), "lockbox": _auc(ordered, 200, 250)},
        "positive_folds": int(sum(item["delta_bps"] > 0.0 for item in folds)), "folds": folds,
        "by_symbol": {symbol: _period(group) for symbol, group in ordered.groupby("symbol", sort=True)},
    }


def run() -> dict[str, Any]:
    trades = pd.read_csv(TRADES).sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    trades["trade_order"] = np.arange(len(trades))
    features = pd.read_csv(FEATURES)
    if len(trades) != 250 or not np.isclose(trades["source_net_bps"].sum(), 69255.74988684537, atol=1e-6):
        raise RuntimeError("Frozen parent mismatch")
    base_columns = ["trade_id", "trade_order", "symbol", "signal_time", "outcome", "path_family", "source_net_bps"]
    results: list[dict[str, Any]] = []
    ledgers: list[pd.DataFrame] = []
    model_cache: dict[tuple[int, float], tuple[Pipeline, pd.DataFrame]] = {}

    for hour in HOURS:
        snapshot = features[features["checkpoint_hour"] == hour].copy()
        frame = trades[base_columns].merge(snapshot[["trade_id", "next_open_net_bps", "transition_group", *FEATURE_COLUMNS]], on="trade_id", how="left")
        frame["is_failure"] = frame["transition_group"].eq("TRUE_DIRECTIONAL_FAILURE").astype(int)
        fit_mask = frame["trade_order"].lt(150) & frame["transition_group"].isin(["LATE_MATURE", "TRUE_DIRECTIONAL_FAILURE"])
        for c_value in CS:
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("logit", LogisticRegression(C=c_value, class_weight="balanced", penalty="l2", solver="liblinear", max_iter=2000, random_state=0)),
            ])
            model.fit(frame.loc[fit_mask, FEATURE_COLUMNS], frame.loc[fit_mask, "is_failure"])
            probability = model.predict_proba(frame.loc[:, FEATURE_COLUMNS])[:, 1]
            scored = frame.copy()
            scored["failure_probability"] = probability
            model_cache[(hour, c_value)] = (model, scored)
            for threshold in THRESHOLDS:
                ledger = scored.copy()
                ledger["base_bps"] = ledger["source_net_bps"].astype(float)
                ledger["fired"] = ledger["failure_probability"] >= threshold
                ledger["alt_bps"] = ledger["base_bps"]
                ledger.loc[ledger["fired"], "alt_bps"] = ledger.loc[ledger["fired"], "next_open_net_bps"]
                metrics = _evaluate(ledger)
                name = f"h{hour}_logitC{c_value:g}_p{threshold:.2f}"
                results.append({"name": name, "hour": hour, "C": c_value, "threshold": threshold, "metrics": metrics})
                ledger.insert(0, "scenario", name)
                ledgers.append(ledger[["scenario", "trade_id", "trade_order", "symbol", "signal_time", "outcome", "path_family", "transition_group", "failure_probability", "fired", "base_bps", "alt_bps"]])

    eligible = [
        item for item in results
        if item["metrics"]["train"]["delta_bps"] > 0.0
        and item["metrics"]["tune"]["delta_bps"] > 0.0
        and item["metrics"]["train"]["triggers"] >= 3
        and item["metrics"]["tune"]["triggers"] >= 1
    ]
    eligible.sort(key=lambda item: min(item["metrics"]["train"]["delta_bps"], item["metrics"]["tune"]["delta_bps"]), reverse=True)
    selected = eligible[0] if eligible else None
    lockbox_pass = bool(
        selected
        and selected["metrics"]["lockbox"]["delta_bps"] > 0.0
        and (selected["metrics"]["lockbox"]["saved_to_sacrificed"] or 0.0) > 1.0
    )
    coefficients = None
    if selected:
        model, _ = model_cache[(selected["hour"], selected["C"])]
        values = model.named_steps["logit"].coef_[0]
        coefficients = sorted(
            [{"feature": feature, "standardized_coefficient": float(value)} for feature, value in zip(FEATURE_COLUMNS, values)],
            key=lambda item: abs(item["standardized_coefficient"]), reverse=True,
        )
    payload: dict[str, Any] = {
        "schema_version": VERSION, "report": "LONG_69K_SHORT_TRANSITION_LOGIT_SCREEN", "research_only": True,
        "parent_core": {"trades": len(trades), "net_bps": float(trades["source_net_bps"].sum()), "status": "FROZEN"},
        "contract": {"fit": "first 150 chronological trades", "threshold_tune": "trades 150:200", "sealed_lockbox": "trades 200:250", "features": FEATURE_COLUMNS},
        "scenario_count": len(results), "results": results, "selected_pre_lockbox": selected,
        "selected_coefficients": coefficients, "selected_lockbox_pass": lockbox_pass,
        "decision": "RAW_SCHEDULER_REPLAY_REQUIRED" if lockbox_pass else "NO_ROBUST_LOGIT_SHORT_TRANSITION_GATE",
        "ledger": str(CSV.relative_to(ROOT)).replace("\\", "/"),
    }
    pd.concat(ledgers, ignore_index=True).to_csv(CSV, index=False, encoding="utf-8-sig", float_format="%.12g")
    payload["report_hash"] = canonical_hash({**payload, "report_hash": None})
    REPORT.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run()
    top = sorted(
        [{"name": item["name"], "full": item["metrics"]["full"]["delta_bps"], "train": item["metrics"]["train"]["delta_bps"], "tune": item["metrics"]["tune"]["delta_bps"], "lockbox": item["metrics"]["lockbox"]["delta_bps"], "auc": item["metrics"]["auc"], "triggers": item["metrics"]["full"]["triggers"], "saved_ratio": item["metrics"]["full"]["saved_to_sacrificed"]} for item in result["results"]],
        key=lambda item: item["full"], reverse=True,
    )[:12]
    print(json.dumps({"decision": result["decision"], "selected": result["selected_pre_lockbox"], "coefficients": result["selected_coefficients"], "top": top}, indent=2, ensure_ascii=False, default=str))
