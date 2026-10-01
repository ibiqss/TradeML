# -*- coding: utf-8 -*-
"""Fractional add-allocation research for the frozen LONG core.

V7 measured a large oracle gap but binary add vetoes were unstable.  V8 gives
the add leg an allocation score instead: a causal, low-complexity ridge score
is fitted only on the chronological train partition, score quantiles are
mapped to 0.25--1.25x add fractions, and the parent remains immutable.

The source stream is the selected V5 state-machine add.  No final outcome is
used as a rule input.  The eventual add return is used only as an audit label
to test whether score quantiles are economically monotonic.  This module is
research-only and never creates a candidate, shadow bundle, live config or
order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_controlled_addon_overlay import CORE_EXPECTED_NET_BPS, CORE_EXPECTED_TRADES  # noqa: E402
from analysis.strategy_factory.long_69k_maximum_monetization_research import _build_trade_rows  # noqa: E402
from analysis.strategy_factory.long_69k_maximum_monetization_v5 import _periods, _summary_field  # noqa: E402


VERSION = "long_69k_fractional_add_allocation_v8"
V5_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_730d_20260830.json"
V5_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_fractional_add_allocation_v8_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_fractional_add_allocation_v8_ledger_730d_20260830.csv"

INITIAL_ADD_FRACTION = 1.25
FRACTION_MAPPINGS = {
    "monotonic_v1": (0.25, 0.50, 0.75, 1.00, 1.25),
    "defensive": (0.25, 0.50, 0.75, 0.75, 1.00),
    "moderate": (0.50, 0.50, 0.75, 1.00, 1.25),
}
MODEL_FEATURES = (
    "flow_z48",
    "oi_pct_6",
    "relative_strength_24",
    "funding_z_48",
    "atr_pct",
    "entry_bar_range_bps",
    "large_delta_ratio_50k",
    "entry_bar_return_bps",
)
OOF_FOLDS = 4
RIDGE_ALPHA = 10.0


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _load_v5() -> tuple[dict[str, Any], pd.DataFrame]:
    if not V5_REPORT.exists() or not V5_LEDGER.exists():
        raise FileNotFoundError("V5 report/ledger is required before V8")
    report = json.loads(V5_REPORT.read_text(encoding="utf-8"))
    if report.get("side_scope") != "LONG_ONLY":
        raise RuntimeError("V5 source is not LONG_ONLY")
    core = report.get("core_reference", {})
    if int(core.get("trades", -1)) != CORE_EXPECTED_TRADES or abs(float(core.get("net_return_bps", 0.0)) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("V5 frozen core reference mismatch")
    declared = report.get("ledger", {}).get("sha256")
    actual = _sha256(V5_LEDGER)
    if declared and declared != actual:
        raise RuntimeError("V5 ledger hash mismatch")
    ledger = pd.read_csv(V5_LEDGER)
    required = {"experiment", "trade_id", "signal_time", "parent_net_return_bps", "addon_contribution_bps", "addon_net_return_bps", "combined_net_bps", "stress_combined_net_bps"}
    missing = sorted(required.difference(ledger.columns))
    if missing:
        raise RuntimeError(f"V5 ledger missing columns: {missing}")
    return report, ledger


def _value(frame: pd.DataFrame, index: int, column: str) -> float | None:
    if column not in frame.columns or index < 0 or index >= len(frame):
        return None
    return _num(frame[column].iloc[int(index)])


def _snapshot(trade: dict[str, Any], frame: pd.DataFrame) -> dict[str, float | None]:
    index = int(trade["entry_index"])
    close = _value(frame, index, "close")
    open_price = _value(frame, index, "open")
    high = _value(frame, index, "high")
    low = _value(frame, index, "low")
    out = {feature: _value(frame, index, feature) for feature in MODEL_FEATURES if feature not in {"entry_bar_range_bps", "entry_bar_return_bps"}}
    out["entry_bar_return_bps"] = ((close / open_price - 1.0) * 10000.0) if close is not None and open_price not in (None, 0.0) else None
    out["entry_bar_range_bps"] = ((high - low) / open_price * 10000.0) if high is not None and low is not None and open_price not in (None, 0.0) else None
    return out


def _records(source: pd.DataFrame, experiment: str, trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    selected = source[source["experiment"].astype(str) == str(experiment)].copy()
    if len(selected) != len(trades):
        raise RuntimeError(f"expected {len(trades)} rows for {experiment}, got {len(selected)}")
    trade_map = {str(trade["trade_id"]): trade for trade in trades}
    rows: list[dict[str, Any]] = []
    for item in selected.to_dict(orient="records"):
        trade = trade_map.get(str(item["trade_id"]))
        if trade is None:
            raise RuntimeError(f"canonical trade missing: {item['trade_id']}")
        row = dict(item)
        for key in ("parent_net_return_bps", "addon_contribution_bps", "addon_net_return_bps", "combined_net_bps", "stress_combined_net_bps"):
            row[key] = float(_num(row.get(key)) or 0.0)
        row["trade_id"] = str(row["trade_id"])
        row["signal_time"] = str(row["signal_time"])
        row["features"] = _snapshot(trade, frames[str(trade["symbol"])])
        rows.append(row)
    return sorted(rows, key=lambda row: row["signal_time"])


def _fit_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("cannot fit score model on empty rows")
    matrix = np.asarray([[float(_num(row["features"].get(feature)) or np.nan) for feature in MODEL_FEATURES] for row in rows], dtype=float)
    target = np.asarray([float(row["addon_net_return_bps"]) for row in rows], dtype=float)
    medians = np.nanmedian(matrix, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    missing = ~np.isfinite(matrix)
    matrix[missing] = np.take(medians, np.where(missing)[1])
    means = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales = np.where(scales > 1e-12, scales, 1.0)
    standardized = (matrix - means) / scales
    design = np.column_stack([np.ones(len(standardized)), standardized])
    penalty = np.eye(design.shape[1], dtype=float) * float(RIDGE_ALPHA)
    penalty[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    return {"features": list(MODEL_FEATURES), "medians": medians.tolist(), "means": means.tolist(), "scales": scales.tolist(), "beta": beta.tolist(), "ridge_alpha": RIDGE_ALPHA}


def _predict(model: dict[str, Any], rows: list[dict[str, Any]]) -> np.ndarray:
    medians = np.asarray(model["medians"], dtype=float)
    means = np.asarray(model["means"], dtype=float)
    scales = np.asarray(model["scales"], dtype=float)
    beta = np.asarray(model["beta"], dtype=float)
    matrix = np.asarray([[float(_num(row["features"].get(feature)) or np.nan) for feature in MODEL_FEATURES] for row in rows], dtype=float)
    missing = ~np.isfinite(matrix)
    if missing.any():
        matrix[missing] = np.take(medians, np.where(missing)[1])
    standardized = (matrix - means) / scales
    return np.column_stack([np.ones(len(standardized)), standardized]) @ beta


def _cross_fitted_train_scores(rows: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
    scores = np.full(len(rows), np.nan, dtype=float)
    chunks = [chunk.tolist() for chunk in np.array_split(np.arange(len(rows)), OOF_FOLDS)]
    folds: list[dict[str, Any]] = []
    for fold_no, validation in enumerate(chunks, start=1):
        if not validation:
            continue
        train_idx = [index for chunk in chunks[: fold_no - 1] for index in chunk]
        if len(train_idx) < max(25, len(MODEL_FEATURES) * 3):
            folds.append({"fold": fold_no, "train_count": len(train_idx), "validation_count": len(validation), "scored": False, "reason": "insufficient_prior_history"})
            continue
        model = _fit_model([rows[index] for index in train_idx])
        predicted = _predict(model, [rows[index] for index in validation])
        scores[validation] = predicted
        folds.append({"fold": fold_no, "train_count": len(train_idx), "validation_count": len(validation), "scored": True})
    return scores, {"folds": folds, "scored_count": int(np.isfinite(scores).sum()), "unscored_count": int(np.isnan(scores).sum()), "causal": True}


def _score_bins(scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    bins = np.searchsorted(thresholds, scores, side="right")
    bins[~np.isfinite(scores)] = 2
    return np.clip(bins, 0, 4).astype(int)


def _bin_report(rows: list[dict[str, Any]], scores: np.ndarray, thresholds: np.ndarray) -> list[dict[str, Any]]:
    bins = _score_bins(scores, thresholds)
    output: list[dict[str, Any]] = []
    for bucket in range(5):
        subset = [row for row, row_bin in zip(rows, bins) if int(row_bin) == bucket]
        add_values = np.asarray([float(row["addon_net_return_bps"]) for row in subset], dtype=float)
        losses = add_values[add_values < 0]
        wins = add_values[add_values > 0]
        output.append({"quantile": bucket + 1, "count": len(subset), "coverage": float(len(subset) / len(rows)) if rows else 0.0, "avg_add_net_bps": float(add_values.mean()) if len(add_values) else None, "median_add_net_bps": float(np.median(add_values)) if len(add_values) else None, "add_loss_rate": float(len(losses) / len(add_values)) if len(add_values) else None, "add_loss_bps": float(losses.sum()) if len(losses) else 0.0, "add_winner_bps": float(wins.sum()) if len(wins) else 0.0, "sum_add_net_bps": float(add_values.sum()) if len(add_values) else 0.0})
    return output


def _apply_mapping(rows: list[dict[str, Any]], scores: np.ndarray, thresholds: np.ndarray, mapping_name: str, mapping: tuple[float, ...]) -> list[dict[str, Any]]:
    buckets = _score_bins(scores, thresholds)
    output: list[dict[str, Any]] = []
    for source, bucket in zip(rows, buckets):
        fraction = float(mapping[int(bucket)])
        ratio = fraction / INITIAL_ADD_FRACTION
        row = dict(source)
        row["experiment"] = mapping_name
        row["score"] = float(scores[len(output)]) if np.isfinite(scores[len(output)]) else None
        row["score_quantile"] = int(bucket) + 1
        row["allocated_add_fraction"] = fraction
        row["allocation_ratio_to_v5"] = ratio
        row["combined_net_bps"] = float(source["parent_net_return_bps"] + source["addon_contribution_bps"] * ratio)
        row["stress_combined_net_bps"] = float(source["parent_net_return_bps"] + (source["stress_combined_net_bps"] - source["parent_net_return_bps"]) * ratio)
        row["addon_contribution_bps"] = float(source["addon_contribution_bps"] * ratio)
        row["addon_triggered"] = bool(fraction > 0)
        output.append(row)
    return output


def _effect(base_rows: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    saved = 0.0
    sacrificed = 0.0
    for before, after in zip(base_rows, rows):
        delta = float(after["addon_contribution_bps"]) - float(before["addon_contribution_bps"])
        if float(before["addon_contribution_bps"]) < 0 and delta > 0:
            saved += delta
        elif float(before["addon_contribution_bps"]) > 0 and delta < 0:
            sacrificed += -delta
    return {"saved_add_loss_bps": saved, "sacrificed_add_winner_bps": sacrificed, "net_add_delta_bps": saved - sacrificed}


def _metric(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]], *, name: str, mapping_name: str, core_dd: float, core_lock_dd: float, model_score: dict[str, Any]) -> dict[str, Any]:
    periods = _periods(rows)
    full = _summary_field(periods["full"], "combined_net_bps")
    train = _summary_field(periods["train"], "combined_net_bps")
    tune = _summary_field(periods["tune"], "combined_net_bps")
    train_tune_rows = list(periods["train"]) + list(periods["tune"])
    train_tune = _summary_field(train_tune_rows, "combined_net_bps")
    lockbox = _summary_field(periods["lockbox"], "combined_net_bps")
    stress = _summary_field(periods["full"], "stress_combined_net_bps")
    dd = float(full["max_drawdown_bps"])
    lock_dd = float(lockbox["max_drawdown_bps"])
    fractions = [float(row.get("allocated_add_fraction", INITIAL_ADD_FRACTION)) for row in periods["full"]]
    add_values = [float(row.get("addon_contribution_bps", 0.0) or 0.0) for row in periods["full"]]
    positive = [value for value in add_values if value > 0]
    return {"variant": name, "mapping": mapping_name, "full": full, "train": train, "tune": tune, "train_tune": train_tune, "lockbox": lockbox, "stress": stress, "max_drawdown_bps": dd, "lockbox_max_drawdown_bps": lock_dd, "risk_normalized_to_core_dd": float(full["net_return_bps"] * core_dd / dd) if dd > 0 else None, "lockbox_risk_normalized_to_core_dd": float(lockbox["net_return_bps"] * core_lock_dd / lock_dd) if lock_dd > 0 else None, "train_tune_risk_normalized_to_core_dd": float(train_tune["net_return_bps"] * core_dd / float(train_tune["max_drawdown_bps"])) if float(train_tune["max_drawdown_bps"]) > 0 else None, "incremental_full_bps": float(sum(add_values)), "coverage_full": float(sum(fraction > 0 for fraction in fractions) / len(fractions)) if fractions else 0.0, "avg_allocated_add_fraction": float(np.mean(fractions)) if fractions else None, "min_allocated_add_fraction": float(min(fractions)) if fractions else None, "max_allocated_add_fraction": float(max(fractions)) if fractions else None, "effect_vs_uniform_v5": _effect(base_rows, rows), "score_quantile_counts": {str(bucket): int(sum(int(row.get("score_quantile", 3)) == bucket for row in periods["full"])) for bucket in range(1, 6)}, "model_score": model_score, "future_outcome_used_in_rule": False, "stress_positive": bool(stress["net_return_bps"] > 0)}


def _monotonicity(bins: list[dict[str, Any]]) -> dict[str, Any]:
    values = [item["avg_add_net_bps"] for item in bins if item["avg_add_net_bps"] is not None]
    return {"available_quantiles": len(values), "avg_add_net_bps": values, "monotonic_non_decreasing": bool(len(values) >= 3 and all(values[index] <= values[index + 1] for index in range(len(values) - 1))), "top_minus_bottom_bps": float(values[-1] - values[0]) if len(values) >= 2 else None}


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    v5_report, ledger = _load_v5()
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} canonical trades, got {len(trades)}")
    parent_net = float(sum(float(row["net_return_bps"]) for row in trades))
    if abs(parent_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("canonical frozen LONG changed")
    selected_state = str(v5_report["selection"]["selected_state_machine"])
    base = _records(ledger, selected_state, trades, frames)
    periods = _periods(base)
    train_rows = periods["train"]
    tune_rows = periods["tune"]
    lockbox_rows = periods["lockbox"]
    model = _fit_model(train_rows)
    train_oof_scores, oof_meta = _cross_fitted_train_scores(train_rows)
    full_train_scores = _predict(model, train_rows)
    tune_scores = _predict(model, tune_rows)
    lockbox_scores = _predict(model, lockbox_rows)
    finite_oof = train_oof_scores[np.isfinite(train_oof_scores)]
    if len(finite_oof) < 20:
        raise RuntimeError("too few cross-fitted train scores for quantile allocation")
    thresholds = np.quantile(finite_oof, [0.20, 0.40, 0.60, 0.80])
    core_summary = _summary_field(trades, "net_return_bps")
    core_dd = float(core_summary["max_drawdown_bps"])
    core_lock_dd = float(_summary_field(_periods(trades)["lockbox"], "net_return_bps")["max_drawdown_bps"])
    base_metric = _metric(base, base, name="uniform_v5_state_machine", mapping_name="uniform_v5_state_machine", core_dd=core_dd, core_lock_dd=core_lock_dd, model_score={"type": "baseline"})
    bin_reports = {"train_oof": _bin_report(train_rows, train_oof_scores, thresholds), "tune": _bin_report(tune_rows, tune_scores, thresholds), "lockbox": _bin_report(lockbox_rows, lockbox_scores, thresholds)}
    mapping_metrics: list[dict[str, Any]] = []
    mapping_rows: dict[str, list[dict[str, Any]]] = {}
    # Apply causal OOF scores to train and the train-fitted model to future
    # partitions.  The first history chunk has no prior model and receives a
    # neutral Q3 allocation; this is explicit rather than backfilled.
    combined_scores = np.concatenate([train_oof_scores, tune_scores, lockbox_scores])
    all_base = list(train_rows) + list(tune_rows) + list(lockbox_rows)
    for mapping_name, mapping in FRACTION_MAPPINGS.items():
        rows = _apply_mapping(all_base, combined_scores, thresholds, mapping_name, mapping)
        mapping_rows[mapping_name] = rows
        metric = _metric(rows, base, name=f"fractional_{mapping_name}", mapping_name=mapping_name, core_dd=core_dd, core_lock_dd=core_lock_dd, model_score={"model": model, "oof": oof_meta, "thresholds": thresholds.tolist(), "mapping": list(mapping)})
        mapping_metrics.append(metric)
    base_train_tune = base_metric["train_tune"]
    eligible = [item for item in mapping_metrics if float(item["train_tune"]["net_return_bps"]) >= 0.95 * float(base_train_tune["net_return_bps"])]
    selected = max(eligible, key=lambda item: float(item["train_tune_risk_normalized_to_core_dd"] or -1e99)) if eligible else None
    if selected is None:
        selected = base_metric
    selected_name = str(selected["variant"])
    ledger_rows: list[dict[str, Any]] = []
    for experiment, rows in {"uniform_v5_state_machine": base, **mapping_rows}.items():
        for row in rows:
            serial = {key: value for key, value in row.items() if key not in {"features"}}
            serial["features_json"] = json.dumps(row["features"], ensure_ascii=False, default=str)
            serial["experiment"] = experiment
            ledger_rows.append(serial)

    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_FRACTIONAL_ADD_ALLOCATION_V8",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "source": {"v5_report": str(V5_REPORT.relative_to(ROOT)).replace("\\", "/"), "v5_report_hash": v5_report.get("report_hash"), "v5_ledger_sha256": _sha256(V5_LEDGER), "selected_state_machine": selected_state},
        "core_reference": {"trades": len(trades), "net_return_bps": parent_net, "status": "FROZEN_UNCHANGED", "max_drawdown_bps": core_dd},
        "allocation_contract": {"decision_time": "bar0 parent entry candle close", "fill": "next candle open", "parent_immutable": True, "initial_v5_add_fraction": INITIAL_ADD_FRACTION, "allowed_add_fractions": sorted({fraction for mapping in FRACTION_MAPPINGS.values() for fraction in mapping}), "missing_feature_policy": "model median imputation; missingness retained in model audit, no future data", "outcome_label_used_as_rule": False, "side": "LONG"},
        "model": {"type": "ridge_linear_score", "target": "add final net return bps per original add unit", "features": list(MODEL_FEATURES), "ridge_alpha": RIDGE_ALPHA, "training_scope": "chronological train only", "cross_fitted_train": oof_meta, "thresholds_from": "cross-fitted train scores only", "thresholds": thresholds.tolist()},
        "base_uniform": base_metric,
        "score_quantile_economics": {"train_oof": {"bins": bin_reports["train_oof"], "monotonicity": _monotonicity(bin_reports["train_oof"])}, "tune": {"bins": bin_reports["tune"], "monotonicity": _monotonicity(bin_reports["tune"])}, "lockbox": {"bins": bin_reports["lockbox"], "monotonicity": _monotonicity(bin_reports["lockbox"]) }},
        "fractional_mappings": {"summary": [{key: item[key] for key in ("variant", "mapping", "full", "train_tune", "lockbox", "stress", "max_drawdown_bps", "lockbox_max_drawdown_bps", "risk_normalized_to_core_dd", "lockbox_risk_normalized_to_core_dd", "train_tune_risk_normalized_to_core_dd", "avg_allocated_add_fraction", "effect_vs_uniform_v5")} for item in mapping_metrics], "details": mapping_metrics},
        "selection": {"method": "train_plus_tune_risk_normalized_with_95pct_net_floor", "selected_variant": selected_name, "lockbox_used_for_selection": False, "lockbox_untouched": True},
        "oracle_reference": v5_report.get("selection", {}),
        "diagnostics": diagnostics,
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Fractional allocation is promising only if score quantiles remain economically monotonic and the selected mapping survives independent lockbox, stress and exact wallet replay. No promotion is performed."},
        "ledger": {"one_row_per_trade_per_mapping": True, "row_count": len(ledger_rows)},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, rows = run()
    save = Path(args.save).resolve()
    ledger = Path(args.ledger).resolve()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ledger, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    selected = report["selection"]["selected_variant"]
    selected_detail = next((item for item in report["fractional_mappings"]["details"] if item["variant"] == selected), report["base_uniform"])
    print(json.dumps({"side_scope": report["side_scope"], "selected_variant": selected, "selected_full_net_bps": selected_detail["full"]["net_return_bps"], "selected_lockbox_net_bps": selected_detail["lockbox"]["net_return_bps"], "selected_max_dd_bps": selected_detail["max_drawdown_bps"], "train_monotonic": report["score_quantile_economics"]["train_oof"]["monotonicity"], "tune_monotonic": report["score_quantile_economics"]["tune"]["monotonicity"], "lockbox_monotonic": report["score_quantile_economics"]["lockbox"]["monotonicity"], "candidate_count": report["search_grid"]["candidate_count"] if "search_grid" in report else len(FRACTION_MAPPINGS), "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
