# -*- coding: utf-8 -*-
"""Univariate fractional add sizing research for the frozen LONG overlay.

V8's multivariate score was not economically monotonic out of sample.  V9
therefore removes model fitting entirely: each predeclared entry-bar feature
is independently converted to train-only quantile buckets and mapped to a
small set of fractional add sizes.  The purpose is to find a stable, simple
ordering before attempting a richer allocation model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_controlled_addon_overlay import CORE_EXPECTED_NET_BPS, CORE_EXPECTED_TRADES  # noqa: E402
from analysis.strategy_factory.long_69k_maximum_monetization_v5 import _periods, _summary_field  # noqa: E402


VERSION = "long_69k_fractional_feature_sizing_v9"
V8_REPORT = ROOT / "analysis/reports/long_69k_fractional_add_allocation_v8_730d_20260830.json"
V8_LEDGER = ROOT / "analysis/reports/long_69k_fractional_add_allocation_v8_ledger_730d_20260830.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_fractional_feature_sizing_v9_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_fractional_feature_sizing_v9_ledger_730d_20260830.csv"
INITIAL_ADD_FRACTION = 1.25
QUANTILES = (0.20, 0.40, 0.60, 0.80)
MAPPINGS = {
    "monotonic_v1": (0.25, 0.50, 0.75, 1.00, 1.25),
    "defensive": (0.25, 0.50, 0.75, 0.75, 1.00),
    "moderate": (0.50, 0.50, 0.75, 1.00, 1.25),
}
FEATURES = (
    "flow_z48",
    "oi_pct_6",
    "relative_strength_24",
    "funding_z_48",
    "atr_pct",
    "entry_bar_range_bps",
    "large_delta_ratio_50k",
    "entry_bar_return_bps",
)


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load() -> tuple[dict[str, Any], pd.DataFrame]:
    if not V8_REPORT.exists() or not V8_LEDGER.exists():
        raise FileNotFoundError("V8 artifacts are required before V9")
    report = json.loads(V8_REPORT.read_text(encoding="utf-8"))
    if report.get("side_scope") != "LONG_ONLY":
        raise RuntimeError("V8 source is not LONG_ONLY")
    core = report.get("core_reference", {})
    if int(core.get("trades", -1)) != CORE_EXPECTED_TRADES or abs(float(core.get("net_return_bps", 0.0)) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("V8 frozen core reference mismatch")
    declared = report.get("source", {}).get("v5_ledger_sha256")
    # V8 source hash is checked by V8; V9 additionally records the local V8
    # artifacts so the report cannot silently drift.
    ledger = pd.read_csv(V8_LEDGER)
    required = {"experiment", "trade_id", "signal_time", "parent_net_return_bps", "addon_contribution_bps", "addon_net_return_bps", "combined_net_bps", "stress_combined_net_bps", "features_json"}
    missing = sorted(required.difference(ledger.columns))
    if missing:
        raise RuntimeError(f"V8 ledger missing columns: {missing}")
    base_name = "uniform_v5_state_machine"
    base = ledger[ledger["experiment"].astype(str) == base_name].copy()
    if len(base) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"V8 base rows mismatch: {len(base)}")
    base = base.sort_values("signal_time").reset_index(drop=True)
    base["features"] = base["features_json"].map(lambda value: json.loads(value) if isinstance(value, str) else {})
    for key in ("parent_net_return_bps", "addon_contribution_bps", "addon_net_return_bps", "combined_net_bps", "stress_combined_net_bps"):
        base[key] = pd.to_numeric(base[key], errors="coerce").fillna(0.0)
    return report, base


def _parts(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return _periods(rows)


def _metric(rows: list[dict[str, Any]], base: list[dict[str, Any]], *, feature: str, direction: str, mapping_name: str, mapping: tuple[float, ...], thresholds: list[float], core_dd: float, core_lock_dd: float, score_bins: np.ndarray) -> dict[str, Any]:
    periods = _parts(rows)
    full = _summary_field(periods["full"], "combined_net_bps")
    train = _summary_field(periods["train"], "combined_net_bps")
    tune = _summary_field(periods["tune"], "combined_net_bps")
    train_tune = _summary_field(list(periods["train"]) + list(periods["tune"]), "combined_net_bps")
    lock = _summary_field(periods["lockbox"], "combined_net_bps")
    stress = _summary_field(periods["full"], "stress_combined_net_bps")
    dd = float(full["max_drawdown_bps"])
    lock_dd = float(lock["max_drawdown_bps"])
    before = {str(row["trade_id"]): row for row in base}
    saved = 0.0
    sacrificed = 0.0
    for row in rows:
        old = before[str(row["trade_id"])]
        delta = float(row["addon_contribution_bps"]) - float(old["addon_contribution_bps"])
        if float(old["addon_contribution_bps"]) < 0 and delta > 0:
            saved += delta
        elif float(old["addon_contribution_bps"]) > 0 and delta < 0:
            sacrificed += -delta
    return {"variant": f"{feature}_{direction}_{mapping_name}", "feature": feature, "direction": direction, "mapping": mapping_name, "mapping_values": list(mapping), "train_quantile_thresholds": thresholds, "full": full, "train": train, "tune": tune, "train_tune": train_tune, "lockbox": lock, "stress": stress, "max_drawdown_bps": dd, "lockbox_max_drawdown_bps": lock_dd, "risk_normalized_to_core_dd": float(full["net_return_bps"] * core_dd / dd) if dd > 0 else None, "lockbox_risk_normalized_to_core_dd": float(lock["net_return_bps"] * core_lock_dd / lock_dd) if lock_dd > 0 else None, "incremental_full_bps": float(sum(float(row["addon_contribution_bps"]) for row in periods["full"])), "avg_allocated_add_fraction": float(np.mean([float(row["allocated_add_fraction"]) for row in periods["full"]])), "effect_vs_uniform_v5": {"saved_add_loss_bps": saved, "sacrificed_add_winner_bps": sacrificed, "net_add_delta_bps": saved - sacrificed}, "score_quantile_counts": {str(index + 1): int(sum(int(bucket) == index for bucket in score_bins)) for index in range(5)}, "future_outcome_used_in_rule": False, "stress_positive": bool(stress["net_return_bps"] > 0)}


def _apply(rows: list[dict[str, Any]], feature: str, direction: str, thresholds: np.ndarray, mapping_name: str, mapping: tuple[float, ...]) -> tuple[list[dict[str, Any]], np.ndarray]:
    values = np.asarray([float(row["features"].get(feature)) if row["features"].get(feature) is not None else np.nan for row in rows], dtype=float)
    score = values if direction == "ge" else -values
    buckets = np.searchsorted(thresholds if direction == "ge" else -thresholds[::-1], score, side="right")
    # Use neutral Q3 when the entry-bar feature is missing.
    buckets[~np.isfinite(values)] = 2
    buckets = np.clip(buckets, 0, 4).astype(int)
    output: list[dict[str, Any]] = []
    for row, bucket in zip(rows, buckets):
        fraction = float(mapping[int(bucket)])
        ratio = fraction / INITIAL_ADD_FRACTION
        item = dict(row)
        item["experiment"] = f"{feature}_{direction}_{mapping_name}"
        item["allocation_feature"] = feature
        item["allocation_direction"] = direction
        item["score_quantile"] = int(bucket) + 1
        item["allocated_add_fraction"] = fraction
        item["combined_net_bps"] = float(row["parent_net_return_bps"] + row["addon_contribution_bps"] * ratio)
        item["stress_combined_net_bps"] = float(row["parent_net_return_bps"] + (row["stress_combined_net_bps"] - row["parent_net_return_bps"]) * ratio)
        item["addon_contribution_bps"] = float(row["addon_contribution_bps"] * ratio)
        output.append(item)
    return output, buckets


def _bin_economics(rows: list[dict[str, Any]], scores: np.ndarray) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for bucket in range(5):
        subset = [row for row, value in zip(rows, scores) if int(value) == bucket]
        values = np.asarray([float(row["addon_net_return_bps"]) for row in subset], dtype=float)
        output.append({"quantile": bucket + 1, "count": len(subset), "avg_add_net_bps": float(values.mean()) if len(values) else None, "median_add_net_bps": float(np.median(values)) if len(values) else None, "add_loss_rate": float(np.mean(values < 0)) if len(values) else None, "sum_add_net_bps": float(values.sum()) if len(values) else 0.0})
    return output


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    v8_report, base_df = _load()
    base = base_df.to_dict(orient="records")
    periods = _parts(base)
    train = periods["train"]
    core_summary = _summary_field(base, "parent_net_return_bps")
    core_dd = float(core_summary["max_drawdown_bps"])
    core_lock_dd = float(_summary_field(periods["lockbox"], "parent_net_return_bps")["max_drawdown_bps"])
    base_metric = _metric(base, base, feature="none", direction="none", mapping_name="uniform_v5_state_machine", mapping=(INITIAL_ADD_FRACTION,) * 5, thresholds=[], core_dd=core_dd, core_lock_dd=core_lock_dd, score_bins=np.full(len(base), 2, dtype=int))
    metrics: list[dict[str, Any]] = []
    rows_by_name: dict[str, list[dict[str, Any]]] = {}
    bin_reports: dict[str, Any] = {}
    feature_list = list(FEATURES)
    for feature in feature_list:
        values = np.asarray([float(row["features"].get(feature)) for row in train if row["features"].get(feature) is not None and np.isfinite(float(row["features"].get(feature)))], dtype=float)
        if len(values) < 30:
            continue
        thresholds = np.quantile(values, QUANTILES)
        for direction in ("ge", "le"):
            # Store feature economics in the same rank convention as the
            # allocation score (Q1 is the least favorable direction).
            raw_scores = np.asarray([float(row["features"].get(feature)) if row["features"].get(feature) is not None else np.nan for row in train], dtype=float)
            rank_scores = raw_scores if direction == "ge" else -raw_scores
            rank_thresholds = np.quantile(rank_scores[np.isfinite(rank_scores)], QUANTILES)
            qbins = np.searchsorted(rank_thresholds, rank_scores, side="right")
            qbins[~np.isfinite(rank_scores)] = 2
            qbins = np.clip(qbins, 0, 4).astype(int)
            bin_reports[f"{feature}_{direction}"] = {"thresholds": rank_thresholds.tolist(), "train": _bin_economics(train, qbins), "monotonic_train": bool(all((_bin_economics(train, qbins)[i]["avg_add_net_bps"] or -1e99) <= (_bin_economics(train, qbins)[i + 1]["avg_add_net_bps"] or -1e99) for i in range(4)))}
            for mapping_name, mapping in MAPPINGS.items():
                rows, buckets = _apply(base, feature, direction, thresholds, mapping_name, mapping)
                metric = _metric(rows, base, feature=feature, direction=direction, mapping_name=mapping_name, mapping=mapping, thresholds=rank_thresholds.tolist(), core_dd=core_dd, core_lock_dd=core_lock_dd, score_bins=buckets)
                metrics.append(metric)
                rows_by_name[metric["variant"]] = rows
    # Include uniform baseline in every comparison, but do not let lockbox
    # performance decide the selected mapping.
    base_train_tune = base_metric["train_tune"]["net_return_bps"]
    eligible = [item for item in metrics if float(item["train_tune"]["net_return_bps"]) >= 0.95 * float(base_train_tune)]
    selected = max(eligible, key=lambda item: float(item["train_tune"]["risk_normalized_to_core_dd"] or -1e99)) if eligible else base_metric
    lockbox_best = max(metrics, key=lambda item: float(item["lockbox"]["net_return_bps"])) if metrics else base_metric
    ledger_rows: list[dict[str, Any]] = []
    for experiment, rows in {"uniform_v5_state_machine": base, **rows_by_name}.items():
        for row in rows:
            serial = {key: value for key, value in row.items() if key != "features"}
            serial["features_json"] = json.dumps(row["features"], ensure_ascii=False, default=str)
            serial["experiment"] = experiment
            ledger_rows.append(serial)
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_FRACTIONAL_FEATURE_SIZING_V9",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "source": {"v8_report": str(V8_REPORT.relative_to(ROOT)).replace("\\", "/"), "v8_report_hash": v8_report.get("report_hash"), "v8_ledger_sha256": _sha256(V8_LEDGER), "selected_state_machine": v8_report.get("source", {}).get("selected_state_machine")},
        "core_reference": {"trades": len(base), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED", "max_drawdown_bps": core_dd},
        "allocation_contract": {"decision_time": "bar0 parent entry candle close", "fill": "next candle open", "parent_immutable": True, "initial_add_fraction": INITIAL_ADD_FRACTION, "allowed_add_fractions": sorted({fraction for mapping in MAPPINGS.values() for fraction in mapping}), "feature_thresholds": "train-only quantiles", "missing_feature_policy": "neutral Q3", "outcome_label_used_in_rule": False},
        "search_grid": {"features": feature_list, "directions": ["ge", "le"], "quantiles": list(QUANTILES), "mappings": {key: list(value) for key, value in MAPPINGS.items()}, "candidate_count": len(metrics), "selection": "train_plus_tune_only", "lockbox_untouched": True},
        "base_uniform": base_metric,
        "score_quantile_economics": bin_reports,
        "fractional_mappings": {"selected_train_tune": selected, "best_lockbox_descriptive": lockbox_best, "top_train_tune": sorted(metrics, key=lambda item: float(item["train_tune"]["net_return_bps"]), reverse=True)[:30], "details": metrics},
        "selection": {"selected_variant": selected["variant"], "selected_by": "train_plus_tune_risk_normalized_with_95pct_net_floor" if selected is not base_metric else "uniform_baseline", "lockbox_used_for_selection": False},
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Fractional sizing is not promoted until quantile economics are monotonic across partitions and exact wallet replay passes."},
        "diagnostics": {"v8_report": v8_report.get("diagnostics"), "oracle_gap_reference": v8_report.get("oracle_reference")},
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
    selected = report["fractional_mappings"]["selected_train_tune"]
    print(json.dumps({"side_scope": report["side_scope"], "candidate_count": report["search_grid"]["candidate_count"], "selected": {"variant": selected["variant"], "full": selected["full"], "train_tune": selected["train_tune"], "lockbox": selected["lockbox"], "effect": selected["effect_vs_uniform_v5"]}, "best_lockbox_descriptive": report["fractional_mappings"]["best_lockbox_descriptive"]["variant"], "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
