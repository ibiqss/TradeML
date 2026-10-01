# -*- coding: utf-8 -*-
"""Causal pre-add filter research for the frozen LONG monetization overlay.

The V5/V6 add-only result showed a large *oracle* improvement when losing
adds were removed.  This lab does not use the eventual trade outcome as a
rule.  It builds an entry-bar feature snapshot and evaluates only predicates
that were observable when the ``bar0 +1.25x`` add would be submitted.  Feature
thresholds are learned from the chronological train partition; tune and
lockbox are reported separately.

This is research-only.  It does not create a candidate, shadow bundle, live
configuration or order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


VERSION = "long_69k_causal_add_filter_v7"
V5_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_730d_20260830.json"
V5_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_causal_add_filter_v7_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_causal_add_filter_v7_ledger_730d_20260830.csv"

QUANTILES = (0.20, 0.35, 0.50, 0.65, 0.80)
PAIR_QUANTILES = (0.35, 0.50, 0.65)
MIN_TRAIN_TUNE_COVERAGE = 0.35

FEATURE_COLUMNS = (
    "flow_z48",
    "flow_delta",
    "delta_ratio_1h",
    "agg_delta_ratio_1h",
    "large_delta_ratio_10k",
    "large_delta_ratio_50k",
    "oi_pct_6",
    "oi_pct_24",
    "funding_z_48",
    "relative_strength_24",
    "peer_basket_return_24",
    "atr_pct",
    "rvol20",
    "close_location",
    "range_position48",
    "shock_ratio",
    "efficiency_96",
    "return24",
)

PAIR_FEATURES = (
    ("flow_z48", "relative_strength_24"),
    ("flow_z48", "oi_pct_6"),
    ("relative_strength_24", "oi_pct_6"),
    ("large_delta_ratio_50k", "flow_z48"),
    ("funding_z_48", "oi_pct_6"),
    ("shock_ratio", "atr_pct"),
    ("close_location", "range_position48"),
    ("entry_bar_return_bps", "entry_bar_range_bps"),
)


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


def _period_train_tune(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    periods = _periods(rows)
    return list(periods["train"]) + list(periods["tune"])


def _load_v5() -> tuple[dict[str, Any], pd.DataFrame]:
    if not V5_REPORT.exists() or not V5_LEDGER.exists():
        raise FileNotFoundError("V5 report/ledger is required before causal filter research")
    report = json.loads(V5_REPORT.read_text(encoding="utf-8"))
    if report.get("side_scope") != "LONG_ONLY" or int(report.get("core_reference", {}).get("trades", -1)) != CORE_EXPECTED_TRADES:
        raise RuntimeError("V5 source scope/core mismatch")
    if abs(float(report.get("core_reference", {}).get("net_return_bps", 0.0)) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("V5 frozen core net mismatch")
    declared = report.get("ledger", {}).get("sha256")
    actual = _sha256(V5_LEDGER)
    if declared and declared != actual:
        raise RuntimeError("V5 ledger hash mismatch")
    ledger = pd.read_csv(V5_LEDGER)
    required = {"experiment", "trade_id", "signal_time", "parent_net_return_bps", "addon_contribution_bps", "combined_net_bps", "stress_combined_net_bps"}
    missing = sorted(required.difference(ledger.columns))
    if missing:
        raise RuntimeError(f"V5 ledger missing columns: {missing}")
    return report, ledger


def _value(frame: pd.DataFrame, index: int, column: str) -> float | None:
    if column not in frame.columns or index < 0 or index >= len(frame):
        return None
    return _num(frame[column].iloc[int(index)])


def _feature_snapshot(trade: dict[str, Any], frame: pd.DataFrame) -> dict[str, float | None]:
    index = int(trade["entry_index"])
    close = _value(frame, index, "close")
    open_price = _value(frame, index, "open")
    high = _value(frame, index, "high")
    low = _value(frame, index, "low")
    out: dict[str, float | None] = {column: _value(frame, index, column) for column in FEATURE_COLUMNS}
    out["entry_bar_return_bps"] = ((close / open_price - 1.0) * 10000.0) if close is not None and open_price not in (None, 0.0) else None
    out["entry_bar_range_bps"] = ((high - low) / open_price * 10000.0) if high is not None and low is not None and open_price not in (None, 0.0) else None
    out["entry_distance_ema24_bps"] = ((close / _value(frame, index, "ema24") - 1.0) * 10000.0) if close is not None and _value(frame, index, "ema24") not in (None, 0.0) else None
    out["entry_distance_ema96_bps"] = ((close / _value(frame, index, "ema96") - 1.0) * 10000.0) if close is not None and _value(frame, index, "ema96") not in (None, 0.0) else None
    return out


def _records(source: pd.DataFrame, experiment: str, trades: list[dict[str, Any]], frames: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    selected = source[source["experiment"].astype(str) == str(experiment)].copy()
    if len(selected) != len(trades):
        raise RuntimeError(f"expected {len(trades)} rows for {experiment}, got {len(selected)}")
    trade_map = {str(trade["trade_id"]): trade for trade in trades}
    rows: list[dict[str, Any]] = []
    for item in selected.to_dict(orient="records"):
        trade_id = str(item["trade_id"])
        trade = trade_map.get(trade_id)
        if trade is None:
            raise RuntimeError(f"trade missing from canonical rows: {trade_id}")
        row: dict[str, Any] = dict(item)
        for key in ("parent_net_return_bps", "addon_contribution_bps", "combined_net_bps", "stress_combined_net_bps"):
            row[key] = float(_num(row.get(key)) or 0.0)
        row["signal_time"] = str(row["signal_time"])
        row["features"] = _feature_snapshot(trade, frames[str(trade["symbol"])])
        row["parent_loser_label"] = bool(row["parent_net_return_bps"] < 0.0)  # label for audit only
        row["add_loser_label"] = bool(row["addon_contribution_bps"] < 0.0)  # label for audit only
        rows.append(row)
    return rows


def _thresholds(rows: list[dict[str, Any]], feature: str, quantiles: Iterable[float]) -> list[tuple[float, float]]:
    values = np.asarray([float(row["features"].get(feature)) for row in rows if _num(row["features"].get(feature)) is not None], dtype=float)
    if not len(values):
        return []
    return [(float(q), float(np.quantile(values, q))) for q in quantiles]


def _predicate_one(feature: str, direction: str, threshold: float):
    def predicate(row: dict[str, Any]) -> bool:
        value = _num(row["features"].get(feature))
        if value is None:
            return False
        return value >= threshold if direction == "ge" else value <= threshold

    return predicate


def _predicate_pair(feature_a: str, direction_a: str, threshold_a: float, feature_b: str, direction_b: str, threshold_b: float):
    one = _predicate_one(feature_a, direction_a, threshold_a)
    two = _predicate_one(feature_b, direction_b, threshold_b)
    return lambda row: bool(one(row) and two(row))


def _filter_rows(rows: list[dict[str, Any]], predicate, name: str, rule: dict[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for source in rows:
        allow = bool(predicate(source))
        row = dict(source)
        row["experiment"] = name
        row["filter_rule"] = rule
        row["add_allowed"] = allow
        row["filtered_add_contribution_bps"] = float(source["addon_contribution_bps"] if allow else 0.0)
        row["combined_net_bps"] = float(source["parent_net_return_bps"] + row["filtered_add_contribution_bps"])
        # V5 parent stress is unchanged; when an add is blocked only parent
        # net remains.  When allowed, retain the V5 stress contribution.
        row["stress_combined_net_bps"] = float(source["stress_combined_net_bps"] if allow else source["parent_net_return_bps"])
        row["addon_triggered"] = allow
        output.append(row)
    return output


def _effect(base_rows: list[dict[str, Any]], filtered_rows: list[dict[str, Any]]) -> dict[str, Any]:
    saved = 0.0
    sacrificed = 0.0
    blocked = 0
    for before, after in zip(base_rows, filtered_rows):
        if bool(after.get("add_allowed")):
            continue
        blocked += 1
        contribution = float(before.get("addon_contribution_bps", 0.0) or 0.0)
        if contribution < 0:
            saved += -contribution
        elif contribution > 0:
            sacrificed += contribution
    return {"blocked_add_count": int(blocked), "saved_add_losses_bps": float(saved), "sacrificed_add_winners_bps": float(sacrificed), "net_add_delta_bps": float(saved - sacrificed)}


def _metric(rows: list[dict[str, Any]], base_rows: list[dict[str, Any]], *, name: str, rule: dict[str, Any], core_dd: float, core_lock_dd: float) -> dict[str, Any]:
    periods = _periods(rows)
    full = _summary_field(periods["full"], "combined_net_bps")
    train = _summary_field(periods["train"], "combined_net_bps")
    tune = _summary_field(periods["tune"], "combined_net_bps")
    train_tune = _summary_field(list(periods["train"]) + list(periods["tune"]), "combined_net_bps")
    lock = _summary_field(periods["lockbox"], "combined_net_bps")
    stress = _summary_field(periods["full"], "stress_combined_net_bps")
    dd = float(full["max_drawdown_bps"])
    lock_dd = float(lock["max_drawdown_bps"])
    allowed = int(sum(bool(row.get("add_allowed")) for row in periods["full"]))
    train_tune_allowed = int(sum(bool(row.get("add_allowed")) for row in list(periods["train"]) + list(periods["tune"])))
    base_periods = _periods(base_rows)
    base_train_tune = _summary_field(list(base_periods["train"]) + list(base_periods["tune"]), "combined_net_bps")
    base_lock = _summary_field(base_periods["lockbox"], "combined_net_bps")
    return {
        "variant": name,
        "rule": rule,
        "full": full,
        "train": train,
        "tune": tune,
        "train_tune": train_tune,
        "lockbox": lock,
        "recent_120d": _summary_field(periods["recent_120d"], "combined_net_bps"),
        "stress": stress,
        "coverage_full": float(allowed / len(periods["full"])) if periods["full"] else 0.0,
        "coverage_train_tune": float(train_tune_allowed / len(list(periods["train"]) + list(periods["tune"]))) if periods["train"] or periods["tune"] else 0.0,
        "allowed_add_count_full": allowed,
        "blocked_add_count_full": len(periods["full"]) - allowed,
        "incremental_full_bps": float(full["net_return_bps"] - _summary_field(periods["full"], "parent_net_return_bps")["net_return_bps"]),
        "incremental_train_tune_bps": float(train_tune["net_return_bps"] - base_train_tune["net_return_bps"] + _summary_field(list(base_periods["train"]) + list(base_periods["tune"]), "parent_net_return_bps")["net_return_bps"] - _summary_field(list(periods["train"]) + list(periods["tune"]), "parent_net_return_bps")["net_return_bps"]),
        "lockbox_delta_vs_base_bps": float(lock["net_return_bps"] - base_lock["net_return_bps"]),
        "max_drawdown_bps": dd,
        "lockbox_max_drawdown_bps": lock_dd,
        "risk_normalized_to_core_dd": float(full["net_return_bps"] * core_dd / dd) if dd > 0 else None,
        "lockbox_risk_normalized_to_core_dd": float(lock["net_return_bps"] * core_lock_dd / lock_dd) if lock_dd > 0 else None,
        "effect_vs_base": _effect(base_rows, rows),
        "walk_forward_positive_folds": int(sum(float(item["net_return_bps"]) > 0 for item in [_summary_field(chunk, "combined_net_bps") for chunk in np.array_split(periods["full"], 5)])),
        "future_outcome_used_in_rule": False,
    }


def _oracle(rows: list[dict[str, Any]], core_dd: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for label, predicate in (("skip_parent_losers", lambda row: bool(row["parent_loser_label"])), ("skip_add_losers", lambda row: bool(row["add_loser_label"]))):
        values = np.asarray([float(row["parent_net_return_bps"] if predicate(row) else row["combined_net_bps"]) for row in sorted(rows, key=lambda row: str(row["signal_time"]))], dtype=float)
        equity = np.cumsum(values)
        dd = float(np.max(np.maximum.accumulate(equity) - equity)) if len(equity) else 0.0
        out[label] = {"full_net_bps": float(values.sum()), "max_drawdown_bps": dd, "oracle_factor_to_base_dd": float(core_dd / dd) if dd > 0 else None, "note": "future outcome label; upper bound only, not executable"}
    return out


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    v5_report, ledger = _load_v5()
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} canonical trades, got {len(trades)}")
    parent_net = float(sum(float(row["net_return_bps"]) for row in trades))
    if abs(parent_net - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("canonical frozen LONG changed")
    selected_name = str(v5_report["selection"]["selected_state_machine"])
    base = _records(ledger, selected_name, trades, frames)
    base = sorted(base, key=lambda row: str(row["signal_time"]))
    core_summary = _summary_field(trades, "net_return_bps")
    core_dd = float(core_summary["max_drawdown_bps"])
    core_lock_dd = float(_summary_field(_periods(trades)["lockbox"], "net_return_bps")["max_drawdown_bps"])
    base_summary = _summary_field(base, "combined_net_bps")

    train_rows = _periods(base)["train"]
    candidates: list[tuple[str, dict[str, Any], Any]] = [("allow_all", {"type": "allow_all"}, lambda row: True)]
    # Univariate screen: both directions are tested; direction is not assumed
    # from a trader narrative and thresholds are train-only quantiles.
    all_features = list(FEATURE_COLUMNS) + ["entry_bar_return_bps", "entry_bar_range_bps", "entry_distance_ema24_bps", "entry_distance_ema96_bps"]
    for feature in all_features:
        for direction in ("ge", "le"):
            for quantile, threshold in _thresholds(train_rows, feature, QUANTILES):
                rule = {"type": "univariate", "feature": feature, "direction": direction, "train_quantile": quantile, "threshold": threshold, "missing": "block"}
                name = f"{feature}_{direction}_q{int(quantile * 100)}"
                candidates.append((name, rule, _predicate_one(feature, direction, threshold)))
    # Small predeclared orthogonal pair set.  Quantiles are still learned on
    # train only, while train+tune decides which candidate is worth reviewing.
    for feature_a, feature_b in PAIR_FEATURES:
        for direction_a in ("ge", "le"):
            for direction_b in ("ge", "le"):
                ta = _thresholds(train_rows, feature_a, PAIR_QUANTILES)
                tb = _thresholds(train_rows, feature_b, PAIR_QUANTILES)
                for quantile_a, threshold_a in ta:
                    for quantile_b, threshold_b in tb:
                        rule = {"type": "pair_and", "features": [feature_a, feature_b], "directions": [direction_a, direction_b], "train_quantiles": [quantile_a, quantile_b], "thresholds": [threshold_a, threshold_b], "missing": "block"}
                        name = f"{feature_a}_{direction_a}_q{int(quantile_a * 100)}__{feature_b}_{direction_b}_q{int(quantile_b * 100)}"
                        candidates.append((name, rule, _predicate_pair(feature_a, direction_a, threshold_a, feature_b, direction_b, threshold_b)))

    metrics: list[dict[str, Any]] = []
    rows_by_name: dict[str, list[dict[str, Any]]] = {}
    for name, rule, predicate in candidates:
        rows = _filter_rows(base, predicate, name, rule)
        metric = _metric(rows, base, name=name, rule=rule, core_dd=core_dd, core_lock_dd=core_lock_dd)
        metrics.append(metric)
        rows_by_name[name] = rows

    # The baseline is the exact V5 state-machine add stream.  Exclude rules
    # that silently reduce train+tune coverage below the declared floor.
    eligible = [item for item in metrics if float(item["coverage_train_tune"]) >= MIN_TRAIN_TUNE_COVERAGE]
    selected = max(eligible, key=lambda item: (float(item["train_tune"]["net_return_bps"]), float(item["tune"]["net_return_bps"]), float(item["risk_normalized_to_core_dd"] or -1e99))) if eligible else metrics[0]
    descriptive_lockbox = max(eligible, key=lambda item: (float(item["lockbox"]["net_return_bps"]), float(item["lockbox_risk_normalized_to_core_dd"] or -1e99))) if eligible else metrics[0]
    selected_rows = rows_by_name[str(selected["variant"])]

    # Compact diagnostic table by feature: this is not selection, only an
    # auditable view of how much add loss/winner mass sits in each half-space.
    feature_diagnostics: list[dict[str, Any]] = []
    for feature in all_features:
        values = [row for row in train_rows if _num(row["features"].get(feature)) is not None]
        if not values:
            continue
        for direction in ("ge", "le"):
            threshold = float(np.median([float(row["features"][feature]) for row in values]))
            pred = _predicate_one(feature, direction, threshold)
            subset = [row for row in values if pred(row)]
            add_losses = [float(row["addon_contribution_bps"]) for row in subset if float(row["addon_contribution_bps"]) < 0]
            add_winners = [float(row["addon_contribution_bps"]) for row in subset if float(row["addon_contribution_bps"]) > 0]
            feature_diagnostics.append({"feature": feature, "direction": direction, "train_median_threshold": threshold, "coverage": float(len(subset) / len(values)), "add_loss_rate": float(len(add_losses) / len(subset)) if subset else None, "add_loss_bps": float(sum(add_losses)), "add_winner_bps": float(sum(add_winners)), "train_net_add_bps": float(sum(float(row["addon_contribution_bps"]) for row in subset))})

    ledger_rows: list[dict[str, Any]] = []
    for name, rows in rows_by_name.items():
        for row in rows:
            serial = {key: value for key, value in row.items() if key != "features"}
            serial["features_json"] = json.dumps(row["features"], ensure_ascii=False, default=str)
            ledger_rows.append(serial)

    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_CAUSAL_ADD_FILTER_V7",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "source": {"v5_report": str(V5_REPORT.relative_to(ROOT)).replace("\\", "/"), "v5_report_hash": v5_report.get("report_hash"), "v5_ledger_sha256": _sha256(V5_LEDGER), "selected_state_machine": selected_name},
        "core_reference": {"trades": len(trades), "net_return_bps": parent_net, "status": "FROZEN_UNCHANGED", "max_drawdown_bps": core_dd},
        "base_add_stream": {"variant": selected_name, "summary": base_summary, "coverage": 1.0, "add_loss_count": int(sum(float(row["addon_contribution_bps"]) < 0 for row in base)), "add_winner_count": int(sum(float(row["addon_contribution_bps"]) > 0 for row in base))},
        "causal_contract": {"decision_time": "bar0 parent entry candle close", "fill": "next candle open", "allowed_inputs": "entry-bar OHLCV/features and historical context through that close", "outcome_labels_used_for_rule": False, "missing_feature_action": "block add", "parent_immutable": True, "one_add_only": True},
        "search_grid": {"univariate_features": all_features, "quantiles": list(QUANTILES), "pair_features": [list(pair) for pair in PAIR_FEATURES], "pair_quantiles": list(PAIR_QUANTILES), "candidate_count": len(candidates), "minimum_train_tune_coverage": MIN_TRAIN_TUNE_COVERAGE, "selection": "train_plus_tune_only", "lockbox_untouched": True},
        "oracle_upper_bounds": _oracle(base, core_dd),
        "feature_diagnostics_train": feature_diagnostics,
        "selected_train_tune": selected,
        "descriptive_lockbox_only": {"variant": descriptive_lockbox["variant"], "metrics": descriptive_lockbox, "warning": "not selected for deployment; lockbox used only for human review"},
        "top_train_tune": sorted(metrics, key=lambda item: (float(item["train_tune"]["net_return_bps"]), float(item["tune"]["net_return_bps"])), reverse=True)[:30],
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "A causal add filter may approximate the oracle upper bound, but it must pass an independent lockbox, stress, feature-stability and exact wallet replay before use."},
        "diagnostics": diagnostics,
        "ledger": {"one_row_per_trade_per_rule": True, "row_count": len(ledger_rows)},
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
    selected = report["selected_train_tune"]
    print(json.dumps({"side_scope": report["side_scope"], "base": report["base_add_stream"]["summary"], "oracle": report["oracle_upper_bounds"], "selected": {"variant": selected["variant"], "full": selected["full"], "train_tune": selected["train_tune"], "lockbox": selected["lockbox"], "stress": selected["stress"], "effect": selected["effect_vs_base"]}, "descriptive_lockbox": report["descriptive_lockbox_only"]["variant"], "candidate_count": report["search_grid"]["candidate_count"], "ledger": report["ledger"], "report": str(save)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
