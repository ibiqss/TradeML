# -*- coding: utf-8 -*-
"""Targeted causal path-state research for the frozen LONG add overlay.

V10 showed that a generic linear score could not separate the oracle's
losers from recovery winners.  V11 tests the actual market-path hypothesis:
an early upside peak which stops making highs is different from an early
drawdown that recovers into acceptance.  These are small, predeclared state
rules, not an unrestricted classifier search.

The parent is immutable.  A state is read only at a closed bar and an
allocation change is filled at the next open.  Final trade outcomes appear
only as audit labels and never as policy inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_50k_controlled_addon_overlay import CORE_EXPECTED_NET_BPS, CORE_EXPECTED_TRADES  # noqa: E402
from analysis.strategy_factory.long_69k_maximum_monetization_research import _build_trade_rows, _periods, _summary_field  # noqa: E402
from analysis.strategy_factory.long_69k_reversible_tactical_add_v10 import _simulate_policy  # noqa: E402


VERSION = "long_69k_path_state_research_v11"
V5_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"
V5_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_730d_20260830.json"
V10_REPORT = ROOT / "analysis/reports/long_69k_reversible_tactical_add_v10_730d_20260830.json"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_path_state_research_v11_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_path_state_research_v11_ledger_730d_20260830.csv"

STATE_BARS = ((3, 6), (3, 6, 8, 12))
Q20, Q40, Q60, Q80 = 0.20, 0.40, 0.60, 0.80


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ts(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _num(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _partition(trades: list[dict[str, Any]]) -> dict[str, str]:
    ordered = sorted(trades, key=lambda row: _ts(row["signal_time"]))
    n = len(ordered)
    return {str(row["trade_id"]): "train" if i < int(n * 0.60) else "tune" if i < int(n * 0.80) else "lockbox" for i, row in enumerate(ordered)}


def _thresholds(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = np.asarray([_num(row["features"].get(key)) for row in rows], dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 20:
        return {"q20": 0.0, "q40": 0.0, "q60": 0.0, "q80": 0.0, "available": False}
    return {"q20": float(np.quantile(values, Q20)), "q40": float(np.quantile(values, Q40)), "q60": float(np.quantile(values, Q60)), "q80": float(np.quantile(values, Q80)), "available": True}


def _threshold_map(train_rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = ("current_return_bps", "running_mfe_bps", "running_mae_bps", "peak_to_current_gap_bps", "bars_since_high", "recovery_ratio", "close_acceptance", "flow_z48", "oi_pct_6", "relative_strength_24")
    return {key: _thresholds(train_rows, key) for key in keys}


def _v(row: dict[str, Any], key: str) -> float | None:
    return _num(row["features"].get(key))


def _le(row: dict[str, Any], key: str, thresholds: dict[str, dict[str, float]], q: str) -> bool:
    value = _v(row, key)
    return value is not None and thresholds[key].get(q) is not None and value <= float(thresholds[key][q])


def _ge(row: dict[str, Any], key: str, thresholds: dict[str, dict[str, float]], q: str) -> bool:
    value = _v(row, key)
    return value is not None and thresholds[key].get(q) is not None and value >= float(thresholds[key][q])


def _state(row: dict[str, Any], thresholds: dict[str, dict[str, float]], variant: str) -> str:
    """Classify only from the path observed through this row's decision bar."""
    # The shared spine is deliberately small: early upside, stale high and
    # acceptance failure versus prior drawdown, recovery and acceptance.
    # Absolute positive return is not the separator: a loser can still be
    # green after its early peak.  Use the observed peak-to-current giveback
    # (a causal path fact) so the state describes exhaustion rather than a
    # merely strong candle.
    current = _v(row, "current_return_bps")
    peak = _v(row, "running_mfe_bps")
    peak_gap = (peak - current) if peak is not None and current is not None else None
    gap_q60 = float(thresholds.get("peak_to_current_gap_bps", {}).get("q60", 0.0))
    upside = peak is not None and peak >= float(thresholds.get("running_mfe_bps", {}).get("q60", 0.0)) and peak_gap is not None and peak_gap >= gap_q60
    stale = _ge(row, "bars_since_high", thresholds, "q60")
    acceptance_fail = _le(row, "close_acceptance", thresholds, "q40")
    recovery = _ge(row, "recovery_ratio", thresholds, "q60")
    drawdown = _le(row, "running_mae_bps", thresholds, "q40")
    accepted = _ge(row, "close_acceptance", thresholds, "q60")
    fresh = _le(row, "bars_since_high", thresholds, "q40")
    flow_weak = _le(row, "flow_z48", thresholds, "q40")
    flow_strong = _ge(row, "flow_z48", thresholds, "q60")
    oi_weak = _le(row, "oi_pct_6", thresholds, "q40")
    oi_strong = _ge(row, "oi_pct_6", thresholds, "q60")
    if variant == "strict_flow":
        exhaustion = upside and stale and acceptance_fail and flow_weak
        recovery_state = drawdown and recovery and accepted and fresh and flow_strong
    elif variant == "strict_positioning":
        exhaustion = upside and stale and acceptance_fail and oi_weak
        recovery_state = drawdown and recovery and accepted and fresh and oi_strong
    elif variant == "path_only":
        exhaustion = upside and stale and acceptance_fail
        recovery_state = drawdown and recovery and accepted and fresh
    elif variant == "path_flow_or_oi":
        exhaustion = upside and stale and acceptance_fail and (flow_weak or oi_weak)
        recovery_state = drawdown and recovery and accepted and fresh and (flow_strong or oi_strong)
    else:
        raise ValueError(variant)
    # If both descriptions occur in one candle, abstain rather than invent a
    # direction.  This is a safety choice, not an outcome-based tie-break.
    if exhaustion and recovery_state:
        return "NEUTRAL"
    if exhaustion:
        return "EXHAUSTION"
    if recovery_state:
        return "RECOVERY"
    return "NEUTRAL"


def _state_report(rows: list[dict[str, Any]], states: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for state in ("EXHAUSTION", "RECOVERY", "NEUTRAL"):
        values = np.asarray([row["future_add_net_bps"] for row, label in zip(rows, states) if label == state], dtype=float)
        out[state] = {"count": int(len(values)), "coverage": float(len(values) / len(rows)) if len(rows) else 0.0, "avg_future_add_net_bps": float(values.mean()) if len(values) else None, "median_future_add_net_bps": float(np.median(values)) if len(values) else None, "loss_rate": float(np.mean(values < 0)) if len(values) else None, "sum_future_add_net_bps": float(values.sum()) if len(values) else 0.0}
    return out


def _state_maps(frontier_rows: dict[int, list[dict[str, Any]]], trades: list[dict[str, Any]], thresholds_by_bar: dict[int, dict[str, dict[str, float]]], variant: str, partitions: dict[str, str]) -> tuple[dict[int, dict[str, int | None]], dict[str, Any]]:
    maps: dict[int, dict[str, int | None]] = {}
    reports: dict[str, Any] = {}
    for bar, rows in frontier_rows.items():
        if not rows:
            maps[bar] = {}
            reports[str(bar)] = {"available": False}
            continue
        thresholds = thresholds_by_bar.get(int(bar), {})
        labels = [_state(row, thresholds, variant) for row in rows]
        maps[bar] = {str(row["trade_id"]): (1 if label == "EXHAUSTION" else 5 if label == "RECOVERY" else 3) for row, label in zip(rows, labels)}
        report = {"available": True, "row_count": len(rows)}
        for part in ("train", "tune", "lockbox"):
            subset = [row for row in rows if partitions.get(str(row["trade_id"])) == part]
            subset_labels = [_state(row, thresholds, variant) for row in subset]
            report[part] = _state_report(subset, subset_labels)
        reports[str(bar)] = report
    return maps, reports


def _metric(rows: list[dict[str, Any]], base: list[dict[str, Any]], name: str) -> dict[str, Any]:
    periods = _periods(rows)
    base_periods = _periods(base)
    full = _summary_field(periods["full"], "combined_net_bps")
    train = _summary_field(periods["train"], "combined_net_bps")
    tune = _summary_field(periods["tune"], "combined_net_bps")
    train_tune = _summary_field(periods["train"] + periods["tune"], "combined_net_bps")
    lock = _summary_field(periods["lockbox"], "combined_net_bps")
    base_full = _summary_field(base_periods["full"], "combined_net_bps")
    base_lock = _summary_field(base_periods["lockbox"], "combined_net_bps")
    return {"variant": name, "full": full, "train": train, "tune": tune, "train_tune": train_tune, "lockbox": lock, "stress": _summary_field(periods["full"], "stress_combined_net_bps"), "max_drawdown_bps": float(full["max_drawdown_bps"]), "lockbox_max_drawdown_bps": float(lock["max_drawdown_bps"]), "incremental_vs_base_bps": float(full["net_return_bps"] - base_full["net_return_bps"]), "lockbox_incremental_vs_base_bps": float(lock["net_return_bps"] - base_lock["net_return_bps"]), "risk_normalized_to_base_dd": float(full["net_return_bps"] * float(base_full["max_drawdown_bps"]) / float(full["max_drawdown_bps"])) if float(full["max_drawdown_bps"]) > 0 else None, "avg_exposure": float(np.mean([row.get("avg_add_exposure", 1.25) for row in periods["full"]])), "peak_exposure": float(max(row.get("peak_add_exposure", 1.25) for row in periods["full"])), "turnover": float(sum(row.get("add_turnover", 0.0) for row in periods["full"])), "future_outcome_used_in_rule": False}


def run() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not V5_REPORT.exists() or not V5_LEDGER.exists():
        raise FileNotFoundError("V5 artifacts are required")
    v5 = json.loads(V5_REPORT.read_text(encoding="utf-8"))
    ledger = pd.read_csv(V5_LEDGER)
    if _sha256(V5_LEDGER) != v5.get("ledger", {}).get("sha256"):
        raise RuntimeError("V5 ledger hash mismatch")
    trades, frames, diagnostics = _build_trade_rows()
    if len(trades) != CORE_EXPECTED_TRADES:
        raise RuntimeError(f"expected {CORE_EXPECTED_TRADES} trades, got {len(trades)}")
    if abs(sum(float(row["net_return_bps"]) for row in trades) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("frozen core changed")
    base = ledger[ledger["experiment"].astype(str) == "bar0_add125x_base"].to_dict(orient="records")
    base.sort(key=lambda row: _ts(row["signal_time"]))
    for row in base:
        for key in ("combined_net_bps", "stress_combined_net_bps"):
            row[key] = float(_num(row.get(key)) or 0.0)
    partitions = _partition(trades)
    # Reuse V10's exact path/label implementation.  It records the future
    # add return only as a label for this diagnostic, not as a rule input.
    from analysis.strategy_factory.long_69k_reversible_tactical_add_v10 import _feature_rows  # noqa: PLC0415

    frontier_rows = _feature_rows(trades, frames)
    for rows in frontier_rows.values():
        for row in rows:
            peak = _num(row["features"].get("running_mfe_bps"))
            current = _num(row["features"].get("current_return_bps"))
            row["features"]["peak_to_current_gap_bps"] = (peak - current) if peak is not None and current is not None else None
    # Every decision horizon has a different path distribution.  Thresholds
    # are therefore calibrated independently for each bar from that bar's
    # chronological train slice; pooling bar3 with bar12 would be a silent
    # feature-scale leak and makes the states artificially rare.
    thresholds_by_bar = {
        int(bar): _threshold_map([row for row in rows if partitions.get(str(row["trade_id"])) == "train"])
        for bar, rows in frontier_rows.items()
    }
    variants = ("path_only", "strict_flow", "strict_positioning", "path_flow_or_oi")
    state_reports: dict[str, Any] = {}
    policy_details: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []
    for variant in variants:
        score_maps, state_report = _state_maps(frontier_rows, trades, thresholds_by_bar, variant, partitions)
        state_reports[variant] = state_report
        for bars in STATE_BARS:
            policy_name = f"{variant}_full_trim_readd_bars{'_'.join(map(str, bars))}"
            policy_rows: list[dict[str, Any]] = []
            for trade in trades:
                scores = {bar: score_maps.get(bar, {}).get(str(trade["trade_id"])) for bar in bars}
                replay = _simulate_policy(trade, frames[str(trade["symbol"])], scores, "full_trim_readd", bars)
                contribution = float(replay.get("contribution_bps", 0.0) or 0.0)
                stress = float(replay.get("stress_contribution_bps", 0.0) or 0.0)
                policy_rows.append({"experiment": policy_name, "trade_id": str(trade["trade_id"]), "trade_number": int(trade["trade_number"]), "symbol": str(trade["symbol"]), "signal_time": str(trade["signal_time"]), "parent_net_return_bps": float(trade["net_return_bps"]), "combined_net_bps": float(trade["net_return_bps"] + contribution), "stress_combined_net_bps": float(trade["net_return_bps"] + stress), "addon_contribution_bps": contribution, "avg_add_exposure": float(replay.get("avg_exposure", 0.0) or 0.0), "peak_add_exposure": float(replay.get("peak_exposure", 0.0) or 0.0), "add_turnover": float(replay.get("turnover", 0.0) or 0.0), "state_scores_json": json.dumps(scores, ensure_ascii=False, default=str), "lifecycle_json": json.dumps(replay.get("lifecycle", []), ensure_ascii=False, default=str), "pieces_json": json.dumps(replay.get("pieces", []), ensure_ascii=False, default=str), "future_mfe_used": False})
            detail = _metric(policy_rows, base, policy_name)
            detail["state_variant"] = variant
            detail["decision_bars"] = list(bars)
            policy_details.append(detail)
            ledger_rows.extend(policy_rows)
    base_metric = _metric(base, base, "bar0_add125x_base")
    eligible = [item for item in policy_details if float(item["train_tune"]["net_return_bps"]) >= 0.95 * float(base_metric["train_tune"]["net_return_bps"])]
    selected = max(eligible, key=lambda item: float(item["risk_normalized_to_base_dd"] or -1e99)) if eligible else None
    report: dict[str, Any] = {"schema_version": VERSION, "report": "LONG_69K_TARGETED_PATH_STATE_V11", "research_only": True, "side_scope": "LONG_ONLY", "strategy_candidate_generation": False, "shadow_bundle_generated": False, "live_promotion": False, "source": {"v5_report": str(V5_REPORT.relative_to(ROOT)).replace("\\", "/"), "v5_ledger_sha256": _sha256(V5_LEDGER), "v10_report": str(V10_REPORT.relative_to(ROOT)).replace("\\", "/") if V10_REPORT.exists() else None}, "core_reference": {"trades": len(trades), "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"}, "causal_contract": {"state_inputs": "price path shape through closed decision candle plus flow/OI context", "decision": "closed candle", "fill": "next candle open", "parent_immutable": True, "future_outcome_used_in_rule": False, "labels_are_audit_only": True, "hard_stop_bps": 1000.0}, "oracle_gap_reference": {"skip_parent_losers_full_bps": 166319.41284961338, "skip_add_losers_full_bps": 168469.80486519448, "note": "future-outcome upper bounds; not executable"}, "thresholds_by_decision_bar": {str(bar): value for bar, value in thresholds_by_bar.items()}, "state_definitions": {"path_only": "early upside + stale high + acceptance failure versus drawdown + recovery + fresh high + acceptance", "strict_flow": "path_only plus flow weak/strong confirmation", "strict_positioning": "path_only plus OI weak/strong confirmation", "path_flow_or_oi": "path_only plus flow or OI confirmation"}, "state_economics": state_reports, "base_uniform": base_metric, "policies": {"summary": [{key: item[key] for key in ("variant", "state_variant", "decision_bars", "full", "train_tune", "lockbox", "stress", "max_drawdown_bps", "lockbox_max_drawdown_bps", "incremental_vs_base_bps", "lockbox_incremental_vs_base_bps", "risk_normalized_to_base_dd", "avg_exposure", "peak_exposure", "turnover")} for item in policy_details], "details": policy_details}, "selection": {"method": "train_plus_tune 95pct baseline-net floor; lockbox untouched", "selected_variant": selected["variant"] if selected else "bar0_add125x_base", "lockbox_used_for_selection": False}, "diagnostics": diagnostics, "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "Targeted path states are diagnostic until state separation is positive out-of-sample and a wallet/margin replay confirms the risk budget."}, "ledger": {"one_row_per_trade_per_policy": True, "row_count": len(ledger_rows)}}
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
    selected_detail = next((x for x in report["policies"]["details"] if x["variant"] == selected), report["base_uniform"])
    print(json.dumps({"selected_variant": selected, "selected_full_net_bps": selected_detail["full"]["net_return_bps"], "selected_lockbox_net_bps": selected_detail["lockbox"]["net_return_bps"], "policy_count": len(report["policies"]["details"]), "report": str(save), "ledger": str(ledger)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
