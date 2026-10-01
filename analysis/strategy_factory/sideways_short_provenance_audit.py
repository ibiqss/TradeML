# -*- coding: utf-8 -*-
"""Provenance and timing audit for the existing 1h sideways-short candidate.

This is an audit of an immutable research bundle, not a strategy optimizer.
It checks the manifest, blueprint, execution profile, trade ledger, event
independence, controls already recorded by the run, and sample adequacy.  It
does not change the registry or create a new blueprint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "sideways_short_upper_flow_confirm_h48_20260814T144029Z_47b20837fd"
RUN_DIR = ROOT / "analysis" / "runs" / f"{RUN_ID}_component_horizon_repair_v1"
REPORTS = ROOT / "analysis" / "reports"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pf(values: pd.Series) -> float | None:
    values = pd.to_numeric(values, errors="coerce").dropna()
    gains = float(values[values > 0].sum())
    losses = float(-values[values < 0].sum())
    if losses <= 0:
        return None if gains <= 0 else float("inf")
    return gains / losses


def _iso(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return pd.Timestamp(value).tz_localize("UTC").isoformat() if pd.Timestamp(value).tzinfo is None else pd.Timestamp(value).tz_convert("UTC").isoformat()


def _check(name: str, passed: bool, detail: Any, severity: str = "HIGH") -> dict[str, Any]:
    return {"name": name, "status": "PASS" if passed else "FAIL", "severity": severity, "detail": detail}


def build_audit() -> dict[str, Any]:
    manifest_path = RUN_DIR / "artifact_manifest.json"
    validation_path = RUN_DIR / "validation_snapshot.json"
    blueprint_path = RUN_DIR / "artifacts" / "blueprint.json"
    report_path = RUN_DIR / "artifacts" / "research_report.json"
    trades_path = RUN_DIR / "artifacts" / "trades.parquet"
    manifest = _read_json(manifest_path)
    validation = _read_json(validation_path)
    blueprint = _read_json(blueprint_path)
    report = _read_json(report_path)
    trades = pd.read_parquet(trades_path).copy()

    signal = pd.to_datetime(trades["signal_time"], utc=True, errors="coerce")
    entry = pd.to_datetime(trades["entry_time"], utc=True, errors="coerce")
    exit_ = pd.to_datetime(trades["exit_time"], utc=True, errors="coerce")
    trades["_signal"] = signal
    trades["_entry"] = entry
    trades["_exit"] = exit_
    trades["_entry_delay_hours"] = (entry - signal).dt.total_seconds() / 3600.0
    trades["_holding_hours"] = (exit_ - entry).dt.total_seconds() / 3600.0

    profile = manifest.get("execution_profile", {})
    parameters = manifest.get("parameters", {})
    checks: list[dict[str, Any]] = []

    manifest_artifacts = {item.get("path", ""): item for item in manifest.get("immutable_artifacts", [])}
    hash_results = []
    for relative_path, metadata in manifest_artifacts.items():
        path = ROOT / relative_path
        actual = _sha256(path) if path.exists() else None
        expected = metadata.get("sha256")
        hash_results.append({"path": relative_path, "exists": path.exists(), "expected": expected, "actual": actual, "match": actual == expected})
    checks.append(_check("immutable_artifact_hashes", all(item["match"] for item in hash_results), hash_results))

    full = report.get("metrics", {}).get("full", {})
    recent = report.get("metrics", {}).get("recent_120d", {})
    holdout = report.get("metrics", {}).get("holdout_54d", {})
    stress = report.get("metrics", {}).get("stress_30bps", {})
    expected_horizon = int(profile.get("horizon_bars", parameters.get("horizon_bars", 24)))
    checks.extend([
        _check("candidate_identity", set(trades["candidate_id"].dropna().unique()) == {"SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48"}, sorted(trades["candidate_id"].dropna().unique())),
        _check("closed_1h_next_open_contract", bool((trades["_entry_delay_hours"] == 1.0).all() and (trades["entry_latency_bars"] == 0).all()), {
            "unique_entry_delay_hours": sorted(trades["_entry_delay_hours"].dropna().unique().tolist()),
            "unique_latency_bars": sorted(trades["entry_latency_bars"].dropna().unique().tolist()),
        }),
        _check("inclusive_horizon_contract", bool(((trades["exit_index"] >= trades["entry_index"]) & (trades["exit_index"] <= trades["entry_index"] + expected_horizon - 1)).all()), {
            "expected_max_horizon_bars": expected_horizon,
            "early_exit_count": int((trades["exit_index"] < trades["entry_index"] + expected_horizon - 1).sum()),
            "late_exit_count": int((trades["exit_index"] > trades["entry_index"] + expected_horizon - 1).sum()),
        }),
        _check("hour_aligned_timestamps", bool((signal.dt.minute == 0).all() and (entry.dt.minute == 0).all()), {
            "signal_non_hour_count": int((signal.dt.minute != 0).sum()),
            "entry_non_hour_count": int((entry.dt.minute != 0).sum()),
        }),
        _check("ledger_count_matches_report", int(len(trades)) == int(full.get("trade_count", -1)), {"ledger": len(trades), "report": full.get("trade_count")}),
        _check("ledger_count_matches_manifest", int(len(trades)) == int(next((item.get("row_count", -1) for item in manifest.get("immutable_artifacts", []) if item.get("kind") == "trade_ledger"), -1)), {"ledger": len(trades), "manifest": next((item.get("row_count") for item in manifest.get("immutable_artifacts", []) if item.get("kind") == "trade_ledger"), None)}),
        _check("side_and_timeframe", set(trades["side"].dropna().unique()) == {"SHORT"} and profile.get("timeframe") == "1h", {"sides": sorted(trades["side"].dropna().unique()), "timeframe": profile.get("timeframe")}),
        _check("causal_contract_declared", bool(blueprint.get("confirmation", {}).get("causal_features_only")), blueprint.get("confirmation")),
    ])

    duplicate_signal_count = int(trades.duplicated(subset=["symbol", "_signal"]).sum())
    checks.append(_check("unique_symbol_events", duplicate_signal_count == 0, {"duplicate_count": duplicate_signal_count}))

    independent_rows: list[dict[str, Any]] = []
    overlap_count = 0
    for symbol, group in trades.sort_values("_signal").groupby("symbol", sort=True):
        group = group.sort_values("_signal")
        gaps = group["_signal"].diff().dt.total_seconds().div(3600.0).dropna()
        independent = int((gaps >= expected_horizon).sum()) + (1 if len(group) else 0)
        overlap_count += int((group["_entry"] < group["_exit"].shift(1)).sum())
        independent_rows.append({
            "symbol": symbol,
            "trade_count": len(group),
            "independent_event_count_at_horizon": independent,
            "min_signal_gap_hours": float(gaps.min()) if len(gaps) else None,
            "median_signal_gap_hours": float(gaps.median()) if len(gaps) else None,
            "signal_times": [_iso(value) for value in group["_signal"]],
        })
    checks.append(_check("no_open_position_overlap", overlap_count == 0, {"overlap_count": overlap_count}))

    symbol_counts = trades.groupby("symbol").size().to_dict()
    checks.append(_check("multi_symbol_coverage", len(symbol_counts) >= 2, symbol_counts))
    checks.append(_check("minimum_trade_gate", len(trades) >= 80, {"trades": len(trades), "minimum": 80}, severity="MEDIUM"))

    risk_values = pd.to_numeric(trades.get("risk_return_bps"), errors="coerce")
    price_values = pd.to_numeric(trades.get("net_return_bps"), errors="coerce")
    actual_net = float(risk_values.sum())
    actual_price_net = float(price_values.sum())
    shifted = report.get("metrics", {}).get("shifted", {})
    shifted_nets = {str(key): value.get("net_return_bps") for key, value in shifted.items() if isinstance(value, dict) and isinstance(value.get("net_return_bps"), (int, float))}
    max_shifted = max(shifted_nets.values()) if shifted_nets else None
    checks.extend([
        _check("shifted_controls_do_not_lead", max_shifted is None or actual_net > max_shifted, {"actual_risk_net_bps": actual_net, "shifted_net_bps": shifted_nets}),
        _check("recent_positive", float(recent.get("net_return_bps", 0)) > 0, recent),
        _check("holdout_positive", float(holdout.get("net_return_bps", 0)) > 0, holdout),
        _check("stress_positive", float(stress.get("net_return_bps", 0)) > 0, stress),
        _check("report_risk_pf_matches_ledger", abs((_pf(risk_values) or 0.0) - float(full.get("pf", 0.0))) < 1e-9, {"ledger": _pf(risk_values), "report": full.get("pf")}),
    ])

    random_timing = report.get("metrics", {}).get("random_timing", {})
    random_pass = all(
        isinstance(value, dict) and float(value.get("actual_net_bps", 0)) > float(value.get("p90_net_bps", 0))
        for value in random_timing.values()
    ) if random_timing else False
    checks.append(_check("random_timing_controls", random_pass, random_timing, severity="MEDIUM"))

    by_symbol: dict[str, Any] = {}
    for symbol, group in trades.groupby("symbol", sort=True):
        values = pd.to_numeric(group["risk_return_bps"], errors="coerce")
        by_symbol[symbol] = {
            "trades": len(group),
            "risk_net_bps": float(values.sum()),
            "risk_pf": _pf(values),
            "price_net_bps": float(pd.to_numeric(group["net_return_bps"], errors="coerce").sum()),
            "mfe_median_bps": float(pd.to_numeric(group["mfe_bps"], errors="coerce").median()),
            "mae_median_bps": float(pd.to_numeric(group["mae_bps"], errors="coerce").median()),
            "time_to_mfe_median_bars": float(pd.to_numeric(group["time_to_mfe_bars"], errors="coerce").median()),
        }

    exit_model = blueprint.get("exit_model", {})
    checks.append(_check("fixed_triple_barrier_declared", exit_model.get("type") == "triple_barrier", {"exit_model_type": exit_model.get("type")}, severity="LOW"))
    checks.append(_check("no_5m_signal_dependency", profile.get("timeframe") == "1h" and "5m" not in json.dumps(blueprint.get("confirmation", {})), blueprint.get("confirmation"), severity="MEDIUM"))

    failed_high = [item["name"] for item in checks if item["status"] == "FAIL" and item["severity"] == "HIGH"]
    if failed_high:
        disposition = "AUDIT_FAIL_KILL"
    elif len(trades) < 80:
        disposition = "AUDIT_PASS_RESEARCH_MORE_UNDERPOWERED"
    else:
        disposition = "AUDIT_PASS_REVIEW_GATES"

    return {
        "schema_version": "sideways_short_provenance_audit_v1",
        "research_only": True,
        "live_promotion": False,
        "active_registry_mutated": False,
        "candidate_id": "SIDEWAYS_SHORT_UPPER_FLOW_CONFIRM_H48",
        "run_id": RUN_ID,
        "disposition": disposition,
        "checks": checks,
        "immutable_hashes": hash_results,
        "event_independence": independent_rows,
        "symbol_breakdown": by_symbol,
        "summary": {
            "ledger_trades": len(trades),
            "symbol_counts": symbol_counts,
            "actual_risk_net_bps": actual_net,
            "actual_price_net_bps": actual_price_net,
            "actual_risk_pf": _pf(risk_values),
            "actual_price_pf": _pf(price_values),
            "recent_120d": recent,
            "holdout_54d": holdout,
            "stress_30bps": stress,
            "shifted_controls": shifted_nets,
            "random_timing": random_timing,
            "exit_model": exit_model,
        },
        "interpretation": [
            "A clean provenance/timing audit is not a profitability pass.",
            "The existing 17-trade result remains underpowered against the project minimum of 80.",
            "No threshold, feature, exit, or 5m timing rescue is permitted from this audit.",
        ],
        "next_action": "Keep the immutable shadow observation unchanged; if the audit passes, design a pre-registered common-730d evidence expansion before any new blueprint or promotion decision.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/sideways_short_provenance_audit_1h_v1.json")
    args = parser.parse_args()
    output = ROOT / args.save
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build_audit(), ensure_ascii=False, indent=2), encoding="utf-8")
    result = build_audit()
    print(json.dumps({"output": str(output), "disposition": result["disposition"], "failed_checks": [item["name"] for item in result["checks"] if item["status"] == "FAIL"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
