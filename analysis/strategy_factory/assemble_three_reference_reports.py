"""Assemble protocol reports from the immutable three-reference replay.

The replay runner produces the economic rows.  This adapter only adds the
research-protocol dimensions and validates the arithmetic against the ledger;
it never changes a signal, selects a parameter, or creates a bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.strategy_factory import research_governance as governance

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/reports/three_reference_validation_v1"
ITEMS = {
    "LONG_FROZEN_CORE_69K": ("legacy_parent_reference_20260907_v6", ["SIDEWAYS_LOWVOL", "TRANSITION"]),
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": ("causal_ranker_reference_h96_20260907_v6", ["SIDEWAYS_LOWVOL"]),
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": ("causal_ranker_reference_h96_20260907_v6", ["TRANSITION"]),
}
EXPECTED_SOURCE_PATHS = {
    "LONG_FROZEN_CORE_69K": "archive/strategy_surface_overflow_20260903/long_69k_parent_execution_readiness_ledger_20260831.csv",
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json",
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": "analysis/reports/regime_mechanism_ls_730d_219d_v1_short_causal_ranker.json",
}
SOURCE_SELECTORS = {
    "LONG_FROZEN_CORE_69K": {"format": "csv", "scenario": "raw_reference"},
    "SHORT_CAUSAL_RANKER_SIDEWAYS_H96": {
        "format": "canonical_validation",
        "experiment_id": "short_70k_causal_ranker_SIDEWAYS_LOWVOL_96",
    },
    "SHORT_CAUSAL_RANKER_TRANSITION_H96": {
        "format": "canonical_validation",
        "experiment_id": "short_70k_causal_ranker_TRANSITION_96",
    },
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def write_json(path: Path, value: Any) -> Path:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def find_registration(candidate_id: str, candidate_version: str) -> tuple[Path, dict[str, Any]]:
    """Resolve the canonical registration bound to this producer revision."""
    current_hash = digest(Path(__file__).resolve())
    matches: list[tuple[str, Path, dict[str, Any]]] = []
    store = ROOT / "analysis/research_protocol/registrations"
    for path in store.glob("*/registration.json"):
        try:
            registration = governance.registration(ROOT, path)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
        plan = registration["plan"]
        bound = any(
            item.get("role") == "code"
            and item.get("path") == rel(Path(__file__).resolve())
            and item.get("sha256") == current_hash
            for item in plan.get("inputs", [])
        )
        if plan.get("candidate_id") == candidate_id and plan.get("candidate_version") == candidate_version and bound:
            matches.append((registration["registered_at"], path, registration))
    if not matches:
        raise FileNotFoundError(f"no canonical registration bound to current assembler: {candidate_id}")
    _, path, registration = max(matches, key=lambda item: item[0])
    return path, registration


def summarize(rows: pd.DataFrame) -> dict[str, Any]:
    values = pd.to_numeric(rows["net_return_bps"], errors="coerce").to_numpy(dtype=float)
    wins = values[values > 0]
    losses = values[values < 0]
    grouped = rows.groupby("outcome_available_at", sort=True)["net_return_bps"].sum()
    curve = pd.Series([0.0] + grouped.cumsum().tolist(), dtype=float)
    dd = float((curve.cummax() - curve).max()) if len(curve) else 0.0
    return {"return_basis": "unlevered_fixed_notional_bps", "trade_count": int(len(values)), "net_bps": float(values.sum()), "gross_winner_bps": float(wins.sum()), "gross_loser_bps": float(losses.sum()), "max_dd_bps": dd}


def audit_ledger_arithmetic(ledger: pd.DataFrame) -> dict[str, Any]:
    """Recompute fill/cost/net arithmetic from persisted ledger columns."""

    required = {
        "side",
        "entry_price",
        "exit_price",
        "gross_return_bps",
        "fee_bps",
        "slippage_bps",
        "funding_pnl_bps",
        "net_return_bps",
    }
    missing = sorted(required - set(ledger.columns))
    if missing:
        return {"status": "FAIL", "reason": f"ledger arithmetic columns missing: {', '.join(missing)}"}
    price_errors: list[float] = []
    cost_errors: list[float] = []
    invalid_rows: list[int] = []
    for index, row in ledger.iterrows():
        try:
            entry = float(row["entry_price"])
            exit_price = float(row["exit_price"])
            gross = float(row["gross_return_bps"])
            fee = float(row["fee_bps"])
            slippage = float(row["slippage_bps"])
            funding = float(row["funding_pnl_bps"])
            net = float(row["net_return_bps"])
            if (
                row["side"] not in {"LONG", "SHORT"}
                or not all(math.isfinite(value) for value in (entry, exit_price, gross, fee, slippage, funding, net))
                or entry <= 0.0
                or exit_price <= 0.0
                or fee < 0.0
                or slippage < 0.0
            ):
                raise ValueError("invalid value")
            direction = 1.0 if row["side"] == "LONG" else -1.0
            expected_gross = direction * (exit_price / entry - 1.0) * 10_000.0
            expected_cost = fee + slippage
            reported_cost = gross + funding - net
            price_errors.append(abs(gross - expected_gross))
            cost_errors.append(abs(reported_cost - expected_cost))
        except (TypeError, ValueError, OverflowError):
            invalid_rows.append(int(index))
    max_price_error = max(price_errors, default=math.inf if invalid_rows else 0.0)
    max_cost_error = max(cost_errors, default=math.inf if invalid_rows else 0.0)
    status = (
        "PASS"
        if not invalid_rows and max_price_error <= 1e-6 and max_cost_error <= 1e-6
        else "FAIL"
    )
    return {
        "status": status,
        "rows": int(len(ledger)),
        "max_abs_price_error_bps": float(max_price_error),
        "max_abs_cost_error_bps": float(max_cost_error),
        "invalid_rows": invalid_rows,
    }


def assess_cost_stress(
    candidate_id: str,
    candidate_version: str,
    registration_hash: str,
    diagnostics: dict[str, Any],
    scenario_rows: pd.DataFrame,
    plan: dict[str, Any],
    replay_dir: Path,
    *,
    registered_ledger_ref: dict[str, str] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Bind the frozen cost scenarios to this report's immutable identity.

    The economic replay intentionally consumes frozen source trades.  That is
    sufficient for the *cost* dimension, but not for signal, causality, or
    portfolio acceptance.  Keep those dimensions separate and fail closed when
    any required scenario or coverage check is missing.
    """
    required = ("S1_ACCOUNT_REALISTIC", "S2_OPERATIONAL_P75", "S3_HOSTILE_100", "S4_TAIL_200")
    failures: list[str] = []
    not_validated_scenarios: list[str] = []
    invalid_arithmetic_scenarios: list[str] = []
    provenance_failures: list[str] = []
    diagnostic_path = replay_dir / f"{candidate_id.lower()}_diagnostic.json"
    scenario_path = replay_dir / "scenario_trades.parquet"
    lineage_path = replay_dir / "lineage.json"
    cost_snapshot_path = replay_dir / "execution_cost_snapshot.json"
    expected_source = EXPECTED_SOURCE_PATHS.get(candidate_id)
    source = diagnostics.get("source", {})
    source_path = ROOT / str(source.get("path", ""))
    if source.get("path") != expected_source or not source_path.is_file() or digest(source_path) != source.get("sha256"):
        provenance_failures.append("source_artifact")
    try:
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        lineage_source = lineage.get("source_artifacts", {}).get(candidate_id, {})
        if lineage_source.get("path") != source.get("path") or lineage_source.get("sha256") != source.get("sha256"):
            provenance_failures.append("lineage_source_mismatch")
    except (OSError, json.JSONDecodeError, AttributeError):
        provenance_failures.append("lineage_artifact")
    execution_ref = next((item for item in plan.get("inputs", []) if item.get("role") == "execution"), None)
    if not execution_ref or not (ROOT / execution_ref["path"]).is_file() or digest(ROOT / execution_ref["path"]) != execution_ref["sha256"]:
        provenance_failures.append("execution_profile")
    if not isinstance(plan.get("execution"), dict):
        provenance_failures.append("execution_contract")

    def is_pinned(ref: Any, roles: set[str] | None = None) -> bool:
        if not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not isinstance(ref.get("sha256"), str):
            return False
        candidates: list[dict[str, Any]] = []
        baseline = plan.get("baseline")
        if isinstance(baseline, dict):
            candidates.append(baseline)
        inputs = plan.get("inputs")
        if isinstance(inputs, list):
            candidates.extend(item for item in inputs if isinstance(item, dict))
        return any(
            item.get("path") == ref["path"]
            and item.get("sha256") == ref["sha256"]
            and (roles is None or item.get("role") in roles)
            for item in candidates
        )

    if not is_pinned(source):
        provenance_failures.append("source_report_not_pinned")
    if registered_ledger_ref is None:
        provenance_failures.append("registered_report_ledger_binding_missing")
    elif (
        not isinstance(registered_ledger_ref, dict)
        or registered_ledger_ref.get("path") != source.get("path")
        or registered_ledger_ref.get("sha256") != source.get("sha256")
    ):
        provenance_failures.append("registered_report_ledger_binding_mismatch")

    # Cost PASS depends on recomputable market inputs, not merely the existence
    # of a profile file. Require the exact lineage tables to be pinned as raw
    # data/context inputs before this legacy producer can emit PASS.
    try:
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        inputs = plan.get("inputs", [])
        for field, label in (("context_5m", "raw_5m_inputs"), ("funding", "raw_funding_inputs")):
            refs = lineage.get(field)
            if not isinstance(refs, dict) or not refs or any(
                not is_pinned(ref, {"data", "context"}) for ref in refs.values()
            ):
                provenance_failures.append(label)
        if not isinstance(inputs, list) or not any(
            item.get("role") == "execution"
            and isinstance(item.get("path"), str)
            and item.get("path") == (execution_ref or {}).get("path")
            and item.get("sha256") == (execution_ref or {}).get("sha256")
            for item in inputs if isinstance(item, dict)
        ):
            provenance_failures.append("registered_execution_profile")
    except (OSError, json.JSONDecodeError, AttributeError, TypeError):
        provenance_failures.append("raw_execution_lineage")
    for required_path, name in ((diagnostic_path, "diagnostic_artifact"), (scenario_path, "scenario_ledger"), (lineage_path, "lineage_artifact"), (cost_snapshot_path, "cost_snapshot")):
        if not required_path.is_file():
            provenance_failures.append(name)
    stop_declared = diagnostics.get("stop_declared")
    scenarios: dict[str, Any] = {}
    for scenario_id in required:
        item = diagnostics.get("scenarios", {}).get(scenario_id, {})
        metric = item.get("metrics", {})
        net_bps = metric.get("net_bps")
        trade_count = metric.get("trade_count")
        ledger = scenario_rows.loc[(scenario_rows["candidate_id"] == candidate_id) & (scenario_rows["scenario_id"] == scenario_id) & (scenario_rows["status"] == "OK")]
        all_scenario_rows = scenario_rows.loc[(scenario_rows["candidate_id"] == candidate_id) & (scenario_rows["scenario_id"] == scenario_id)]
        ledger_count = int(len(ledger))
        total_rows = int(len(all_scenario_rows))
        non_comparable_count = int(total_rows - ledger_count)
        ledger_net_bps = float(pd.to_numeric(ledger["net_return_bps"], errors="coerce").sum()) if not ledger.empty else None
        invalid_arithmetic_rows: list[int] = []
        definition = governance.COST_STRESS_SCENARIO_DEFINITIONS[scenario_id]
        for row_index, row in ledger.iterrows():
            try:
                governance._validate_cost_scenario_arithmetic(
                    row.to_dict(),
                    f"{scenario_id} row {row_index}",
                    definition,
                )
            except (TypeError, ValueError, OverflowError):
                invalid_arithmetic_rows.append(int(row_index))
        arithmetic_valid = ledger_count > 0 and not invalid_arithmetic_rows
        if invalid_arithmetic_rows:
            invalid_arithmetic_scenarios.append(scenario_id)
        funding_coverage = item.get("funding_coverage_pct", 0.0)
        path_coverage = item.get("path_coverage_pct")
        path_valid = (stop_declared is True and isinstance(path_coverage, (int, float)) and float(path_coverage) >= 99.0) or (stop_declared is False and path_coverage is None)
        ledger_valid = isinstance(trade_count, int) and ledger_count == trade_count and isinstance(net_bps, (int, float)) and ledger_net_bps is not None and abs(ledger_net_bps - float(net_bps)) <= 1e-6
        source_trade_count = item.get("source_trade_count")
        coverage_valid = type(source_trade_count) is int and source_trade_count > 0 and total_rows == source_trade_count and ledger_count == source_trade_count and non_comparable_count == 0
        comparable = (
            ledger_valid
            and coverage_valid
            and path_valid
            and isinstance(funding_coverage, (int, float))
            and math.isfinite(float(funding_coverage))
            and float(funding_coverage) >= 99.0
            and arithmetic_valid
        )
        provenance_valid = not provenance_failures
        valid = (
            item.get("status") == "POSITIVE_REFERENCE"
            and isinstance(trade_count, int) and trade_count > 0
            and isinstance(net_bps, (int, float))
            and float(net_bps) > 0.0
            and comparable
            and provenance_valid
        )

        # A failed economic result is meaningful only when the measured
        # scenario reconciles to the full source trade set. Missing coverage,
        # incomplete funding/path data, or inconsistent metrics are unknown,
        # not an economic FAIL.
        economic_fail = (
            provenance_valid
            and comparable
            and isinstance(net_bps, (int, float))
            and float(net_bps) <= 0.0
        )
        if economic_fail:
            failures.append(scenario_id)
            scenario_status = "FAIL"
        elif valid:
            scenario_status = "PASS"
        else:
            not_validated_scenarios.append(scenario_id)
            scenario_status = "NOT_VALIDATED"
        scenarios[scenario_id] = {
            "status": scenario_status,
            "trade_count": trade_count,
            "net_bps": net_bps,
            "funding_coverage_pct": funding_coverage,
            "path_coverage_pct": path_coverage,
            "ledger_trade_count": ledger_count,
            "source_trade_count": source_trade_count,
            "total_rows": total_rows,
            "evaluated_trade_count": ledger_count,
            "non_comparable_count": non_comparable_count,
            "coverage_valid": coverage_valid,
            "ledger_net_bps": ledger_net_bps,
            "ledger_reconciled": ledger_valid,
            "arithmetic_valid": arithmetic_valid,
            "invalid_arithmetic_rows": invalid_arithmetic_rows,
        }
    source_refs = {
        "diagnostic": {"path": rel(diagnostic_path), "sha256": digest(diagnostic_path)} if diagnostic_path.is_file() else None,
        "scenario_ledger": {"path": rel(scenario_path), "sha256": digest(scenario_path)} if scenario_path.is_file() else None,
        "lineage": {"path": rel(lineage_path), "sha256": digest(lineage_path)} if lineage_path.is_file() else None,
        "cost_snapshot": {"path": rel(cost_snapshot_path), "sha256": digest(cost_snapshot_path)} if cost_snapshot_path.is_file() else None,
        "execution_profile": {"path": execution_ref["path"], "sha256": execution_ref["sha256"]} if execution_ref else None,
        "source_trade_artifact": source if source else None,
    }
    evidence = {
        "check_id": "cost_stress",
        "method": "frozen_cost_scenarios",
        "status": "NOT_VALIDATED",
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "registration_hash": registration_hash,
        "scenarios": scenarios,
        "required_scenarios": list(required),
        "failed_scenarios": failures,
        "not_validated_scenarios": not_validated_scenarios,
        "invalid_arithmetic_scenarios": invalid_arithmetic_scenarios,
        "provenance_failures": provenance_failures,
        "source_artifacts": source_refs,
        "scenario_definitions": governance.COST_STRESS_SCENARIO_DEFINITIONS,
        "source_selector": SOURCE_SELECTORS[candidate_id],
        "stop_coverage_applicability": "required_and_checked" if stop_declared is True else "explicitly_not_declared_in_reference" if stop_declared is False else "missing_declaration",
        "source_signal_boundary": "frozen_source_trades_only; signal_and_causality_are_not_claimed",
    }
    if provenance_failures or not_validated_scenarios:
        evidence["status"] = "NOT_VALIDATED"
    elif failures:
        evidence["status"] = "FAIL"
    else:
        evidence["status"] = "PASS"
    path = replay_dir / f"{candidate_id.lower()}_cost_stress_evidence.json"
    return evidence, write_json(path, evidence)


def cost_stress_report_check(evidence: dict[str, Any], evidence_path: Path) -> dict[str, Any]:
    """Preserve cost-stress evidence status in the research report matrix."""

    status = evidence.get("status")
    evidence_ref = {"path": rel(evidence_path), "sha256": digest(evidence_path)}
    if status == "PASS":
        return {"status": "PASS", "evidence": evidence_ref}
    if status == "FAIL":
        details = list(evidence.get("failed_scenarios", []))
        reason = "Cost scenarios failed economically" + (": " + ", ".join(details) if details else ".")
        return {"status": "FAIL", "reason": reason, "evidence": evidence_ref}
    if status == "NOT_VALIDATED":
        details = [
            *(f"provenance:{item}" for item in evidence.get("provenance_failures", [])),
            *(f"scenario:{item}" for item in evidence.get("not_validated_scenarios", [])),
            *(f"measured_economic_failure:{item}" for item in evidence.get("failed_scenarios", [])),
        ]
        reason = "Cost stress provenance or comparability is incomplete"
        if details:
            reason += ": " + ", ".join(details)
        return {"status": "NOT_VALIDATED", "reason": reason, "evidence": evidence_ref}
    return {
        "status": "NOT_VALIDATED",
        "reason": f"Unknown cost-stress producer status: {status!r}",
        "evidence": evidence_ref,
    }


def assess_data_coverage(candidate_id: str, candidate_version: str, registration_hash: str, plan: dict[str, Any], replay_dir: Path) -> tuple[dict[str, Any], Path]:
    """Validate registered source/context grids without claiming signal validity."""
    start = pd.Timestamp(plan["scope"]["start"])
    end = pd.Timestamp(plan["scope"]["end"])
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    expected_paths = {
        f"data/historical/{symbol}USDT_1h.parquet" for symbol in plan["scope"]["symbols"]
    } | {
        f"data/historical/{symbol}USDT_5m.parquet" for symbol in plan["scope"]["symbols"]
    } | {
        f"data/futures_context/{symbol}USDT_funding.parquet" for symbol in plan["scope"]["symbols"]
    }
    actual_paths = {item.get("path") for item in plan.get("inputs", []) if item.get("role") in {"data", "context"}}
    missing_expected = sorted(expected_paths - actual_paths)
    failures.extend(f"missing_expected_input:{path}" for path in missing_expected)
    if not actual_paths:
        failures.append("no_registered_data_or_context_inputs")
    for item in plan["inputs"]:
        if item.get("role") not in {"data", "context"}:
            continue
        path = ROOT / item["path"]
        result: dict[str, Any] = {"path": item["path"], "sha256": item["sha256"], "role": item["role"]}
        valid = path.is_file() and digest(path) == item["sha256"]
        if valid:
            try:
                stamps = pd.to_datetime(pd.read_parquet(path, columns=["timestamp"])["timestamp"], utc=True, errors="coerce").dropna()
                result["rows"] = int(len(stamps))
                result["duplicate_timestamps"] = int(stamps.duplicated().sum())
                stamps = stamps.sort_values()
                scoped = stamps[(stamps >= start) & (stamps <= end)]
                result["scope_rows"] = int(len(scoped))
                result["scope_start"] = scoped.min().isoformat() if len(scoped) else None
                result["scope_end"] = scoped.max().isoformat() if len(scoped) else None
                expected = pd.Timedelta(5, unit="m") if "_5m" in path.name else pd.Timedelta(1, unit="h") if "_1h" in path.name else None
                if expected is not None:
                    expected_grid = pd.date_range(start, end, freq=expected)
                    scoped_index = pd.DatetimeIndex(scoped)
                    result["grid_gaps"] = int(len(expected_grid.difference(scoped_index)))
                    result["grid_extras"] = int(len(scoped_index.difference(expected_grid)))
                    result["expected_rows"] = int(len(expected_grid))
                    result["expected_frequency"] = str(expected)
                    valid = valid and result["duplicate_timestamps"] == 0 and result["grid_gaps"] == 0 and result["grid_extras"] == 0
                elif "funding" in path.name:
                    funding_scope = stamps[(stamps >= start - pd.Timedelta(8, unit="h")) & (stamps <= end + pd.Timedelta(8, unit="h"))]
                    gaps = funding_scope.diff().dropna()
                    result["grid_gaps"] = int((gaps > pd.Timedelta(8, unit="h") + pd.Timedelta(1, unit="s")).sum())
                    result["expected_frequency"] = "funding_interval<=8h+1s"
                    result["coverage_start"] = stamps.min().isoformat() if len(stamps) else None
                    result["coverage_end"] = stamps.max().isoformat() if len(stamps) else None
                    valid = valid and result["duplicate_timestamps"] == 0 and bool(stamps.iloc[0] <= start) and bool(stamps.iloc[-1] >= end) and not funding_scope.empty and result["grid_gaps"] == 0
                else:
                    result["grid_gaps"] = None
                    valid = valid and result["duplicate_timestamps"] == 0 and not scoped.empty
            except (OSError, KeyError, TypeError, ValueError) as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
                valid = False
        result["status"] = "PASS" if valid else "FAIL"
        if not valid:
            failures.append(item["path"])
        rows.append(result)
    evidence = {
        "check_id": "data_coverage",
        "method": "source_level_continuity",
        "status": "PASS" if not failures else "FAIL",
        "candidate_id": candidate_id,
        "candidate_version": candidate_version,
        "registration_hash": registration_hash,
        "scope": plan["scope"],
        "inputs": rows,
        "failed_inputs": failures,
        "boundary": "source/context grid continuity only; point-in-time signal lineage is not claimed",
    }
    path = replay_dir / f"{candidate_id.lower()}_data_coverage_evidence.json"
    return evidence, write_json(path, evidence)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-dir", default=str(OUT))
    args = parser.parse_args()
    replay_dir = Path(args.replay_dir).resolve()
    all_rows = pd.read_parquet(replay_dir / "scenario_trades.parquet")
    now = datetime.now(timezone.utc).isoformat()
    for candidate_id, (candidate_version, regimes) in ITEMS.items():
        registration_path, registration = find_registration(candidate_id, candidate_version)
        reg_hash = registration["registration_hash"]
        if registration["plan"]["candidate_id"] != candidate_id or registration["plan"]["candidate_version"] != candidate_version:
            raise ValueError(f"registered identity mismatch: {candidate_id}")
        experiment_id = registration["plan"]["experiment_id"]
        subset = all_rows[(all_rows["candidate_id"] == candidate_id) & (all_rows["scenario_id"] == "S1_ACCOUNT_REALISTIC") & (all_rows["status"] == "OK")].copy()
        if subset.empty:
            raise RuntimeError(f"empty S1 ledger: {candidate_id}")
        # Purge labels that cross the train/evaluation boundary.  They remain
        # in the raw economic diagnostic, but cannot enter a protocol ledger.
        raw_signal = pd.to_datetime(subset["signal_time"], utc=True)
        raw_outcome = pd.to_datetime(subset["actual_exit_time"], utc=True)
        subset = subset.loc[~((raw_signal < pd.Timestamp("2026-01-15T09:00:00Z")) & (raw_outcome > pd.Timestamp("2026-01-15T09:00:00Z")))].copy()
        subset = subset.reset_index(drop=True)
        subset["trade_id"] = [f"{candidate_id.lower()}_s1_{i:04d}" for i in range(len(subset))]
        subset["candidate_version"] = candidate_version
        subset["regime"] = regimes[0] if len(regimes) == 1 else "DECLARED_SCOPE_MIXED_UNATTRIBUTED"
        subset["timeframe"] = "1h"
        subset["signal_available_at"] = subset["signal_time"]
        subset["outcome_available_at"] = subset["actual_exit_time"]
        subset["entry_time"] = subset["actual_entry_time"]
        subset["fee_bps"] = subset["entry_fee_bps"] + subset["exit_fee_bps"]
        subset["slippage_bps"] = subset["entry_slippage_bps"] + subset["exit_slippage_bps"] + subset["minimum_round_trip_cost_bps"].fillna(0.0)
        subset["engine"] = "independent_economic_replay_v1"
        subset["scenario_id"] = "S1_ACCOUNT_REALISTIC"
        ledger_cols = ["trade_id", "candidate_id", "candidate_version", "regime", "timeframe", "side", "symbol", "signal_available_at", "entry_time", "actual_entry_time", "actual_exit_time", "outcome_available_at", "entry_price", "exit_price", "gross_return_bps", "fee_bps", "slippage_bps", "funding_pnl_bps", "net_return_bps", "scenario_id", "engine"]
        ledger = subset[ledger_cols].copy()
        ledger_path = replay_dir / f"{candidate_id.lower()}_s1_ledger.parquet"
        ledger.to_parquet(ledger_path, index=False)

        plan = registration["plan"]
        split = plan["split"]
        signal = pd.to_datetime(ledger["signal_available_at"], utc=True)
        end = pd.Timestamp(plan["scope"]["end"])
        train_end = pd.Timestamp(split["train_end"])
        evaluation_start = pd.Timestamp(split["evaluation_start"])
        holdout_start = pd.Timestamp(split["holdout_start"])
        windows = {
            "train_diagnostic": ledger.loc[signal < train_end],
            "evaluation": ledger.loc[signal >= evaluation_start],
            "holdout": ledger.loc[signal >= holdout_start],
            "recent_120d": ledger.loc[signal >= end - pd.Timedelta(days=120)],
        }
        report_metrics = {name: summarize(frame) for name, frame in windows.items()}
        diagnostics = json.loads((replay_dir / f"{candidate_id.lower()}_diagnostic.json").read_text(encoding="utf-8"))
        coverage_evidence, coverage_evidence_path = assess_data_coverage(candidate_id, candidate_version, reg_hash, plan, replay_dir)
        baseline = {"candidate_id": candidate_id, "source": diagnostics["source"], "source_metrics": diagnostics["source_metrics"], "economic_scenarios": diagnostics["scenarios"], "comparison_scenario": "S1_ACCOUNT_REALISTIC"}
        baseline_path = write_json(replay_dir / f"{candidate_id.lower()}_baseline_comparison.json", baseline)
        environment = {"schema_version": "validation_environment_v1", "candidate_id": candidate_id, "candidate_version": candidate_version, "registration_hash": reg_hash, "runner": {"path": "analysis/strategy_factory/three_reference_validation.py", "sha256": digest(ROOT / "analysis/strategy_factory/three_reference_validation.py")}, "scope": plan["scope"], "split": split, "lineage": json.loads((replay_dir / "lineage.json").read_text(encoding="utf-8")), "cost_snapshot": json.loads((replay_dir / "execution_cost_snapshot.json").read_text(encoding="utf-8")), "independent_signal": diagnostics["independent_signal"]}
        environment_path = write_json(replay_dir / f"{candidate_id.lower()}_environment.json", environment)
        arithmetic = audit_ledger_arithmetic(ledger)
        evidence = {"check_id": "ledger_arithmetic", "method": "price_fill_cost_reconciliation", "status": arithmetic["status"], "candidate_id": candidate_id, "candidate_version": candidate_version, "registration_hash": reg_hash, "ledger_path": rel(ledger_path), "ledger_artifact": {"path": rel(ledger_path), "sha256": digest(ledger_path)}, **arithmetic}
        evidence_path = write_json(replay_dir / f"{candidate_id.lower()}_ledger_arithmetic_evidence.json", evidence)
        cost_evidence, cost_evidence_path = assess_cost_stress(
            candidate_id,
            candidate_version,
            reg_hash,
            diagnostics,
            all_rows,
            plan,
            replay_dir,
            registered_ledger_ref={"path": rel(ledger_path), "sha256": digest(ledger_path)},
        )
        human_path = replay_dir / f"{candidate_id.lower()}_protocol_report.md"
        human = [f"# {candidate_id}", "", "Validation-only economic replay; no shadow/live promotion.", "", f"Regime attribution: **{subset['regime'].iloc[0]}** (source-level attribution is not inferred when the scope is mixed).", f"Data coverage check: **{coverage_evidence['status']}** (registered source/context grids only).", f"Cost stress check: **{cost_evidence['status']}** (S1–S4; frozen source trades only).", "", "| Window | Trades | Net bps | Gross winner bps | Gross loser bps | Max DD bps |", "|---|---:|---:|---:|---:|---:|"]
        for name, m in report_metrics.items():
            human.append(f"| {name} | {m['trade_count']} | {m['net_bps']:,.2f} | {m['gross_winner_bps']:,.2f} | {m['gross_loser_bps']:,.2f} | {m['max_dd_bps']:,.2f} |")
        human.extend(["", f"Independent signal check: **{diagnostics['independent_signal']['status']}** — {diagnostics['independent_signal']['reason']}", "", "S1 uses conservative fallback 5 bps taker fee/side, causal 5m slippage and signed historical funding. S2–S4 are cost/latency diagnostics. A positive economic table is not a scientific quality pass; no untouched holdout, independent exact signal implementation, synchronous portfolio replay or live permission is claimed.", ""])
        human_path.write_text("\n".join(human), encoding="utf-8")
        cost_check = cost_stress_report_check(cost_evidence, cost_evidence_path)
        coverage_check = {"status": coverage_evidence["status"], "evidence": {"path": rel(coverage_evidence_path), "sha256": digest(coverage_evidence_path)}} if coverage_evidence["status"] == "PASS" else {"status": "FAIL", "reason": "Registered source/context coverage failed: " + ", ".join(coverage_evidence["failed_inputs"])}
        ledger_check = {"status": "PASS", "evidence": {"path": rel(evidence_path), "sha256": digest(evidence_path)}} if arithmetic["status"] == "PASS" else {"status": "FAIL", "reason": "Persisted ledger price/fill/cost arithmetic did not reconcile: " + str(arithmetic.get("reason") or arithmetic.get("invalid_rows") or "numeric mismatch")}
        # Keep the producer aligned with the fixed governance matrix.  The
        # economic replay can provide useful diagnostics, but it does not
        # manufacture performance, random-control, drawdown, or portfolio
        # evidence that was not actually registered and persisted.
        checks = {
            "causality": {"status": "NOT_VALIDATED", "reason": "This run replays frozen source trades; it does not independently prove prefix-invariant signal decisions."},
            "data_coverage": coverage_check,
            "ledger_arithmetic": ledger_check,
            "minimum_closed_trades": {"status": "NOT_VALIDATED", "reason": "Trade count is descriptive here and is not bound to a registered performance evidence artifact."},
            "full_pf": {"status": "NOT_VALIDATED", "reason": "Profit factor is descriptive here and is not bound to a registered performance evidence artifact."},
            "recent_positive": {"status": "NOT_VALIDATED", "reason": "Recent-window economics are not bound to a registered performance evidence artifact."},
            "holdout_positive": {"status": "NOT_VALIDATED", "reason": "The inspected evaluation is not an untouched holdout and has no registered performance evidence artifact."},
            "stress_positive": {"status": "NOT_VALIDATED", "reason": "Stress economics are covered by the scenario diagnostic, not by a registered performance-gate evidence artifact."},
            "max_drawdown": {"status": "NOT_VALIDATED", "reason": "No persisted mark-to-market timeline is registered for the drawdown gate."},
            "walk_forward": {"status": "NOT_VALIDATED", "reason": "No purged rolling refit was run; the registered reference thresholds are frozen."},
            "monte_carlo": {"status": "NOT_VALIDATED", "reason": "Candidate-level block bootstrap is diagnostic only and not a synchronous portfolio path-preserving validation."},
            "timing_controls": {"status": "NOT_VALIDATED", "reason": "S0–S4 latency scenarios are economic diagnostics, not a registered shifted/random signal control."},
            "cost_stress": cost_check,
            "independent_signal": {"status": "NOT_VALIDATED", "reason": diagnostics["independent_signal"]["reason"]},
            "portfolio_risk": {"status": "NOT_VALIDATED", "reason": "No synchronous multi-candidate wallet mark-to-market replay was run for these three references."},
            "random_p90_beaten": {"status": "NOT_VALIDATED", "reason": "No same-lifecycle persisted randomized signal control is registered."},
        }
        if set(checks) != set(governance.CHECKS):
            raise AssertionError("three-reference report checks drifted from the governance matrix")
        report = {"schema_version": "research_report_v1", "experiment_id": experiment_id, "candidate_id": candidate_id, "candidate_version": candidate_version, "registration": {"path": rel(registration_path), "sha256": digest(registration_path)}, "started_at": now, "finished_at": datetime.now(timezone.utc).isoformat(), "training_pnl_included_in_headline": False, "ledger_dimensions": {"scenario_id": "S1_ACCOUNT_REALISTIC", "engine": "independent_economic_replay_v1"}, "selected_trial_id": "economic_s1", "trials": [{"trial_id": "economic_s1", "status": "RESEARCH_MORE", "artifact": {"path": rel(replay_dir / f"{candidate_id.lower()}_diagnostic.json"), "sha256": digest(replay_dir / f"{candidate_id.lower()}_diagnostic.json")}}], "artifacts": {"ledger": {"path": rel(ledger_path), "sha256": digest(ledger_path)}, "baseline_comparison": {"path": rel(baseline_path), "sha256": digest(baseline_path)}, "environment": {"path": rel(environment_path), "sha256": digest(environment_path)}, "human_report": {"path": rel(human_path), "sha256": digest(human_path)}}, "metrics": report_metrics, "checks": checks, "conclusion": "Economic replay is positive in the reported scenarios for this frozen source trade set, but independent signal validation is unresolved and the previously inspected evaluation window is not an untouched holdout. Keep all three in research-only status; do not create shadow bundles or live configurations."}
        report_path = replay_dir / f"{candidate_id.lower()}_research_report.json"
        write_json(report_path, report)
        print(report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
