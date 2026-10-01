# -*- coding: utf-8 -*-
"""V6 risk-budget re-leveraging study for the frozen LONG monetization core.

V5 showed that add-only de-risk can reduce drawdown while sacrificing some
nominal return.  This lab asks the economically correct follow-up question:
can the released risk budget be re-deployed without exceeding the base
monetization drawdown?  It does not create a strategy candidate or shadow
bundle.  The calculation is deliberately separated into:

* an oracle full-sample factor (descriptive only; uses the full DD), and
* a train+tune calibrated factor (the only factor allowed to be evaluated as
  an out-of-sample proposal).

The source V5 ledger is trade-level and does not contain a complete wallet,
overlap, liquidation or exchange-margin replay.  Scaling is therefore a
declared portfolio-proxy, not a claim of executable leverage parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.long_50k_controlled_addon_overlay import CORE_EXPECTED_NET_BPS, CORE_EXPECTED_TRADES
from analysis.strategy_factory.long_69k_maximum_monetization_v5 import (
    _periods,
    _summary_field,
)


VERSION = "long_69k_releveraging_v6"
DEFAULT_V5_REPORT = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_730d_20260830.json"
DEFAULT_V5_LEDGER = ROOT / "analysis/reports/long_69k_maximum_monetization_v5_ledger_730d_20260830.csv"
DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_releveraging_v6_730d_20260830.json"
DEFAULT_LEDGER = ROOT / "analysis/reports/long_69k_releveraging_v6_ledger_730d_20260830.csv"
EXECUTION_LEVERAGE = 10.0
FACTOR_GRID = (1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30)


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _summary_for(rows: list[dict[str, Any]], field: str = "combined_net_bps") -> dict[str, Any]:
    return _summary_field(rows, field)


def _period_train_tune(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    periods = _periods(rows)
    return list(periods["train"]) + list(periods["tune"])


def _load_source(report_path: Path, ledger_path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    if not report_path.exists():
        raise FileNotFoundError(f"V5 report missing: {report_path}")
    if not ledger_path.exists():
        raise FileNotFoundError(f"V5 ledger missing: {ledger_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("side_scope") != "LONG_ONLY":
        raise RuntimeError("V5 source is not LONG_ONLY")
    core = report.get("core_reference", {})
    if int(core.get("trades", -1)) != CORE_EXPECTED_TRADES or abs(float(core.get("net_return_bps", 0.0)) - CORE_EXPECTED_NET_BPS) > 1e-5:
        raise RuntimeError("V5 frozen core reference mismatch")
    declared_ledger_hash = report.get("ledger", {}).get("sha256")
    actual_ledger_hash = _sha256(ledger_path)
    if declared_ledger_hash and actual_ledger_hash != declared_ledger_hash:
        raise RuntimeError("V5 ledger hash mismatch; refusing to re-leverage stale data")
    ledger = pd.read_csv(ledger_path)
    required = {"experiment", "trade_id", "signal_time", "combined_net_bps", "stress_combined_net_bps", "parent_net_return_bps", "entry_index", "exit_index"}
    missing = sorted(required.difference(ledger.columns))
    if missing:
        raise RuntimeError(f"V5 ledger missing required columns: {missing}")
    return report, ledger


def _records(frame: pd.DataFrame, experiment: str) -> list[dict[str, Any]]:
    subset = frame[frame["experiment"].astype(str) == str(experiment)].copy()
    if subset.empty:
        raise RuntimeError(f"V5 experiment not found in ledger: {experiment}")
    rows: list[dict[str, Any]] = []
    for item in subset.to_dict(orient="records"):
        row: dict[str, Any] = dict(item)
        for key in ("combined_net_bps", "stress_combined_net_bps", "parent_net_return_bps", "entry_index", "exit_index", "addon_contribution_bps", "addon_duration_weighted", "addon_fraction"):
            if key in row and pd.notna(row[key]):
                row[key] = float(row[key])
        row["signal_time"] = str(row["signal_time"])
        row["trade_id"] = str(row["trade_id"])
        return_rows = rows
        return_rows.append(row)
    return rows


def _scale_rows(rows: list[dict[str, Any]], factor: float, *, name: str, method: str) -> list[dict[str, Any]]:
    scaled: list[dict[str, Any]] = []
    for source in rows:
        row = dict(source)
        row["source_experiment"] = str(source.get("experiment", source.get("variant", "")))
        row["experiment"] = name
        row["scale_method"] = method
        row["releverage_factor"] = float(factor)
        row["combined_net_bps"] = float(source["combined_net_bps"]) * float(factor)
        row["stress_combined_net_bps"] = float(source["stress_combined_net_bps"]) * float(factor)
        # Parent return is retained as a diagnostic.  The scaled value is a
        # portfolio-size proxy, not a change to the frozen parent signal.
        row["parent_net_return_bps"] = float(source["parent_net_return_bps"])
        row["risk_scaling_proxy"] = True
        scaled.append(row)
    return scaled


def _metric(raw_rows: list[dict[str, Any]], scaled_rows: list[dict[str, Any]], *, source: str, factor: float, method: str, target_dd: float, raw_metric: dict[str, Any]) -> dict[str, Any]:
    periods = _periods(scaled_rows)
    full = _summary_for(periods["full"])
    train_tune = _summary_for(list(periods["train"]) + list(periods["tune"]))
    lockbox = _summary_for(periods["lockbox"])
    stress = _summary_for(periods["full"], "stress_combined_net_bps")
    raw_full = _summary_for(_periods(raw_rows)["full"])
    raw_lockbox = _summary_for(_periods(raw_rows)["lockbox"])
    raw_dd = float(raw_full["max_drawdown_bps"])
    dd_delta = float(full["max_drawdown_bps"] - target_dd)
    peak_raw = _float(raw_metric.get("peak_exposure_multiple")) or 1.0
    avg_raw = _float(raw_metric.get("avg_exposure_multiple")) or 1.0
    peak_exposure = peak_raw * float(factor)
    avg_exposure = avg_raw * float(factor)
    return {
        "source_variant": source,
        "scale_method": method,
        "releverage_factor": float(factor),
        "target_max_drawdown_bps": float(target_dd),
        "target_breach_bps": dd_delta,
        "raw": {"full": raw_full, "lockbox": raw_lockbox, "max_drawdown_bps": raw_dd, "net_return_bps": raw_full["net_return_bps"]},
        "full": full,
        "train_tune": train_tune,
        "lockbox": lockbox,
        "stress": stress,
        "incremental_vs_frozen_core_bps": float(full["net_return_bps"] - CORE_EXPECTED_NET_BPS),
        "lockbox_incremental_vs_frozen_core_bps": float(lockbox["net_return_bps"] - _summary_for(_periods(raw_rows)["lockbox"], "parent_net_return_bps")["net_return_bps"]),
        "max_drawdown_within_target": bool(float(full["max_drawdown_bps"]) <= float(target_dd) + 1e-9),
        "return_to_drawdown": float(full["net_return_bps"] / full["max_drawdown_bps"]) if full["max_drawdown_bps"] > 0 else None,
        "risk_normalized_to_target_dd": float(full["net_return_bps"] * target_dd / full["max_drawdown_bps"]) if full["max_drawdown_bps"] > 0 else None,
        "gross_exposure_proxy": {"raw_peak_multiple": peak_raw, "scaled_peak_multiple": peak_exposure, "raw_avg_multiple": avg_raw, "scaled_avg_multiple": avg_exposure, "execution_leverage": EXECUTION_LEVERAGE, "peak_margin_multiple_proxy": peak_exposure / EXECUTION_LEVERAGE},
        "model_limits": ["trade-level scaling proxy", "overlapping wallet positions not replayed", "liquidation and exchange maintenance margin not replayed", "nonlinear fee/slippage tiers not replayed"],
    }


def _grid_summary(rows: list[dict[str, Any]], *, source: str, target_dd: float, raw_metric: dict[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for factor in FACTOR_GRID:
        scaled = _scale_rows(rows, factor, name=f"{source}_grid_{factor:.2f}x", method="fixed_factor_grid")
        metric = _metric(rows, scaled, source=source, factor=factor, method="fixed_factor_grid", target_dd=target_dd, raw_metric=raw_metric)
        output.append({"source_variant": source, "factor": factor, "full_net_bps": metric["full"]["net_return_bps"], "lockbox_net_bps": metric["lockbox"]["net_return_bps"], "stress_net_bps": metric["stress"]["net_return_bps"], "max_drawdown_bps": metric["full"]["max_drawdown_bps"], "within_target": metric["max_drawdown_within_target"], "return_to_drawdown": metric["return_to_drawdown"]})
    return output


def run(report_path: Path = DEFAULT_V5_REPORT, ledger_path: Path = DEFAULT_V5_LEDGER) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    v5_report, ledger = _load_source(report_path, ledger_path)
    base_name = "bar0_add125x_base"
    one_name = str(v5_report["selection"]["selected_one_stage"])
    state_name = str(v5_report["selection"]["selected_state_machine"])
    experiments = {"base": base_name, "selected_one_stage": one_name, "selected_state_machine": state_name}
    raw_by_key = {key: _records(ledger, name) for key, name in experiments.items()}
    raw_metrics = {key: (v5_report["base_monetization"]["metrics"] if key == "base" else (v5_report["one_stage_derisk"]["selected_train_tune"] if key == "selected_one_stage" else v5_report["state_machine"]["selected_train_tune"])) for key in raw_by_key}
    base_raw = raw_by_key["base"]
    base_full_dd = float(_summary_for(_periods(base_raw)["full"])["max_drawdown_bps"])
    base_train_tune_dd = float(_summary_for(_period_train_tune(base_raw))["max_drawdown_bps"])

    details: dict[str, Any] = {}
    ledger_rows: list[dict[str, Any]] = []
    for key, rows in raw_by_key.items():
        raw_metric = raw_metrics[key]
        raw_full_dd = float(_summary_for(_periods(rows)["full"])["max_drawdown_bps"])
        variant_train_dd = float(_summary_for(_period_train_tune(rows))["max_drawdown_bps"])
        oracle_factor = base_full_dd / raw_full_dd if raw_full_dd > 0 else 1.0
        train_factor = base_train_tune_dd / variant_train_dd if variant_train_dd > 0 else 1.0
        target_metrics: dict[str, Any] = {}
        for method, factor, target in (("oracle_full_dd_target", oracle_factor, base_full_dd), ("train_tune_dd_target", train_factor, base_train_tune_dd)):
            scaled = _scale_rows(rows, factor, name=f"{key}_{method}", method=method)
            metric = _metric(rows, scaled, source=key, factor=factor, method=method, target_dd=target, raw_metric=raw_metric)
            target_metrics[method] = metric
            ledger_rows.extend(scaled)
        grid = _grid_summary(rows, source=key, target_dd=base_full_dd, raw_metric=raw_metric)
        details[key] = {"source_experiment": experiments[key], "raw_metric": raw_metric, "raw_full_dd_bps": raw_full_dd, "raw_train_tune_dd_bps": variant_train_dd, "oracle_full_dd_factor": oracle_factor, "train_tune_dd_factor": train_factor, "oracle_full_dd_target": target_metrics["oracle_full_dd_target"], "train_tune_dd_target": target_metrics["train_tune_dd_target"], "factor_grid_at_base_full_dd": grid}

    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_RISK_BUDGET_RELEVERAGING_V6",
        "research_only": True,
        "side_scope": "LONG_ONLY",
        "strategy_candidate_generation": False,
        "shadow_bundle_generated": False,
        "live_promotion": False,
        "source": {"v5_report": str(report_path.relative_to(ROOT)).replace("\\", "/"), "v5_report_hash": v5_report.get("report_hash"), "v5_ledger": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "v5_ledger_sha256": _sha256(ledger_path), "source_selection": experiments},
        "core_reference": {"trades": CORE_EXPECTED_TRADES, "net_return_bps": CORE_EXPECTED_NET_BPS, "status": "FROZEN_UNCHANGED"},
        "execution_contract": {"parent": "immutable frozen LONG core", "base_add": "bar0 +1.25x", "releverage": "trade-level portfolio-size proxy", "target": "base monetization max drawdown", "execution_leverage": EXECUTION_LEVERAGE, "overlap_replay": False, "wallet_margin_replay": False, "liquidation_replay": False},
        "economic_question": "Can de-risk release risk budget that is safely re-deployed to increase net PnL without exceeding the base monetization DD?",
        "risk_budget": {"base_full_max_drawdown_bps": base_full_dd, "base_train_tune_max_drawdown_bps": base_train_tune_dd, "oracle_factor_is_descriptive": True, "train_tune_factor_is_oos_proposal": True},
        "variants": details,
        "decision": {"status": "RESEARCH_MORE", "shadow_ready": False, "reason": "The uplift is a trade-level scaling proxy. Exact overlap-aware wallet, fee/slippage, margin and liquidation replay is still required before any shadow or execution change."},
        "ledger": {"row_count": len(ledger_rows), "one_row_per_trade_per_scale_experiment": True, "source_rows_not_deleted": True},
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, ledger_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-report", default=str(DEFAULT_V5_REPORT))
    parser.add_argument("--v5-ledger", default=str(DEFAULT_V5_LEDGER))
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    parser.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    args = parser.parse_args()
    report, rows = run(Path(args.v5_report).resolve(), Path(args.v5_ledger).resolve())
    save = Path(args.save).resolve()
    ledger = Path(args.ledger).resolve()
    ledger.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ledger, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"].update({"path": str(ledger.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha256(ledger)})
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    summary = {"base_target_dd_bps": report["risk_budget"]["base_full_max_drawdown_bps"], "variants": {key: {"oracle_factor": value["oracle_full_dd_factor"], "train_factor": value["train_tune_dd_factor"], "oracle_full": value["oracle_full_dd_target"]["full"]["net_return_bps"], "oracle_lockbox": value["oracle_full_dd_target"]["lockbox"]["net_return_bps"], "train_full": value["train_tune_dd_target"]["full"]["net_return_bps"], "train_lockbox": value["train_tune_dd_target"]["lockbox"]["net_return_bps"]} for key, value in report["variants"].items()}, "report": str(save), "ledger": str(ledger)}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
