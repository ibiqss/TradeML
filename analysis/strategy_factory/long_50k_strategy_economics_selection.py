# -*- coding: utf-8 -*-
"""Select the strongest validated economics profile for the 50k LONG alpha.

This is a research/reporting adapter only.  It never creates a strategy
candidate, shadow bundle, live config, or order.  Price-return alpha and the
wallet-sized risk projection remain separate by construction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash


DEFAULT_SAVE = ROOT / "analysis/reports/long_50k_strategy_economics_selection_730d_20260829.json"
WALLET_GRID = ROOT / "analysis/reports/long_50k_wallet_economics_grid_730d_20260829.json"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _gate_pass(value: Any) -> bool:
    if isinstance(value, dict):
        return str(value.get("status", "")).upper() == "PASS"
    return str(value).upper() == "PASS"


def _alpha_is_valid(report: dict[str, Any]) -> bool:
    full = report.get("full", {})
    stress = report.get("stress", {})
    gates = report.get("gates", {})
    required = (
        "contract",
        "full_target_60k_70k",
        "full_pf",
        "recent_positive",
        "holdout_positive",
        "stress_positive",
        "walk_forward_recent",
        "monte_carlo_recent",
        "shifted",
        "latency",
        "random_timing",
        "independent_engine_parity",
    )
    return bool(
        report.get("status") == "VALIDATION_PASS_RESEARCH_ONLY"
        and 60_000.0 <= float(full.get("net_return_bps", 0.0)) <= 70_000.0
        and float(stress.get("net_return_bps", 0.0)) > 0.0
        and all(_gate_pass(gates.get(key)) for key in required)
    )


def _alpha_row(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    full = report["full"]
    stress = report["stress"]
    overlay = report.get("risk_overlay", {})
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "report_hash": report.get("report_hash"),
        "stop_bps": float(overlay.get("hard_stop_bps", 0.0)),
        "trade_count": int(full.get("trade_count", 0)),
        "net_bps": float(full.get("net_return_bps", 0.0)),
        "pf": float(full.get("profit_factor", 0.0)),
        "max_dd_bps": float(full.get("max_drawdown_bps", 0.0)),
        "recent_120d_bps": float(report.get("recent_120d", {}).get("net_return_bps", 0.0)),
        "holdout_219d_bps": float(report.get("holdout_219d", {}).get("net_return_bps", 0.0)),
        "stress_bps": float(stress.get("net_return_bps", 0.0)),
        "status": report.get("status"),
        "all_quality_gates_pass": _alpha_is_valid(report),
    }


def _risk_is_valid(report: dict[str, Any]) -> bool:
    gates = report.get("risk_gates", {})
    required = ("risk_budget", "account_drawdown", "risk_performance", "exchange_liquidation_buffer")
    return bool(report.get("status") == "RISK_AUDIT_PASS" and all(_gate_pass(gates.get(key)) for key in required))


def _risk_row(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    metrics = report.get("risk_metrics", {})
    full = metrics.get("full", {})
    compound = metrics.get("compound", {})
    gates = report.get("risk_gates", {})
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "report_hash": report.get("report_hash"),
        "leverage": float(report.get("risk_profile", {}).get("leverage", 0.0)),
        "risk_budget_pct": float(report.get("risk_profile", {}).get("risk_budget_pct", 0.0)),
        "risk_net_bps": float(full.get("net_return_bps", 0.0)),
        "risk_pf": float(full.get("pf", 0.0)),
        "risk_max_dd_pct": float(full.get("max_dd_pct", 0.0)),
        "compound_multiple": float(compound.get("final_equity_multiple", 0.0)),
        "compound_return_pct": float(compound.get("compound_net_return_pct", 0.0)),
        "compound_max_dd_pct": float(compound.get("max_compound_drawdown_pct", 0.0)),
        "status": report.get("status"),
        "all_risk_gates_pass": _risk_is_valid(report),
        "exchange_liquidation_buffer": gates.get("exchange_liquidation_buffer", {}).get("status"),
    }


def _find_risk_report(row: dict[str, Any]) -> dict[str, Any]:
    """Resolve a risk-grid row to its evidence report by declared dimensions."""

    if row.get("path"):
        return _read(ROOT / str(row["path"]))
    stop = int(float(row.get("stop_bps", 0.0)))
    leverage = float(row.get("leverage", 0.0))
    risk_pct = float(row.get("risk_budget_pct", 0.0))
    for path in sorted(ROOT.glob("analysis/reports/long_50k_risk_readiness_stop*_730d_20260829.json")):
        report = _read(path)
        profile = report.get("risk_profile", {})
        report_stop = float(report.get("stop", {}).get("hard_stop_bps", 0.0))
        report_lev = float(profile.get("leverage", 0.0))
        report_risk = float(profile.get("risk_budget_pct", 0.0))
        if abs(report_stop - stop) < 1e-9 and abs(report_lev - leverage) < 1e-9 and abs(report_risk - risk_pct) < 1e-9:
            return report
    raise FileNotFoundError(f"risk evidence not found for stop={stop}, leverage={leverage}, risk={risk_pct}")


def run(*, save_path: Path = DEFAULT_SAVE) -> dict[str, Any]:
    # The joint wallet grid is authoritative when available: selecting by
    # alpha alone can prefer a wider stop whose wallet compounding is worse.
    # Keep the fallback below for reproducible use before the grid exists.
    wallet_grid = _read(WALLET_GRID) if WALLET_GRID.exists() else None
    alpha_paths = sorted(ROOT.glob("analysis/reports/long_50k_hard_stop*_window48_pause72_validation_730d_20260829.json"))
    alpha_reports = [(path, _read(path)) for path in alpha_paths]
    alpha_rows = [_alpha_row(path, report) for path, report in alpha_reports]
    valid_alpha = [row for row in alpha_rows if row["all_quality_gates_pass"]]
    if not valid_alpha:
        raise RuntimeError("no validated alpha report in the declared 60k–70k band")
    # For equal alpha, prefer the tighter stop.  This prevents a looser stop
    # from winning merely because it has identical replay results.
    selected_alpha = sorted(valid_alpha, key=lambda row: (-row["net_bps"], row["stop_bps"]))[0]

    risk_paths = sorted(ROOT.glob("analysis/reports/long_50k_risk_readiness_stop1200_*_window48_pause72_730d_20260829.json"))
    risk_reports = [(path, _read(path)) for path in risk_paths]
    risk_rows = [_risk_row(path, report) for path, report in risk_reports]
    valid_risk = [row for row in risk_rows if row["all_risk_gates_pass"]]
    if not valid_risk:
        raise RuntimeError("no risk profile passed the declared wallet and liquidation gates")
    selected_risk = sorted(
        valid_risk,
        key=lambda row: (row["compound_multiple"], row["risk_budget_pct"], row["leverage"]),
        reverse=True,
    )[0]

    selected_report = _read(ROOT / selected_alpha["path"])
    selected_risk_report = _read(ROOT / selected_risk["path"])
    if wallet_grid is not None:
        # Reuse the fully paired stop/risk/leverage selection and its complete
        # evidence tables.  This prevents the compatibility report from
        # advertising an alpha-only choice after wallet optimization changes.
        selected_alpha = wallet_grid["selected"]["alpha"]
        selected_risk = wallet_grid["selected"]["wallet"]
        alpha_rows = wallet_grid.get("alpha_candidates", alpha_rows)
        risk_rows = wallet_grid.get("risk_candidates", risk_rows)
        selected_report = _read(ROOT / selected_alpha["path"])
        selected_risk_report = _find_risk_report(selected_risk)
    report: dict[str, Any] = {
        "schema_version": "long_50k_strategy_economics_selection_v1",
        "report": "LONG_50K_STRATEGY_ECONOMICS_SELECTION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "selection_rule": {
            "alpha": "all declared validation gates pass; full net is in 60k–70k bps; highest net, then tightest stop",
            "wallet": "all wallet/liquidation gates pass; highest time-ordered compound multiple, then risk budget, then leverage",
        },
        "return_semantics": {
            "alpha_net_bps": "simple sum of per-trade net_return_bps; not compound and not account ROI",
            "alpha_percent_display": "sum_bps / 100 is aggregate return points, not wallet percentage",
            "wallet_risk_bps": "per-trade net bps multiplied by risk-contract notional_multiple",
            "wallet_compound": "time-ordered equity product after stop, sizing, fees, slippage and risk limits",
            "leverage": "margin/liquidation constraint; it does not multiply alpha when notional is risk-budgeted",
        },
        "selected": {
            "alpha": selected_alpha,
            "wallet": selected_risk,
            "profile": {
                "hard_stop_bps": float(selected_alpha["stop_bps"]),
                "loss_count": 2,
                "window_hours": 48,
                "cooldown_hours": 72,
                "leverage": float(selected_risk["leverage"]),
                "risk_budget_pct": float(selected_risk["risk_budget_pct"]),
                "max_drawdown_pct": float(selected_risk_report.get("risk_metrics", {}).get("max_drawdown_pct_allowed", 0.10)),
                "live_execution": False,
            },
        },
        "alpha_candidates": alpha_rows,
        "risk_candidates": risk_rows,
        "evidence": {
            "alpha_report_hash": selected_report.get("report_hash"),
            "risk_report_hash": selected_risk_report.get("report_hash"),
            "wallet_grid_report_hash": wallet_grid.get("report_hash") if wallet_grid is not None else None,
        },
        "interpretation": (
            "The selected profile preserves the validated price-return alpha while keeping wallet sizing and leverage separate. "
            "This is a research selection report only; it does not promote or create an executable strategy."
        ),
    }
    report["report_hash"] = canonical_hash(report)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    args = parser.parse_args()
    report = run(save_path=Path(args.save))
    print("selected_alpha", report["selected"]["alpha"])
    print("selected_wallet", report["selected"]["wallet"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
