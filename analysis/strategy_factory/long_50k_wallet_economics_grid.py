# -*- coding: utf-8 -*-
"""Joint stop/risk/leverage economics grid for the 50k LONG alpha.

The grid is research-only.  It reuses the frozen signal stream, applies each
declared protective stop and causal loss pause, then projects the resulting
trades through the shared wallet-risk contract.  No candidate, bundle, live
config or order is created.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory import long_50k_combo_circuit_breaker_validation as harness  # noqa: E402
from analysis.strategy_factory.long_50k_hard_stop_search import _hard_stop_row  # noqa: E402
from analysis.strategy_factory.long_50k_rolling_loss_window_search import (  # noqa: E402
    EXTENSION_MIX,
    WindowSpec,
    apply_window,
)
from analysis.strategy_factory.long_50k_strategy_economics_selection import (  # noqa: E402
    _alpha_is_valid,
    _alpha_row,
)
from analysis.strategy_factory.risk_contract import apply_risk_sizing  # noqa: E402
from analysis.strategy_factory.alpha_allocator import validate_leverage_plan  # noqa: E402


DEFAULT_SAVE = ROOT / "analysis/reports/long_50k_wallet_economics_grid_730d_20260829.json"
STOPS = (600, 800, 900, 1000, 1100, 1200, 1300, 1500)
RISKS = (0.02, 0.03, 0.04, 0.05)
# Keep the complete leverage ladder visible in the economics artifact.  The
# risk contract may make several rungs economically identical, but their
# margin requirement and liquidation buffer are still different.
LEVERAGES = tuple(float(value) for value in range(1, 11))
OVERLAY = WindowSpec("global_loss2_window48h_pause72h", "global", 2, 48, 72)


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _alpha_reports() -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for path in sorted(ROOT.glob("analysis/reports/long_50k_hard_stop*_window48_pause72_validation_730d_20260829.json")):
        report = _read(path)
        try:
            stop = int(float(report.get("risk_overlay", {}).get("hard_stop_bps")))
        except (TypeError, ValueError):
            continue
        result[stop] = {"path": path, "report": report, "row": _alpha_row(path, report)}
    return result


def _risk_row(
    *,
    stop: int,
    risk_pct: float,
    leverage: float,
    metrics: dict[str, Any],
    gates: dict[str, Any],
) -> dict[str, Any]:
    full = metrics.get("full", {})
    compound = metrics.get("compound", {})
    exchange = gates.get("exchange_liquidation_buffer", {})
    return {
        "stop_bps": int(stop),
        "risk_budget_pct": float(risk_pct),
        "leverage": float(leverage),
        "risk_net_bps": float(full.get("net_return_bps", 0.0)),
        "risk_pf": float(full.get("pf", 0.0) or 0.0),
        "risk_max_dd_pct": float(full.get("max_dd_pct", 0.0)),
        "compound_multiple": float(compound.get("final_equity_multiple", 0.0)),
        "compound_return_pct": float(compound.get("compound_net_return_pct", 0.0)),
        "compound_max_dd_pct": float(compound.get("max_compound_drawdown_pct", 0.0)),
        "worst_trade_pct": float(compound.get("worst_trade_pct", 0.0)),
        "max_notional_multiple": float(metrics.get("max_notional_multiple", 0.0)),
        "status": "RISK_AUDIT_PASS" if all(
            str(gates.get(key, {}).get("status", "")) == "PASS"
            for key in ("risk_budget", "account_drawdown", "risk_performance", "exchange_liquidation_buffer")
        ) else "RISK_AUDIT_WARN",
        "exchange_liquidation_buffer": exchange.get("status"),
        "account_drawdown": gates.get("account_drawdown", {}).get("status"),
    }


def run(*, save_path: Path = DEFAULT_SAVE) -> dict[str, Any]:
    alpha = _alpha_reports()
    base_rows, _ = harness._build_events(harness.COMBO_DEFAULT, EXTENSION_MIX)
    frames = harness._load_frames(
        harness.SYMBOLS,
        "data/historical",
        "data/microstructure",
        "data/futures_context",
        allow_derived_oi=True,
    )
    alpha_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    eligible_pairs: list[dict[str, Any]] = []
    for stop in STOPS:
        alpha_info = alpha.get(stop)
        if alpha_info is None:
            continue
        alpha_row = dict(alpha_info["row"])
        alpha_rows.append(alpha_row)
        stopped = [
            _hard_stop_row(row, frames[str(row["symbol"])], float(stop), stress=False)
            for row in base_rows
        ]
        accepted, _ = apply_window(stopped, OVERLAY)
        for risk_pct in RISKS:
            for leverage in LEVERAGES:
                _, metrics, gates = apply_risk_sizing(
                    accepted,
                    leverage=leverage,
                    risk_budget_pct=risk_pct,
                    max_stop_pct=float(stop) / 10000.0,
                )
                stop_distance = float(stop) / 10000.0
                liq_ok, liq_reason, liq_distance = validate_leverage_plan(
                    stop_distance,
                    leverage=leverage,
                    maintenance_margin_rate=0.005,
                    buffer_multiple=2.0,
                )
                gates["exchange_liquidation_buffer"] = {
                    "status": "PASS" if liq_ok else "FAIL",
                    "reason": liq_reason,
                    "stop_distance_pct": stop_distance,
                    "required_buffer_multiple": 2.0,
                    "estimated_liquidation_distance_pct": float(liq_distance),
                }
                row = _risk_row(stop=stop, risk_pct=risk_pct, leverage=leverage, metrics=metrics, gates=gates)
                row.update(
                    {
                        "margin_usage_pct": float(row["max_notional_multiple"] / leverage * 100.0),
                        "estimated_liquidation_distance_pct": float(liq_distance * 100.0),
                        "required_liquidation_buffer_pct": float(stop_distance * 2.0 * 100.0),
                    }
                )
                row["alpha_quality_gates_pass"] = bool(alpha_row.get("all_quality_gates_pass"))
                row["pair_eligible"] = bool(row["alpha_quality_gates_pass"] and row["status"] == "RISK_AUDIT_PASS")
                risk_rows.append(row)
                if row["pair_eligible"]:
                    eligible_pairs.append(row)
    if not eligible_pairs:
        raise RuntimeError("no stop/risk/leverage pair passed both alpha and wallet gates")
    selected = sorted(
        eligible_pairs,
        key=lambda row: (
            row["compound_multiple"],
            row["compound_return_pct"],
            row["risk_budget_pct"],
            row["leverage"],
            -row["stop_bps"],
        ),
        reverse=True,
    )[0]
    selected_alpha = next(row for row in alpha_rows if row["stop_bps"] == selected["stop_bps"])
    report: dict[str, Any] = {
        "schema_version": "long_50k_wallet_economics_grid_v1",
        "report": "LONG_50K_WALLET_ECONOMICS_GRID",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "grid": {
            "stops_bps": list(STOPS),
            "risk_budget_pct": list(RISKS),
            "leverage": list(LEVERAGES),
            "overlay": OVERLAY.__dict__,
            "max_drawdown_pct": 0.10,
        },
        "selection_rule": (
            "pair only alpha reports with every declared quality gate PASS and wallet reports with "
            "risk-budget, account-DD, risk-performance and liquidation-buffer PASS; maximize time-ordered compound equity"
        ),
        "return_semantics": {
            "alpha_net_bps": "simple sum of per-trade net bps; not account ROI and not compound",
            "wallet_compound": "time-ordered equity product after stop, risk sizing, fees, slippage and account limits",
            "leverage": "changes margin/liquidation constraint; it does not multiply a risk-capped notional",
        },
        "selected": {
            "alpha": selected_alpha,
            "wallet": selected,
            "profile": {
                "hard_stop_bps": selected["stop_bps"],
                "loss_count": OVERLAY.loss_count,
                "window_hours": OVERLAY.window_hours,
                "cooldown_hours": OVERLAY.cooldown_hours,
                "leverage": selected["leverage"],
                "risk_budget_pct": selected["risk_budget_pct"],
                "live_execution": False,
            },
        },
        "alpha_candidates": alpha_rows,
        "risk_candidates": risk_rows,
        "eligible_pair_count": len(eligible_pairs),
        "interpretation": (
            "This report separates alpha return points from wallet economics. It is a research selection only and "
            "does not promote, deploy or place orders."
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
    print("selected", report["selected"])
    print("eligible_pair_count", report["eligible_pair_count"])
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
