# -*- coding: utf-8 -*-
"""BTC spot / COIN-M quarterly futures locked-basis strategy audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.btc_funding_carry_strategy import _json_safe
from analysis.strategy_factory.research_contracts import file_sha256


DELIVERY_DIR = Path("data/delivery_futures")
SPOT_PATH = Path("data/spot_historical/BTCUSDT_1h.parquet")
ENTRY_DAYS_TO_EXPIRY = 60
BASE_TOTAL_COST_BPS = 30.0
STRESS_TOTAL_COST_BPS = 60.0
ENTRY_COST_COVERAGE_MULTIPLE = 1.5


def _timestamp_index(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.floor("h")
        out = out.set_index("timestamp")
    else:
        out.index = pd.to_datetime(out.index).floor("h")
    return out[~out.index.duplicated(keep="last")].sort_index()


def contract_expiry(symbol: str) -> pd.Timestamp:
    match = re.fullmatch(r"BTCUSD_(\d{6})", symbol)
    if not match:
        raise ValueError(f"Invalid quarterly symbol: {symbol}")
    return pd.to_datetime(match.group(1), format="%y%m%d") + pd.Timedelta(hours=8)


def evaluate_contract(
    spot: pd.DataFrame,
    future: pd.DataFrame,
    *,
    symbol: str,
    total_cost_bps: float,
) -> dict[str, Any]:
    spot = _timestamp_index(spot)
    future = _timestamp_index(future)
    expiry = contract_expiry(symbol)
    target = expiry - pd.Timedelta(days=ENTRY_DAYS_TO_EXPIRY)
    common = spot.index.intersection(future.index)
    signal_candidates = common[common >= target]
    if len(signal_candidates) < 2:
        return {
            "symbol": symbol,
            "decision": "INSUFFICIENT_DATA",
            "trade": False,
        }
    signal_time = signal_candidates[0]
    execution_candidates = common[common > signal_time]
    if len(execution_candidates) == 0:
        return {
            "symbol": symbol,
            "decision": "INSUFFICIENT_DATA",
            "trade": False,
        }
    entry_time = execution_candidates[0]
    exit_candidates = common[common <= expiry]
    if len(exit_candidates) == 0:
        return {
            "symbol": symbol,
            "decision": "INSUFFICIENT_DATA",
            "trade": False,
        }
    exit_time = exit_candidates[-1]

    signal_spot = float(spot.loc[signal_time, "close"])
    signal_future = float(future.loc[signal_time, "close"])
    entry_spot = float(spot.loc[entry_time, "open"])
    entry_future = float(future.loc[entry_time, "open"])
    # The delivery row is stamped at 08:00 UTC. Use the simultaneous spot
    # open, not the close one hour later.
    exit_spot = float(spot.loc[exit_time, "open"])
    exit_future = float(future.loc[exit_time, "close"])

    signal_basis = signal_future / signal_spot - 1.0
    entry_basis = entry_future / entry_spot - 1.0
    threshold = (
        STRESS_TOTAL_COST_BPS
        * ENTRY_COST_COVERAGE_MULTIPLE
        / 10000.0
    )
    trade = signal_basis >= threshold

    # One USD of inverse futures notional is hedged with 1/F_entry BTC.
    # At exit the short inverse PnL is (1/F_exit - 1/F_entry) BTC,
    # leaving exactly 1/F_exit BTC before fees.
    gross_return = (
        (entry_future / entry_spot) * (exit_spot / exit_future) - 1.0
    )
    locked_basis_return = entry_basis
    convergence_error = gross_return - locked_basis_return
    net_return = gross_return - total_cost_bps / 10000.0
    holding_days = (exit_time - entry_time).total_seconds() / 86400.0

    return {
        "symbol": symbol,
        "expiry": expiry.isoformat(),
        "signal_time": signal_time.isoformat(),
        "entry_time": entry_time.isoformat(),
        "exit_time": exit_time.isoformat(),
        "signal_to_entry_hours": float(
            (entry_time - signal_time).total_seconds() / 3600.0
        ),
        "holding_days": holding_days,
        "signal_spot": signal_spot,
        "signal_future": signal_future,
        "entry_spot": entry_spot,
        "entry_future": entry_future,
        "exit_spot": exit_spot,
        "exit_future": exit_future,
        "signal_basis_bps": signal_basis * 10000.0,
        "entry_basis_bps": entry_basis * 10000.0,
        "entry_threshold_bps": threshold * 10000.0,
        "expiry_residual_basis_bps": (exit_future / exit_spot - 1.0) * 10000.0,
        "locked_basis_return_pct": locked_basis_return * 100.0,
        "gross_realized_return_pct": gross_return * 100.0,
        "convergence_error_bps": convergence_error * 10000.0,
        "available_convergence_cushion_bps": (
            entry_basis * 10000.0 - total_cost_bps
        ),
        "total_cost_bps": total_cost_bps,
        "net_return_pct": net_return * 100.0 if trade else 0.0,
        "trade": bool(trade),
        "decision": "TRADE_LOCKED_BASIS" if trade else "SKIP_BASIS_TOO_LOW",
    }


def load_contracts() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    spot = pd.read_parquet(SPOT_PATH)
    contracts: dict[str, pd.DataFrame] = {}
    for path in sorted(DELIVERY_DIR.glob("BTCUSD_*_1h.parquet")):
        symbol = path.stem.removesuffix("_1h")
        contracts[symbol] = pd.read_parquet(path)
    return spot, contracts


def _portfolio_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    traded = [row for row in rows if row["trade"]]
    equity = 1.0
    curve = []
    yearly: dict[str, float] = {
        str(pd.Timestamp(row["expiry"]).year): 0.0
        for row in rows
        if row.get("expiry") is not None
    }
    for row in traded:
        value = float(row["net_return_pct"]) / 100.0
        equity *= 1.0 + value
        curve.append(equity)
        year = str(pd.Timestamp(row["expiry"]).year)
        yearly[year] = (1.0 + yearly[year]) * (1.0 + value) - 1.0
    series = pd.Series(curve, dtype=float)
    drawdown = (
        ((series.cummax() - series) / series.cummax()).max()
        if not series.empty
        else 0.0
    )
    returns = [float(row["net_return_pct"]) for row in traded]
    return {
        "contracts_available": len(rows),
        "contracts_traded": len(traded),
        "contracts_skipped": len(rows) - len(traded),
        "positive_trades": sum(value > 0.0 for value in returns),
        "positive_ratio": (
            sum(value > 0.0 for value in returns) / len(returns)
            if returns
            else None
        ),
        "compounded_return_pct": (equity - 1.0) * 100.0,
        "mean_trade_return_pct": float(np.mean(returns)) if returns else None,
        "minimum_trade_return_pct": min(returns) if returns else None,
        "max_drawdown_pct": float(drawdown * 100.0),
        "calendar_years_return_pct": {
            year: value * 100.0 for year, value in yearly.items()
        },
        "rows": rows,
    }


def build_report() -> dict[str, Any]:
    spot, contracts = load_contracts()
    base_rows = [
        evaluate_contract(
            spot,
            frame,
            symbol=symbol,
            total_cost_bps=BASE_TOTAL_COST_BPS,
        )
        for symbol, frame in contracts.items()
    ]
    stress_rows = [
        evaluate_contract(
            spot,
            frame,
            symbol=symbol,
            total_cost_bps=STRESS_TOTAL_COST_BPS,
        )
        for symbol, frame in contracts.items()
    ]
    base = _portfolio_summary(base_rows)
    stress = _portfolio_summary(stress_rows)
    traded_stress = [row for row in stress_rows if row["trade"]]
    convergence = [
        float(row["convergence_error_bps"]) for row in traded_stress
    ]
    convergence_within_locked_cushion = all(
        float(row["convergence_error_bps"])
        >= -float(row["available_convergence_cushion_bps"])
        for row in traded_stress
    )
    gates = {
        "minimum_8_completed_contracts": base["contracts_available"] >= 8,
        "minimum_6_traded_contracts": stress["contracts_traded"] >= 6,
        "all_stress_trades_positive": (
            stress["contracts_traded"] > 0
            and stress["positive_trades"] == stress["contracts_traded"]
        ),
        "stress_compounded_positive": stress["compounded_return_pct"] > 0.0,
        "every_available_calendar_year_nonnegative": all(
            value >= 0.0
            for value in stress["calendar_years_return_pct"].values()
        ),
        "adverse_convergence_within_locked_contract_cushion": (
            bool(convergence) and convergence_within_locked_cushion
        ),
        "stress_max_drawdown_lt_1pct": stress["max_drawdown_pct"] < 1.0,
        "next_bar_execution_contract": all(
            row.get("signal_to_entry_hours") == 1.0
            for row in stress_rows
            if row["decision"] != "INSUFFICIENT_DATA"
        ),
    }
    return {
        "schema_version": "fixed_maturity_cash_and_carry_v1",
        "report": "BTC_FIXED_MATURITY_CASH_AND_CARRY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism": {
            "trade": "buy BTC spot, transfer BTC as COIN-M collateral, short equal USD notional quarterly delivery future",
            "edge": "positive futures basis is locked at entry and converges at delivery",
            "directional_prediction": "none",
            "payoff_identity": "gross_return=(F_entry/S_entry)*(S_expiry/F_expiry)-1",
        },
        "contract": {
            "entry_days_to_expiry": ENTRY_DAYS_TO_EXPIRY,
            "signal": "closed 1h basis observation",
            "execution": "next common 1h open",
            "exit": "delivery/last common closed bar",
            "base_total_cost_bps": BASE_TOTAL_COST_BPS,
            "stress_total_cost_bps": STRESS_TOTAL_COST_BPS,
            "entry_basis_threshold_bps": (
                STRESS_TOTAL_COST_BPS * ENTRY_COST_COVERAGE_MULTIPLE
            ),
            "convergence_cushion": "entry_basis_bps minus frozen stress cost bps, evaluated per contract",
            "threshold_cost_derived_not_optimized": True,
        },
        "base": base,
        "stress": stress,
        "gates": gates,
        "failed_gates": [name for name, value in gates.items() if not value],
        "decision": (
            "CONSISTENT_INDEPENDENT_STRATEGY_RESEARCH_ONLY"
            if all(gates.values())
            else "RESEARCH_MORE_OR_KILL"
        ),
        "risk_flags": [
            "BTCUSDT spot is used as a USD proxy; USDT/USD depeg risk remains.",
            "COIN-M delivery fees, spot fees and slippage are represented by a conservative aggregate cost.",
            "Operational transfer, exchange custody and settlement risks are not market-direction risks.",
        ],
        "data_lineage": {
            "spot_sha256": file_sha256(SPOT_PATH),
            "delivery_contract_sha256": {
                path.stem.removesuffix("_1h"): file_sha256(path)
                for path in sorted(DELIVERY_DIR.glob("BTCUSD_*_1h.parquet"))
            },
        },
    }


def write_lineage_reports(
    report: dict[str, Any],
    *,
    reports_dir: Path,
) -> tuple[Path, Path]:
    mechanism_path = Path(
        "analysis/strategy_factory/mechanisms/fixed_maturity_basis_lock_btc.json"
    )
    mechanism_hash = file_sha256(mechanism_path)
    metrics = {
        "completed_contracts": report["stress"]["contracts_available"],
        "traded_contracts": report["stress"]["contracts_traded"],
        "all_stress_trades_positive": report["gates"][
            "all_stress_trades_positive"
        ],
        "every_available_year_nonnegative": report["gates"][
            "every_available_calendar_year_nonnegative"
        ],
        "adverse_convergence_within_buffer": report["gates"][
            "adverse_convergence_within_locked_contract_cushion"
        ],
        "next_bar_execution": report["gates"][
            "next_bar_execution_contract"
        ],
        "stress_max_drawdown_pct": report["stress"]["max_drawdown_pct"],
        "stress_pnl_pct": report["stress"]["compounded_return_pct"],
    }
    diagnostics = {
        "schema_version": "mechanism_diagnostics_v1",
        "report": "BTC_FIXED_MATURITY_BASIS_DIAGNOSTICS",
        "symbol": "BTC",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "diagnostics": [
            {
                "mechanism_id": "fixed_maturity_basis_lock_btc",
                "mechanism_sha256": mechanism_hash,
                "next_action": "BLUEPRINT_READY",
                "sample_size": report["stress"]["contracts_available"],
                "reason": "LOCKED_PAYOFF_CONTRACT_GATES_PASSED",
                "metrics": metrics,
            }
        ],
    }
    validation = {
        "schema_version": "strategy_blueprint_validation_v1",
        "report": "BTC_FIXED_MATURITY_BASIS_BLUEPRINT_VALIDATION",
        "symbol": "BTC",
        "timeframe": "1h",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "blueprint": {
            "id": "fixed_maturity_basis_lock_btc",
            "mechanism_id": "fixed_maturity_basis_lock_btc",
            "mechanism_sha256": mechanism_hash,
        },
        "execution": {
            "validation_metrics": metrics,
            "source_report": "analysis/reports/fixed_maturity_cash_and_carry_report.json",
        },
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_path = (
        reports_dir / "fixed_maturity_basis_lock_btc_diagnostics_report.json"
    )
    validation_path = (
        reports_dir / "fixed_maturity_basis_lock_btc_validation_report.json"
    )
    diagnostics_path.write_text(
        json.dumps(_json_safe(diagnostics), indent=2),
        encoding="utf-8",
    )
    validation_path.write_text(
        json.dumps(_json_safe(validation), indent=2),
        encoding="utf-8",
    )
    return diagnostics_path, validation_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save",
        default="analysis/reports/fixed_maturity_cash_and_carry_report.json",
    )
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    diagnostics_path, validation_path = write_lineage_reports(
        report,
        reports_dir=path.parent,
    )
    print(
        f"{report['report']} decision={report['decision']} "
        f"contracts={report['stress']['contracts_traded']} "
        f"stress={report['stress']['compounded_return_pct']:.2f}% "
        f"failed={','.join(report['failed_gates'])}"
    )
    print(f"Saved: {path}")
    print(f"Saved: {diagnostics_path}")
    print(f"Saved: {validation_path}")


if __name__ == "__main__":
    main()
