# -*- coding: utf-8 -*-
"""Research-only leveraged rotation for the frozen 2026 long engines.

The alpha definitions are not searched here. This legacy diagnostic combines
two historical engines; their old acceptance is not current governance
approval. It never publishes a registered v2 result or shadow permission.
"""

from __future__ import annotations

import argparse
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

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.pure_long_multisource_stack import COMPONENTS, run_stack  # noqa: E402
from analysis.strategy_factory.pure_long_spot_perp_target_search import frame_for  # noqa: E402


REGIME_START = pd.Timestamp("2026-01-01")
VOL_START = pd.Timestamp("2024-01-01")
VOL_END = pd.Timestamp("2026-01-01")
MAX_LEVERAGE = 5
STRESS_LEVELS_BPS = (0.0, 20.0, 40.0)
SOURCE_REPORT = ROOT / "analysis" / "reports" / "pure_long_multisource_stack_20260704_report.json"

FROZEN_ENGINES = {
    "SOL": (COMPONENTS["SOL"][1],),
    "ETH": COMPONENTS["ETH"][:2],
}


def annualized_hourly_vol(frame: pd.DataFrame) -> float:
    close = pd.to_numeric(frame.loc[(frame.index >= VOL_START) & (frame.index < VOL_END), "close"], errors="coerce")
    returns = np.log(close).diff().dropna()
    if len(returns) < 100:
        raise ValueError("insufficient pre-2026 history for leverage calibration")
    return float(returns.std(ddof=1) * math.sqrt(24.0 * 365.0))


def derive_leverage_policy(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    vols = {symbol: annualized_hourly_vol(frame) for symbol, frame in frames.items()}
    eth_leverage = MAX_LEVERAGE
    raw_sol = eth_leverage * vols["ETH"] / vols["SOL"]
    sol_leverage = max(1, min(MAX_LEVERAGE, int(math.floor(raw_sol))))
    return {
        "method": "whole_number_inverse_volatility_pre_2026",
        "calibration_start": VOL_START.isoformat(),
        "calibration_end_exclusive": VOL_END.isoformat(),
        "annualized_volatility": vols,
        "raw_sol_leverage": float(raw_sol),
        "leverage": {"SOL": sol_leverage, "ETH": eth_leverage},
        "max_gross_leverage": MAX_LEVERAGE,
        "target_return_used_for_calibration": False,
    }


def collect_candidate_trades(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for symbol, components in FROZEN_ENGINES.items():
        trades = run_stack(frames[symbol], components)
        if trades.empty:
            continue
        trades = trades[pd.to_datetime(trades["entry_time"]) >= REGIME_START].copy()
        trades["symbol"] = symbol
        rows.append(trades)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).sort_values(
        ["entry_time", "symbol", "component"], kind="mergesort"
    ).reset_index(drop=True)


def select_single_slot_rotation(candidates: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    if candidates.empty:
        return candidates.copy(), {"candidate_trades": 0, "accepted_trades": 0, "overlap_rejections": 0}
    accepted = []
    next_free = pd.Timestamp.min
    for _, row in candidates.iterrows():
        entry_time = pd.Timestamp(row["entry_time"])
        if entry_time < next_free:
            continue
        accepted.append(row.to_dict())
        next_free = pd.Timestamp(row["exit_time"])
    ledger = pd.DataFrame(accepted)
    diagnostics = {
        "candidate_trades": int(len(candidates)),
        "accepted_trades": int(len(ledger)),
        "overlap_rejections": int(len(candidates) - len(ledger)),
    }
    return ledger, diagnostics


def _has_no_overlap(ledger: pd.DataFrame) -> bool:
    if ledger.empty:
        return True
    ordered = ledger.sort_values(["entry_time", "symbol"], kind="mergesort").reset_index(drop=True)
    entries = pd.to_datetime(ordered["entry_time"])
    exits = pd.to_datetime(ordered["exit_time"])
    return bool((entries.iloc[1:].reset_index(drop=True) >= exits.iloc[:-1].reset_index(drop=True)).all())


def _period_stats(ledger: pd.DataFrame, stress_bps: float) -> dict[str, Any]:
    if ledger.empty:
        return {
            "trades": 0,
            "compounded_return_pct": 0.0,
            "linear_return_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
            "ending_equity": 1.0,
        }
    returns = (pd.to_numeric(ledger["net_return_bps"], errors="coerce") - stress_bps) / 10000.0
    returns = returns * pd.to_numeric(ledger["leverage"], errors="coerce")
    equity = (1.0 + returns).cumprod()
    drawdown = (equity.cummax() - equity) / equity.cummax()
    positive = returns[returns > 0].sum()
    negative = -returns[returns < 0].sum()
    return {
        "trades": int(len(returns)),
        "compounded_return_pct": float((equity.iloc[-1] - 1.0) * 100.0),
        "linear_return_pct": float(returns.sum() * 100.0),
        "profit_factor": float(positive / negative) if negative > 0 else None,
        "win_rate": float((returns > 0).mean()),
        "max_drawdown_pct": float(drawdown.max() * 100.0),
        "ending_equity": float(equity.iloc[-1]),
        "worst_trade_pct": float(returns.min() * 100.0),
        "best_trade_pct": float(returns.max() * 100.0),
    }


def _calendar_breakdown(ledger: pd.DataFrame, stress_bps: float) -> dict[str, Any]:
    entry = pd.to_datetime(ledger["entry_time"])
    periods = {
        "q1": (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")),
        "q2": (pd.Timestamp("2026-04-01"), pd.Timestamp("2026-07-01")),
        "q3_to_date": (pd.Timestamp("2026-07-01"), pd.Timestamp.max),
    }
    return {
        name: _period_stats(ledger[(entry >= start) & (entry < end)].copy(), stress_bps)
        for name, (start, end) in periods.items()
    }


def monte_carlo_order_drawdown(
    ledger: pd.DataFrame,
    *,
    stress_bps: float = 20.0,
    runs: int = 1000,
    seed: int = 20260704,
) -> dict[str, Any]:
    returns = (
        (pd.to_numeric(ledger["net_return_bps"], errors="coerce") - stress_bps)
        / 10000.0
        * pd.to_numeric(ledger["leverage"], errors="coerce")
    ).to_numpy(dtype=float)
    if not len(returns):
        return {"runs": 0, "max_drawdown_pct": {}}
    rng = np.random.default_rng(seed)
    drawdowns = []
    for _ in range(runs):
        shuffled = rng.permutation(returns)
        equity = np.cumprod(1.0 + shuffled)
        peak = np.maximum.accumulate(equity)
        drawdowns.append(float(np.max((peak - equity) / peak) * 100.0))
    values = pd.Series(drawdowns)
    return {
        "runs": int(runs),
        "seed": int(seed),
        "sampling": "permutation_without_replacement",
        "max_drawdown_pct": {
            "p50": float(values.quantile(0.50)),
            "p90": float(values.quantile(0.90)),
            "p95": float(values.quantile(0.95)),
            "max": float(values.max()),
        },
    }


def _source_gate_evidence() -> dict[str, Any]:
    if not SOURCE_REPORT.exists():
        return {"status": "MISSING", "path": str(SOURCE_REPORT.relative_to(ROOT))}
    report = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    rows = {}
    for symbol_row in report.get("symbols", []):
        symbol = symbol_row.get("symbol")
        if symbol not in FROZEN_ENGINES:
            continue
        best = symbol_row.get("best", {})
        rows[symbol] = {
            "components": best.get("components", []),
            "controls": best.get("controls", {}).get("status"),
            "walk_forward": best.get("walk_forward", {}).get("status"),
            "monte_carlo": best.get("monte_carlo", {}).get("status"),
            "stress_return_pct": best.get("stress_180d_extra_20bps", {}).get("return_pct"),
        }
    passed = len(rows) == len(FROZEN_ENGINES) and all(
        row.get(gate) == "PASS"
        for row in rows.values()
        for gate in ("controls", "walk_forward", "monte_carlo")
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "path": str(SOURCE_REPORT.relative_to(ROOT)),
        "symbols": rows,
    }


def build_report() -> tuple[dict[str, Any], pd.DataFrame]:
    frames = {symbol: frame_for(symbol) for symbol in FROZEN_ENGINES}
    leverage_policy = derive_leverage_policy(frames)
    candidates = collect_candidate_trades(frames)
    ledger, overlap = select_single_slot_rotation(candidates)
    ledger["leverage"] = ledger["symbol"].map(leverage_policy["leverage"]).astype(float)
    ledger["stress_20_return_pct"] = (
        (pd.to_numeric(ledger["net_return_bps"], errors="coerce") - 20.0)
        / 10000.0
        * ledger["leverage"]
        * 100.0
    )
    ledger["levered_mae_pct"] = (
        pd.to_numeric(ledger["mae_bps"], errors="coerce") / 10000.0 * ledger["leverage"] * 100.0
    )
    ledger["levered_mfe_pct"] = (
        pd.to_numeric(ledger["mfe_bps"], errors="coerce") / 10000.0 * ledger["leverage"] * 100.0
    )

    stress = {f"extra_{int(level)}bps": _period_stats(ledger, level) for level in STRESS_LEVELS_BPS}
    calendar = _calendar_breakdown(ledger, 20.0)
    source_evidence = _source_gate_evidence()
    risk = {
        "observed_stress_20_max_drawdown_pct": stress["extra_20bps"]["max_drawdown_pct"],
        "monte_carlo_order_risk": monte_carlo_order_drawdown(ledger),
        "max_levered_mae_pct": float(ledger["levered_mae_pct"].max()),
        "p95_levered_mae_pct": float(ledger["levered_mae_pct"].quantile(0.95)),
        "per_symbol": {
            symbol: {
                "trades": int((ledger["symbol"] == symbol).sum()),
                "leverage": int(leverage_policy["leverage"][symbol]),
                "max_underlying_mae_pct": float(
                    ledger.loc[ledger["symbol"] == symbol, "mae_bps"].max() / 100.0
                ),
                "max_levered_mae_pct": float(
                    ledger.loc[ledger["symbol"] == symbol, "levered_mae_pct"].max()
                ),
                "zero_equity_move_proxy_pct": float(100.0 / leverage_policy["leverage"][symbol]),
            }
            for symbol in FROZEN_ENGINES
        },
        "liquidation_model": "NOT_MODELED; zero-equity move is a conservative arithmetic proxy, not exchange liquidation price",
        "risk_classification": "VERY_HIGH",
    }
    gates = {
        "stress_20_compounded_return_at_least_200pct": stress["extra_20bps"]["compounded_return_pct"] >= 200.0,
        "q1_positive": calendar["q1"]["compounded_return_pct"] > 0.0,
        "q2_positive": calendar["q2"]["compounded_return_pct"] > 0.0,
        "single_global_position": _has_no_overlap(ledger),
        "max_gross_leverage_at_most_5x": float(ledger["leverage"].max()) <= MAX_LEVERAGE,
        "source_controls_walk_forward_monte_carlo_pass": source_evidence["status"] == "PASS",
        "no_single_trade_total_loss": stress["extra_20bps"]["worst_trade_pct"] > -100.0,
    }
    target_hit = all(gates.values())
    report = {
        "schema_version": "leveraged_rotation_2026_v1",
        "report": "LEVERAGED_SINGLE_SLOT_ROTATION_2026",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "target_regime": "2026-01-01_to_latest",
        "alpha_selection_period": "2026_only",
        "pre_2026_data_role": "leverage_calibration_only",
        "engines": {
            symbol: [component.key for component in components]
            for symbol, components in FROZEN_ENGINES.items()
        },
        "leverage_policy": leverage_policy,
        "execution_contract": {
            "portfolio_slots": 1,
            "overlap_resolution": "earliest_entry_then_symbol_then_component",
            "capital_allocation": "100_percent_to_single_open_trade",
            "compounding": True,
            "entry_exit_prices": "inherited_from_frozen_source_engines",
        },
        "overlap": overlap,
        "source_gate_evidence": source_evidence,
        "performance": stress,
        "stress_20_calendar": calendar,
        "risk": risk,
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "decision": (
            "TARGET_200_HIT_HIGH_RISK_RESEARCH_ONLY"
            if target_hit
            else "TARGET_200_NOT_VERIFIED"
        ),
        "interpretation": (
            "The 2026 return target is met after 20 bps extra execution stress, "
            "but drawdown is too high for live use. This is regime-specific "
            "research evidence, not a safe or approved strategy."
            if target_hit else
            "The historical return target is NOT verified: one or more declared "
            "diagnostic gates failed or source evidence is missing. This is not "
            "a registered strategy approval or shadow admission."
        ),
        "limitations": [
            "The alpha engines were selected using the 2026 research sample; this is not a pristine independent holdout.",
            "Q1 and Q2 are both positive, but no fresh Q3 trade has yet validated the frozen portfolio.",
            "Compounding assumes full equity is available at every accepted entry.",
            "The report does not model Binance maintenance margin tiers or exact liquidation prices.",
        ],
    }
    return report, ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/leveraged_rotation_2026_report.json")
    parser.add_argument("--save-ledger", default="analysis/reports/leveraged_rotation_2026_ledger.parquet")
    args = parser.parse_args()
    report, ledger = build_report()
    save = Path(args.save)
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    ledger_path = Path(args.save_ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_parquet(ledger_path, index=False)
    stress = report["performance"]["extra_20bps"]
    print(
        f"{report['decision']} stress20={stress['compounded_return_pct']:.2f}% "
        f"dd={stress['max_drawdown_pct']:.2f}% trades={stress['trades']}"
    )
    print(f"Saved: {save}")
    print(f"Ledger: {ledger_path}")


if __name__ == "__main__":
    main()
