# -*- coding: utf-8 -*-
"""Causal, cost-aware BTC spot/perpetual funding carry strategy audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.btc_funding_carry_strategy import (
    BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    MAINTENANCE_BUFFER_RATIO,
    STRESS_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    _json_safe,
    load_carry_frame,
)


LOOKBACK_DAYS = 30
EXPECTED_HOLD_DAYS = 90
MINIMUM_HOLD_DAYS = EXPECTED_HOLD_DAYS
ENTRY_COST_COVERAGE_MULTIPLE = 1.5
EXIT_COST_COVERAGE_MULTIPLE = 1.0


def build_carry_state(
    frame: pd.DataFrame,
    *,
    cost_bps_hedge_notional: float | None = None,
) -> pd.DataFrame:
    """Build causal activation state from funding known after each settlement."""
    out = frame.copy()
    settlements = LOOKBACK_DAYS * 3
    trailing = out["funding_rate"].rolling(
        settlements,
        min_periods=settlements,
    ).sum()
    projected_capital_carry = (
        0.5 * trailing * (EXPECTED_HOLD_DAYS / LOOKBACK_DAYS)
    )
    # Signal identity must not change between base and stress execution runs.
    # Activation is always justified against the frozen stress cost.
    stress_round_trip_capital_cost = (
        0.5 * STRESS_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL / 10000.0
    )
    out["trailing_30d_funding_sum"] = trailing
    out["projected_90d_capital_carry"] = projected_capital_carry
    out["entry_threshold"] = (
        stress_round_trip_capital_cost * ENTRY_COST_COVERAGE_MULTIPLE
    )
    out["exit_threshold"] = (
        stress_round_trip_capital_cost * EXIT_COST_COVERAGE_MULTIPLE
    )
    out["carry_entry_ok"] = (
        out["projected_90d_capital_carry"] >= out["entry_threshold"]
    )
    out["carry_entry_trigger"] = (
        out["carry_entry_ok"]
        & ~out["carry_entry_ok"].shift(1, fill_value=False)
    )
    out["carry_exit_due"] = (
        out["projected_90d_capital_carry"] < out["exit_threshold"]
    )
    return out


def simulate_conditional_carry(
    frame: pd.DataFrame,
    *,
    cost_bps_hedge_notional: float,
    trade_start: pd.Timestamp | None = None,
    return_equity: bool = False,
) -> dict[str, Any]:
    state = build_carry_state(
        frame,
        cost_bps_hedge_notional=cost_bps_hedge_notional,
    )
    if trade_start is None:
        trade_start = state.index.min()
    trade_start = pd.Timestamp(trade_start)
    one_way_leg_cost = cost_bps_hedge_notional / 2.0 / 10000.0

    cash = 1.0
    active = False
    quantity = 0.0
    collateral = 0.0
    entry_mark = 0.0
    entry_time: pd.Timestamp | None = None
    previous_month: pd.Period | None = None
    entries = 0
    exits = 0
    active_settlements = 0
    funding_cash = 0.0
    trading_cost = 0.0
    min_margin_ratio = np.inf
    margin_buffer_breached = False
    equity_rows: list[tuple[pd.Timestamp, float]] = []
    episode_rows: list[dict[str, Any]] = []

    for timestamp, row in state.iterrows():
        spot = float(row["spot"])
        mark = float(row["mark"])
        if timestamp < trade_start:
            continue

        futures_equity = 0.0
        if active:
            payment = quantity * mark * float(row["funding_rate"])
            collateral += payment
            funding_cash += payment
            active_settlements += 1
            unrealized = quantity * (entry_mark - mark)
            futures_equity = collateral + unrealized
            notional = quantity * mark
            margin_ratio = futures_equity / notional if notional > 0.0 else np.inf
            min_margin_ratio = min(min_margin_ratio, margin_ratio)
            if margin_ratio < MAINTENANCE_BUFFER_RATIO:
                margin_buffer_breached = True

            month = timestamp.to_period("M")
            if month != previous_month:
                equity_before = quantity * spot + futures_equity
                new_quantity = 0.5 * equity_before / spot
                delta = abs(new_quantity - quantity)
                cost = delta * (spot + mark) * one_way_leg_cost
                trading_cost += cost
                quantity = new_quantity
                entry_mark = mark
                collateral = equity_before - quantity * spot - cost
                futures_equity = collateral
                previous_month = month

            held_days = (
                (timestamp - entry_time).total_seconds() / 86400.0
                if entry_time is not None
                else 0.0
            )
            if bool(row["carry_exit_due"]) and held_days >= MINIMUM_HOLD_DAYS:
                equity_before_exit = quantity * spot + futures_equity
                cost = quantity * (spot + mark) * one_way_leg_cost
                trading_cost += cost
                cash = equity_before_exit - cost
                episode_rows[-1]["exit"] = timestamp.isoformat()
                episode_rows[-1]["capital_after"] = cash
                active = False
                quantity = 0.0
                collateral = 0.0
                entry_time = None
                exits += 1

        if not active and bool(row["carry_entry_trigger"]):
            entry_cost = 0.5 * cash * 2.0 * one_way_leg_cost
            trading_cost += entry_cost
            quantity = 0.5 * cash / spot
            entry_mark = mark
            collateral = cash - quantity * spot - entry_cost
            entry_time = timestamp
            previous_month = timestamp.to_period("M")
            active = True
            entries += 1
            episode_rows.append(
                {
                    "entry": timestamp.isoformat(),
                    "exit": None,
                    "capital_before": cash,
                    "capital_after": None,
                }
            )

        if active:
            unrealized = quantity * (entry_mark - mark)
            equity_value = quantity * spot + collateral + unrealized
        else:
            equity_value = cash
        equity_rows.append((timestamp, float(equity_value)))

    if not equity_rows:
        return {"capital_return_pct": None, "entries": 0, "exits": 0}

    if active:
        timestamp = state.index[state.index >= trade_start][-1]
        row = state.loc[timestamp]
        spot = float(row["spot"])
        mark = float(row["mark"])
        terminal = quantity * spot + collateral + quantity * (entry_mark - mark)
        cost = quantity * (spot + mark) * one_way_leg_cost
        trading_cost += cost
        cash = terminal - cost
        episode_rows[-1]["exit"] = timestamp.isoformat()
        episode_rows[-1]["capital_after"] = cash
        exits += 1
        equity_rows[-1] = (timestamp, cash)

    equity = pd.Series(
        [value for _, value in equity_rows],
        index=[timestamp for timestamp, _ in equity_rows],
        dtype=float,
    )
    drawdown = (equity.cummax() - equity) / equity.cummax()
    result = {
        "start": equity.index.min().isoformat(),
        "end": equity.index.max().isoformat(),
        "capital_return_pct": float((equity.iloc[-1] - 1.0) * 100.0),
        "max_drawdown_pct": float(drawdown.max() * 100.0),
        "entries": int(entries),
        "exits": int(exits),
        "active_settlements": int(active_settlements),
        "active_ratio": float(active_settlements / max(len(equity), 1)),
        "funding_cash_pct_initial_capital": float(funding_cash * 100.0),
        "trading_cost_pct_initial_capital": float(trading_cost * 100.0),
        "minimum_futures_margin_ratio": (
            float(min_margin_ratio) if np.isfinite(min_margin_ratio) else None
        ),
        "margin_buffer_breached": bool(margin_buffer_breached),
        "episodes": episode_rows,
    }
    if return_equity:
        result["_equity_curve"] = equity
    return result


def _period_audit(
    frame: pd.DataFrame,
    *,
    frequency: str,
    cost_bps: float,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for period in frame.index.to_period(frequency).unique():
        start = period.start_time
        end = min(period.end_time, frame.index.max())
        warmup = start - pd.Timedelta(days=LOOKBACK_DAYS + 2)
        sub = frame.loc[(frame.index >= warmup) & (frame.index <= end)]
        result = simulate_conditional_carry(
            sub,
            cost_bps_hedge_notional=cost_bps,
            trade_start=start,
        )
        if result["capital_return_pct"] is not None:
            rows[str(period)] = result
    returns = [float(row["capital_return_pct"]) for row in rows.values()]
    return {
        "rows": rows,
        "period_count": len(returns),
        "nonnegative_periods": sum(value >= 0.0 for value in returns),
        "positive_periods": sum(value > 0.0 for value in returns),
        "nonnegative_ratio": (
            sum(value >= 0.0 for value in returns) / len(returns)
            if returns
            else None
        ),
    }


def _rolling_audit(frame: pd.DataFrame, cost_bps: float) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    first = frame.index.min().normalize() + pd.Timedelta(days=LOOKBACK_DAYS + 2)
    last_start = frame.index.max() - pd.Timedelta(days=120)
    for start in pd.date_range(first, last_start, freq="30D"):
        warmup = start - pd.Timedelta(days=LOOKBACK_DAYS + 2)
        end = start + pd.Timedelta(days=120)
        sub = frame.loc[(frame.index >= warmup) & (frame.index <= end)]
        rows.append(
            simulate_conditional_carry(
                sub,
                cost_bps_hedge_notional=cost_bps,
                trade_start=start,
            )
        )
    returns = [
        float(row["capital_return_pct"])
        for row in rows
        if row["capital_return_pct"] is not None
    ]
    return {
        "rows": rows,
        "windows": len(returns),
        "nonnegative_windows": sum(value >= 0.0 for value in returns),
        "positive_windows": sum(value > 0.0 for value in returns),
        "nonnegative_ratio": (
            sum(value >= 0.0 for value in returns) / len(returns)
            if returns
            else None
        ),
        "median_return_pct": float(np.median(returns)) if returns else None,
        "latest_return_pct": returns[-1] if returns else None,
    }


def build_report(symbol: str = "BTC") -> dict[str, Any]:
    symbol = symbol.upper()
    frame = load_carry_frame(symbol)
    base = simulate_conditional_carry(
        frame,
        cost_bps_hedge_notional=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    stress = simulate_conditional_carry(
        frame,
        cost_bps_hedge_notional=STRESS_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    years = _period_audit(
        frame,
        frequency="Y",
        cost_bps=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    quarters = _period_audit(
        frame,
        frequency="Q",
        cost_bps=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    rolling = _rolling_audit(
        frame,
        BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    gates = {
        "coverage_700d": (frame.index.max() - frame.index.min()).days >= 700,
        "base_positive": (base["capital_return_pct"] or -999.0) > 0.0,
        "stress_positive": (stress["capital_return_pct"] or -999.0) > 0.0,
        "multiple_independent_episodes": base["entries"] >= 3,
        "margin_buffer_never_breached": not base["margin_buffer_breached"],
        "calendar_years_nonnegative": years["nonnegative_ratio"] == 1.0,
        "calendar_quarters_nonnegative_70pct": (
            quarters["nonnegative_ratio"] or 0.0
        ) >= 0.70,
        "rolling_120d_nonnegative_80pct": (
            rolling["nonnegative_ratio"] or 0.0
        ) >= 0.80,
        "latest_120d_nonnegative": (
            rolling["latest_return_pct"] is not None
            and rolling["latest_return_pct"] >= 0.0
        ),
    }
    return {
        "schema_version": "btc_funding_carry_regime_strategy_v1",
        "report": f"{symbol}_CONDITIONAL_DELTA_NEUTRAL_FUNDING_CARRY",
        "symbol": symbol,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism": {
            "trapped_actor": "perpetual longs paying recurring funding",
            "pressure_source": "realized positive BTC perpetual funding",
            "observable_pressure": "trailing_30d_funding_sum",
            "release_trigger": "projected 90d capital carry crosses above stress round-trip cost coverage of 1.5x",
            "trade": "long equal BTC spot quantity and short BTC perpetual quantity",
            "invalidation": "projected carry falls below one stress round-trip cost after 30 minimum holding days",
        },
        "economic_contract": {
            "lookback_days": LOOKBACK_DAYS,
            "expected_hold_days": EXPECTED_HOLD_DAYS,
            "minimum_hold_days": MINIMUM_HOLD_DAYS,
            "entry_cost_coverage_multiple": ENTRY_COST_COVERAGE_MULTIPLE,
            "exit_cost_coverage_multiple": EXIT_COST_COVERAGE_MULTIPLE,
            "thresholds_are_cost_derived_not_sample_optimized": True,
        },
        "base": base,
        "stress": stress,
        "calendar_years": years,
        "calendar_quarters": quarters,
        "rolling_120d": rolling,
        "gates": gates,
        "failed_gates": [name for name, value in gates.items() if not value],
        "decision": (
            "CONSISTENT_INDEPENDENT_STRATEGY_RESEARCH_ONLY"
            if all(gates.values())
            else "RESEARCH_MORE_OR_KILL"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="BTC")
    parser.add_argument(
        "--save",
        default="analysis/reports/btc_funding_carry_regime_strategy_report.json",
    )
    args = parser.parse_args()
    report = build_report(args.symbol)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(report), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"{report['report']} decision={report['decision']} "
        f"return={report['base']['capital_return_pct']:.2f}% "
        f"stress={report['stress']['capital_return_pct']:.2f}% "
        f"entries={report['base']['entries']} "
        f"failed={','.join(report['failed_gates'])}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
