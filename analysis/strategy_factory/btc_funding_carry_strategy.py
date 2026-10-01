# -*- coding: utf-8 -*-
"""BTC delta-neutral spot/perpetual funding carry consistency audit.

Capital contract:
- 50% of capital buys BTC spot;
- 50% remains as 1x futures collateral;
- an equal BTC quantity is sold short on BTCUSDT perpetual;
- positive funding is received by the short leg.

The strategy is continuously hedged and does not predict direction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL = 40.0
STRESS_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL = 80.0
MAINTENANCE_BUFFER_RATIO = 0.10


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp, pd.Period)):
        return str(value)
    return value


def load_carry_frame(symbol: str = "BTC") -> pd.DataFrame:
    symbol = symbol.upper()
    spot = pd.read_parquet(f"data/spot_historical/{symbol}USDT_1h.parquet")
    mark = pd.read_parquet(
        f"data/futures_context/{symbol}USDT_mark_price_1h.parquet"
    )
    funding = pd.read_parquet(
        f"data/futures_context/{symbol}USDT_funding.parquet"
    )
    for frame in (spot, mark, funding):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    spot = spot.set_index("timestamp").sort_index()
    mark = mark.set_index("timestamp").sort_index()
    funding = funding.set_index("timestamp").sort_index()
    out = funding[["funding_rate"]].copy()
    out["spot"] = pd.to_numeric(spot["close"], errors="coerce").reindex(out.index, method="ffill")
    out["mark"] = pd.to_numeric(mark["close"], errors="coerce").reindex(out.index, method="ffill")
    return out.dropna().sort_index()


def evaluate_period(
    frame: pd.DataFrame,
    *,
    cost_bps_hedge_notional: float,
) -> dict[str, Any]:
    if len(frame) < 2:
        return {
            "funding_settlements": int(len(frame)),
            "capital_return_pct": None,
        }
    spot0 = float(frame["spot"].iloc[0])
    mark0 = float(frame["mark"].iloc[0])
    spot_return = frame["spot"] / spot0 - 1.0
    short_return = (mark0 - frame["mark"]) / mark0
    funding_rate = frame["funding_rate"].copy()
    # A position opened at the first timestamp has not earned that settlement.
    funding_rate.iloc[0] = 0.0
    funding_cash_return = (funding_rate * frame["mark"] / mark0).cumsum()
    hedge_notional_return = spot_return + short_return + funding_cash_return
    capital_gross = 0.5 * hedge_notional_return
    entry_cost_capital = 0.5 * (cost_bps_hedge_notional / 2.0) / 10000.0
    exit_cost_capital = entry_cost_capital
    equity = 1.0 - entry_cost_capital + capital_gross
    final_equity = float(equity.iloc[-1] - exit_cost_capital)
    drawdown = (equity.cummax() - equity) / equity.cummax()
    funding_only_capital = float(0.5 * funding_cash_return.iloc[-1])
    hedge_price_capital = float(0.5 * (spot_return.iloc[-1] + short_return.iloc[-1]))
    no_funding_final = float(
        1.0
        - entry_cost_capital
        + 0.5 * (spot_return.iloc[-1] + short_return.iloc[-1])
        - exit_cost_capital
    )
    return {
        "start": frame.index.min().isoformat(),
        "end": frame.index.max().isoformat(),
        "funding_settlements": int(len(frame)),
        "positive_funding_ratio": float((frame["funding_rate"] > 0.0).mean()),
        "funding_capital_return_pct": funding_only_capital * 100.0,
        "spot_perp_hedge_price_return_pct": hedge_price_capital * 100.0,
        "round_trip_cost_pct_capital": float(
            0.5 * cost_bps_hedge_notional / 100.0
        ),
        "capital_return_pct": (final_equity - 1.0) * 100.0,
        "no_funding_control_return_pct": (no_funding_final - 1.0) * 100.0,
        "max_drawdown_pct": float(drawdown.max() * 100.0),
    }


def simulate_monthly_rebalanced_carry(
    frame: pd.DataFrame,
    *,
    cost_bps_hedge_notional: float,
    include_funding: bool = True,
) -> dict[str, Any]:
    """Simulate a self-financing spot/perp hedge with monthly margin resets.

    The total cost input is split evenly across spot and perpetual legs. A
    rebalance trades only the quantity difference; entry and terminal exit
    trade the full hedge.
    """
    if len(frame) < 2:
        return {
            "funding_settlements": int(len(frame)),
            "capital_return_pct": None,
        }

    work = frame[["spot", "mark", "funding_rate"]].dropna().copy()
    one_way_leg_cost = cost_bps_hedge_notional / 2.0 / 10000.0
    capital = 1.0
    quantity = 0.5 * capital / float(work["spot"].iloc[0])
    entry_mark = float(work["mark"].iloc[0])
    spot_value = quantity * float(work["spot"].iloc[0])
    collateral = capital - spot_value
    entry_cost = quantity * (
        float(work["spot"].iloc[0]) + float(work["mark"].iloc[0])
    ) * one_way_leg_cost
    collateral -= entry_cost

    equity_curve: list[float] = []
    funding_cash = 0.0
    rebalance_cost = 0.0
    rebalance_count = 0
    min_margin_ratio = np.inf
    max_futures_leverage = 0.0
    margin_buffer_breached = False
    previous_month = work.index[0].to_period("M")

    for offset, (timestamp, row) in enumerate(work.iterrows()):
        spot_price = float(row["spot"])
        mark_price = float(row["mark"])
        if offset > 0 and include_funding:
            payment = quantity * mark_price * float(row["funding_rate"])
            collateral += payment
            funding_cash += payment

        unrealized = quantity * (entry_mark - mark_price)
        futures_equity = collateral + unrealized
        futures_notional = quantity * mark_price
        margin_ratio = (
            futures_equity / futures_notional
            if futures_notional > 0.0
            else np.inf
        )
        min_margin_ratio = min(min_margin_ratio, margin_ratio)
        max_futures_leverage = max(
            max_futures_leverage,
            futures_notional / max(futures_equity, 1e-12),
        )
        if margin_ratio < MAINTENANCE_BUFFER_RATIO:
            margin_buffer_breached = True

        month = timestamp.to_period("M")
        if month != previous_month:
            equity_before = quantity * spot_price + futures_equity
            new_quantity = 0.5 * equity_before / spot_price
            quantity_change = abs(new_quantity - quantity)
            cost = quantity_change * (spot_price + mark_price) * one_way_leg_cost
            rebalance_cost += cost
            rebalance_count += 1
            quantity = new_quantity
            entry_mark = mark_price
            collateral = equity_before - quantity * spot_price - cost
            futures_equity = collateral
            previous_month = month

        equity_curve.append(quantity * spot_price + futures_equity)

    final_spot = float(work["spot"].iloc[-1])
    final_mark = float(work["mark"].iloc[-1])
    terminal_equity = equity_curve[-1]
    exit_cost = quantity * (final_spot + final_mark) * one_way_leg_cost
    final_equity = terminal_equity - exit_cost
    equity = pd.Series(equity_curve, index=work.index, dtype=float)
    drawdown = (equity.cummax() - equity) / equity.cummax()
    return {
        "start": work.index.min().isoformat(),
        "end": work.index.max().isoformat(),
        "funding_settlements": int(len(work)),
        "positive_funding_ratio": float((work["funding_rate"].iloc[1:] > 0.0).mean()),
        "capital_return_pct": float((final_equity - 1.0) * 100.0),
        "max_drawdown_pct": float(drawdown.max() * 100.0),
        "funding_cash_pct_initial_capital": float(funding_cash * 100.0),
        "entry_exit_cost_pct_initial_capital": float((entry_cost + exit_cost) * 100.0),
        "rebalance_cost_pct_initial_capital": float(rebalance_cost * 100.0),
        "rebalance_count": int(rebalance_count),
        "minimum_futures_margin_ratio": float(min_margin_ratio),
        "maximum_effective_futures_leverage": float(max_futures_leverage),
        "margin_buffer_ratio": MAINTENANCE_BUFFER_RATIO,
        "margin_buffer_breached": bool(margin_buffer_breached),
    }


def _calendar_periods(frame: pd.DataFrame, frequency: str, cost_bps: float) -> dict[str, Any]:
    rows = {}
    periods = frame.index.to_period(frequency)
    for period, sub in frame.groupby(periods):
        rows[str(period)] = simulate_monthly_rebalanced_carry(
            sub,
            cost_bps_hedge_notional=cost_bps,
        )
    valid = [
        row
        for row in rows.values()
        if row["capital_return_pct"] is not None
        and (
            pd.Timestamp(row["end"]) - pd.Timestamp(row["start"])
        ).days >= (60 if frequency == "Q" else 120)
    ]
    return {
        "rows": rows,
        "positive_periods": int(sum(row["capital_return_pct"] > 0.0 for row in valid)),
        "period_count": int(len(valid)),
        "positive_ratio": (
            float(sum(row["capital_return_pct"] > 0.0 for row in valid) / len(valid))
            if valid
            else None
        ),
    }


def _rolling_deployments(
    frame: pd.DataFrame,
    *,
    window_days: int,
    step_days: int,
    cost_bps: float,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    first = frame.index.min().normalize()
    last_start = frame.index.max() - pd.Timedelta(days=window_days)
    for start in pd.date_range(first, last_start, freq=f"{step_days}D"):
        end = start + pd.Timedelta(days=window_days)
        sub = frame.loc[(frame.index >= start) & (frame.index <= end)]
        if len(sub) < int(window_days * 2.5):
            continue
        result = simulate_monthly_rebalanced_carry(
            sub,
            cost_bps_hedge_notional=cost_bps,
        )
        rows.append(result)
    returns = [
        float(row["capital_return_pct"])
        for row in rows
        if row["capital_return_pct"] is not None
    ]
    return {
        "window_days": int(window_days),
        "step_days": int(step_days),
        "rows": rows,
        "windows": int(len(returns)),
        "positive_windows": int(sum(value > 0.0 for value in returns)),
        "positive_ratio": (
            float(sum(value > 0.0 for value in returns) / len(returns))
            if returns
            else None
        ),
        "median_return_pct": float(np.median(returns)) if returns else None,
        "latest_return_pct": returns[-1] if returns else None,
    }


def build_report() -> dict[str, Any]:
    frame = load_carry_frame()
    base = simulate_monthly_rebalanced_carry(
        frame,
        cost_bps_hedge_notional=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    stress = simulate_monthly_rebalanced_carry(
        frame,
        cost_bps_hedge_notional=STRESS_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    no_funding = simulate_monthly_rebalanced_carry(
        frame,
        cost_bps_hedge_notional=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
        include_funding=False,
    )
    years = _calendar_periods(
        frame,
        "Y",
        BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    quarters = _calendar_periods(
        frame,
        "Q",
        BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    rolling_120d = _rolling_deployments(
        frame,
        window_days=120,
        step_days=30,
        cost_bps=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    monthly_funding = (
        frame["funding_rate"].groupby(frame.index.to_period("M")).sum()
    )
    gates = {
        "coverage_700d": (frame.index.max() - frame.index.min()).days >= 700,
        "base_positive": (base["capital_return_pct"] or -999.0) > 0.0,
        "stress_positive": (stress["capital_return_pct"] or -999.0) > 0.0,
        "funding_is_edge": (base["capital_return_pct"] or -999.0)
        > (no_funding["capital_return_pct"] or -999.0),
        "max_drawdown_lt_5pct": (base["max_drawdown_pct"] or 999.0) < 5.0,
        "margin_buffer_never_breached": not base["margin_buffer_breached"],
        "calendar_years_positive": all(
            row["capital_return_pct"] is not None
            and row["capital_return_pct"] > 0.0
            for row in years["rows"].values()
        ),
        "positive_funding_month_ratio_60pct": float(
            (monthly_funding > 0.0).mean()
        ) >= 0.60,
        "rolling_120d_positive_ratio_70pct": (
            rolling_120d["positive_ratio"] or 0.0
        ) >= 0.70,
        "latest_120d_positive": (rolling_120d["latest_return_pct"] or -999.0) > 0.0,
    }
    return {
        "schema_version": "btc_funding_carry_strategy_v1",
        "report": "BTC_DELTA_NEUTRAL_FUNDING_CARRY_CONSISTENCY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism": "Long BTC spot and short the equal BTC quantity on perpetual futures. Directional price exposure is hedged; positive perpetual funding is the structural return source.",
        "capital_contract": {
            "spot_allocation": 0.5,
            "futures_collateral_allocation": 0.5,
            "perpetual_leverage": 1.0,
            "net_delta": "approximately_zero",
            "rebalance": "monthly_equal_quantity_and_margin_reset",
            "margin_transfer": "self_financing_between_spot_and_futures_legs",
        },
        "execution": {
            "entry": "first common closed BTC spot/mark/funding timestamp",
            "exit": "end_of_research_sample_for_mark_to_market",
            "base_round_trip_cost_bps_hedge_notional": BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
            "stress_round_trip_cost_bps_hedge_notional": STRESS_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
        },
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "spot_source": "data/spot_historical/BTCUSDT_1h.parquet",
            "mark_source": "data/futures_context/BTCUSDT_mark_price_1h.parquet",
            "funding_source": "data/futures_context/BTCUSDT_funding.parquet",
        },
        "base": base,
        "stress": stress,
        "no_funding_control": no_funding,
        "calendar_years": years,
        "calendar_quarters": quarters,
        "rolling_120d_deployments": rolling_120d,
        "monthly_funding": {
            "positive_months": int((monthly_funding > 0.0).sum()),
            "months": int(len(monthly_funding)),
            "positive_ratio": float((monthly_funding > 0.0).mean()),
        },
        "gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "decision": (
            "CONSISTENT_INDEPENDENT_STRATEGY_RESEARCH_ONLY"
            if all(gates.values())
            else "RESEARCH_MORE_OR_KILL"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--save",
        default="analysis/reports/btc_funding_carry_strategy_report.json",
    )
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"{report['report']} decision={report['decision']} "
        f"return={report['base']['capital_return_pct']:.2f}% "
        f"stress={report['stress']['capital_return_pct']:.2f}% "
        f"dd={report['base']['max_drawdown_pct']:.2f}% "
        f"failed={','.join(report['failed_gates'])}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
