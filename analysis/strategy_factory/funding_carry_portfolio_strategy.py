# -*- coding: utf-8 -*-
"""Equal-capital multi-asset delta-neutral funding carry audit."""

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

from analysis.strategy_factory.btc_funding_carry_regime_strategy import (
    LOOKBACK_DAYS,
    simulate_conditional_carry,
)
from analysis.strategy_factory.btc_funding_carry_strategy import (
    BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    STRESS_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    _json_safe,
    load_carry_frame,
)


SYMBOLS = ("BTC", "ETH", "SOL")


def evaluate_portfolio_period(
    frames: dict[str, pd.DataFrame],
    *,
    cost_bps: float,
    trade_start: pd.Timestamp | None = None,
) -> dict[str, Any]:
    sleeve_results: dict[str, Any] = {}
    curves: dict[str, pd.Series] = {}
    for symbol, frame in frames.items():
        result = simulate_conditional_carry(
            frame,
            cost_bps_hedge_notional=cost_bps,
            trade_start=trade_start,
            return_equity=True,
        )
        curve = result.pop("_equity_curve")
        sleeve_results[symbol] = result
        normalized = curve.copy()
        normalized.index = normalized.index.floor("h")
        curves[symbol] = normalized.groupby(level=0).last()

    aligned = pd.concat(curves, axis=1).sort_index().ffill().dropna()
    portfolio = aligned.mean(axis=1)
    drawdown = (portfolio.cummax() - portfolio) / portfolio.cummax()
    return {
        "start": portfolio.index.min().isoformat(),
        "end": portfolio.index.max().isoformat(),
        "capital_return_pct": float((portfolio.iloc[-1] - 1.0) * 100.0),
        "max_drawdown_pct": float(drawdown.max() * 100.0),
        "entries": int(sum(row["entries"] for row in sleeve_results.values())),
        "active_symbols": int(
            sum(row["entries"] > 0 for row in sleeve_results.values())
        ),
        "sleeves": sleeve_results,
        "_equity_curve": portfolio,
    }


def _periods(
    frames: dict[str, pd.DataFrame],
    *,
    frequency: str,
    cost_bps: float,
) -> dict[str, Any]:
    common_start = max(frame.index.min() for frame in frames.values())
    common_end = min(frame.index.max() for frame in frames.values())
    periods = pd.period_range(
        common_start.to_period(frequency),
        common_end.to_period(frequency),
        freq=frequency,
    )
    rows: dict[str, Any] = {}
    for period in periods:
        start = max(period.start_time, common_start)
        end = min(period.end_time, common_end)
        warmup = start - pd.Timedelta(days=LOOKBACK_DAYS + 2)
        subsets = {
            symbol: frame.loc[(frame.index >= warmup) & (frame.index <= end)]
            for symbol, frame in frames.items()
        }
        result = evaluate_portfolio_period(
            subsets,
            cost_bps=cost_bps,
            trade_start=start,
        )
        result.pop("_equity_curve")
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


def _rolling(frames: dict[str, pd.DataFrame], cost_bps: float) -> dict[str, Any]:
    common_start = max(frame.index.min() for frame in frames.values()).normalize()
    common_end = min(frame.index.max() for frame in frames.values())
    first = common_start + pd.Timedelta(days=LOOKBACK_DAYS + 2)
    last_start = common_end - pd.Timedelta(days=120)
    rows: list[dict[str, Any]] = []
    for start in pd.date_range(first, last_start, freq="30D"):
        warmup = start - pd.Timedelta(days=LOOKBACK_DAYS + 2)
        end = start + pd.Timedelta(days=120)
        subsets = {
            symbol: frame.loc[(frame.index >= warmup) & (frame.index <= end)]
            for symbol, frame in frames.items()
        }
        result = evaluate_portfolio_period(
            subsets,
            cost_bps=cost_bps,
            trade_start=start,
        )
        result.pop("_equity_curve")
        rows.append(result)
    returns = [float(row["capital_return_pct"]) for row in rows]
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


def _directional_independence(
    portfolio: pd.Series,
    btc_frame: pd.DataFrame,
) -> dict[str, Any]:
    daily_equity = portfolio.resample("1D").last().ffill()
    btc = btc_frame["spot"].copy()
    btc.index = btc.index.floor("h")
    daily_btc = btc.groupby(level=0).last().resample("1D").last().ffill()
    returns = pd.concat(
        {
            "strategy": daily_equity.pct_change(),
            "btc": daily_btc.pct_change(),
        },
        axis=1,
    ).dropna()
    correlation = float(returns["strategy"].corr(returns["btc"]))
    variance = float(returns["btc"].var())
    beta = (
        float(returns["strategy"].cov(returns["btc"]) / variance)
        if variance > 0.0
        else None
    )
    return {
        "daily_observations": int(len(returns)),
        "btc_return_correlation": correlation,
        "btc_beta": beta,
    }


def build_report() -> dict[str, Any]:
    frames = {symbol: load_carry_frame(symbol) for symbol in SYMBOLS}
    base = evaluate_portfolio_period(
        frames,
        cost_bps=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    base_curve = base.pop("_equity_curve")
    stress = evaluate_portfolio_period(
        frames,
        cost_bps=STRESS_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    stress.pop("_equity_curve")
    years = _periods(
        frames,
        frequency="Y",
        cost_bps=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    quarters = _periods(
        frames,
        frequency="Q",
        cost_bps=BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    rolling = _rolling(
        frames,
        BASE_ROUND_TRIP_COST_BPS_HEDGE_NOTIONAL,
    )
    independence = _directional_independence(base_curve, frames["BTC"])
    stress_episode_returns = [
        (episode["capital_after"] / episode["capital_before"] - 1.0) * 100.0
        for sleeve in stress["sleeves"].values()
        for episode in sleeve["episodes"]
    ]
    gates = {
        "coverage_700d": (
            min(frame.index.max() for frame in frames.values())
            - max(frame.index.min() for frame in frames.values())
        ).days
        >= 700,
        "base_positive": base["capital_return_pct"] > 0.0,
        "stress_positive": stress["capital_return_pct"] > 0.0,
        "minimum_10_completed_episodes": len(stress_episode_returns) >= 10,
        "stress_episode_positive_ratio_60pct": (
            sum(value > 0.0 for value in stress_episode_returns)
            / max(len(stress_episode_returns), 1)
        )
        >= 0.60,
        "calendar_years_nonnegative": years["nonnegative_ratio"] == 1.0,
        "calendar_quarters_nonnegative_70pct": (
            quarters["nonnegative_ratio"] or 0.0
        )
        >= 0.70,
        "rolling_120d_nonnegative_75pct": (
            rolling["nonnegative_ratio"] or 0.0
        )
        >= 0.75,
        "latest_120d_nonnegative": (
            rolling["latest_return_pct"] is not None
            and rolling["latest_return_pct"] >= 0.0
        ),
        "max_drawdown_lt_3pct": base["max_drawdown_pct"] < 3.0,
        "absolute_btc_beta_lt_0_10": (
            independence["btc_beta"] is not None
            and abs(independence["btc_beta"]) < 0.10
        ),
    }
    return {
        "schema_version": "funding_carry_portfolio_strategy_v1",
        "report": "MULTI_ASSET_DELTA_NEUTRAL_FUNDING_CARRY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(SYMBOLS),
        "allocation": "equal_capital_one_third_per_symbol",
        "frozen_rule_across_symbols": True,
        "base": base,
        "stress": stress,
        "calendar_years": years,
        "calendar_quarters": quarters,
        "rolling_120d": rolling,
        "directional_independence": independence,
        "stress_episode_summary": {
            "episodes": len(stress_episode_returns),
            "positive_episodes": sum(value > 0.0 for value in stress_episode_returns),
            "positive_ratio": (
                sum(value > 0.0 for value in stress_episode_returns)
                / max(len(stress_episode_returns), 1)
            ),
            "returns_pct": stress_episode_returns,
        },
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
    parser.add_argument(
        "--save",
        default="analysis/reports/funding_carry_portfolio_strategy_report.json",
    )
    args = parser.parse_args()
    report = build_report()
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
        f"beta={report['directional_independence']['btc_beta']:.4f} "
        f"failed={','.join(report['failed_gates'])}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
