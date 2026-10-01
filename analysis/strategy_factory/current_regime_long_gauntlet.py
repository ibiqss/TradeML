# -*- coding: utf-8 -*-
"""Frozen current-regime LONG gauntlet for SOL/BTC/ETH 1h.

The candidate definitions were selected from 2026-Q1 only. Q2 diagnostics are
reported as confirmation evidence, but not called untouched because exploratory
inspection occurred before this module was frozen.

Research-only. No live config, approved strategy, or strategy candidate output.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.motif_backtest import MotifBacktestConfig, run_motif_backtest  # noqa: E402
from analysis.strategy_factory.per_coin_alpha_scout_lab import _bh_passes, _prep  # noqa: E402
from analysis.strategy_factory.pure_long_context_target_search import context_frame  # noqa: E402


DISCOVERY_START = pd.Timestamp("2026-01-01")
CONFIRMATION_START = pd.Timestamp("2026-04-01")
END = pd.Timestamp("2026-07-01")
INITIAL_CAPITAL = 10_000.0
RANDOM_RUNS = 500
SHIFTS = (-4, -2, -1, 1, 2, 4)


@dataclass(frozen=True)
class FrozenLongSpec:
    symbol: str
    name: str
    delay_bars: int
    exit_bars: int
    mechanism: str
    signal: Callable[[pd.DataFrame], pd.Series]
    eligibility: Callable[[pd.DataFrame], pd.Series]


def frozen_specs() -> tuple[FrozenLongSpec, ...]:
    return (
        FrozenLongSpec(
            symbol="SOL",
            name="basket_risk_on_lag_recovery_long",
            delay_bars=8,
            exit_bars=48,
            mechanism="BTC/ETH basket turns risk-on while SOL remains unusually weak, then SOL relative performance and close quality recover.",
            eligibility=lambda f: (f["basket_ret4_bps"] >= 50.0) & (f["relative_z96"] <= -1.0),
            signal=lambda f: (f["basket_ret4_bps"] >= 50.0)
            & (f["relative_z96"] <= -1.0)
            & (f["relative_ret4_bps"] > 0.0)
            & (f["close_location"] >= 0.55),
        ),
        FrozenLongSpec(
            symbol="SOL",
            name="capitulation_absorption_long",
            delay_bars=6,
            exit_bars=12,
            mechanism="Abnormal aggressive selling reaches the lower range but a strong close shows failure of downside acceptance.",
            eligibility=lambda f: (f["agg_large_sell_quote_10k"] > f["sell_p90_10k_240"])
            & (f["position20"] <= 0.35),
            signal=lambda f: (f["agg_large_sell_quote_10k"] > f["sell_p90_10k_240"])
            & (f["position20"] <= 0.35)
            & (f["large_delta_ratio_10k"] < -0.03)
            & (f["close_location"] >= 0.58),
        ),
        FrozenLongSpec(
            symbol="ETH",
            name="negative_funding_reclaim_long",
            delay_bars=8,
            exit_bars=48,
            mechanism="Negative funding marks short crowding; EMA21 reclaim with positive flow is the measurable release trigger.",
            eligibility=lambda f: f["funding_rate"] < 0.0,
            signal=lambda f: (f["funding_rate"] < 0.0)
            & f["ema21_reclaim"].fillna(False)
            & (f["delta_ratio"] > 0.0)
            & (f["close_location"] >= 0.55),
        ),
        FrozenLongSpec(
            symbol="ETH",
            name="bear_regime_buyer_acceptance_long",
            delay_bars=4,
            exit_bars=48,
            mechanism="Inside a bearish regime, an above-EMA21 high close with real volume and positive delta identifies a tradable countertrend acceptance leg.",
            eligibility=lambda f: f["ema55"] < f["ema200"],
            signal=lambda f: (f["ema55"] < f["ema200"])
            & (f["close"] > f["ema21"])
            & (f["close_location"] >= 0.65)
            & (f["rvol20"] >= 1.0)
            & (f["delta_ratio"] > 0.0),
        ),
    )


def _frame(symbol: str) -> pd.DataFrame:
    return _prep(context_frame(symbol)).sort_index()


def _run(frame: pd.DataFrame, signal: pd.Series, spec: FrozenLongSpec, *, stress_bps: float = 0.0) -> pd.DataFrame:
    _, trades = run_motif_backtest(
        frame,
        signal.shift(spec.delay_bars).fillna(False).astype(bool),
        default_side="LONG",
        config=MotifBacktestConfig(
            initial_capital=INITIAL_CAPITAL,
            position_fraction=1.0,
            max_bars=spec.exit_bars,
            fee_bps_per_side=5.0 + stress_bps / 2.0,
            slippage_bps_per_side=5.0,
            allow_compounding=False,
        ),
    )
    return trades


def _slice(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    times = pd.to_datetime(trades["signal_time"])
    return trades[(times >= start) & (times < end)].copy()


def _summary(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "return_pct_noncomp": 0.0,
            "return_pct_compound": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "expectancy_bps": None,
            "max_drawdown_pct_compound": 0.0,
            "mfe_mae_ratio": None,
        }
    returns = pd.to_numeric(trades["net_return_bps"], errors="coerce").dropna() / 10000.0
    wins = returns[returns > 0].sum()
    losses = returns[returns < 0].abs().sum()
    compound = (1.0 + returns).cumprod()
    drawdown = (compound.cummax() - compound) / compound.cummax()
    avg_mfe = float(pd.to_numeric(trades["mfe_bps"], errors="coerce").mean())
    avg_mae = float(pd.to_numeric(trades["mae_bps"], errors="coerce").mean())
    return {
        "trades": int(len(returns)),
        "return_pct_noncomp": float(returns.sum() * 100.0),
        "return_pct_compound": float((compound.iloc[-1] - 1.0) * 100.0),
        "profit_factor": float(wins / losses) if losses > 0 else None,
        "win_rate": float((returns > 0).mean()),
        "expectancy_bps": float(returns.mean() * 10000.0),
        "max_drawdown_pct_compound": float(drawdown.max() * 100.0),
        "mfe_mae_ratio": float(avg_mfe / avg_mae) if avg_mae > 0 else None,
    }


def _fixed_net_bps(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1) * 1.0005
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-horizon) * 0.9995
    return (exit_price / entry - 1.0) * 10000.0 - 10.0


def _sample_non_overlap(positions: np.ndarray, count: int, horizon: int, rng: np.random.Generator) -> np.ndarray:
    selected: list[int] = []
    for candidate in rng.permutation(positions):
        value = int(candidate)
        if all(abs(value - prior) > horizon for prior in selected):
            selected.append(value)
            if len(selected) == count:
                return np.sort(np.asarray(selected, dtype=int))
    return np.asarray([], dtype=int)


def _controls(frame: pd.DataFrame, spec: FrozenLongSpec, real: pd.DataFrame) -> dict[str, Any]:
    base_signal = spec.signal(frame)
    real_mean = float(pd.to_numeric(real["net_return_bps"], errors="coerce").mean()) if not real.empty else None
    shifted = {}
    for shift in SHIFTS:
        shifted_trades = _run(frame, base_signal.shift(shift).fillna(False), spec)
        sub = _slice(shifted_trades, CONFIRMATION_START, END)
        shifted[str(shift)] = _summary(sub)
    better = [
        key
        for key, row in shifted.items()
        if real_mean is not None
        and row["expectancy_bps"] is not None
        and row["expectancy_bps"] >= real_mean
    ]
    best_shift_mean = max(
        (
            row["expectancy_bps"]
            for row in shifted.values()
            if row["expectancy_bps"] is not None
        ),
        default=None,
    )
    timing_zone_ratio = (
        float(real_mean / best_shift_mean)
        if real_mean is not None and best_shift_mean is not None and best_shift_mean > 0.0
        else None
    )

    returns = _fixed_net_bps(frame, spec.exit_bars)
    eligible = spec.eligibility(frame).fillna(False).astype(bool)
    mask = (
        eligible
        & frame.index.to_series().ge(CONFIRMATION_START)
        & frame.index.to_series().lt(END)
        & returns.notna()
    )
    positions = np.flatnonzero(mask.to_numpy())
    rng = np.random.default_rng(20260702 + sum(ord(char) for char in spec.name))
    means = []
    for _ in range(RANDOM_RUNS):
        sampled = _sample_non_overlap(positions, len(real), spec.exit_bars, rng)
        if len(sampled) == len(real) and len(sampled):
            means.append(float(returns.iloc[sampled].mean()))
    null = pd.Series(means, dtype=float)
    p_value = (
        float((null.ge(real_mean).sum() + 1) / (len(null) + 1))
        if len(null) and real_mean is not None
        else None
    )
    return {
        "shifted_status": "PASS" if not better else "FAIL",
        "timing_zone_status": (
            "PASS"
            if timing_zone_ratio is not None and timing_zone_ratio >= 0.90
            else "FAIL"
        ),
        "real_to_best_shift_expectancy_ratio": timing_zone_ratio,
        "best_shift_mean_bps": best_shift_mean,
        "better_or_equal_shifts": better,
        "shifted": shifted,
        "matched_random_runs": int(len(null)),
        "matched_random_p90_mean_bps": float(null.quantile(0.90)) if len(null) else None,
        "real_mean_bps": real_mean,
        "empirical_p_value": p_value,
        "random_status": (
            "PASS"
            if len(null) and real_mean is not None and real_mean > float(null.quantile(0.90))
            else "FAIL"
        ),
    }


def _discipline(trades: pd.DataFrame, seed: int) -> dict[str, Any]:
    if trades.empty:
        return {"walk_forward": "FAIL", "monte_carlo": "FAIL"}
    ordered = trades.sort_values("entry_time")
    chunks = np.array_split(np.arange(len(ordered)), 6)
    window_returns = [
        float(pd.to_numeric(ordered.iloc[chunk]["net_return_bps"], errors="coerce").sum())
        for chunk in chunks
        if len(chunk)
    ]
    values = pd.to_numeric(ordered["net_return_bps"], errors="coerce").dropna().to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    totals = [
        float(rng.choice(values, size=len(values), replace=True).sum())
        for _ in range(1000)
    ] if len(values) >= 15 else []
    return {
        "walk_forward": "PASS" if sum(value > 0.0 for value in window_returns) >= 4 else "FAIL",
        "positive_windows": int(sum(value > 0.0 for value in window_returns)),
        "window_total_bps": window_returns,
        "monte_carlo": "PASS" if totals and float(np.quantile(totals, 0.05)) > 0.0 else "FAIL",
        "mc_p05_total_bps": float(np.quantile(totals, 0.05)) if totals else None,
    }


def _combine_symbol_trades(rows: list[pd.DataFrame]) -> pd.DataFrame:
    available = [row for row in rows if not row.empty]
    if not available:
        return pd.DataFrame()
    raw = pd.concat(available, ignore_index=True).sort_values(["entry_time", "signal_time"])
    accepted = []
    last_exit: pd.Timestamp | None = None
    for _, trade in raw.iterrows():
        entry = pd.Timestamp(trade["entry_time"])
        if last_exit is not None and entry <= last_exit:
            continue
        accepted.append(trade)
        last_exit = pd.Timestamp(trade["exit_time"])
    return pd.DataFrame(accepted).reset_index(drop=True)


def build_report() -> dict[str, Any]:
    frames = {symbol: _frame(symbol) for symbol in ("SOL", "BTC", "ETH")}
    rows = []
    confirmation_trades: dict[str, list[pd.DataFrame]] = {"SOL": [], "BTC": [], "ETH": []}
    p_values: list[float | None] = []
    for index, spec in enumerate(frozen_specs()):
        frame = frames[spec.symbol]
        base = _run(frame, spec.signal(frame), spec)
        discovery = _slice(base, DISCOVERY_START, CONFIRMATION_START)
        confirmation = _slice(base, CONFIRMATION_START, END)
        stress = _slice(_run(frame, spec.signal(frame), spec, stress_bps=20.0), CONFIRMATION_START, END)
        controls = _controls(frame, spec, confirmation)
        full_regime = _slice(base, DISCOVERY_START, END)
        discipline = _discipline(full_regime, 20260702 + index)
        row = {
            "symbol": spec.symbol,
            "name": spec.name,
            "mechanism": spec.mechanism,
            "delay_bars": spec.delay_bars,
            "exit_bars": spec.exit_bars,
            "discovery_q1": _summary(discovery),
            "confirmation_q2_contaminated": _summary(confirmation),
            "stress_q2_extra_20bps": _summary(stress),
            "controls_q2": controls,
            "discipline_h1": discipline,
        }
        rows.append(row)
        p_values.append(controls["empirical_p_value"])
        confirmation_trades[spec.symbol].append(confirmation.assign(motif=spec.name))

    fdr = _bh_passes(p_values, alpha=0.10)
    for row, fdr_pass in zip(rows, fdr):
        q2 = row["confirmation_q2_contaminated"]
        gates = {
            "q2_min_15_trades": q2["trades"] >= 15,
            "q2_pf_1_20": (q2["profit_factor"] or 0.0) >= 1.20,
            "q2_positive": q2["return_pct_noncomp"] > 0.0,
            "stress_positive": row["stress_q2_extra_20bps"]["return_pct_noncomp"] > 0.0,
            "mfe_mae_1_20": (q2["mfe_mae_ratio"] or 0.0) >= 1.20,
            "shifted_pass": row["controls_q2"]["shifted_status"] == "PASS",
            "matched_random_pass": row["controls_q2"]["random_status"] == "PASS",
            "fdr_10pct": bool(fdr_pass),
            "walk_forward_pass": row["discipline_h1"]["walk_forward"] == "PASS",
            "monte_carlo_pass": row["discipline_h1"]["monte_carlo"] == "PASS",
        }
        row["gates"] = gates
        strict_pass = all(gates.values())
        zone_gates = dict(gates)
        zone_gates["shifted_pass"] = row["controls_q2"]["timing_zone_status"] == "PASS"
        zone_pass = all(zone_gates.values())
        row["timing_interpretation"] = (
            "EXACT_TIMING_EDGE"
            if row["controls_q2"]["shifted_status"] == "PASS"
            else "REGIME_ENTRY_ZONE"
            if row["controls_q2"]["timing_zone_status"] == "PASS"
            else "TIMING_NOT_IDENTIFIED"
        )
        row["decision"] = (
            "REGIME_LONG_EDGE_RESEARCH_ONLY"
            if strict_pass
            else "REGIME_ZONE_EDGE_INCUBATION_REQUIRED"
            if zone_pass
            else "RESEARCH_MORE_OR_KILL"
        )
        compound = q2["return_pct_compound"] / 100.0
        annualized = (
            ((1.0 + compound) ** (365.0 / 91.0) - 1.0) * 100.0
            if compound > -1.0
            else None
        )
        row["target_200_diagnostic"] = {
            "observed_period_days": 91,
            "observed_compound_return_pct": q2["return_pct_compound"],
            "annualized_pace_pct_not_forecast": annualized,
            "annualized_pace_reaches_200": annualized is not None and annualized >= 200.0,
            "warning": "Annualized pace is an extrapolation, not validated annual performance.",
        }

    symbol_results = {}
    for symbol in ("SOL", "BTC", "ETH"):
        combined = _combine_symbol_trades(confirmation_trades[symbol])
        summary = _summary(combined)
        symbol_results[symbol] = {
            "confirmation_q2_single_position_1x": summary,
            "target_return_pct": 200.0,
            "target_gap_noncomp_pct": float(200.0 - summary["return_pct_noncomp"]),
            "target_gap_compound_pct": float(200.0 - summary["return_pct_compound"]),
        }

    return {
        "schema_version": "current_regime_long_gauntlet_v1",
        "report": "SOL_BTC_ETH_1H_CURRENT_REGIME_LONG_GAUNTLET",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "leverage": 1.0,
        "capital_contract": "one open LONG per symbol; no overlapping full-capital trades",
        "discovery": "2026-Q1",
        "confirmation": "2026-Q2 inspected previously; evidence is contaminated and cannot be called untouched",
        "candidates": rows,
        "per_symbol": symbol_results,
        "decision": (
            "REGIME_LONG_EDGE_FOUND_RESEARCH_ONLY"
            if any(
                row["decision"]
                in {"REGIME_LONG_EDGE_RESEARCH_ONLY", "REGIME_ZONE_EDGE_INCUBATION_REQUIRED"}
                for row in rows
            )
            else "NO_VALIDATED_REGIME_LONG_EDGE"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/current_regime_long_gauntlet_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} decision={report['decision']}")
    for row in report["candidates"]:
        q2 = row["confirmation_q2_contaminated"]
        failed = [name for name, passed in row["gates"].items() if not passed]
        print(
            f"{row['symbol']} {row['name']}: {row['decision']} "
            f"trades={q2['trades']} noncomp={q2['return_pct_noncomp']:.2f}% "
            f"compound={q2['return_pct_compound']:.2f}% PF={q2['profit_factor']} "
            f"failed={','.join(failed)}"
        )
    for symbol, row in report["per_symbol"].items():
        summary = row["confirmation_q2_single_position_1x"]
        print(
            f"{symbol} combined 1x: trades={summary['trades']} "
            f"noncomp={summary['return_pct_noncomp']:.2f}% "
            f"compound={summary['return_pct_compound']:.2f}%"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
