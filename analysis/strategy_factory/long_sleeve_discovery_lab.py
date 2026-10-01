# -*- coding: utf-8 -*-
"""Separate long-sleeve discovery for the 1h research stack.

This intentionally does not invert the existing upper-reversion short sleeve.
Long edges must stand on their own mechanism and controls:

- closed 1h signal candle N -> N+1 open,
- fixed-time exit,
- fee/slippage included,
- shifted timing controls,
- random fixed-horizon controls,
- walk-forward and Monte Carlo diagnostics.

Research-only. No live configs, approved strategies, or strategy candidates.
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
from analysis.strategy_factory.per_coin_alpha_scout_lab import _prep, build_asset_frame  # noqa: E402


INITIAL_CAPITAL = 10_000.0
RECENT_DAYS = 180
HOLDOUT_DAYS = 120
EXTRA_STRESS_BPS = 20.0
RANDOM_RUNS = 300
MIN_RECENT_TRADES = 50
SHIFT_BARS = (-4, -2, -1, 1, 2, 4)
_FRAME_CACHE: dict[str, pd.DataFrame] = {}


@dataclass(frozen=True)
class LongRule:
    name: str
    mechanism: str
    condition: Callable[[pd.DataFrame], pd.Series]


def long_rules() -> tuple[LongRule, ...]:
    return (
        LongRule(
            name="asia_high_close_rvol_continuation",
            mechanism="Asia-session high close with participation can continue for 1-2 days rather than mean-revert immediately.",
            condition=lambda f: (f["session"] == "Asia") & (f["close_location"] >= 0.622539) & (f["rvol20"] >= 1.0),
        ),
        LongRule(
            name="asia_high_close_rvol_taker_confirmation",
            mechanism="Asia high close plus taker-buy participation suggests real buyer acceptance.",
            condition=lambda f: (
                (f["session"] == "Asia")
                & (f["close_location"] >= 0.622539)
                & (f["rvol20"] >= 1.0)
                & (f["taker_buy_ratio"] >= 0.51)
            ),
        ),
        LongRule(
            name="asia_high_close_calm_acceptance",
            mechanism="Asia high close in non-chaotic range expansion avoids late chase bars.",
            condition=lambda f: (
                (f["session"] == "Asia")
                & (f["close_location"] >= 0.65)
                & (f["rvol20"] >= 0.80)
                & (f["rvol20"] <= 1.80)
                & (f["range_expansion"] <= 1.40)
            ),
        ),
        LongRule(
            name="global_upper_acceptance_taker_long",
            mechanism="High close with participation and taker confirmation tests whether upper acceptance can be directional long.",
            condition=lambda f: (
                (f["close_location"] >= 0.70)
                & (f["rvol20"] >= 1.0)
                & (f["taker_buy_ratio"] >= 0.51)
            ),
        ),
        LongRule(
            name="lower_reclaim_positive_flow_long",
            mechanism="Lower-zone recovery with positive taker flow tests dip absorption into snapback.",
            condition=lambda f: (
                (f["position20"] <= 0.35)
                & (f["close_location"] >= 0.60)
                & (f["delta_ratio"] >= 0.0)
                & (f["taker_buy_ratio"] >= 0.50)
                & (f["rvol20"] >= 0.80)
            ),
        ),
    )


def _frame(symbol: str) -> pd.DataFrame:
    if symbol not in _FRAME_CACHE:
        _FRAME_CACHE[symbol] = _prep(build_asset_frame(symbol)).sort_index()
    return _FRAME_CACHE[symbol]


def _recent_start(frame: pd.DataFrame, days: int = RECENT_DAYS) -> pd.Timestamp:
    return pd.Timestamp(frame.index.max()) - pd.Timedelta(days=days)


def _fixed_horizon_net_bps(frame: pd.DataFrame, exit_bars: int, side: str = "LONG") -> pd.Series:
    entry_raw = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    # Signal N enters at N+1 open and exits after exactly exit_bars candles,
    # therefore the fixed-time close is N+exit_bars.
    exit_raw = pd.to_numeric(frame["close"], errors="coerce").shift(-exit_bars)
    slippage_bps = 5.0
    fee_bps = 10.0
    if side.upper() == "LONG":
        entry = entry_raw * (1.0 + slippage_bps / 10000.0)
        exit_price = exit_raw * (1.0 - slippage_bps / 10000.0)
        gross = (exit_price - entry) / entry
    else:
        entry = entry_raw * (1.0 - slippage_bps / 10000.0)
        exit_price = exit_raw * (1.0 + slippage_bps / 10000.0)
        gross = (exit_price - entry) / entry * -1.0
    return gross * 10000.0 - fee_bps


def _mfe_mae(frame: pd.DataFrame, exit_bars: int) -> tuple[pd.Series, pd.Series]:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1) * (1.0 + 5.0 / 10000.0)
    highs = pd.concat([pd.to_numeric(frame["high"], errors="coerce").shift(-i) for i in range(1, exit_bars + 1)], axis=1).max(axis=1)
    lows = pd.concat([pd.to_numeric(frame["low"], errors="coerce").shift(-i) for i in range(1, exit_bars + 1)], axis=1).min(axis=1)
    mfe = ((highs - entry) / entry * 10000.0).clip(lower=0.0)
    mae = ((entry - lows) / entry * 10000.0).clip(lower=0.0)
    return mfe, mae


def _profit_factor(pnl: pd.Series) -> float | None:
    wins = float(pnl[pnl > 0].sum())
    losses = abs(float(pnl[pnl < 0].sum()))
    if losses <= 0.0:
        return None
    return wins / losses


def _summarize_trades(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {
            "trades": 0,
            "total_pnl": 0.0,
            "total_pnl_pct": 0.0,
            "profit_factor": None,
            "win_rate": None,
            "max_drawdown_pct": 0.0,
            "avg_mfe_bps": None,
            "avg_mae_bps": None,
            "mfe_mae_ratio": None,
        }
    pnl = pd.to_numeric(trades["pnl"], errors="coerce")
    equity = INITIAL_CAPITAL + pnl.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax().replace(0.0, np.nan)
    avg_mfe = float(pd.to_numeric(trades["mfe_bps"], errors="coerce").mean())
    avg_mae = float(pd.to_numeric(trades["mae_bps"], errors="coerce").mean())
    return {
        "trades": int(len(trades)),
        "total_pnl": float(pnl.sum()),
        "total_pnl_pct": float(pnl.sum() / INITIAL_CAPITAL * 100.0),
        "profit_factor": _profit_factor(pnl),
        "win_rate": float((pnl > 0).mean()),
        "max_drawdown_pct": float(dd.max() * 100.0) if dd.notna().any() else 0.0,
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "mfe_mae_ratio": float(avg_mfe / avg_mae) if avg_mae > 0 else None,
    }


def _period_summary(trades: pd.DataFrame, days: int) -> dict[str, Any]:
    if trades.empty:
        return _summarize_trades(trades)
    entry = pd.to_datetime(trades["entry_time"])
    return _summarize_trades(trades[entry >= entry.max() - pd.Timedelta(days=days)].copy())


def _pnl_series(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=float)
    return pd.Series(
        pd.to_numeric(trades["pnl"], errors="coerce").to_numpy(dtype=float),
        index=pd.to_datetime(trades["entry_time"]),
    ).sort_index()


def _walk_forward(pnl: pd.Series, windows: int = 6) -> dict[str, Any]:
    if pnl.empty:
        return {"status": "FAIL", "positive_windows": 0, "window_count": windows, "windows": []}
    chunks = np.array_split(np.arange(len(pnl)), windows)
    rows = []
    positive = 0
    for idx, chunk in enumerate(chunks, start=1):
        sub = pnl.iloc[chunk]
        total = float(sub.sum())
        if total > 0:
            positive += 1
        rows.append(
            {
                "window": idx,
                "start": sub.index.min().isoformat(),
                "end": sub.index.max().isoformat(),
                "trades": int(len(sub)),
                "total_pnl": total,
                "total_pnl_pct": float(total / INITIAL_CAPITAL * 100.0),
            }
        )
    return {
        "status": "PASS" if positive >= 4 else "FAIL",
        "positive_windows": int(positive),
        "window_count": int(windows),
        "windows": rows,
    }


def _monte_carlo(pnl: pd.Series, runs: int = 500, seed: int = 20260606) -> dict[str, Any]:
    vals = pnl.to_numpy(dtype=float)
    if len(vals) == 0:
        return {"status": "FAIL", "runs": 0}
    rng = np.random.default_rng(seed)
    totals = []
    max_dds = []
    for _ in range(runs):
        sample = rng.choice(vals, size=len(vals), replace=True)
        equity = INITIAL_CAPITAL + np.cumsum(sample)
        peak = np.maximum.accumulate(equity)
        dd = (peak - equity) / np.where(peak == 0, np.nan, peak)
        totals.append(float(sample.sum()))
        max_dds.append(float(np.nanmax(dd) * 100.0) if len(dd) else 0.0)
    total_s = pd.Series(totals)
    dd_s = pd.Series(max_dds)
    return {
        "status": "PASS" if total_s.quantile(0.05) > 0.0 and dd_s.quantile(0.95) <= 30.0 else "FAIL",
        "runs": int(runs),
        "bootstrap_total_pnl": {
            "p05": float(total_s.quantile(0.05)),
            "p50": float(total_s.quantile(0.50)),
            "p95": float(total_s.quantile(0.95)),
        },
        "bootstrap_max_drawdown_pct": {
            "p50": float(dd_s.quantile(0.50)),
            "p95": float(dd_s.quantile(0.95)),
        },
    }


def _screen_candidate(symbol: str, rule: LongRule, exit_bars: int) -> dict[str, Any]:
    frame = _frame(symbol)
    signal = rule.condition(frame).fillna(False)
    recent = frame.index >= _recent_start(frame)
    net = _fixed_horizon_net_bps(frame, exit_bars)
    mfe, mae = _mfe_mae(frame, exit_bars)
    mask = signal & recent & net.notna()
    vals = net[mask].dropna()
    if vals.empty:
        return {
            "symbol": symbol,
            "rule": rule.name,
            "exit_bars": exit_bars,
            "recent_events": 0,
            "recent_sum_bps": 0.0,
            "profit_factor_bps": None,
        }
    return {
        "symbol": symbol,
        "rule": rule.name,
        "exit_bars": int(exit_bars),
        "mechanism": rule.mechanism,
        "recent_events": int(len(vals)),
        "recent_sum_bps": float(vals.sum()),
        "recent_mean_bps": float(vals.mean()),
        "hit_rate": float((vals > 0).mean()),
        "profit_factor_bps": _profit_factor(vals),
        "avg_mfe_bps": float(mfe[mask].mean()),
        "avg_mae_bps": float(mae[mask].mean()),
        "mfe_mae_ratio": float(mfe[mask].mean() / mae[mask].mean()) if float(mae[mask].mean()) > 0 else None,
    }


def screen_long_candidates() -> list[dict[str, Any]]:
    rows = []
    for symbol in ("SOL", "ETH", "BTC"):
        for rule in long_rules():
            for exit_bars in (8, 16, 24, 48, 72):
                rows.append(_screen_candidate(symbol, rule, exit_bars))
    return sorted(
        rows,
        key=lambda row: (
            row.get("recent_events", 0) >= MIN_RECENT_TRADES,
            row.get("recent_sum_bps", 0.0),
            row.get("profit_factor_bps") or 0.0,
        ),
        reverse=True,
    )


def _shift_signal(signal: pd.Series, shift: int) -> pd.Series:
    return signal.shift(shift).fillna(False).astype(bool)


def _stress_trades(trades: pd.DataFrame, extra_bps: float = EXTRA_STRESS_BPS) -> pd.DataFrame:
    out = trades.copy()
    out["net_return_bps"] = pd.to_numeric(out["net_return_bps"], errors="coerce") - float(extra_bps)
    out["pnl"] = INITIAL_CAPITAL * out["net_return_bps"] / 10000.0
    out["pnl_pct_initial"] = out["pnl"] / INITIAL_CAPITAL * 100.0
    return out


def _random_control(frame: pd.DataFrame, signal: pd.Series, exit_bars: int, real_trades: pd.DataFrame) -> dict[str, Any]:
    recent_start = _recent_start(frame)
    recent_real = real_trades[pd.to_datetime(real_trades["entry_time"]) >= recent_start].copy()
    count = int(len(recent_real))
    if count <= 0:
        return {"status": "FAIL", "runs": 0}
    net = _fixed_horizon_net_bps(frame, exit_bars)
    eligible = frame.index[
        (frame.index >= recent_start)
        & (frame.index < frame.index.max() - pd.Timedelta(hours=exit_bars + 1))
        & net.notna()
    ]
    values = net.reindex(eligible).dropna().to_numpy(dtype=float)
    if len(values) <= count:
        return {"status": "FAIL", "runs": 0, "reason": "insufficient_random_pool"}
    rng = np.random.default_rng(20260606)
    totals = [float(np.sum(rng.choice(values, size=count, replace=False))) for _ in range(RANDOM_RUNS)]
    series = pd.Series(totals)
    real_bps = float(pd.to_numeric(recent_real["net_return_bps"], errors="coerce").sum())
    return {
        "status": "PASS" if real_bps > float(series.quantile(0.90)) else "FAIL",
        "runs": int(len(series)),
        "real_sum_bps": real_bps,
        "random_sum_bps": {
            "p50": float(series.quantile(0.50)),
            "p90": float(series.quantile(0.90)),
            "p95": float(series.quantile(0.95)),
        },
    }


def validate_candidate(symbol: str, rule_name: str, exit_bars: int) -> dict[str, Any]:
    rule = {item.name: item for item in long_rules()}[rule_name]
    frame = _frame(symbol)
    signal = rule.condition(frame).fillna(False)
    _, trades = run_motif_backtest(
        frame,
        signal,
        default_side="LONG",
        config=MotifBacktestConfig(
            initial_capital=INITIAL_CAPITAL,
            position_fraction=1.0,
            max_bars=exit_bars,
            fee_bps_per_side=5.0,
            slippage_bps_per_side=5.0,
            allow_compounding=False,
        ),
    )
    if trades.empty:
        return {"symbol": symbol, "rule": rule_name, "exit_bars": exit_bars, "status": "KILL_NO_TRADES"}
    trades["symbol"] = symbol
    trades["rule"] = rule_name
    recent_summary = _period_summary(trades, RECENT_DAYS)
    holdout_summary = _period_summary(trades, HOLDOUT_DAYS)
    stress_summary = _period_summary(_stress_trades(trades), RECENT_DAYS)
    recent_trades = trades[pd.to_datetime(trades["entry_time"]) >= _recent_start(frame)].copy()
    pnl = _pnl_series(recent_trades)
    discipline = {"walk_forward": _walk_forward(pnl), "monte_carlo": _monte_carlo(pnl)}

    shifted: dict[str, Any] = {}
    better_shifts = []
    real_pnl = float(recent_summary["total_pnl_pct"])
    for shift in SHIFT_BARS:
        shifted_signal = _shift_signal(signal, shift)
        _, shifted_trades = run_motif_backtest(
            frame,
            shifted_signal,
            default_side="LONG",
            config=MotifBacktestConfig(
                initial_capital=INITIAL_CAPITAL,
                position_fraction=1.0,
                max_bars=exit_bars,
                fee_bps_per_side=5.0,
                slippage_bps_per_side=5.0,
                allow_compounding=False,
            ),
        )
        summary = _period_summary(shifted_trades, RECENT_DAYS)
        shifted[str(shift)] = summary
        if summary["total_pnl_pct"] >= real_pnl:
            better_shifts.append(str(shift))
    shifted_status = "PASS" if not better_shifts else "FAIL"
    randoms = _random_control(frame, signal, exit_bars, trades)

    status = "KILL"
    if (
        recent_summary["trades"] >= MIN_RECENT_TRADES
        and (recent_summary["profit_factor"] or 0.0) >= 1.20
        and recent_summary["total_pnl_pct"] > 0.0
        and holdout_summary["total_pnl_pct"] > 0.0
        and stress_summary["total_pnl_pct"] > 0.0
        and discipline["walk_forward"]["status"] == "PASS"
        and discipline["monte_carlo"]["status"] == "PASS"
        and shifted_status == "PASS"
        and randoms["status"] == "PASS"
    ):
        status = "LONG_SLEEVE_VALIDATION_READY"
    elif recent_summary["trades"] >= MIN_RECENT_TRADES and recent_summary["total_pnl_pct"] > 0.0:
        status = "WATCHLIST_LONG_SLEEVE"

    return {
        "symbol": symbol,
        "rule": rule_name,
        "side": "LONG",
        "exit_bars": int(exit_bars),
        "mechanism": rule.mechanism,
        "status": status,
        "recent_180d": recent_summary,
        "recent_120d": holdout_summary,
        "stress_180d_extra_20bps": stress_summary,
        "discipline_180d": discipline,
        "shifted_controls": {
            "status": shifted_status,
            "better_or_equal_shifted": better_shifts,
            "shifted": shifted,
        },
        "random_controls": randoms,
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
    }


def build_report(top_n: int = 6) -> dict[str, Any]:
    screen = screen_long_candidates()
    eligible = [
        row
        for row in screen
        if row.get("recent_events", 0) >= MIN_RECENT_TRADES
        and row.get("recent_sum_bps", 0.0) > 0.0
        and (row.get("profit_factor_bps") or 0.0) >= 1.10
        and (row.get("mfe_mae_ratio") or 0.0) >= 1.05
    ][:top_n]
    validations = [validate_candidate(row["symbol"], row["rule"], row["exit_bars"]) for row in eligible]
    validations.sort(
        key=lambda row: (
            row["status"] == "LONG_SLEEVE_VALIDATION_READY",
            row["status"] == "WATCHLIST_LONG_SLEEVE",
            row["recent_180d"]["total_pnl_pct"],
            row["recent_180d"]["profit_factor"] or 0.0,
        ),
        reverse=True,
    )
    return {
        "schema_version": "long_sleeve_discovery_lab_v1",
        "report": "SEPARATE_LONG_SLEEVE_DISCOVERY_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "contract": {
            "purpose": "find independent long sleeves, not inverse short filters",
            "entry": "closed 1h signal candle N -> N+1 open",
            "costs": "5bps fee per side + 5bps slippage per side; stress adds 20bps",
            "minimum_recent_trades": MIN_RECENT_TRADES,
        },
        "screened_candidates": screen[:60],
        "validated_candidates": validations,
        "summary": {
            "validation_ready": [row for row in validations if row["status"] == "LONG_SLEEVE_VALIDATION_READY"],
            "watchlist": [row for row in validations if row["status"] == "WATCHLIST_LONG_SLEEVE"],
            "killed": [row for row in validations if row["status"] == "KILL"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate 1h long-sleeve discovery")
    parser.add_argument("--save", default="analysis/reports/long_sleeve_discovery_report.json")
    parser.add_argument("--top-n", type=int, default=6)
    args = parser.parse_args()
    report = build_report(top_n=args.top_n)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    best = report["validated_candidates"][0] if report["validated_candidates"] else None
    if best:
        print(
            f"{report['report']} best={best['symbol']}::{best['rule']} exit={best['exit_bars']} "
            f"status={best['status']} pnl180={best['recent_180d']['total_pnl_pct']:.2f}% "
            f"pf={best['recent_180d']['profit_factor']:.2f} trades={best['recent_180d']['trades']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
