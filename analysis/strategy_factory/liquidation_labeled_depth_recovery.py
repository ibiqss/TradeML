# -*- coding: utf-8 -*-
"""Independent LONG study: liquidation-labelled depth recovery.

Liquidation snapshots are stale and are never used as a deployable signal.
They supervise the historical overlap only. The live-observable hypothesis is
that a downside shock depletes near bids, bids replenish, spot flow improves,
and price then reclaims the shock level.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.orderbook_context_features import (  # noqa: E402
    add_liquidation_teacher_labels,
    add_orderbook_context,
)
from analysis.spot_perp_flow_features import add_spot_perp_flow_context  # noqa: E402
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.pure_long_context_target_search import context_frame  # noqa: E402
from analysis.strategy_factory.pure_long_target_search import (  # noqa: E402
    HOLDOUT_DAYS,
    RECENT_DAYS,
    TARGET_RETURN_PCT,
    _monte_carlo,
    _period_trades,
    _stress_trades,
    _summarize_trades,
    _walk_forward,
    controls_for_signal,
    run_non_overlap_backtest,
)


SYMBOLS = ("SOL", "BTC", "ETH")
TEACHER_END = pd.Timestamp("2024-10-14 23:59:59")
OOS_START = pd.Timestamp("2024-10-15 00:00:00")
PRIMARY_EXIT_BARS = 24
RECLAIM_WINDOW_BARS = 4


def _rolling_quantile(
    series: pd.Series,
    quantile: float,
    *,
    window: int = 720,
    minimum: int = 240,
) -> pd.Series:
    return (
        pd.to_numeric(series, errors="coerce")
        .rolling(window, min_periods=minimum)
        .quantile(quantile)
        .shift(1)
    )


def build_research_frame(symbol: str) -> pd.DataFrame:
    frame = context_frame(symbol).copy()
    frame = add_spot_perp_flow_context(frame, symbol)
    frame = add_orderbook_context(frame, symbol)
    frame = add_liquidation_teacher_labels(frame, symbol)
    frame["ema200_slope_24"] = frame["ema200"].pct_change(24)
    frame["rising_regime"] = (
        frame["close"].gt(frame["ema200"])
        & frame["ema200_slope_24"].gt(0.0)
    )
    frame["ret4_bps"] = frame["close"].pct_change(4) * 10000.0
    frame["shock_return_threshold"] = _rolling_quantile(frame["ret4_bps"], 0.10)
    frame["sell_flow_threshold"] = _rolling_quantile(
        frame["perp_agg_delta_ratio"],
        0.20,
    )
    frame["bid_depletion_threshold"] = _rolling_quantile(
        frame["book_bid_depletion"],
        0.20,
    )
    frame["bid_replenishment_threshold"] = _rolling_quantile(
        frame["book_bid_replenishment"],
        0.80,
    )
    frame["downside_depth_shock"] = (
        frame["book_depth_context_ready"]
        & frame["ret4_bps"].le(frame["shock_return_threshold"])
        & frame["perp_agg_delta_ratio"].le(frame["sell_flow_threshold"])
        & frame["book_bid_depletion"].le(frame["bid_depletion_threshold"])
    )
    frame["depth_recovery_ok"] = (
        frame["book_depth_context_ready"]
        & frame["book_bid_replenishment"].ge(
            frame["bid_replenishment_threshold"]
        )
        & frame["book_depth_recovery_delta"].gt(0.0)
        & frame["book_near_imbalance"].gt(frame["book_near_imbalance_mean"])
    )
    frame["spot_support_ok"] = (
        frame["spot_perp_flow_ready"]
        & frame["spot_agg_delta_ratio"].gt(0.0)
        & frame["spot_perp_delta_spread"].gt(0.0)
    )
    frame["long_liquidation_intensity"] = (
        pd.to_numeric(frame["long_liquidation_usd"], errors="coerce")
        / pd.to_numeric(frame["quote_volume"], errors="coerce").replace(0.0, np.nan)
    )
    frame["long_liquidation_p95"] = _rolling_quantile(
        frame["long_liquidation_intensity"],
        0.95,
    )
    frame["teacher_long_liquidation_burst"] = (
        frame["liquidation_teacher_available"]
        & frame["long_liquidation_usd"].gt(0.0)
        & frame["long_liquidation_intensity"].ge(frame["long_liquidation_p95"])
    )
    return frame


def _sequence_signal(
    frame: pd.DataFrame,
    *,
    require_depth: bool,
    require_spot: bool,
    require_rising_regime: bool,
) -> pd.Series:
    signal = pd.Series(False, index=frame.index)
    shocks = frame["downside_depth_shock"].fillna(False).to_numpy(dtype=bool)
    depth = frame["depth_recovery_ok"].fillna(False).to_numpy(dtype=bool)
    spot = frame["spot_support_ok"].fillna(False).to_numpy(dtype=bool)
    rising = frame["rising_regime"].fillna(False).to_numpy(dtype=bool)
    close = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
    high = pd.to_numeric(frame["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(frame["low"], errors="coerce").to_numpy(dtype=float)

    active: dict[str, float | int] | None = None
    for i in range(len(frame)):
        if shocks[i]:
            active = {
                "index": i,
                "midpoint": (high[i] + low[i]) / 2.0,
            }
            continue
        if active is None:
            continue
        age = i - int(active["index"])
        if age > RECLAIM_WINDOW_BARS:
            active = None
            continue
        recovery_ok = (
            (not require_depth or depth[i])
            and (not require_spot or spot[i])
            and (not require_rising_regime or rising[i])
        )
        if recovery_ok and close[i] > float(active["midpoint"]):
            signal.iloc[i] = True
            active = None
    return signal


def signal_variants(frame: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "reclaim_only": _sequence_signal(
            frame,
            require_depth=False,
            require_spot=False,
            require_rising_regime=False,
        ),
        "reclaim_plus_spot": _sequence_signal(
            frame,
            require_depth=False,
            require_spot=True,
            require_rising_regime=False,
        ),
        "reclaim_plus_depth": _sequence_signal(
            frame,
            require_depth=True,
            require_spot=False,
            require_rising_regime=False,
        ),
        "reclaim_plus_spot_depth": _sequence_signal(
            frame,
            require_depth=True,
            require_spot=True,
            require_rising_regime=False,
        ),
        "reclaim_plus_spot_depth_rising": _sequence_signal(
            frame,
            require_depth=True,
            require_spot=True,
            require_rising_regime=True,
        ),
    }


def _trades_after(trades: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    if trades.empty:
        return trades
    return trades[pd.to_datetime(trades["entry_time"]) >= start].copy()


def _evaluate_signal(
    frame: pd.DataFrame,
    signal: pd.Series,
    *,
    controls: bool,
) -> dict[str, Any]:
    trades = run_non_overlap_backtest(
        frame,
        signal,
        PRIMARY_EXIT_BARS,
        exit_model="fixed",
    )
    oos = _trades_after(trades, OOS_START)
    recent = _period_trades(trades, RECENT_DAYS)
    holdout = _period_trades(trades, HOLDOUT_DAYS)
    stress = _period_trades(_stress_trades(trades), RECENT_DAYS)
    result = {
        "signal_count": int(signal.fillna(False).sum()),
        "full": _summarize_trades(trades),
        "post_teacher_oos": _summarize_trades(oos),
        "recent_180d": _summarize_trades(recent),
        "recent_120d": _summarize_trades(holdout),
        "stress_180d_extra_20bps": _summarize_trades(stress),
        "walk_forward_recent": _walk_forward(recent),
        "monte_carlo_recent": _monte_carlo(recent),
        "controls": (
            controls_for_signal(
                frame,
                signal,
                PRIMARY_EXIT_BARS,
                recent,
                exit_model="fixed",
            )
            if controls
            else {"status": "NOT_RUN"}
        ),
    }
    return result


def _forward_bps(frame: pd.DataFrame, horizon: int = PRIMARY_EXIT_BARS) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-horizon)
    return (exit_price / entry - 1.0) * 10000.0 - 20.0


def incremental_depth_test(
    frame: pd.DataFrame,
    variants: dict[str, pd.Series],
    *,
    runs: int = 2000,
    seed: int = 20260701,
) -> dict[str, Any]:
    baseline = variants["reclaim_plus_spot"].fillna(False)
    depth = frame["depth_recovery_ok"].fillna(False)
    oos = frame.index >= OOS_START
    returns = _forward_bps(frame)
    treated = returns[baseline & depth & oos].dropna()
    controls = returns[baseline & ~depth & oos].dropna()
    if len(treated) < 10 or len(controls) < 10:
        return {
            "status": "INSUFFICIENT_SAMPLE",
            "depth_events": int(len(treated)),
            "non_depth_events": int(len(controls)),
        }
    observed = float(treated.mean() - controls.mean())
    combined = np.concatenate([treated.to_numpy(), controls.to_numpy()])
    n_treated = len(treated)
    rng = np.random.default_rng(seed)
    null_diffs = []
    for _ in range(runs):
        shuffled = rng.permutation(combined)
        null_diffs.append(
            float(shuffled[:n_treated].mean() - shuffled[n_treated:].mean())
        )
    null = pd.Series(null_diffs)
    p_value = float((null.ge(observed).sum() + 1) / (len(null) + 1))
    return {
        "status": (
            "DEPTH_ADDS_VALUE"
            if observed > 0.0 and p_value < 0.05
            else "DEPTH_NOT_INCREMENTAL"
        ),
        "depth_events": int(len(treated)),
        "non_depth_events": int(len(controls)),
        "depth_avg_bps": float(treated.mean()),
        "non_depth_avg_bps": float(controls.mean()),
        "incremental_avg_bps": observed,
        "one_sided_permutation_p_value": p_value,
        "null_difference_p90_bps": float(null.quantile(0.90)),
        "runs": int(runs),
    }


def teacher_label_study(
    frame: pd.DataFrame,
    *,
    runs: int = 500,
    seed: int = 20260701,
) -> dict[str, Any]:
    teacher_period = (
        frame["liquidation_teacher_available"].fillna(False)
        & (frame.index <= TEACHER_END)
    )
    labels = frame["teacher_long_liquidation_burst"].fillna(False) & teacher_period
    metric = (
        frame["book_bid_replenishment"]
        .rolling(RECLAIM_WINDOW_BARS, min_periods=1)
        .max()
        .shift(-(RECLAIM_WINDOW_BARS - 1))
    )
    real = metric[labels].dropna()
    eligible = metric[
        teacher_period
        & frame["ret4_bps"].le(frame["shock_return_threshold"])
        & ~labels
    ].dropna()
    if len(real) < 10 or len(eligible) < len(real):
        return {
            "status": "INSUFFICIENT_TEACHER_EVENTS",
            "teacher_events": int(len(real)),
            "eligible_controls": int(len(eligible)),
        }
    rng = np.random.default_rng(seed)
    null_means = []
    for _ in range(runs):
        sampled = rng.choice(eligible.to_numpy(), size=len(real), replace=False)
        null_means.append(float(np.mean(sampled)))
    null = pd.Series(null_means)
    real_mean = float(real.mean())
    return {
        "status": (
            "TEACHER_SIGNATURE_PRESENT"
            if real_mean > float(null.quantile(0.90))
            else "TEACHER_SIGNATURE_NOT_FOUND"
        ),
        "teacher_events": int(len(real)),
        "eligible_controls": int(len(eligible)),
        "teacher_mean_max_bid_replenishment": real_mean,
        "matched_null_mean": {
            "p50": float(null.quantile(0.50)),
            "p90": float(null.quantile(0.90)),
            "p95": float(null.quantile(0.95)),
        },
        "runs": int(runs),
    }


def classify_symbol(
    evaluations: dict[str, dict[str, Any]],
    incremental: dict[str, Any],
) -> str:
    full = evaluations["reclaim_plus_spot_depth_rising"]
    recent = full["recent_180d"]
    if incremental.get("status") != "DEPTH_ADDS_VALUE":
        return "KILL_DEPTH_NOT_INCREMENTAL"
    if recent["trades"] < 25:
        return "RESEARCH_MORE_SAMPLE"
    if (
        recent["return_pct"] > 0.0
        and (recent["profit_factor"] or 0.0) >= 1.20
        and full["recent_120d"]["return_pct"] > 0.0
        and full["stress_180d_extra_20bps"]["return_pct"] > 0.0
        and full["controls"]["status"] == "PASS"
    ):
        return (
            "TARGET_200_RESEARCH_ONLY"
            if recent["return_pct"] >= TARGET_RETURN_PCT
            else "INDEPENDENT_LONG_EDGE_BELOW_TARGET"
        )
    return "KILL_VALIDATION_FAIL"


def evaluate_symbol(symbol: str) -> dict[str, Any]:
    frame = build_research_frame(symbol)
    variants = signal_variants(frame)
    evaluations = {
        name: _evaluate_signal(
            frame,
            signal,
            controls=name == "reclaim_plus_spot_depth_rising",
        )
        for name, signal in variants.items()
    }
    incremental = incremental_depth_test(frame, variants)
    teacher = teacher_label_study(frame)
    decision = classify_symbol(evaluations, incremental)
    return {
        "symbol": symbol,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat(),
            "end": frame.index.max().isoformat(),
            "bookdepth_ready_rows": int(
                frame["book_depth_context_ready"].fillna(False).sum()
            ),
            "spot_perp_ready_rows": int(
                frame["spot_perp_flow_ready"].fillna(False).sum()
            ),
            "teacher_label_hours": int(
                frame["liquidation_teacher_available"].fillna(False).sum()
            ),
        },
        "teacher_label_study": teacher,
        "incremental_depth_test": incremental,
        "variants": evaluations,
        "decision": decision,
    }


def build_report(symbols: tuple[str, ...] = SYMBOLS) -> dict[str, Any]:
    rows = [evaluate_symbol(symbol) for symbol in symbols]
    pooled_events = sum(
        row["variants"]["reclaim_plus_spot_depth_rising"]["recent_180d"]["trades"]
        for row in rows
    )
    target_hits = [
        row["symbol"]
        for row in rows
        if row["decision"] == "TARGET_200_RESEARCH_ONLY"
    ]
    return {
        "schema_version": "liquidation_labeled_depth_recovery_v1",
        "report": "INDEPENDENT_LONG_LIQUIDATION_LABELLED_DEPTH_RECOVERY_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism_contract": {
            "side": "LONG_ONLY",
            "independent_from_short": True,
            "trapped_actor": "leveraged longs forced to sell during a downside shock",
            "historical_teacher": "COIN-M liquidationSnapshot through 2024-10-14",
            "current_observable": "USD-M cumulative bookDepth state",
            "release_trigger": "bid-depth recovery plus spot support and closed 1h reclaim",
            "entry": "next 1h open",
            "primary_exit_bars": PRIMARY_EXIT_BARS,
            "leverage": 1.0,
        },
        "symbols": rows,
        "pooled_primary_recent_trades": int(pooled_events),
        "target_200_symbols": target_hits,
        "direction_check": {
            "verdict": (
                "CONTINUE_WITH_CONSTRAINTS"
                if any(
                    row["decision"]
                    in {
                        "TARGET_200_RESEARCH_ONLY",
                        "INDEPENDENT_LONG_EDGE_BELOW_TARGET",
                        "RESEARCH_MORE_SAMPLE",
                    }
                    for row in rows
                )
                else "KILL"
            ),
            "is_this_still_the_right_direction": (
                "Yes"
                if any(
                    row["incremental_depth_test"].get("status")
                    == "DEPTH_ADDS_VALUE"
                    for row in rows
                )
                else "No"
            ),
            "stop_condition": (
                "Kill the order-book thesis when frozen depth recovery fails "
                "to improve reclaim plus spot flow out of sample."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default=",".join(SYMBOLS))
    parser.add_argument(
        "--save",
        default="analysis/reports/liquidation_labeled_depth_recovery_report.json",
    )
    args = parser.parse_args()
    symbols = tuple(
        item.strip().upper() for item in args.symbols.split(",") if item.strip()
    )
    report = build_report(symbols)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report["report"])
    for row in report["symbols"]:
        primary = row["variants"]["reclaim_plus_spot_depth_rising"]["recent_180d"]
        print(
            f"{row['symbol']}: {row['decision']} ret180={primary['return_pct']:.2f}% "
            f"trades={primary['trades']} pf={primary['profit_factor']} "
            f"incremental={row['incremental_depth_test']['status']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
