# -*- coding: utf-8 -*-
"""Frozen 216-day diagnostics for spot-led accepted-breakout LONG events."""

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

from analysis.orderbook_context_features import add_orderbook_context  # noqa: E402
from analysis.spot_perp_flow_features import add_spot_perp_flow_context  # noqa: E402
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.pure_long_context_target_search import context_frame  # noqa: E402


SYMBOLS = ("SOL", "BTC", "ETH")
COMMON_START = pd.Timestamp("2025-11-27 00:00:00")
COMMON_END = pd.Timestamp("2026-06-30 23:00:00")
HORIZONS = (8, 16, 24, 48, 72)
PRIMARY_HORIZON = 48
ROUND_TRIP_COST_BPS = 20.0
RANDOM_RUNS = 500


def build_diagnostic_frame(symbol: str) -> pd.DataFrame:
    frame = add_spot_perp_flow_context(context_frame(symbol), symbol)
    frame = add_orderbook_context(frame, symbol)
    frame = frame.loc[
        (frame.index >= COMMON_START) & (frame.index <= COMMON_END)
    ].copy()
    frame["prior_48h_high"] = frame["high"].rolling(48, min_periods=48).max().shift(1)
    frame["first_breakout"] = frame["close"].gt(frame["prior_48h_high"])
    frame["ask_depth_0_2_3h"] = (
        frame["book_ask_notional_0_2_mean"].rolling(3, min_periods=3).median()
    )
    frame["ask_depth_0_2_prior24h"] = (
        frame["book_ask_notional_0_2_mean"]
        .shift(3)
        .rolling(24, min_periods=18)
        .median()
    )
    frame["ask_depth_0_2_ratio_3h_vs_prior24h"] = (
        frame["ask_depth_0_2_3h"]
        / frame["ask_depth_0_2_prior24h"].replace(0.0, np.nan)
    )
    frame["displayed_ask_withdrawal"] = (
        frame["book_depth_context_ready"]
        & frame["ask_depth_0_2_ratio_3h_vs_prior24h"].le(0.80)
    )
    frame["spot_led_accumulation"] = (
        frame["spot_perp_flow_ready"]
        & frame["spot_flow_12_z"].ge(1.0)
        & frame["spot_perp_flow_spread_12_z"].ge(1.0)
        & frame["perp_flow_12"].le(0.0)
    )
    frame["spot_only_accumulation"] = (
        frame["spot_perp_flow_ready"]
        & frame["spot_flow_12_z"].ge(1.0)
    )
    frame["perp_substitution_accumulation"] = (
        frame["spot_perp_flow_ready"]
        & frame["perp_flow_12_z"].ge(1.0)
    )
    return frame


def _accepted_signal(
    frame: pd.DataFrame,
    setup_before_first_break: pd.Series,
) -> pd.Series:
    first = frame["first_breakout"].fillna(False)
    frozen_level = frame["prior_48h_high"].shift(1)
    second_acceptance = first.shift(1).fillna(False) & frame["close"].gt(frozen_level)
    return (
        second_acceptance
        & setup_before_first_break.shift(1).fillna(False)
    ).astype(bool)


def signal_variants(frame: pd.DataFrame) -> dict[str, pd.Series]:
    ready = frame["book_depth_context_ready"] & frame["spot_perp_flow_ready"]
    setup_spot = frame["spot_led_accumulation"].shift(1).fillna(False)
    setup_spot_only = frame["spot_only_accumulation"].shift(1).fillna(False)
    setup_perp = frame["perp_substitution_accumulation"].shift(1).fillna(False)
    setup_depth = frame["displayed_ask_withdrawal"].shift(1).fillna(False)
    setup_ready = ready.shift(1).fillna(False)
    return {
        "price_only": _accepted_signal(frame, pd.Series(True, index=frame.index)),
        "no_depth": _accepted_signal(frame, setup_spot & setup_ready),
        "no_divergence": _accepted_signal(
            frame,
            setup_spot_only & setup_depth & setup_ready,
        ),
        "perp_substitution": _accepted_signal(
            frame,
            setup_perp & setup_depth & setup_ready,
        ),
        "full": _accepted_signal(
            frame,
            setup_spot & setup_depth & setup_ready,
        ),
    }


def _forward_return_bps(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["close"], errors="coerce").shift(-horizon)
    return (exit_price / entry - 1.0) * 10000.0 - ROUND_TRIP_COST_BPS


def _mfe_mae(
    frame: pd.DataFrame,
    events: pd.Index,
    horizon: int,
) -> tuple[pd.Series, pd.Series]:
    mfe: dict[pd.Timestamp, float] = {}
    mae: dict[pd.Timestamp, float] = {}
    for event in events:
        pos = frame.index.get_loc(event)
        entry_pos = pos + 1
        end_pos = entry_pos + horizon
        if end_pos >= len(frame):
            continue
        entry = float(frame["open"].iloc[entry_pos])
        path = frame.iloc[entry_pos : end_pos + 1]
        mfe[event] = (float(path["high"].max()) / entry - 1.0) * 10000.0
        mae[event] = (1.0 - float(path["low"].min()) / entry) * 10000.0
    return pd.Series(mfe, dtype=float), pd.Series(mae, dtype=float)


def _profit_factor(values: pd.Series) -> float | None:
    wins = float(values[values > 0.0].sum())
    losses = abs(float(values[values < 0.0].sum()))
    return wins / losses if losses > 0.0 else None


def _summary(
    frame: pd.DataFrame,
    signal: pd.Series,
    horizon: int,
    *,
    start: pd.Timestamp | None = None,
) -> dict[str, Any]:
    mask = signal.reindex(frame.index).fillna(False)
    if start is not None:
        mask &= frame.index >= start
    events = frame.index[mask]
    returns = _forward_return_bps(frame, horizon).reindex(events).dropna()
    events = returns.index
    mfe, mae = _mfe_mae(frame, events, horizon)
    avg_mfe = float(mfe.mean()) if len(mfe) else None
    avg_mae = float(mae.mean()) if len(mae) else None
    return {
        "events": int(len(returns)),
        "total_return_pct_fixed_notional": float(returns.sum() / 100.0),
        "mean_bps": float(returns.mean()) if len(returns) else None,
        "median_bps": float(returns.median()) if len(returns) else None,
        "hit_rate": float(returns.gt(0.0).mean()) if len(returns) else None,
        "profit_factor": _profit_factor(returns) if len(returns) else None,
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "mfe_mae_ratio": (
            float(avg_mfe / avg_mae)
            if avg_mfe is not None and avg_mae is not None and avg_mae > 0.0
            else None
        ),
    }


def _holdout_start(frame: pd.DataFrame) -> pd.Timestamp:
    split = int(len(frame) * 0.70)
    return frame.index[min(max(split, 0), len(frame) - 1)]


def _matched_random_control(
    frame: pd.DataFrame,
    full_signal: pd.Series,
    price_only_signal: pd.Series,
    *,
    horizon: int = PRIMARY_HORIZON,
    runs: int = RANDOM_RUNS,
    seed: int = 20260702,
) -> dict[str, Any]:
    forward = _forward_return_bps(frame, horizon)
    real = forward[full_signal].dropna()
    eligible = forward[price_only_signal & ~full_signal].dropna()
    if len(real) == 0 or len(eligible) < len(real):
        return {
            "status": "INSUFFICIENT_SAMPLE",
            "real_events": int(len(real)),
            "eligible_price_breakouts": int(len(eligible)),
        }
    rng = np.random.default_rng(seed)
    means = []
    totals = []
    for _ in range(runs):
        sampled = rng.choice(eligible.to_numpy(), size=len(real), replace=False)
        means.append(float(np.mean(sampled)))
        totals.append(float(np.sum(sampled)))
    mean_null = pd.Series(means)
    total_null = pd.Series(totals)
    return {
        "status": (
            "PASS"
            if float(real.mean()) > float(mean_null.quantile(0.90))
            else "FAIL"
        ),
        "runs": int(runs),
        "real_events": int(len(real)),
        "real_mean_bps": float(real.mean()),
        "real_total_bps": float(real.sum()),
        "null_mean_bps": {
            "p50": float(mean_null.quantile(0.50)),
            "p90": float(mean_null.quantile(0.90)),
            "p95": float(mean_null.quantile(0.95)),
        },
        "null_total_bps": {
            "p50": float(total_null.quantile(0.50)),
            "p90": float(total_null.quantile(0.90)),
            "p95": float(total_null.quantile(0.95)),
        },
    }


def _buy_hold(frame: pd.DataFrame) -> dict[str, Any]:
    if len(frame) < 2:
        return {"return_pct": None}
    return {
        "return_pct": float(
            (float(frame["close"].iloc[-1]) / float(frame["open"].iloc[0]) - 1.0)
            * 100.0
        )
    }


def evaluate_symbol(symbol: str) -> dict[str, Any]:
    frame = build_diagnostic_frame(symbol)
    variants = signal_variants(frame)
    holdout = _holdout_start(frame)
    variant_rows: dict[str, Any] = {}
    for name, signal in variants.items():
        variant_rows[name] = {
            "horizons": {
                str(horizon): _summary(frame, signal, horizon)
                for horizon in HORIZONS
            },
            "holdout_30pct": _summary(
                frame,
                signal,
                PRIMARY_HORIZON,
                start=holdout,
            ),
        }

    full = variants["full"]
    shifted = full.shift(24).fillna(False).astype(bool)
    shifted_summary = _summary(frame, shifted, PRIMARY_HORIZON)
    random_control = _matched_random_control(
        frame,
        full,
        variants["price_only"],
    )
    primary = variant_rows["full"]["horizons"][str(PRIMARY_HORIZON)]
    price_only = variant_rows["price_only"]["horizons"][str(PRIMARY_HORIZON)]
    no_depth = variant_rows["no_depth"]["horizons"][str(PRIMARY_HORIZON)]
    no_divergence = variant_rows["no_divergence"]["horizons"][
        str(PRIMARY_HORIZON)
    ]

    enough = primary["events"] >= 80
    forward_edge = (
        primary["mean_bps"] is not None
        and primary["mean_bps"] > 0.0
        and (primary["mfe_mae_ratio"] or 0.0) >= 1.20
    )
    incremental = (
        primary["mean_bps"] is not None
        and price_only["mean_bps"] is not None
        and no_depth["mean_bps"] is not None
        and no_divergence["mean_bps"] is not None
        and primary["mean_bps"] > price_only["mean_bps"]
        and primary["mean_bps"] > no_depth["mean_bps"]
        and primary["mean_bps"] > no_divergence["mean_bps"]
    )
    holdout_positive = (
        variant_rows["full"]["holdout_30pct"]["mean_bps"] is not None
        and variant_rows["full"]["holdout_30pct"]["mean_bps"] > 0.0
    )
    controls_pass = (
        random_control.get("status") == "PASS"
        and (
            shifted_summary["mean_bps"] is None
            or primary["mean_bps"] > shifted_summary["mean_bps"]
        )
    )
    if not enough:
        decision = "INSUFFICIENT_SAMPLE_NO_BLUEPRINT"
    elif forward_edge and incremental and holdout_positive and controls_pass:
        decision = "BLUEPRINT_READY"
    else:
        decision = "MECHANISM_RANDOM_LIKE_OR_NON_INCREMENTAL"
    return {
        "symbol": symbol,
        "data": {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat() if len(frame) else None,
            "end": frame.index.max().isoformat() if len(frame) else None,
            "holdout_start": holdout.isoformat() if len(frame) else None,
            "bookdepth_ready_rows": int(
                frame["book_depth_context_ready"].fillna(False).sum()
            ),
            "spot_perp_ready_rows": int(
                frame["spot_perp_flow_ready"].fillna(False).sum()
            ),
        },
        "buy_and_hold": _buy_hold(frame),
        "variants": variant_rows,
        "controls": {
            "shifted_24h": shifted_summary,
            "matched_random_price_breakouts": random_control,
        },
        "gates": {
            "sample_80": enough,
            "forward_edge": forward_edge,
            "incremental_vs_price_no_depth_no_divergence": incremental,
            "holdout_positive": holdout_positive,
            "controls_pass": controls_pass,
        },
        "decision": decision,
    }


def build_report(symbols: tuple[str, ...] = SYMBOLS) -> dict[str, Any]:
    rows = [evaluate_symbol(symbol) for symbol in symbols]
    return {
        "schema_version": "spot_led_accumulation_breakout_diagnostics_v1",
        "report": "SPOT_LED_ACCUMULATION_BREAKOUT_LONG_DIAGNOSTICS",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism_id": "spot_led_accumulation_breakout_long",
        "scope": {
            "label": "216_DAY_EXPLORATORY",
            "start": COMMON_START.isoformat(),
            "end": COMMON_END.isoformat(),
            "synthetic_spot_history": False,
            "threshold_optimization": False,
            "primary_horizon": PRIMARY_HORIZON,
            "round_trip_cost_bps": ROUND_TRIP_COST_BPS,
        },
        "symbols": rows,
        "summary": {
            row["symbol"]: {
                "decision": row["decision"],
                "events": row["variants"]["full"]["horizons"][
                    str(PRIMARY_HORIZON)
                ]["events"],
                "mean_bps": row["variants"]["full"]["horizons"][
                    str(PRIMARY_HORIZON)
                ]["mean_bps"],
                "holdout_mean_bps": row["variants"]["full"]["holdout_30pct"][
                    "mean_bps"
                ],
                "buy_hold_pct": row["buy_and_hold"]["return_pct"],
                "gates": row["gates"],
            }
            for row in rows
        },
        "direction_check": {
            "verdict": (
                "CONTINUE_WITH_CONSTRAINTS"
                if any(row["decision"] == "BLUEPRINT_READY" for row in rows)
                else "KILL"
            ),
            "is_this_still_the_right_direction": (
                "Yes"
                if any(row["decision"] == "BLUEPRINT_READY" for row in rows)
                else "No"
            ),
            "stop_condition": (
                "If no coin reaches BLUEPRINT_READY, stop LONG research with "
                "the current spot/perp/bookDepth information set."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", default=",".join(SYMBOLS))
    parser.add_argument(
        "--save",
        default=(
            "analysis/reports/"
            "spot_led_accumulation_breakout_diagnostics_report.json"
        ),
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
    for symbol, row in report["summary"].items():
        print(
            f"{symbol}: {row['decision']} events={row['events']} "
            f"mean48={row['mean_bps']} holdout={row['holdout_mean_bps']} "
            f"buyhold={row['buy_hold_pct']:.2f}%"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
