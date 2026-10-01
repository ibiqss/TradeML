# -*- coding: utf-8 -*-
"""Frozen H1-2026 cross-venue spot absorption LONG pilot."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.cross_sectional_breadth_thrust_diagnostics import (  # noqa: E402
    _mfe_mae,
    decluster_signal,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.pure_long_context_target_search import context_frame  # noqa: E402
from data.cross_venue_spot import (  # noqa: E402
    DEFAULT_OUTPUT_DIR,
    collect_event_window,
)


SYMBOLS = ("SOL", "BTC", "ETH")
PILOT_START = pd.Timestamp("2026-01-01 00:00:00")
PILOT_END = pd.Timestamp("2026-07-01 00:00:00")
HORIZONS = (4, 8, 16, 24, 48)
PRIMARY_HORIZON = 24
ROUND_TRIP_COST_BPS = 20.0
DECLUSTER_HOURS = 12
RANDOM_RUNS = 500
RANDOM_SEED = 20260702


def build_candidate_frame(symbol: str) -> pd.DataFrame:
    frame = context_frame(symbol).copy()
    frame["ret4_bps_causal_p10_720"] = (
        frame["ret4_bps"].rolling(720, min_periods=240).quantile(0.10).shift(1)
    )
    frame["large_delta_ratio_10k_causal_p20_720"] = (
        frame["large_delta_ratio_10k"]
        .rolling(720, min_periods=240)
        .quantile(0.20)
        .shift(1)
    )
    frame["binance_deleveraging_candidate_raw"] = (
        frame["ret4_bps"].le(frame["ret4_bps_causal_p10_720"])
        & frame["large_delta_ratio_10k"].le(
            frame["large_delta_ratio_10k_causal_p20_720"]
        )
        & frame["premium_z96"].le(0.0)
        & frame.index.to_series().ge(PILOT_START)
        & frame.index.to_series().lt(PILOT_END)
    ).fillna(False)
    frame["binance_deleveraging_candidate"] = decluster_signal(
        frame["binance_deleveraging_candidate_raw"],
        DECLUSTER_HOURS,
    )
    frame["binance_event_return_bps"] = (
        pd.to_numeric(frame["close"], errors="coerce")
        / pd.to_numeric(frame["open"], errors="coerce")
        - 1.0
    ) * 10000.0
    return frame


def build_candidate_schedule(
    symbols: tuple[str, ...] = SYMBOLS,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    frames = {symbol: build_candidate_frame(symbol) for symbol in symbols}
    rows = []
    for symbol, frame in frames.items():
        events = frame.index[frame["binance_deleveraging_candidate"]]
        for event in events:
            rows.append(
                {
                    "symbol": symbol,
                    "event_timestamp": event,
                    "ret4_bps": float(frame.at[event, "ret4_bps"]),
                    "large_delta_ratio_10k": float(
                        frame.at[event, "large_delta_ratio_10k"]
                    ),
                    "premium_z96": float(frame.at[event, "premium_z96"]),
                    "binance_event_return_bps": float(
                        frame.at[event, "binance_event_return_bps"]
                    ),
                }
            )
    schedule = pd.DataFrame(rows)
    if not schedule.empty:
        schedule = schedule.sort_values(
            ["event_timestamp", "symbol"]
        ).reset_index(drop=True)
    return schedule, frames


def _event_path(
    symbol: str,
    event_timestamp: pd.Timestamp,
    output_dir: str | Path,
) -> Path:
    return (
        Path(output_dir)
        / "event_windows"
        / symbol
        / f"{event_timestamp.strftime('%Y%m%dT%H%M%S')}.parquet"
    )


def fetch_candidate_windows(
    schedule: pd.DataFrame,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    workers: int = 3,
    overwrite: bool = False,
) -> dict[str, Any]:
    jobs = [
        (str(row.symbol), pd.Timestamp(row.event_timestamp))
        for row in schedule.itertuples(index=False)
    ]
    completed = 0
    existing = 0
    incomplete = 0
    errors = []

    def run(job: tuple[str, pd.Timestamp]) -> dict[str, Any]:
        symbol, event = job
        _, metadata = collect_event_window(
            symbol,
            event,
            output_dir=output_dir,
            overwrite=overwrite,
        )
        return metadata

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        futures = {executor.submit(run, job): job for job in jobs}
        for future in as_completed(futures):
            symbol, event = futures[future]
            try:
                metadata = future.result()
            except Exception as exc:  # noqa: BLE001 - resumable fetch report
                errors.append(
                    f"{symbol}:{event.isoformat()}:{type(exc).__name__}:{exc}"
                )
                continue
            status = metadata.get("status")
            if status == "EXISTING":
                existing += 1
            elif status == "COMPLETE":
                completed += 1
            else:
                incomplete += 1
    return {
        "scheduled": int(len(jobs)),
        "completed": int(completed),
        "existing": int(existing),
        "incomplete": int(incomplete),
        "errors": errors,
        "error_count": int(len(errors)),
    }


def load_external_event_features(
    schedule: pd.DataFrame,
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> pd.DataFrame:
    rows = []
    for event in schedule.itertuples(index=False):
        timestamp = pd.Timestamp(event.event_timestamp)
        path = _event_path(str(event.symbol), timestamp, output_dir)
        if not path.exists():
            continue
        venue_rows = pd.read_parquet(path)
        if set(venue_rows["venue"]) != {"coinbase", "kraken"}:
            continue
        venue_rows = venue_rows.set_index("venue")
        coinbase = venue_rows.loc["coinbase"]
        kraken = venue_rows.loc["kraken"]
        rows.append(
            {
                "symbol": str(event.symbol),
                "event_timestamp": timestamp,
                "binance_event_return_bps": float(
                    event.binance_event_return_bps
                ),
                "coinbase_complete": bool(coinbase["complete"]),
                "kraken_complete": bool(kraken["complete"]),
                "coinbase_trades": int(coinbase["trades"]),
                "kraken_trades": int(kraken["trades"]),
                "coinbase_taker_delta_ratio": float(
                    coinbase["taker_delta_ratio"]
                ),
                "kraken_taker_delta_ratio": float(
                    kraken["taker_delta_ratio"]
                ),
                "coinbase_event_return_bps": float(
                    coinbase["event_return_bps"]
                ),
                "kraken_event_return_bps": float(
                    kraken["event_return_bps"]
                ),
            }
        )
    features = pd.DataFrame(rows)
    if features.empty:
        return features
    features["external_mean_return_bps"] = features[
        ["coinbase_event_return_bps", "kraken_event_return_bps"]
    ].mean(axis=1)
    features["external_minus_binance_event_return_bps"] = (
        features["external_mean_return_bps"]
        - features["binance_event_return_bps"]
    )
    features["coinbase_positive"] = (
        features["coinbase_complete"]
        & features["coinbase_trades"].gt(0)
        & features["coinbase_taker_delta_ratio"].gt(0.0)
        & features["coinbase_event_return_bps"].gt(0.0)
    )
    features["kraken_positive"] = (
        features["kraken_complete"]
        & features["kraken_trades"].gt(0)
        & features["kraken_taker_delta_ratio"].gt(0.0)
        & features["kraken_event_return_bps"].gt(0.0)
    )
    features["two_venue_absorption"] = (
        features["coinbase_positive"]
        & features["kraken_positive"]
        & features["external_minus_binance_event_return_bps"].gt(0.0)
    )
    return features.sort_values(
        ["symbol", "event_timestamp"]
    ).reset_index(drop=True)


def _forward_return_bps(
    frame: pd.DataFrame,
    horizon: int,
    *,
    cost_bps: float = ROUND_TRIP_COST_BPS,
) -> pd.Series:
    entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
    exit_price = pd.to_numeric(frame["open"], errors="coerce").shift(
        -(horizon + 1)
    )
    return (exit_price / entry - 1.0) * 10000.0 - cost_bps


def _causal_beta(
    target: pd.DataFrame,
    factor_return: pd.Series,
) -> pd.Series:
    target_return = pd.to_numeric(
        target["close"],
        errors="coerce",
    ).pct_change(fill_method=None)
    covariance = target_return.rolling(720, min_periods=576).cov(factor_return)
    variance = factor_return.rolling(720, min_periods=576).var()
    return (covariance / variance.replace(0.0, np.nan)).shift(1)


def _beta_neutral_forward_bps(
    frames: dict[str, pd.DataFrame],
    target: str,
    horizon: int,
) -> pd.Series:
    peers = [symbol for symbol in SYMBOLS if symbol != target]
    factor_hourly = pd.DataFrame(
        {
            symbol: pd.to_numeric(
                frames[symbol]["close"],
                errors="coerce",
            ).pct_change(fill_method=None)
            for symbol in peers
        }
    ).mean(axis=1)
    beta = _causal_beta(frames[target], factor_hourly)
    target_forward = _forward_return_bps(
        frames[target],
        horizon,
        cost_bps=0.0,
    )
    peer_forward = pd.DataFrame(
        {
            symbol: _forward_return_bps(
                frames[symbol],
                horizon,
                cost_bps=0.0,
            )
            for symbol in peers
        }
    ).mean(axis=1)
    return target_forward - beta * peer_forward - ROUND_TRIP_COST_BPS


def _profit_factor(values: pd.Series) -> float | None:
    wins = float(values[values > 0.0].sum())
    losses = abs(float(values[values < 0.0].sum()))
    return wins / losses if losses > 0.0 else None


def _summarize_values(values: pd.Series) -> dict[str, Any]:
    clean = values.dropna()
    return {
        "events": int(len(clean)),
        "total_return_pct_fixed_notional": (
            float(clean.sum() / 100.0) if len(clean) else None
        ),
        "mean_bps": float(clean.mean()) if len(clean) else None,
        "median_bps": float(clean.median()) if len(clean) else None,
        "hit_rate": float(clean.gt(0.0).mean()) if len(clean) else None,
        "profit_factor": _profit_factor(clean) if len(clean) else None,
    }


def _event_series(
    frame: pd.DataFrame,
    timestamps: pd.Series | pd.Index | list[pd.Timestamp],
) -> pd.Series:
    signal = pd.Series(False, index=frame.index)
    valid = frame.index.intersection(pd.DatetimeIndex(timestamps))
    signal.loc[valid] = True
    return signal


def _summaries_for_signal(
    frames: dict[str, pd.DataFrame],
    target: str,
    signal: pd.Series,
) -> dict[str, Any]:
    frame = frames[target]
    events = frame.index[signal.reindex(frame.index).fillna(False)]
    horizons = {}
    for horizon in HORIZONS:
        raw = _forward_return_bps(frame, horizon).reindex(events)
        residual = _beta_neutral_forward_bps(
            frames,
            target,
            horizon,
        ).reindex(events)
        horizons[str(horizon)] = {
            "raw": _summarize_values(raw),
            "beta_neutral": _summarize_values(residual),
        }
    mfe, mae = _mfe_mae(frame, events, PRIMARY_HORIZON)
    avg_mfe = float(mfe.mean()) if len(mfe) else None
    avg_mae = float(mae.mean()) if len(mae) else None
    return {
        "horizons": horizons,
        "primary_mfe_mae": {
            "avg_mfe_bps": avg_mfe,
            "avg_mae_bps": avg_mae,
            "ratio": (
                float(avg_mfe / avg_mae)
                if avg_mfe is not None
                and avg_mae is not None
                and avg_mae > 0.0
                else None
            ),
        },
    }


def _matched_candidate_random(
    residual: pd.Series,
    confirmed_events: pd.Index,
    candidate_events: pd.Index,
    *,
    runs: int = RANDOM_RUNS,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    real = residual.reindex(confirmed_events).dropna()
    eligible = residual.reindex(
        candidate_events.difference(confirmed_events)
    ).dropna()
    if len(real) == 0 or len(eligible) < len(real):
        return {
            "status": "INSUFFICIENT_CONTROL_SAMPLE",
            "real_events": int(len(real)),
            "eligible_unconfirmed_candidates": int(len(eligible)),
        }
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(runs):
        sample = rng.choice(eligible.to_numpy(), size=len(real), replace=False)
        means.append(float(np.mean(sample)))
    null = pd.Series(means)
    return {
        "status": (
            "PASS"
            if float(real.mean()) > float(null.quantile(0.90))
            else "FAIL"
        ),
        "runs": int(runs),
        "real_mean_bps": float(real.mean()),
        "null_mean_bps": {
            "p50": float(null.quantile(0.50)),
            "p90": float(null.quantile(0.90)),
            "p95": float(null.quantile(0.95)),
        },
    }


def evaluate_symbol(
    symbol: str,
    frames: dict[str, pd.DataFrame],
    external: pd.DataFrame,
) -> dict[str, Any]:
    frame = frames[symbol]
    required_external_columns = [
        "symbol",
        "event_timestamp",
        "two_venue_absorption",
        "coinbase_positive",
        "kraken_positive",
    ]
    if external.empty or "symbol" not in external.columns:
        rows = pd.DataFrame(columns=required_external_columns)
    else:
        rows = external[external["symbol"].eq(symbol)].copy()
    candidate_events = frame.index[frame["binance_deleveraging_candidate"]]
    full_events = pd.DatetimeIndex(
        rows.loc[rows["two_venue_absorption"], "event_timestamp"]
    )
    coinbase_events = pd.DatetimeIndex(
        rows.loc[rows["coinbase_positive"], "event_timestamp"]
    )
    kraken_events = pd.DatetimeIndex(
        rows.loc[rows["kraken_positive"], "event_timestamp"]
    )
    full_signal = _event_series(frame, full_events)
    candidate_signal = _event_series(frame, candidate_events)
    coinbase_signal = _event_series(frame, coinbase_events)
    kraken_signal = _event_series(frame, kraken_events)
    full = _summaries_for_signal(frames, symbol, full_signal)
    baseline = _summaries_for_signal(frames, symbol, candidate_signal)
    coinbase_only = _summaries_for_signal(frames, symbol, coinbase_signal)
    kraken_only = _summaries_for_signal(frames, symbol, kraken_signal)

    split = PILOT_START + (PILOT_END - PILOT_START) * 0.70
    holdout_signal = full_signal & frame.index.to_series().ge(split)
    holdout = _summaries_for_signal(frames, symbol, holdout_signal)
    primary_residual = _beta_neutral_forward_bps(
        frames,
        symbol,
        PRIMARY_HORIZON,
    )
    random_control = _matched_candidate_random(
        primary_residual,
        full_events,
        candidate_events,
        seed=RANDOM_SEED + SYMBOLS.index(symbol),
    )
    shifts = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted = full_signal.shift(shift).fillna(False).astype(bool)
        events = frame.index[shifted]
        shifts[str(shift)] = _summarize_values(
            primary_residual.reindex(events)
        )

    primary = full["horizons"][str(PRIMARY_HORIZON)]["beta_neutral"]
    baseline_primary = baseline["horizons"][str(PRIMARY_HORIZON)][
        "beta_neutral"
    ]
    holdout_primary = holdout["horizons"][str(PRIMARY_HORIZON)][
        "beta_neutral"
    ]
    coinbase_primary = coinbase_only["horizons"][str(PRIMARY_HORIZON)][
        "beta_neutral"
    ]
    kraken_primary = kraken_only["horizons"][str(PRIMARY_HORIZON)][
        "beta_neutral"
    ]
    shifted_means = [
        row["mean_bps"]
        for row in shifts.values()
        if row["mean_bps"] is not None
    ]
    gates = {
        "sample_30": primary["events"] >= 30,
        "positive_primary_beta_neutral": (
            primary["mean_bps"] is not None and primary["mean_bps"] > 0.0
        ),
        "incremental_vs_binance_candidate": (
            primary["mean_bps"] is not None
            and baseline_primary["mean_bps"] is not None
            and primary["mean_bps"] > baseline_primary["mean_bps"]
        ),
        "holdout_positive": (
            holdout_primary["events"] > 0
            and holdout_primary["total_return_pct_fixed_notional"] is not None
            and holdout_primary["total_return_pct_fixed_notional"] > 0.0
        ),
        "coinbase_dropout_positive": (
            coinbase_primary["mean_bps"] is not None
            and coinbase_primary["mean_bps"] > 0.0
        ),
        "kraken_dropout_positive": (
            kraken_primary["mean_bps"] is not None
            and kraken_primary["mean_bps"] > 0.0
        ),
        "beats_all_shifts": (
            primary["mean_bps"] is not None
            and bool(shifted_means)
            and primary["mean_bps"] > max(shifted_means)
        ),
        "beats_candidate_random_p90": random_control.get("status") == "PASS",
        "mfe_mae_1_20": (
            full["primary_mfe_mae"]["ratio"] or 0.0
        ) >= 1.20,
    }
    if len(rows) < len(candidate_events):
        decision = "NEEDS_DATA"
    else:
        decision = "PILOT_PASS" if all(gates.values()) else "KILL_PILOT"
    return {
        "symbol": symbol,
        "side": "LONG_ONLY",
        "independent_from_short": True,
        "candidate_events": int(len(candidate_events)),
        "external_windows_loaded": int(len(rows)),
        "two_venue_events": int(len(full_events)),
        "full_two_venue": full,
        "binance_candidate_baseline": baseline,
        "coinbase_only": coinbase_only,
        "kraken_only": kraken_only,
        "holdout_final_30pct": holdout,
        "controls": {
            "shifted": shifts,
            "matched_unconfirmed_candidates": random_control,
        },
        "gates": gates,
        "decision": decision,
    }


def build_report(
    *,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    fetch: bool = False,
    workers: int = 3,
    overwrite: bool = False,
) -> dict[str, Any]:
    schedule, frames = build_candidate_schedule()
    fetch_report = (
        fetch_candidate_windows(
            schedule,
            output_dir=output_dir,
            workers=workers,
            overwrite=overwrite,
        )
        if fetch
        else {
            "scheduled": int(len(schedule)),
            "completed": 0,
            "existing": int(
                sum(
                    _event_path(
                        str(row.symbol),
                        pd.Timestamp(row.event_timestamp),
                        output_dir,
                    ).exists()
                    for row in schedule.itertuples(index=False)
                )
            ),
            "incomplete": 0,
            "errors": [],
            "error_count": 0,
        }
    )
    external = load_external_event_features(schedule, output_dir=output_dir)
    evaluations = [
        evaluate_symbol(symbol, frames, external)
        for symbol in SYMBOLS
    ]
    passing = [
        row["symbol"] for row in evaluations if row["decision"] == "PILOT_PASS"
    ]
    needs_data = any(row["decision"] == "NEEDS_DATA" for row in evaluations)
    return {
        "schema_version": "cross_venue_spot_absorption_pilot_v1",
        "report": "CROSS_VENUE_SPOT_ABSORPTION_AFTER_DELEVERAGING_LONG",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "mechanism_id": (
            "cross_venue_spot_absorption_after_deleveraging_long"
        ),
        "pilot_contract": {
            "window_start": PILOT_START.isoformat(),
            "window_end_exclusive": PILOT_END.isoformat(),
            "side": "LONG_ONLY",
            "independent_from_short": True,
            "primary_horizon_hours": PRIMARY_HORIZON,
            "entry": "closed_event_t_then_binance_t_plus_1_open",
            "exit": "binance_open_after_24_complete_hours",
            "round_trip_cost_bps": ROUND_TRIP_COST_BPS,
            "oi_used": False,
            "threshold_optimization": False,
        },
        "schedule": {
            "rows": int(len(schedule)),
            "per_symbol": {
                symbol: int(schedule["symbol"].eq(symbol).sum())
                for symbol in SYMBOLS
            },
        },
        "fetch": fetch_report,
        "external_feature_rows": int(len(external)),
        "symbols": evaluations,
        "passing_symbols": passing,
        "pilot_decision": (
            "PILOT_PASS"
            if passing
            else "NEEDS_DATA"
            if needs_data
            else "KILL_PILOT"
        ),
        "direction_check": {
            "verdict": (
                "CONTINUE_WITH_CONSTRAINTS"
                if passing
                else "PAUSE_FOR_DATA"
                if needs_data
                else "KILL"
            ),
            "is_this_still_the_right_direction": (
                "Yes" if passing else "Partly" if needs_data else "No"
            ),
            "stop_condition": (
                "If no target passes the frozen H1 pilot, do not acquire a "
                "900-day cross-venue tick warehouse or tune this event."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
    )
    parser.add_argument(
        "--save",
        default=(
            "analysis/reports/"
            "cross_venue_spot_absorption_pilot_report.json"
        ),
    )
    args = parser.parse_args()
    report = build_report(
        output_dir=args.output_dir,
        fetch=args.fetch,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report["report"])
    print(
        f"schedule={report['schedule']['rows']} "
        f"external_rows={report['external_feature_rows']} "
        f"decision={report['pilot_decision']}"
    )
    for row in report["symbols"]:
        primary = row["full_two_venue"]["horizons"][
            str(PRIMARY_HORIZON)
        ]["beta_neutral"]
        print(
            f"{row['symbol']}: {row['decision']} "
            f"events={primary['events']} mean={primary['mean_bps']} "
            f"pf={primary['profit_factor']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
