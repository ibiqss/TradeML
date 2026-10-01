# -*- coding: utf-8 -*-
"""Frozen 1h edge-life diagnostic for the existing balance absorption motif.

This is deliberately a diagnostic lab, not a strategy generator.  It reuses
the already registered ``balance_lower_sell_absorption_delayed_v1`` event
definition, builds a common latest 730-day BTC/ETH/SOL window, and measures
what happens after the event without selecting a favorable horizon or barrier
after seeing outcomes.

The lab never writes blueprints, candidates, approved/active registry files,
shadow bundles, or orders.  Its only output is an auditable research report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.event_study_core import (
    DEFAULT_SHIFT_BARS,
    EventStudyConfig,
    event_index,
    non_overlapping_event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.liquidity_reversal_edge_lab import (
    _balance_lower_sell_absorption,
    prepare_frame,
)
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "analysis" / "strategy_factory" / "protocols" / "balance_lower_sell_absorption_edge_life_1h_730d_v1.json"
SYMBOLS = ("BTC", "ETH", "SOL")
TIMEFRAME = "1h"
INDEPENDENCE_BARS = 48
EDGE_HORIZONS = (1, 2, 4, 8, 12, 16, 24, 32, 48)
BARRIER_UPPER_ATR = (0.5, 1.0, 1.5, 2.0)
BARRIER_LOWER_ATR = (0.5, 1.0, 1.5, 2.0)
COST_BANDS_BPS = (0.0, 20.0, 30.0)
PRIMARY_BARRIER = (1.0, 1.0, 16)
PRIMARY_FIXED_HORIZON = 16
RANDOM_RUNS = 300
RANDOM_SEED = 20260825


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.ndarray,)):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _number(frame: pd.DataFrame, timestamp: pd.Timestamp, column: str) -> float | None:
    if column not in frame.columns:
        return None
    value = pd.to_numeric(pd.Series([frame.at[timestamp, column]]), errors="coerce").iloc[0]
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def _source_hash(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _provenance(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    files: dict[str, str | None] = {}
    for symbol in frames:
        for root, filename in (
            (ROOT / "data" / "historical", f"{symbol}USDT_1h.parquet"),
            (ROOT / "data" / "microstructure", f"{symbol}USDT_aggtrades_1h.parquet"),
        ):
            path = root / filename
            files[str(path.relative_to(ROOT))] = _source_hash(path)
    code_paths = [
        ROOT / "analysis" / "strategy_factory" / "liquidity_reversal_edge_lab.py",
        ROOT / "analysis" / "strategy_factory" / "alpha_features.py",
        ROOT / "analysis" / "strategy_factory" / "event_study_core.py",
        PROTOCOL_PATH,
    ]
    return {
        "code_sha256": {str(path.relative_to(ROOT)): _source_hash(path) for path in code_paths},
        "data_sha256": files,
    }


def _load_frames(
    *,
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    raw = build_cross_asset_frames(
        SYMBOLS,
        timeframe=TIMEFRAME,
        data_dir=data_dir,
        micro_dir=micro_dir,
        futures_dir=futures_dir,
    )
    prepared = {symbol: prepare_frame(frame) for symbol, frame in raw.items()}
    return resolve_research_window(prepared, lookback_days=PRIMARY_LOOKBACK_DAYS)


def _frozen_signal(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return the exact registered setup and two-closed-candle delayed signal."""

    setup = _balance_lower_sell_absorption(frame)[0].fillna(False).astype(bool)
    signal = setup.shift(2).fillna(False).astype(bool)
    return setup, signal


def _ledger(
    symbol: str,
    frame: pd.DataFrame,
    setup: pd.Series,
    raw_events: pd.Index,
    independent_events: pd.Index,
) -> list[dict[str, Any]]:
    independent = set(independent_events)
    rows: list[dict[str, Any]] = []
    for decision_timestamp in raw_events:
        decision_pos = frame.index.get_loc(decision_timestamp)
        setup_pos = int(decision_pos) - 2
        entry_pos = int(decision_pos) + 1
        if setup_pos < 0 or entry_pos >= len(frame):
            continue
        setup_timestamp = frame.index[setup_pos]
        entry_timestamp = frame.index[entry_pos]
        rows.append(
            {
                "symbol": symbol,
                "side": "LONG",
                "setup_timestamp": setup_timestamp,
                "decision_timestamp": decision_timestamp,
                "entry_timestamp": entry_timestamp,
                "entry_price": _number(frame, entry_timestamp, "open"),
                "setup_low": _number(frame, setup_timestamp, "low"),
                "prior_low_20": _number(frame, setup_timestamp, "prior_low_20"),
                "decision_low": _number(frame, decision_timestamp, "low"),
                "atr14_at_decision": _number(frame, decision_timestamp, "atr_14"),
                "efficiency_96": _number(frame, setup_timestamp, "efficiency_96"),
                "atr_rank_240": _number(frame, setup_timestamp, "atr_rank_240"),
                "large_sell_quote_10k": _number(frame, setup_timestamp, "agg_large_sell_quote_10k"),
                "sell_p90_10k_240": _number(frame, setup_timestamp, "large_sell_p90_10k_240"),
                "large_delta_ratio_10k": _number(frame, setup_timestamp, "large_delta_ratio_10k"),
                "close_location_pct": _number(frame, setup_timestamp, "close_location_pct"),
                "raw_event": True,
                "independent_48h_event": decision_timestamp in independent,
                "definition_version": "balance_lower_sell_absorption_delayed_v1",
            }
        )
    return rows


def _event_positions(frame: pd.DataFrame, events: Iterable[pd.Timestamp]) -> list[int]:
    positions: list[int] = []
    for timestamp in events:
        position = frame.index.get_loc(timestamp)
        if isinstance(position, slice):
            position = position.start
        positions.append(int(position))
    return positions


def _path_observations(
    frame: pd.DataFrame,
    events: pd.Index,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gross: list[float] = []
    mfes: list[float] = []
    maes: list[float] = []
    for decision_pos in _event_positions(frame, events):
        entry_pos = decision_pos + 1
        end_pos = entry_pos + horizon
        if entry_pos >= len(frame) or end_pos > len(frame):
            continue
        entry = float(frame["open"].iloc[entry_pos])
        if not np.isfinite(entry) or entry <= 0:
            continue
        window = frame.iloc[entry_pos:end_pos]
        close = float(window["close"].iloc[-1])
        high = float(window["high"].max())
        low = float(window["low"].min())
        gross.append((close - entry) / entry * 10000.0)
        mfes.append(max(0.0, (high - entry) / entry * 10000.0))
        maes.append(max(0.0, (entry - low) / entry * 10000.0))
    return np.asarray(gross), np.asarray(mfes), np.asarray(maes)


def _fixed_horizon_diagnostics(frame: pd.DataFrame, events: pd.Index) -> dict[str, Any]:
    horizons: dict[str, Any] = {}
    for horizon in EDGE_HORIZONS:
        gross, mfes, maes = _path_observations(frame, events, horizon)
        result: dict[str, Any] = {
            "trades": int(len(gross)),
            "mfe_bps": float(mfes.mean()) if len(mfes) else None,
            "mfe_p50_bps": float(np.median(mfes)) if len(mfes) else None,
            "mae_bps": float(maes.mean()) if len(maes) else None,
            "mae_p50_bps": float(np.median(maes)) if len(maes) else None,
            "mfe_mae_ratio": float(mfes.mean() / maes.mean()) if len(mfes) and maes.mean() > 0 else None,
        }
        for cost in COST_BANDS_BPS:
            result[f"cost_{int(cost)}bps"] = summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.array([]))
        horizons[str(horizon)] = result
    return horizons


def _barrier_outcome(
    frame: pd.DataFrame,
    decision_pos: int,
    upper_atr: float,
    lower_atr: float,
    time_bar: int,
) -> dict[str, Any]:
    entry_pos = decision_pos + 1
    if entry_pos >= len(frame) or entry_pos + time_bar > len(frame):
        return {"outcome": "UNRESOLVED", "bars_held": None, "gross_pnl_bps": None}
    entry = float(frame["open"].iloc[entry_pos])
    atr = float(frame["atr_14"].iloc[decision_pos])
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr) or atr <= 0:
        return {"outcome": "UNRESOLVED", "bars_held": None, "gross_pnl_bps": None}
    upper = entry + upper_atr * atr
    lower = entry - lower_atr * atr
    for offset in range(time_bar):
        bar = frame.iloc[entry_pos + offset]
        upper_hit = float(bar["high"]) >= upper
        lower_hit = float(bar["low"]) <= lower
        if upper_hit and lower_hit:
            return {
                "outcome": "AMBIGUOUS",
                "bars_held": offset + 1,
                "gross_pnl_bps": None,
                "exit_price": None,
                "upper_price": upper,
                "lower_price": lower,
            }
        if upper_hit:
            return {
                "outcome": "UPPER",
                "bars_held": offset + 1,
                "gross_pnl_bps": (upper - entry) / entry * 10000.0,
                "exit_price": upper,
                "upper_price": upper,
                "lower_price": lower,
            }
        if lower_hit:
            return {
                "outcome": "LOWER",
                "bars_held": offset + 1,
                "gross_pnl_bps": (lower - entry) / entry * 10000.0,
                "exit_price": lower,
                "upper_price": upper,
                "lower_price": lower,
            }
    exit_bar = frame.iloc[entry_pos + time_bar - 1]
    close = float(exit_bar["close"])
    return {
        "outcome": "TIME",
        "bars_held": time_bar,
        "gross_pnl_bps": (close - entry) / entry * 10000.0,
        "exit_price": close,
        "upper_price": upper,
        "lower_price": lower,
    }


def _barrier_surface(frame: pd.DataFrame, events: pd.Index) -> dict[str, Any]:
    surface: dict[str, Any] = {}
    for upper_atr in BARRIER_UPPER_ATR:
        for lower_atr in BARRIER_LOWER_ATR:
            for time_bar in EDGE_HORIZONS:
                outcomes = [
                    _barrier_outcome(frame, position, upper_atr, lower_atr, time_bar)
                    for position in _event_positions(frame, events)
                ]
                resolved = [row for row in outcomes if row["gross_pnl_bps"] is not None]
                gross = np.asarray([row["gross_pnl_bps"] for row in resolved], dtype=float)
                held = [row["bars_held"] for row in outcomes if row["bars_held"] is not None]
                counts = {name: sum(row["outcome"] == name for row in outcomes) for name in ("UPPER", "LOWER", "TIME", "AMBIGUOUS", "UNRESOLVED")}
                cell = {
                    "upper_atr": upper_atr,
                    "lower_atr": lower_atr,
                    "time_bar_bars": time_bar,
                    "counts": counts,
                    "resolved_trades": int(len(gross)),
                    "median_bars_held": float(np.median(held)) if held else None,
                    "costs": {
                        str(int(cost)): summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.array([]))
                        for cost in COST_BANDS_BPS
                    },
                }
                surface[f"u{upper_atr:g}_l{lower_atr:g}_t{time_bar}"] = cell
    primary_key = f"u{PRIMARY_BARRIER[0]:g}_l{PRIMARY_BARRIER[1]:g}_t{PRIMARY_BARRIER[2]}"
    primary = surface[primary_key]
    hazard: dict[str, int] = {}
    for position in _event_positions(frame, events):
        row = _barrier_outcome(frame, position, *PRIMARY_BARRIER)
        if row["bars_held"] is not None:
            key = str(int(row["bars_held"]))
            hazard[key] = hazard.get(key, 0) + 1
    return {
        "primary_key": primary_key,
        "primary": primary,
        "primary_time_to_outcome_counts": hazard,
        "surface": surface,
    }


def _primary_config() -> EventStudyConfig:
    return EventStudyConfig(
        horizon=PRIMARY_FIXED_HORIZON,
        side="LONG",
        fixed_cost_bps=20.0,
        cost_model="fixed20",
        random_runs=RANDOM_RUNS,
        random_seed=RANDOM_SEED,
    )


def _control_signal(frame: pd.DataFrame, events: pd.Index) -> pd.Series:
    signal = pd.Series(False, index=frame.index, dtype=bool)
    signal.loc[events] = True
    return signal


def _controls(frame: pd.DataFrame, events: pd.Index, holdout_start: pd.Timestamp) -> dict[str, Any]:
    config = _primary_config()
    signal = _control_signal(frame, events)
    real = summarize_pnl(pnl_for_events(frame, events, config))
    shifted = shifted_controls(frame, signal, config)
    random = random_controls(frame, signal, config)

    holdout_events = events[events >= holdout_start]
    holdout_frame = frame.loc[frame.index >= holdout_start]
    holdout_signal = _control_signal(holdout_frame, holdout_events)
    holdout_real = summarize_pnl(pnl_for_events(holdout_frame, holdout_events, config))
    holdout_shifted = shifted_controls(holdout_frame, holdout_signal, config)
    holdout_random = random_controls(holdout_frame, holdout_signal, config)
    random_p90 = random.get("avg_pnl_bps", {}).get("p90")
    holdout_random_p90 = holdout_random.get("avg_pnl_bps", {}).get("p90")
    return {
        "primary_fixed_horizon": PRIMARY_FIXED_HORIZON,
        "real": real,
        "shifted_controls": shifted,
        "random_controls": random,
        "status": {
            "beats_all_shifted": all(
                value.get("total_pnl_bps") is None or real["total_pnl_bps"] is None or real["total_pnl_bps"] > value["total_pnl_bps"]
                for value in shifted.values()
            ),
            "beats_random_p90_mean": bool(real["avg_pnl_bps"] is not None and random_p90 is not None and real["avg_pnl_bps"] > random_p90),
        },
        "holdout_last_30pct": {
            "real": holdout_real,
            "shifted_controls": holdout_shifted,
            "random_controls": holdout_random,
            "beats_random_p90_mean": bool(
                holdout_real["avg_pnl_bps"] is not None
                and holdout_random_p90 is not None
                and holdout_real["avg_pnl_bps"] > holdout_random_p90
            ),
        },
    }


def _asset_result(symbol: str, frame: pd.DataFrame, holdout_start: pd.Timestamp) -> dict[str, Any]:
    setup, signal = _frozen_signal(frame)
    raw_events = event_index(frame, signal, INDEPENDENCE_BARS)
    independent_events = non_overlapping_event_index(frame, signal, INDEPENDENCE_BARS)
    ledger = _ledger(symbol, frame, setup, raw_events, independent_events)
    ready = {
        "large_flow_ready_ratio": float(frame.get("large_flow_ready", pd.Series(False, index=frame.index)).mean()),
        "bar_flow_ready_ratio": float(frame.get("bar_flow_ready", pd.Series(False, index=frame.index)).mean()),
        "peer_count_ge_2_ratio": float(pd.to_numeric(frame.get("peer_count", pd.Series(0, index=frame.index)), errors="coerce").ge(2).mean()),
    }
    return {
        "symbol": symbol,
        "rows": int(len(frame)),
        "start": frame.index.min(),
        "end": frame.index.max(),
        "readiness": ready,
        "raw_event_count": int(len(raw_events)),
        "independent_48h_event_count": int(len(independent_events)),
        "event_ledger": ledger,
        "edge_life": _fixed_horizon_diagnostics(frame, independent_events),
        "triple_barrier": _barrier_surface(frame, independent_events),
        "controls": _controls(frame, independent_events, holdout_start),
        "holdout_event_count": int((independent_events >= holdout_start).sum()),
    }


def _pooled_fixed_stats(
    assets: dict[str, pd.DataFrame],
    events: dict[str, pd.Index],
    *,
    horizon: int,
    cost: float,
) -> dict[str, Any]:
    values: list[float] = []
    config = EventStudyConfig(horizon=horizon, side="LONG", fixed_cost_bps=cost, cost_model="fixed20")
    for symbol, frame in assets.items():
        values.extend(pnl_for_events(frame, events.get(symbol, pd.Index([])), config).tolist())
    return summarize_pnl(np.asarray(values, dtype=float))


def _pooled_edge_life(assets: dict[str, pd.DataFrame], events: dict[str, pd.Index]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for horizon in EDGE_HORIZONS:
        gross_values: list[float] = []
        mfe_values: list[float] = []
        mae_values: list[float] = []
        for symbol, frame in assets.items():
            gross, mfe, mae = _path_observations(frame, events.get(symbol, pd.Index([])), horizon)
            gross_values.extend(gross.tolist())
            mfe_values.extend(mfe.tolist())
            mae_values.extend(mae.tolist())
        gross_array = np.asarray(gross_values, dtype=float)
        mfe_array = np.asarray(mfe_values, dtype=float)
        mae_array = np.asarray(mae_values, dtype=float)
        out[str(horizon)] = {
            "trades": int(len(gross_array)),
            "mfe_bps": float(mfe_array.mean()) if len(mfe_array) else None,
            "mae_bps": float(mae_array.mean()) if len(mae_array) else None,
            "mfe_mae_ratio": float(mfe_array.mean() / mae_array.mean()) if len(mfe_array) and mae_array.mean() > 0 else None,
            "costs": {str(int(cost)): summarize_pnl(gross_array - cost) if len(gross_array) else summarize_pnl(np.array([])) for cost in COST_BANDS_BPS},
        }
    return out


def _pooled_controls(
    assets: dict[str, pd.DataFrame],
    events: dict[str, pd.Index],
    holdout_start: pd.Timestamp,
) -> dict[str, Any]:
    config = _primary_config()
    real = _pooled_fixed_stats(assets, events, horizon=PRIMARY_FIXED_HORIZON, cost=20.0)
    shifted: dict[str, Any] = {}
    for shift in DEFAULT_SHIFT_BARS:
        values: list[float] = []
        for symbol, frame in assets.items():
            signal = _control_signal(frame, events.get(symbol, pd.Index([]))).shift(shift).fillna(False)
            shifted_events = event_index(frame, signal, PRIMARY_FIXED_HORIZON)
            values.extend(pnl_for_events(frame, shifted_events, config).tolist())
        shifted[str(shift)] = summarize_pnl(np.asarray(values, dtype=float))

    holdout_events = {symbol: idx[idx >= holdout_start] for symbol, idx in events.items()}
    holdout_real = _pooled_fixed_stats(assets, holdout_events, horizon=PRIMARY_FIXED_HORIZON, cost=20.0)

    def matched_random_null(
        selected_assets: dict[str, pd.DataFrame],
        selected_events: dict[str, pd.Index],
        seed: int,
    ) -> dict[str, Any]:
        """Preserve per-symbol counts and eligible rows for a pooled null."""

        rng = np.random.default_rng(seed)
        eligible_by_symbol: dict[str, np.ndarray] = {}
        counts_by_symbol: dict[str, int] = {}
        for symbol, frame in selected_assets.items():
            eligible = event_index(
                frame,
                pd.Series(True, index=frame.index),
                PRIMARY_FIXED_HORIZON,
            )
            eligible_by_symbol[symbol] = pnl_for_events(frame, eligible, config)
            counts_by_symbol[symbol] = len(selected_events.get(symbol, pd.Index([])))

        totals: list[float] = []
        avgs: list[float] = []
        for _ in range(RANDOM_RUNS):
            sampled: list[float] = []
            for symbol, eligible_pnl in eligible_by_symbol.items():
                count = min(counts_by_symbol[symbol], len(eligible_pnl))
                if count:
                    sampled.extend(rng.choice(eligible_pnl, size=count, replace=False).tolist())
            values = np.asarray(sampled, dtype=float)
            if len(values):
                totals.append(float(values.sum()))
                avgs.append(float(values.mean()))
        return {
            "runs": len(totals),
            "same_trade_count": int(sum(counts_by_symbol.values())),
            "total_pnl_bps": {
                "p10": float(np.quantile(totals, 0.10)) if totals else None,
                "p50": float(np.quantile(totals, 0.50)) if totals else None,
                "p90": float(np.quantile(totals, 0.90)) if totals else None,
            },
            "avg_pnl_bps": {
                "p10": float(np.quantile(avgs, 0.10)) if avgs else None,
                "p50": float(np.quantile(avgs, 0.50)) if avgs else None,
                "p90": float(np.quantile(avgs, 0.90)) if avgs else None,
            },
        }

    full_null = matched_random_null(assets, events, RANDOM_SEED)
    holdout_assets = {
        symbol: frame.loc[frame.index >= holdout_start]
        for symbol, frame in assets.items()
    }
    holdout_shifted: dict[str, Any] = {}
    for shift in DEFAULT_SHIFT_BARS:
        values: list[float] = []
        for symbol, frame in holdout_assets.items():
            signal = _control_signal(frame, holdout_events.get(symbol, pd.Index([]))).shift(shift).fillna(False)
            shifted_events = event_index(frame, signal, PRIMARY_FIXED_HORIZON)
            values.extend(pnl_for_events(frame, shifted_events, config).tolist())
        holdout_shifted[str(shift)] = summarize_pnl(np.asarray(values, dtype=float))
    holdout_null = matched_random_null(holdout_assets, holdout_events, RANDOM_SEED + 1)
    holdout_random_p90 = holdout_null["avg_pnl_bps"]["p90"]
    return {
        "real": real,
        "shifted_controls": shifted,
        "matched_random_null": full_null,
        "holdout_last_30pct": {
            "real": holdout_real,
            "shifted_controls": holdout_shifted,
            "matched_random_null": holdout_null,
            "beats_random_p90_mean": bool(
                holdout_real["avg_pnl_bps"] is not None
                and holdout_random_p90 is not None
                and holdout_real["avg_pnl_bps"] > holdout_random_p90
            ),
        },
    }


def _leave_one_out(assets: dict[str, pd.DataFrame], events: dict[str, pd.Index]) -> dict[str, Any]:
    return {
        f"without_{excluded}": _pooled_fixed_stats(
            {symbol: frame for symbol, frame in assets.items() if symbol != excluded},
            {symbol: index for symbol, index in events.items() if symbol != excluded},
            horizon=PRIMARY_FIXED_HORIZON,
            cost=20.0,
        )
        for excluded in assets
    }


def _control_superiority(controls: dict[str, Any]) -> dict[str, Any]:
    real = controls["real"]
    shifted = controls["shifted_controls"]
    real_total = real.get("total_pnl_bps")
    return {
        "beats_all_shifted_by_total_pnl": bool(
            real_total is not None
            and all(
                value.get("total_pnl_bps") is None
                or real_total > value["total_pnl_bps"]
                for value in shifted.values()
            )
        ),
        "beats_all_shifted_by_profit_factor": bool(
            real.get("profit_factor") is not None
            and all(
                value.get("profit_factor") is None
                or real["profit_factor"] > value["profit_factor"]
                for value in shifted.values()
            )
        ),
    }


def build_report(
    *,
    data_dir: str | Path = "data/historical",
    micro_dir: str | Path = "data/microstructure",
    futures_dir: str | Path = "data/futures_context",
) -> dict[str, Any]:
    frames, window = _load_frames(data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    if set(frames) != set(SYMBOLS):
        missing = sorted(set(SYMBOLS) - set(frames))
        raise RuntimeError(f"common universe incomplete; missing={missing}")
    holdout_start = pd.Timestamp(window["start"]) + (pd.Timestamp(window["end"]) - pd.Timestamp(window["start"])) * 0.70
    assets = {symbol: _asset_result(symbol, frames[symbol], holdout_start) for symbol in SYMBOLS}
    independent_events = {
        symbol: pd.DatetimeIndex([row["decision_timestamp"] for row in result["event_ledger"] if row["independent_48h_event"]])
        for symbol, result in assets.items()
    }
    pooled_primary = _pooled_fixed_stats(assets=frames, events=independent_events, horizon=PRIMARY_FIXED_HORIZON, cost=20.0)
    pooled = {
        "raw_event_count": int(sum(item["raw_event_count"] for item in assets.values())),
        "independent_48h_event_count": int(sum(item["independent_48h_event_count"] for item in assets.values())),
        "primary_fixed_horizon_16_20bps": pooled_primary,
        "edge_life": _pooled_edge_life(frames, independent_events),
        "controls": _pooled_controls(frames, independent_events, holdout_start),
        "leave_one_out": _leave_one_out(frames, independent_events),
        "holdout_start": holdout_start,
    }
    pooled_holdout = pooled["controls"]["holdout_last_30pct"]["real"]
    null_p90 = pooled["controls"]["holdout_last_30pct"]["matched_random_null"]["avg_pnl_bps"]["p90"]
    pooled["control_superiority"] = _control_superiority(pooled["controls"])
    pooled["holdout_control_superiority"] = _control_superiority(pooled["controls"]["holdout_last_30pct"])
    per_symbol_pf = {
        symbol: assets[symbol]["controls"]["real"].get("profit_factor")
        for symbol in SYMBOLS
    }
    leave_one_out_pf = {
        name: result.get("profit_factor")
        for name, result in pooled["leave_one_out"].items()
    }
    pooled["gate_check"] = {
        "minimum_independent_events_reached": pooled["independent_48h_event_count"] >= 80,
        "cost_adjusted_pf_reached": pooled_primary.get("profit_factor") is not None and pooled_primary["profit_factor"] >= 1.20,
        "holdout_positive": pooled_holdout.get("total_pnl_bps") is not None and pooled_holdout["total_pnl_bps"] > 0,
        "holdout_beats_null_p90": pooled_holdout.get("avg_pnl_bps") is not None and null_p90 is not None and pooled_holdout["avg_pnl_bps"] > null_p90,
        "full_window_beats_shifted_controls": pooled["control_superiority"]["beats_all_shifted_by_total_pnl"],
        "holdout_beats_shifted_controls": pooled["holdout_control_superiority"]["beats_all_shifted_by_total_pnl"],
        "at_least_two_symbols_pf_ge_1_20": sum(
            value is not None and value >= 1.20 for value in per_symbol_pf.values()
        ) >= 2,
        "not_single_symbol_dominated": all(
            value is not None and value >= 1.20 for value in leave_one_out_pf.values()
        ),
    }
    if pooled["independent_48h_event_count"] < 80:
        pooled["gate_check"]["status"] = "DIAGNOSTIC_CONTINUE"
    else:
        required = (
            pooled["gate_check"]["cost_adjusted_pf_reached"]
            and pooled["gate_check"]["holdout_positive"]
            and pooled["gate_check"]["holdout_beats_null_p90"]
            and pooled["gate_check"]["full_window_beats_shifted_controls"]
            and pooled["gate_check"]["holdout_beats_shifted_controls"]
            and pooled["gate_check"]["at_least_two_symbols_pf_ge_1_20"]
            and pooled["gate_check"]["not_single_symbol_dominated"]
        )
        pooled["gate_check"]["status"] = "RESEARCH_MORE" if required else "KILL"
    pooled["gate_check"]["failed_gates"] = [
        name for name, passed in pooled["gate_check"].items()
        if name not in {"status", "failed_gates"} and passed is False
    ]
    return {
        "schema_version": "balance_absorption_edge_life_lab_v1",
        "report": "BALANCE_LOWER_SELL_ABSORPTION_EDGE_LIFE_1H",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "protocol": json.loads(PROTOCOL_PATH.read_text(encoding="utf-8")),
        "universe": {
            "symbols": list(SYMBOLS),
            "timeframe": TIMEFRAME,
            "window": window,
            "holdout_start": holdout_start,
        },
        "provenance": _provenance(frames),
        "assets": assets,
        "pooled": pooled,
        "summary": {
            "per_symbol_independent_events": {symbol: assets[symbol]["independent_48h_event_count"] for symbol in SYMBOLS},
            "per_symbol_primary_pf_20bps": {
                symbol: assets[symbol]["controls"]["real"].get("profit_factor") for symbol in SYMBOLS
            },
            "pooled_primary_pf_20bps": pooled_primary.get("profit_factor"),
            "pooled_primary_total_pnl_bps": pooled_primary.get("total_pnl_bps"),
            "holdout_total_pnl_bps": pooled_holdout.get("total_pnl_bps"),
            "holdout_null_p90_avg_bps": null_p90,
            "gate_status": pooled["gate_check"]["status"],
            "failed_gates": pooled["gate_check"]["failed_gates"],
            "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/balance_absorption_edge_life_1h_730d_v1.json")
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--micro-dir", default="data/microstructure")
    parser.add_argument("--futures-dir", default="data/futures_context")
    args = parser.parse_args()
    report = build_report(data_dir=args.data_dir, micro_dir=args.micro_dir, futures_dir=args.futures_dir)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    summary = report["summary"]
    print(
        f"{report['report']} | independent={report['pooled']['independent_48h_event_count']} "
        f"PF20={summary['pooled_primary_pf_20bps']} holdout={summary['holdout_total_pnl_bps']} "
        f"status={summary['gate_status']}"
    )
    for symbol, result in report["assets"].items():
        print(
            f"{symbol}: raw={result['raw_event_count']} independent={result['independent_48h_event_count']} "
            f"PF20={result['controls']['real']['profit_factor']} "
            f"holdout={result['controls']['holdout_last_30pct']['real']['total_pnl_bps']}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
