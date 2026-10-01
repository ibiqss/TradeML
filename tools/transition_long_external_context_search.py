# -*- coding: utf-8 -*-
"""Research-only TRANSITION LONG search using independent market context.

This lab is deliberately separate from the rejected long-horizon breakout
probe.  It tests whether spot participation and stable order-book support can
lower downside risk while retaining a causal transition continuation setup.
Liquidation labels are tested in a separately scoped branch because the
historical COIN-M liquidation archive currently ends in October 2024.

No strategy candidate, shadow bundle, live config, or runtime state is written.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.orderbook_context_features import add_liquidation_teacher_labels, add_orderbook_context  # noqa: E402
from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)
from tools.transition_episode_long_search import (  # noqa: E402
    _episode_positions,
    _episodes,
    _load_frames,
    _prepare,
    _returns,
    _non_overlapping_positions,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
BASE_SCOPE_DAYS = 940
LIQ_SCOPE_DAYS = 270
WINDOWS = (6, 12, 24)
HORIZONS = (48, 96, 144, 192, 288, 432)
STRESS_EXTRA_BPS = 40.0


def _as_index(frame: pd.DataFrame, column: str = "timestamp") -> pd.DataFrame:
    value = frame.copy()
    if column in value.columns:
        idx = pd.to_datetime(value.pop(column), errors="coerce", utc=True)
    else:
        idx = pd.to_datetime(value.index, errors="coerce", utc=True)
    value.index = idx
    value = value[~value.index.isna()]
    value.index = value.index.tz_convert("UTC").tz_localize(None)
    return value[~value.index.duplicated(keep="last")].sort_index()


def _join_spot(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    path = ROOT / "data" / "spot_historical" / f"{symbol}USDT_1h.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    spot = _as_index(pd.read_parquet(path))
    value = frame.copy()
    spot_close = pd.to_numeric(spot["close"], errors="coerce").rename("spot_close")
    spot_quote = pd.to_numeric(spot.get("quote_volume"), errors="coerce")
    spot_taker = pd.to_numeric(spot.get("taker_buy_quote_volume"), errors="coerce")
    value = value.join(spot_close, how="left")
    value["spot_taker_buy_ratio"] = (spot_taker / spot_quote.replace(0.0, np.nan)).reindex(value.index)
    value["basis_bps"] = (value["close"] / value["spot_close"] - 1.0) * 10000.0
    value["basis_change6"] = value["basis_bps"].diff(6)
    value["spot_return6"] = value["spot_close"].pct_change(6)
    value["futures_return6"] = value["close"].pct_change(6)
    value["spot_lead6_bps"] = (value["spot_return6"] - value["futures_return6"]) * 10000.0
    value["spot_basis_ready"] = value[["spot_close", "basis_bps", "spot_taker_buy_ratio"]].notna().all(axis=1)
    value.attrs["spot_source"] = str(path)
    return value


def _join_context(symbol: str, base: pd.DataFrame, *, liquidation: bool) -> pd.DataFrame:
    regime_table = base.attrs.get("_contract_regime_table")
    value = _prepare(base)
    # The canonical loader keeps UTC-aware indexes while the external parquet
    # context helpers normalize to UTC-naive hourly stamps.  Normalize before
    # joining; otherwise pandas rejects a tz-aware/naive index mix.
    attrs = dict(value.attrs)
    value = _as_index(value)
    value.attrs.update(attrs)
    value = _join_spot(value, symbol)
    value = add_orderbook_context(value, symbol, context_dir=ROOT / "data" / "orderbook_context")
    value["depth_imbalance"] = pd.to_numeric(value["book_near_imbalance"], errors="coerce")
    value["book_support"] = (
        value["book_near_imbalance"].ge(0.0)
        & value["book_bid_replenishment"].ge(0.0)
        & value["book_bid_depletion"].ge(-0.05)
    )
    value["book_recovery"] = (
        value["book_near_imbalance"].ge(0.0)
        & value["book_depth_recovery_delta"].ge(0.0)
    )
    if liquidation:
        value = add_liquidation_teacher_labels(
            value,
            symbol,
            context_dir=ROOT / "data" / "liquidation_labels",
        )
        liq_total = pd.to_numeric(value["liquidation_total_usd"], errors="coerce")
        quote = pd.to_numeric(value["quote_volume"], errors="coerce")
        value["liq_intensity"] = liq_total / quote.replace(0.0, np.nan)
        mean = value["liq_intensity"].shift(1).rolling(120, min_periods=48).mean()
        std = value["liq_intensity"].shift(1).rolling(120, min_periods=48).std()
        value["liq_intensity_z"] = (value["liq_intensity"] - mean) / std.replace(0.0, np.nan)
        short_liq = pd.to_numeric(value["short_liquidation_usd"], errors="coerce")
        long_liq = pd.to_numeric(value["long_liquidation_usd"], errors="coerce")
        value["short_liq_share"] = short_liq / (short_liq + long_liq).replace(0.0, np.nan)
        value["liq_support"] = (
            value["liquidation_teacher_available"].fillna(False)
            & value["short_liq_share"].ge(0.50)
            & value["liq_intensity_z"].ge(0.50)
        )
    else:
        value["liquidation_teacher_available"] = False
        value["liq_support"] = False
    # Joins rebuild the DataFrame and may drop attrs; restore the frozen
    # classifier table so context cannot relabel the transition universe.
    if isinstance(regime_table, pd.DataFrame):
        source_table = regime_table.copy()
        source_table.index = pd.to_datetime(source_table.index, utc=True).tz_localize(None)
        table = source_table.reindex(value.index).copy()
        # ``evaluate_experiment`` normalizes frames to UTC-aware indexes before
        # comparing the cached table.  Keep the cache on the same index so it
        # is actually used (and pandas never tries to compare a DataFrame attr).
        table.index = pd.to_datetime(table.index, utc=True)
        value.attrs["_contract_regime_table"] = table
    value.attrs["symbol"] = symbol
    value.attrs["timeframe"] = "1h"
    # Return to the canonical loader's UTC-aware index after the external
    # helpers have joined their UTC-naive parquet indexes.  Episode and
    # evaluator reindexing then remains exact and causal.
    value.index = pd.to_datetime(value.index, utc=True)
    if isinstance(value.attrs.get("_contract_regime_table"), pd.DataFrame):
        value.attrs["_contract_regime_table"].index = pd.to_datetime(
            value.attrs["_contract_regime_table"].index, utc=True
        )
    return value.replace([np.inf, -np.inf], np.nan)


def _base_setup(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["breakout"]
        & frame["expansion"]
        & frame["support"]
        & frame["sponsorship"]
        & frame["peer_basket_return_24"].ge(0.0)
    )


def _families(frame: pd.DataFrame, *, liquidation: bool) -> dict[str, pd.Series]:
    base = _base_setup(frame)
    spot = frame["spot_basis_ready"]
    book = frame["book_support"]
    return {
        "transition_breakout_spot_taker": base & spot & frame["spot_taker_buy_ratio"].ge(0.50),
        "transition_breakout_spot_lead": base & spot & frame["spot_lead6_bps"].ge(0.0),
        "transition_breakout_basis_not_hot": base & spot & frame["basis_bps"].le(15.0),
        "transition_breakout_book_support": base & book,
        "transition_breakout_book_recovery": base & frame["book_recovery"],
        "transition_breakout_spot_book": base & spot & frame["spot_taker_buy_ratio"].ge(0.50) & book,
        "transition_breakout_two_of_three": base & (
            spot.astype(int).mul(frame["spot_taker_buy_ratio"].ge(0.50).astype(int))
            + book.astype(int)
            + frame["liq_support"].astype(int)
            >= (2 if liquidation else 1)
        ),
        **({"transition_breakout_liquidation_support": base & frame["liq_support"]} if liquidation else {}),
    }


def _episode_signal(frame: pd.DataFrame, condition: pd.Series, window: int, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    positions = [p for p in _episode_positions(frame, condition, int(window)) if start <= frame.index[p] <= end]
    signal = pd.Series(False, index=frame.index)
    if positions:
        signal.iloc[np.asarray(positions, dtype=int)] = True
    return signal


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(days))
    trimmed: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        value = frame.loc[(frame.index >= start) & (frame.index <= end)].copy()
        regime = frame.attrs.get("_contract_regime_table")
        if isinstance(regime, pd.DataFrame):
            source_table = regime.copy()
            source_table.index = pd.to_datetime(source_table.index, utc=True)
            table = source_table.reindex(value.index).copy()
            table.index = pd.to_datetime(table.index, utc=True)
            value.attrs["_contract_regime_table"] = table
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = "1h"
        trimmed[symbol] = value
    frames.clear()
    frames.update(trimmed)
    return start, end


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_external_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=STRESS_EXTRA_BPS,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding", "orderbook", "spot_basis"),
        entry_latency_bars=0,
    )


def _fast_stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trade_count": 0, "net_return_bps": 0.0, "pf": None, "max_dd_bps": 0.0}
    wins, losses = values[values > 0.0], values[values < 0.0]
    equity = np.cumsum(values)
    return {
        "trade_count": int(len(values)),
        "net_return_bps": float(values.sum()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
        "max_dd_bps": float((np.maximum.accumulate(equity) - equity).max()),
        "positive_trades": int((values > 0).sum()),
        "negative_trades": int((values < 0).sum()),
    }


def _fast_run(frames: dict[str, pd.DataFrame], start: pd.Timestamp, end: pd.Timestamp, *, liquidation: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    names = sorted(set.intersection(*[set(_families(frame, liquidation=liquidation)) for frame in frames.values()]))
    for mechanism in names:
        for window in WINDOWS:
            for horizon in HORIZONS:
                pooled: list[tuple[pd.Timestamp, float]] = []
                for symbol, frame in frames.items():
                    cond = _families(frame, liquidation=liquidation)[mechanism]
                    raw = [p for p in _episode_positions(frame, cond, window) if start <= frame.index[p] <= end]
                    positions = _non_overlapping_positions(raw, horizon)
                    values, times = _returns(frame, positions, horizon, 20.0)
                    pooled.extend((pd.Timestamp(t), float(v)) for t, v in zip(times, values))
                pooled.sort(key=lambda item: item[0])
                vals = np.asarray([v for _, v in pooled], dtype=float)
                times = pd.DatetimeIndex([t for t, _ in pooled]) if pooled else pd.DatetimeIndex([])
                hold_start = end - (end - start) * 0.30
                recent_start = end - pd.Timedelta(days=120)
                rows.append({
                    "mechanism": mechanism,
                    "window_bars": int(window),
                    "horizon_bars": int(horizon),
                    "full": _fast_stats(vals),
                    "holdout": _fast_stats(vals[times >= hold_start] if len(vals) else vals),
                    "recent_120d": _fast_stats(vals[times >= recent_start] if len(vals) else vals),
                    "stress": _fast_stats(vals - 40.0),
                })
    return sorted(rows, key=lambda row: (float(row["full"]["net_return_bps"]), -float(row["full"]["max_dd_bps"])), reverse=True)


def _coverage(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    return {
        symbol: {
            "rows": int(len(frame)),
            "start": frame.index.min().isoformat() if len(frame) else None,
            "end": frame.index.max().isoformat() if len(frame) else None,
            "spot_ready_pct": float(frame["spot_basis_ready"].mean() * 100.0),
            "book_ready_pct": float(frame["book_depth_context_ready"].mean() * 100.0),
            "liquidation_available_start": frame.index[frame["liquidation_teacher_available"]].min().isoformat() if frame["liquidation_teacher_available"].any() else None,
            "liquidation_available_end": frame.index[frame["liquidation_teacher_available"]].max().isoformat() if frame["liquidation_teacher_available"].any() else None,
        }
        for symbol, frame in frames.items()
    }


def run(*, scope_days: int = BASE_SCOPE_DAYS, liquidation: bool = False, random_runs: int = 100) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {symbol: _join_context(symbol, raw[symbol], liquidation=liquidation) for symbol in SYMBOLS}
    if liquidation:
        available_ends = [frame.index[frame["liquidation_teacher_available"]].max() for frame in frames.values()]
        end = min(available_ends)
        start = end - pd.Timedelta(days=int(scope_days))
        # Filter explicitly to the teacher-label window; no zero-filled labels
        # outside their documented archive are admitted to a liquidation run.
        frames = {
            symbol: frame.loc[(frame.index >= start) & (frame.index <= end)].copy()
            for symbol, frame in frames.items()
        }
        for symbol, frame in frames.items():
            table = frame.attrs.get("_contract_regime_table")
            if isinstance(table, pd.DataFrame):
                frame.attrs["_contract_regime_table"] = table.reindex(frame.index)
        scope_start, scope_end = start, end
    else:
        scope_start, scope_end = _scope(frames, scope_days)
    coverage = _coverage(frames)
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"spot_source": f.attrs.get("spot_source"), "book_ready": int(f["book_depth_context_ready"].sum()), "liq_available": int(f["liquidation_teacher_available"].sum())} for s, f in frames.items()})
    all_rows: list[dict[str, Any]] = []
    mechanism_names = sorted(set.intersection(*[set(_families(frame, liquidation=liquidation)) for frame in frames.values()]))
    for mechanism in mechanism_names:
        for window in WINDOWS:
            for horizon in HORIZONS:
                signals = {symbol: _episode_signal(frame, _families(frame, liquidation=liquidation)[mechanism], window, scope_start, scope_end) for symbol, frame in frames.items()}
                spec = ExperimentSpec(
                    experiment_id=f"transition_external_{mechanism}_w{window}_h{horizon}",
                    candidate_id="TRANSITION_LONG_EXTERNAL_CONTEXT_RESEARCH",
                    candidate_version="transition_external_context_v1",
                    sleeve="transition_long_research",
                    side="LONG",
                    timeframe="1h",
                    regime_id=REGIME,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=data_snapshot,
                    context_snapshot_id=context_snapshot,
                    holdout_days=max(1, int(round((scope_end - scope_start).days * 0.30))),
                    random_runs=max(20, int(random_runs)),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["research_mechanism"] = {
                    "mechanism": mechanism,
                    "window_bars": int(window),
                    "horizon_bars": int(horizon),
                    "liquidation_branch": bool(liquidation),
                    "scope_start": scope_start.isoformat(),
                    "scope_end": scope_end.isoformat(),
                    "selection": "pre_registered transition breakout with independent spot/orderbook context",
                    "target_net_bps": 70000.0,
                    "target_is_not_acceptance_gate": True,
                }
                all_rows.append(result)
    all_rows.sort(key=lambda row: (float(row.get("pooled", {}).get("full", {}).get("net_return_bps", 0.0)), -float(row.get("pooled", {}).get("full", {}).get("max_dd_bps", 1e18))), reverse=True)
    return {
        "schema_version": "transition_long_external_context_search_v1",
        "report": "TRANSITION_LONG_EXTERNAL_CONTEXT_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": scope_start.isoformat(), "end": scope_end.isoformat(), "liquidation_branch": bool(liquidation)},
        "context_coverage": coverage,
        "selection_policy": {"families": mechanism_names, "windows": list(WINDOWS), "horizons": list(HORIZONS), "episode_policy": "first confirmation per transition episode", "no_holdout_selection": True, "max_dd_is_risk_filter_not_target": True},
        "results": all_rows,
        "data_snapshot_id": data_snapshot,
        "context_snapshot_id": context_snapshot,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=BASE_SCOPE_DAYS)
    parser.add_argument("--liquidation", action="store_true")
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--fast", action="store_true", help="Skip canonical controls and emit a descriptive shortlist only.")
    parser.add_argument("--save", default=None)
    args = parser.parse_args()
    scope_days = int(args.scope_days if not args.liquidation else min(args.scope_days, LIQ_SCOPE_DAYS))
    if args.fast:
        raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
        frames = {symbol: _join_context(symbol, raw[symbol], liquidation=bool(args.liquidation)) for symbol in SYMBOLS}
        if args.liquidation:
            end = min(frame.index[frame["liquidation_teacher_available"]].max() for frame in frames.values())
            start = end - pd.Timedelta(days=scope_days)
            frames = {symbol: frame.loc[(frame.index >= start) & (frame.index <= end)].copy() for symbol, frame in frames.items()}
        else:
            start, end = _scope(frames, scope_days)
        report = {"schema_version": "transition_long_external_context_fast_v1", "report": "TRANSITION_LONG_EXTERNAL_CONTEXT_FAST_SCREEN", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "regime": REGIME, "side": "LONG", "scope": {"scope_days": scope_days, "start": start.isoformat(), "end": end.isoformat(), "liquidation_branch": bool(args.liquidation)}, "context_coverage": _coverage(frames), "selection_policy": {"fast_screen_only": True, "note": "Descriptive shortlist; canonical controls are required for any candidate decision."}, "results": _fast_run(frames, start, end, liquidation=bool(args.liquidation))}
    else:
        report = run(scope_days=scope_days, liquidation=bool(args.liquidation), random_runs=int(args.random_runs))
    target = Path(args.save or ("analysis/reports/transition_long_external_context_liquidation_20260902.json" if args.liquidation else "analysis/reports/transition_long_external_context_940d_20260902.json"))
    save_report(report, target)
    print(f"Saved: {target} results={len(report['results'])} scope={report['scope']}")
    for row in report["results"][:20]:
        full = row.get("pooled", {}).get("full", {})
        if not full:
            full = row.get("full", {})
        hold = row.get("pooled", {}).get("holdout", {})
        if not hold:
            hold = row.get("holdout", {})
        meta = row.get("research_mechanism", {"mechanism": row.get("mechanism"), "window_bars": row.get("window_bars"), "horizon_bars": row.get("horizon_bars")})
        print(meta["mechanism"], "w", meta["window_bars"], "h", meta["horizon_bars"], "n", full.get("trade_count"), "net", round(float(full.get("net_return_bps") or 0.0), 1), "pf", full.get("pf"), "dd", round(float(full.get("max_dd_bps") or 0.0), 1), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), "fails", row.get("hard_failures"), flush=True)


if __name__ == "__main__":
    main()
