# -*- coding: utf-8 -*-
"""Frozen 1h edge-life diagnostic for buy acceptance in a sideways shock.

This is a research-only diagnostic.  It consumes one already declared event
definition from ``regime_mechanism_search`` and measures event coverage,
independent-event paths, MFE/MAE, triple barriers, shifted timing and random
controls.  It never creates a blueprint, candidate, registry entry, shadow
bundle or order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    non_overlapping_event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.regime_mechanism_search import (  # noqa: E402
    _hypotheses,
    _load_frames,
)


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "analysis" / "strategy_factory" / "protocols" / "buy_acceptance_breakout_sideways_shock_1h_730d_v1.json"
SYMBOLS = ("BTC", "ETH", "SOL")
FAMILY = "buy_acceptance_breakout_long"
REGIME = "SIDEWAYS_SHOCK"
SCOPE_DAYS = 730
INDEPENDENCE_BARS = 48
EDGE_HORIZONS = (1, 2, 4, 8, 12, 16, 24, 32, 48)
BARRIER_UPPER_ATR = (0.5, 1.0, 1.5, 2.0)
BARRIER_LOWER_ATR = (0.5, 1.0, 1.5, 2.0)
BARRIER_TIMES = (8, 16, 24, 32, 48)
PRIMARY_BARRIER = (1.0, 1.0, 16)
COST_BANDS_BPS = (0.0, 20.0, 30.0)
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
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _protocol_hash() -> str | None:
    return _sha256(PROTOCOL_PATH)


def _load_common_frames() -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp]:
    frames = _load_frames(
        SYMBOLS,
        ROOT / "data" / "historical",
        ROOT / "data" / "microstructure",
        ROOT / "data" / "futures_context",
        allow_derived_oi=False,
    )
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=SCOPE_DAYS)
    for frame in frames.values():
        regime_table = frame.attrs["_contract_regime_table"].copy()
        regime_table.loc[regime_table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = regime_table
    return frames, scope_start, scope_end


def _frozen_hypothesis():
    matches = [item for item in _hypotheses() if item.family == FAMILY and item.regime == REGIME]
    if len(matches) != 1:
        raise RuntimeError(f"expected one frozen hypothesis, found {len(matches)}")
    return matches[0]


def _signal(frame: pd.DataFrame, hypothesis: Any, scope_start: pd.Timestamp) -> pd.Series:
    regime_table = frame.attrs["_contract_regime_table"]
    signal = hypothesis.signal_fn(frame).fillna(False).astype(bool)
    signal &= frame.index >= scope_start
    signal &= regime_table["regime_id"].eq(REGIME)
    return signal.fillna(False).astype(bool)


def _generic_continuation_signal(frame: pd.DataFrame) -> pd.Series:
    """Rebuild the existing alpha-lab continuation control causally.

    This is an overlap control, not a rescue feature.  It asks whether the
    frozen buy-acceptance events are merely a subset of the old generic
    breakout-continuation lineage.
    """

    close = pd.to_numeric(frame["close"], errors="coerce")
    open_price = pd.to_numeric(frame["open"], errors="coerce")
    range_size = pd.to_numeric(frame["range"], errors="coerce").replace(0.0, np.nan)
    body_to_range = (close - open_price).abs() / range_size
    ema50 = close.ewm(span=50, adjust=False, min_periods=50).mean()
    slope = ema50.pct_change(12)
    distance = (close - pd.to_numeric(frame["high20_prev"], errors="coerce")) / pd.to_numeric(frame["atr14"], errors="coerce").replace(0.0, np.nan)
    return (
        (close > frame["high20_prev"])
        & (frame["close_location"] >= 0.60)
        & (body_to_range >= 0.50)
        & (frame["rvol20"] >= 1.10)
        & (slope >= 0.0)
        & distance.between(0.0, 1.50)
    ).fillna(False).astype(bool)


def _overlap(frame: pd.DataFrame, signal: pd.Series, generic: pd.Series) -> dict[str, Any]:
    candidate_events = set(event_index(frame, signal, max(EDGE_HORIZONS)))
    generic_events = set(event_index(frame, generic, max(EDGE_HORIZONS)))
    overlap = candidate_events.intersection(generic_events)
    return {
        "candidate_events": int(len(candidate_events)),
        "generic_events": int(len(generic_events)),
        "overlap_events": int(len(overlap)),
        "candidate_share_in_generic": float(len(overlap) / len(candidate_events)) if candidate_events else None,
        "generic_share_captured": float(len(overlap) / len(generic_events)) if generic_events else None,
        "interpretation": "SAME_GENERIC_CONTINUATION_LINEAGE" if candidate_events and len(overlap) / len(candidate_events) >= 0.90 else "INCREMENTAL_OR_PARTIAL_LINEAGE",
    }


def _position(frame: pd.DataFrame, timestamp: pd.Timestamp) -> int:
    value = frame.index.get_loc(timestamp)
    if isinstance(value, slice):
        return int(value.start)
    return int(value)


def _path_values(frame: pd.DataFrame, events: pd.Index, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gross: list[float] = []
    mfe: list[float] = []
    mae: list[float] = []
    for timestamp in events:
        event_pos = _position(frame, timestamp)
        entry_pos = event_pos + 1
        end_pos = entry_pos + horizon
        if end_pos > len(frame):
            continue
        entry = float(frame["open"].iloc[entry_pos])
        if not np.isfinite(entry) or entry <= 0:
            continue
        window = frame.iloc[entry_pos:end_pos]
        close = float(window["close"].iloc[-1])
        high = float(window["high"].max())
        low = float(window["low"].min())
        gross.append((close - entry) / entry * 10000.0)
        mfe.append(max(0.0, (high - entry) / entry * 10000.0))
        mae.append(max(0.0, (entry - low) / entry * 10000.0))
    return np.asarray(gross, dtype=float), np.asarray(mfe, dtype=float), np.asarray(mae, dtype=float)


def _path_summary(frame: pd.DataFrame, events: pd.Index, horizon: int) -> dict[str, Any]:
    gross, mfe, mae = _path_values(frame, events, horizon)
    result: dict[str, Any] = {
        "trades": int(len(gross)),
        "gross_mfe_bps": float(mfe.mean()) if len(mfe) else None,
        "gross_mfe_p50_bps": float(np.median(mfe)) if len(mfe) else None,
        "gross_mae_bps": float(mae.mean()) if len(mae) else None,
        "gross_mae_p50_bps": float(np.median(mae)) if len(mae) else None,
        "mfe_mae_ratio": float(mfe.mean() / mae.mean()) if len(mfe) and mae.mean() > 0 else None,
    }
    for cost in COST_BANDS_BPS:
        result[f"cost_{int(cost)}bps"] = summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.asarray([]))
    return result


def _barrier(frame: pd.DataFrame, event_timestamp: pd.Timestamp, upper_atr: float, lower_atr: float, time_bars: int) -> dict[str, Any]:
    event_pos = _position(frame, event_timestamp)
    entry_pos = event_pos + 1
    if entry_pos >= len(frame) or entry_pos + time_bars > len(frame):
        return {"outcome": "UNRESOLVED", "bars_held": None, "gross_pnl_bps": None}
    entry = float(frame["open"].iloc[entry_pos])
    atr = float(frame["atr14"].iloc[event_pos])
    if not np.isfinite(entry) or entry <= 0 or not np.isfinite(atr) or atr <= 0:
        return {"outcome": "UNRESOLVED", "bars_held": None, "gross_pnl_bps": None}
    upper = entry + upper_atr * atr
    lower = entry - lower_atr * atr
    for offset in range(time_bars):
        bar = frame.iloc[entry_pos + offset]
        hit_lower = float(bar["low"]) <= lower
        hit_upper = float(bar["high"]) >= upper
        if hit_lower:
            return {"outcome": "STOP", "bars_held": offset + 1, "gross_pnl_bps": (lower - entry) / entry * 10000.0}
        if hit_upper:
            return {"outcome": "TARGET", "bars_held": offset + 1, "gross_pnl_bps": (upper - entry) / entry * 10000.0}
    close = float(frame["close"].iloc[entry_pos + time_bars - 1])
    return {"outcome": "TIME", "bars_held": time_bars, "gross_pnl_bps": (close - entry) / entry * 10000.0}


def _barrier_summary(frame: pd.DataFrame, events: pd.Index, upper_atr: float, lower_atr: float, time_bars: int) -> dict[str, Any]:
    rows = [_barrier(frame, timestamp, upper_atr, lower_atr, time_bars) for timestamp in events]
    rows = [row for row in rows if row["gross_pnl_bps"] is not None]
    gross = np.asarray([float(row["gross_pnl_bps"]) for row in rows], dtype=float)
    outcomes = pd.Series([row["outcome"] for row in rows]).value_counts().to_dict()
    return {
        "upper_atr": upper_atr,
        "lower_atr": lower_atr,
        "time_bars": time_bars,
        "trades": int(len(gross)),
        "outcomes": outcomes,
        "mean_bars_held": float(np.mean([row["bars_held"] for row in rows])) if rows else None,
        "cost_0bps": summarize_pnl(gross) if len(gross) else summarize_pnl(np.asarray([])),
        "cost_20bps": summarize_pnl(gross - 20.0) if len(gross) else summarize_pnl(np.asarray([])),
        "cost_30bps": summarize_pnl(gross - 30.0) if len(gross) else summarize_pnl(np.asarray([])),
    }


def _controls(frame: pd.DataFrame, independent_signal: pd.Series) -> dict[str, Any]:
    config = EventStudyConfig(
        horizon=PRIMARY_BARRIER[2],
        side="LONG",
        cost_model="fixed20",
        fixed_cost_bps=20.0,
        random_runs=RANDOM_RUNS,
        random_seed=RANDOM_SEED,
        shift_bars=(-4, -2, -1, 1, 2, 4),
    )
    events = event_index(frame, independent_signal, config.horizon)
    real = summarize_pnl(pnl_for_events(frame, events, config))
    shifted = shifted_controls(frame, independent_signal, config)
    random = random_controls(frame, independent_signal, config)
    real_total = real.get("total_pnl_bps")
    shifted_competitors = [
        shift for shift, summary in shifted.items()
        if real_total is not None and summary.get("total_pnl_bps") is not None and summary["total_pnl_bps"] >= real_total
    ]
    random_p90 = (random.get("total_pnl_bps") or {}).get("p90")
    return {
        "real": real,
        "shifted": shifted,
        "shifted_competitors": shifted_competitors,
        "random": random,
        "random_total_p90_bps": random_p90,
        "real_beats_random_p90": bool(real_total is not None and random_p90 is not None and real_total > random_p90),
    }


def _ledger_rows(symbol: str, frame: pd.DataFrame, raw_events: pd.Index, independent_events: pd.Index) -> list[dict[str, Any]]:
    independent = set(independent_events)
    rows: list[dict[str, Any]] = []
    for timestamp in raw_events:
        event_pos = _position(frame, timestamp)
        entry_pos = event_pos + 1
        if entry_pos >= len(frame):
            continue
        row = {
            "symbol": symbol,
            "family": FAMILY,
            "regime": REGIME,
            "decision_timestamp": timestamp,
            "entry_timestamp": frame.index[entry_pos],
            "entry_price": float(frame["open"].iloc[entry_pos]),
            "independent_48h_event": timestamp in independent,
            "close": float(frame["close"].iloc[event_pos]),
            "high20_prev": float(frame["high20_prev"].iloc[event_pos]),
            "large_buy_quote_50k": float(frame["agg_large_buy_quote_50k"].iloc[event_pos]),
            "large_buy_p95_240": float(frame["large_buy_p95_240"].iloc[event_pos]),
            "range_expansion": float((frame["range"] / frame["range20_mean"]).iloc[event_pos]),
            "taker_buy_ratio": float(frame["taker_buy_ratio"].iloc[event_pos]),
            "close_location": float(frame["close_location"].iloc[event_pos]),
            "atr14": float(frame["atr14"].iloc[event_pos]),
            "definition_version": "buy_acceptance_breakout_sideways_shock_1h_730d_v1",
        }
        rows.append(row)
    return rows


def run_lab() -> dict[str, Any]:
    frames, scope_start, scope_end = _load_common_frames()
    hypothesis = _frozen_hypothesis()
    all_ledger: list[dict[str, Any]] = []
    per_symbol: dict[str, Any] = {}
    pooled_horizon_events: dict[int, list[tuple[pd.DataFrame, pd.Index]]] = {h: [] for h in EDGE_HORIZONS}
    pooled_barrier_events: list[tuple[pd.DataFrame, pd.Index]] = []

    for symbol, frame in frames.items():
        signal = _signal(frame, hypothesis, scope_start)
        generic_signal = _generic_continuation_signal(frame)
        raw_events = event_index(frame, signal, max(EDGE_HORIZONS))
        independent_events = non_overlapping_event_index(frame, signal, INDEPENDENCE_BARS)
        all_ledger.extend(_ledger_rows(symbol, frame, raw_events, independent_events))
        controls_signal = pd.Series(False, index=frame.index, dtype=bool)
        controls_signal.loc[independent_events] = True
        horizon_stats = {
            str(horizon): _path_summary(frame, independent_events, horizon)
            for horizon in EDGE_HORIZONS
        }
        barrier_grid = [
            _barrier_summary(frame, independent_events, upper, lower, time_bars)
            for upper in BARRIER_UPPER_ATR
            for lower in BARRIER_LOWER_ATR
            for time_bars in BARRIER_TIMES
        ]
        primary = _barrier_summary(frame, independent_events, *PRIMARY_BARRIER)
        per_symbol[symbol] = {
            "raw_events": int(len(raw_events)),
            "independent_events": int(len(independent_events)),
            "event_timestamps": [timestamp.isoformat() for timestamp in independent_events],
            "edge_life": horizon_stats,
            "triple_barrier_primary": primary,
            "triple_barrier_grid": barrier_grid,
            "controls": _controls(frame, controls_signal),
            "overlap_with_generic_continuation": _overlap(frame, signal, generic_signal),
            "oi_source": frame.attrs.get("oi_source", "unknown"),
            "data_rows": int(len(frame)),
            "data_start": frame.index.min().isoformat(),
            "data_end": frame.index.max().isoformat(),
        }

    pooled_edge_life: dict[str, Any] = {}
    pooled_primary_gross: list[float] = []
    pooled_primary_cost20: list[float] = []
    pooled_primary_cost30: list[float] = []
    pooled_outcomes: list[dict[str, Any]] = []
    for horizon in EDGE_HORIZONS:
        gross_parts: list[np.ndarray] = []
        mfe_parts: list[np.ndarray] = []
        mae_parts: list[np.ndarray] = []
        for symbol, frame in frames.items():
            signal = _signal(frame, hypothesis, scope_start)
            events = non_overlapping_event_index(frame, signal, INDEPENDENCE_BARS)
            gross, mfe, mae = _path_values(frame, events, horizon)
            gross_parts.append(gross)
            mfe_parts.append(mfe)
            mae_parts.append(mae)
        gross = np.concatenate(gross_parts) if gross_parts else np.asarray([])
        mfe = np.concatenate(mfe_parts) if mfe_parts else np.asarray([])
        mae = np.concatenate(mae_parts) if mae_parts else np.asarray([])
        pooled_edge_life[str(horizon)] = {
            "trades": int(len(gross)),
            "gross_mfe_bps": float(mfe.mean()) if len(mfe) else None,
            "gross_mae_bps": float(mae.mean()) if len(mae) else None,
            "mfe_mae_ratio": float(mfe.mean() / mae.mean()) if len(mfe) and mae.mean() > 0 else None,
            **{f"cost_{int(cost)}bps": summarize_pnl(gross - cost) if len(gross) else summarize_pnl(np.asarray([])) for cost in COST_BANDS_BPS},
        }

    for symbol, frame in frames.items():
        signal = _signal(frame, hypothesis, scope_start)
        events = non_overlapping_event_index(frame, signal, INDEPENDENCE_BARS)
        for timestamp in events:
            outcome = _barrier(frame, timestamp, *PRIMARY_BARRIER)
            if outcome["gross_pnl_bps"] is not None:
                pooled_outcomes.append(outcome)
    pooled_gross = np.asarray([float(row["gross_pnl_bps"]) for row in pooled_outcomes], dtype=float)
    pooled_primary = {
        "upper_atr": PRIMARY_BARRIER[0],
        "lower_atr": PRIMARY_BARRIER[1],
        "time_bars": PRIMARY_BARRIER[2],
        "trades": int(len(pooled_gross)),
        "outcomes": pd.Series([row["outcome"] for row in pooled_outcomes]).value_counts().to_dict(),
        "cost_0bps": summarize_pnl(pooled_gross) if len(pooled_gross) else summarize_pnl(np.asarray([])),
        "cost_20bps": summarize_pnl(pooled_gross - 20.0) if len(pooled_gross) else summarize_pnl(np.asarray([])),
        "cost_30bps": summarize_pnl(pooled_gross - 30.0) if len(pooled_gross) else summarize_pnl(np.asarray([])),
    }

    independent_total = sum(item["independent_events"] for item in per_symbol.values())
    leave_one_symbol_out: dict[str, Any] = {}
    for excluded in SYMBOLS:
        gross_parts: list[np.ndarray] = []
        for symbol, frame in frames.items():
            if symbol == excluded:
                continue
            signal = _signal(frame, hypothesis, scope_start)
            events = non_overlapping_event_index(frame, signal, INDEPENDENCE_BARS)
            gross, _, _ = _path_values(frame, events, PRIMARY_BARRIER[2])
            gross_parts.append(gross)
        gross = np.concatenate(gross_parts) if gross_parts else np.asarray([])
        leave_one_symbol_out[excluded] = {
            "excluded_symbol": excluded,
            "trades": int(len(gross)),
            "cost_20bps": summarize_pnl(gross - 20.0) if len(gross) else summarize_pnl(np.asarray([])),
            "cost_30bps": summarize_pnl(gross - 30.0) if len(gross) else summarize_pnl(np.asarray([])),
        }

    overlap_candidate_events = sum(item["overlap_with_generic_continuation"]["candidate_events"] for item in per_symbol.values())
    overlap_events = sum(item["overlap_with_generic_continuation"]["overlap_events"] for item in per_symbol.values())
    overlap_summary = {
        "candidate_events": int(overlap_candidate_events),
        "generic_overlap_events": int(overlap_events),
        "candidate_share_in_generic": float(overlap_events / overlap_candidate_events) if overlap_candidate_events else None,
        "interpretation": "SAME_GENERIC_CONTINUATION_LINEAGE" if overlap_candidate_events and overlap_events / overlap_candidate_events >= 0.90 else "INCREMENTAL_OR_PARTIAL_LINEAGE",
    }
    shifted_failure_symbols = [
        symbol for symbol, item in per_symbol.items() if item["controls"]["shifted_competitors"]
    ]
    random_failure_symbols = [
        symbol for symbol, item in per_symbol.items() if not item["controls"]["real_beats_random_p90"]
    ]
    symbol_negative_20bps = [
        symbol for symbol, item in per_symbol.items() if (item["controls"]["real"].get("total_pnl_bps") or 0.0) <= 0.0
    ]
    gate_summary = {
        "coverage_80_independent": bool(independent_total >= 80),
        "three_symbols_present": bool(all(item["independent_events"] > 0 for item in per_symbol.values())),
        "shifted_timing_clean": not shifted_failure_symbols,
        "random_control_beaten_per_symbol": not random_failure_symbols,
        "primary_20bps_positive": bool((pooled_primary["cost_20bps"].get("total_pnl_bps") or 0.0) > 0.0),
        "primary_30bps_positive": bool((pooled_primary["cost_30bps"].get("total_pnl_bps") or 0.0) > 0.0),
        "all_symbols_20bps_positive": not symbol_negative_20bps,
        "generic_overlap_not_dominant": overlap_summary["interpretation"] != "SAME_GENERIC_CONTINUATION_LINEAGE",
        "shifted_failure_symbols": shifted_failure_symbols,
        "random_failure_symbols": random_failure_symbols,
        "symbol_negative_20bps": symbol_negative_20bps,
    }
    if shifted_failure_symbols:
        diagnostic_status = "KILL_SHIFTED_TIMING_CONTROL"
    elif overlap_summary["interpretation"] == "SAME_GENERIC_CONTINUATION_LINEAGE":
        diagnostic_status = "RESEARCH_MORE_SAME_GENERIC_LINEAGE"
    elif random_failure_symbols or not gate_summary["primary_30bps_positive"]:
        diagnostic_status = "RESEARCH_MORE_COST_OR_RANDOM_CONTROL"
    else:
        diagnostic_status = "DIAGNOSTIC_PASS_NO_PROMOTION"
    return {
        "schema_version": "acceptance_breakout_edge_life_lab_v1",
        "report": "BUY_ACCEPTANCE_BREAKOUT_SIDEWAYS_SHOCK_EDGE_LIFE",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "protocol": {
            "path": str(PROTOCOL_PATH.relative_to(ROOT)),
            "sha256": _protocol_hash(),
            "family": FAMILY,
            "regime": REGIME,
            "hypothesis_id": hypothesis.hypothesis_id,
            "params": hypothesis.params,
        },
        "scope": {
            "symbols": list(SYMBOLS),
            "timeframe": "1h",
            "scope_days": SCOPE_DAYS,
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "entry": "next 1h open after the closed signal candle",
            "independence_bars": INDEPENDENCE_BARS,
        },
        "lineage": {symbol: {"oi_source": frame.attrs.get("oi_source", "unknown")} for symbol, frame in frames.items()},
        "coverage": {
            "raw_events": int(sum(item["raw_events"] for item in per_symbol.values())),
            "independent_events": int(independent_total),
            "symbols_with_independent_events": int(sum(item["independent_events"] > 0 for item in per_symbol.values())),
            "by_symbol": {symbol: {"raw": item["raw_events"], "independent": item["independent_events"]} for symbol, item in per_symbol.items()},
        },
        "per_symbol": per_symbol,
        "edge_life": pooled_edge_life,
        "triple_barrier_primary": pooled_primary,
        "leave_one_symbol_out": leave_one_symbol_out,
        "overlap_with_generic_continuation": overlap_summary,
        "gate_summary": gate_summary,
        "controls_note": "Controls use the independent-event signal with fixed 20 bps cost; no control result changes the frozen event definition.",
        "diagnostic_status": diagnostic_status,
        "promotion_status": "NO_PROMOTION_RESEARCH_ONLY",
        "post_result_policy": "No threshold, regime, delay or exit mutation is allowed from this report; a changed mechanism requires a new protocol.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/buy_acceptance_breakout_sideways_shock_1h_730d_v1.json")
    parser.add_argument("--ledger", default="analysis/reports/buy_acceptance_breakout_sideways_shock_1h_730d_v1_event_ledger.parquet")
    args = parser.parse_args()
    report = run_lab()
    output = ROOT / args.save
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    ledger_rows = []
    frames, scope_start, _ = _load_common_frames()
    hypothesis = _frozen_hypothesis()
    for symbol, frame in frames.items():
        signal = _signal(frame, hypothesis, scope_start)
        raw = event_index(frame, signal, max(EDGE_HORIZONS))
        independent = non_overlapping_event_index(frame, signal, INDEPENDENCE_BARS)
        ledger_rows.extend(_ledger_rows(symbol, frame, raw, independent))
    pd.DataFrame(ledger_rows).to_parquet(ROOT / args.ledger, index=False)
    print(
        f"{report['report']} | raw={report['coverage']['raw_events']} "
        f"independent={report['coverage']['independent_events']} "
        f"status={report['diagnostic_status']}"
    )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
