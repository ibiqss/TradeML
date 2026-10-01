# -*- coding: utf-8 -*-
"""Train-only multi-mechanism SHORT router inside one explicit regime.

The experiment combines two pre-registered, causal family sets:

* the wider OHLCV + historical OI families; and
* the wider cross-sectional breadth/relative-strength families.

For every symbol the train portion selects the strongest one or more family /
horizon pairs.  Events are then merged with a one-position-per-symbol rule on
the complete timeline before train/holdout statistics are split.  This avoids
the usual boundary duplicate and keeps regime, selection and execution scope
visible.  It is exploratory evidence only; it never writes a candidate,
bundle, or runtime configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_wide_breadth_screen import (  # noqa: E402
    _families as _breadth_families,
    _load as _load_breadth,
    _events,
    _stats,
    _values,
)
from analysis.strategy_factory.short_70k_wide_universe_contract_search import (  # noqa: E402
    SYMBOLS,
    _families as _wide_families,
    _load as _load_wide,
)


SCOPE_DAYS = 730
# Keep the classifier's shock sub-regime explicit.  It is sparse, but
# silently folding it into SIDEWAYS_LOWVOL would make the SHORT search look
# healthier than the actual regime coverage.
REGIMES = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION")
# Include the longer continuation windows in the same declared search.  The
# horizon is part of the execution contract, so a result is never silently
# compared with a different exit window.
HORIZONS = (12, 24, 48, 72, 96, 120, 144)
COST_BPS = 20.0
CORE_SYMBOLS = ("BTC", "ETH", "SOL")


@dataclass(frozen=True)
class Candidate:
    name: str
    source: str
    description: str
    horizon: int
    signal: pd.Series
    train_score: float
    train_trades: int


def _merge_frames() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    wide = {symbol: _load_wide(symbol) for symbol in SYMBOLS}
    breadth = _load_breadth()
    # The two loaders use the same canonical 1h historical index.  Keep the
    # wide frame as the execution frame and add only non-duplicate breadth
    # features; all joins are index-aligned and causal.
    for symbol, frame in wide.items():
        bframe = breadth[symbol].reindex(frame.index)
        for column in bframe.columns:
            if column not in frame.columns:
                frame[column] = bframe[column]
        # The wide loader attaches a DataFrame regime table in attrs.  Pandas
        # compares attrs while normalising/concatenating OHLC columns, and a
        # DataFrame-valued attr makes that comparison ambiguous.  Recompute
        # the regime table below and keep only scalar lineage attrs here.
        frame.attrs = {"symbol": symbol, "timeframe": "1h", "oi_source": "historical_metrics_5m_resampled"}
    return wide, breadth


def _stats_values(frame: pd.DataFrame, indices: list[int], horizon: int) -> dict[str, Any]:
    return _stats(_values(frame, indices, horizon))


def _events_with_specs(
    frame: pd.DataFrame,
    specs: list[Candidate],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[tuple[int, Candidate]]:
    occurrences: list[tuple[int, Candidate]] = []
    for spec in specs:
        for index in _events(spec.signal, frame.index, start, end, spec.horizon):
            occurrences.append((int(index), spec))
    # At one candle, prefer the mechanism with the strongest train-only score.
    # Across candles chronological ordering is retained for deterministic
    # one-position scheduling.
    occurrences.sort(key=lambda item: (item[0], -float(item[1].train_score), item[1].name, item[1].horizon))
    return occurrences


def _schedule(
    occurrences: list[tuple[int, Candidate]],
) -> list[tuple[int, Candidate]]:
    accepted: list[tuple[int, Candidate]] = []
    blocked_until = -1
    for signal_index, spec in occurrences:
        if signal_index < blocked_until:
            continue
        accepted.append((signal_index, spec))
        # signal N -> entry N+1 and horizon-inclusive exit at N+horizon;
        # next signal may start only after that exit.
        blocked_until = int(signal_index) + int(spec.horizon)
    return accepted


def _event_values(frame: pd.DataFrame, scheduled: list[tuple[int, Candidate]]) -> list[float]:
    by_horizon: dict[int, list[int]] = {}
    for index, spec in scheduled:
        by_horizon.setdefault(int(spec.horizon), []).append(int(index))
    values: list[float] = []
    for horizon, indices in by_horizon.items():
        values.extend(_values(frame, indices, horizon))
    return values


def _candidate_pool(
    wide_frame: pd.DataFrame,
    breadth_frame: pd.DataFrame,
    regime_mask: pd.Series,
    scope_start: pd.Timestamp,
    split: pd.Timestamp,
    scope_end: pd.Timestamp,
    min_train_trades: int,
) -> list[Candidate]:
    pool: list[Candidate] = []
    for family in _wide_families():
        signal = family.signal(wide_frame).fillna(False).astype(bool) & regime_mask
        for horizon in HORIZONS:
            train_indices = _events(signal, wide_frame.index, scope_start, split, horizon)
            train_values = _values(wide_frame, train_indices, horizon)
            if len(train_values) < int(min_train_trades):
                continue
            pool.append(Candidate(
                name=family.name,
                source="wide_ohlcv_oi",
                description=family.description,
                horizon=int(horizon),
                signal=signal,
                train_score=float(sum(train_values)),
                train_trades=len(train_values),
            ))
    for family, raw_signal in _breadth_families(breadth_frame).items():
        signal = raw_signal.fillna(False).astype(bool) & regime_mask.reindex(raw_signal.index).fillna(False)
        for horizon in HORIZONS:
            train_indices = _events(signal, breadth_frame.index, scope_start, split, horizon)
            train_values = _values(wide_frame, train_indices, horizon)
            if len(train_values) < int(min_train_trades):
                continue
            pool.append(Candidate(
                name=family,
                source="breadth_relative_strength",
                description="Cross-sectional breadth/relative-strength family.",
                horizon=int(horizon),
                signal=signal,
                train_score=float(sum(train_values)),
                train_trades=len(train_values),
            ))
    return pool


def _run_symbol(
    wide_frame: pd.DataFrame,
    breadth_frame: pd.DataFrame,
    regime: str,
    scope_start: pd.Timestamp,
    split: pd.Timestamp,
    scope_end: pd.Timestamp,
    top_k: int,
    min_train_trades: int,
) -> dict[str, Any]:
    regime_table = classify_regimes(wide_frame, timeframe="1h")
    mask = regime_table["regime_id"].eq(regime).fillna(False)
    pool = _candidate_pool(wide_frame, breadth_frame, mask, scope_start, split, scope_end, min_train_trades)
    ranked = sorted(pool, key=lambda item: (-float(item.train_score), item.name, item.horizon))
    selected = ranked[: max(1, int(top_k))]
    occurrences = _events_with_specs(wide_frame, selected, scope_start, scope_end)
    scheduled = _schedule(occurrences)
    train_scheduled = [(idx, spec) for idx, spec in scheduled if wide_frame.index[idx] < split]
    hold_scheduled = [(idx, spec) for idx, spec in scheduled if wide_frame.index[idx] >= split]
    train_values = _event_values(wide_frame, train_scheduled)
    hold_values = _event_values(wide_frame, hold_scheduled)
    return {
        "status": "SELECTED_TRAIN_ONLY" if selected else "INSUFFICIENT_TRAIN",
        "selected": [
            {"family": item.name, "source": item.source, "horizon_1h": item.horizon, "train_score": item.train_score, "train_trades": item.train_trades, "description": item.description}
            for item in selected
        ],
        "scheduled_events": len(scheduled),
        "train": _stats(train_values),
        "holdout": _stats(hold_values),
        "full": _stats(train_values + hold_values),
    }


def run(*, scope_days: int = SCOPE_DAYS, regime: str = "SIDEWAYS_LOWVOL", top_k: int = 2, min_train_trades: int = 20, symbols: tuple[str, ...] = CORE_SYMBOLS) -> dict[str, Any]:
    regime = str(regime).upper()
    if regime not in REGIMES:
        raise ValueError(f"unsupported regime: {regime}")
    wide, breadth = _merge_frames()
    selected_symbols = tuple(symbol.upper() for symbol in symbols)
    unknown = [symbol for symbol in selected_symbols if symbol not in wide]
    if unknown:
        raise ValueError(f"unknown symbol(s): {', '.join(unknown)}")
    scope_end = min(wide[symbol].index.max() for symbol in selected_symbols)
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    split = scope_start + (scope_end - scope_start) * 0.70
    selected_by_symbol = {
        symbol: _run_symbol(wide[symbol], breadth[symbol], regime, scope_start, split, scope_end, top_k, min_train_trades)
        for symbol in selected_symbols
    }
    train_values: list[float] = []
    hold_values: list[float] = []
    # Symbol summaries are already scheduled under the same causal rule.  A
    # second replay below reconstructs exact pooled values without inventing a
    # portfolio weighting or allowing train/holdout boundary overlap.
    # Exact pooled net/PF is reconstructed from each symbol's selected specs.
    for symbol, item in selected_by_symbol.items():
        frame = wide[symbol]
        regime_table = classify_regimes(frame, timeframe="1h")
        mask = regime_table["regime_id"].eq(regime).fillna(False)
        pool = _candidate_pool(frame, breadth[symbol], mask, scope_start, split, scope_end, min_train_trades)
        chosen_keys = {(row["family"], int(row["horizon_1h"]), row["source"]) for row in item.get("selected", [])}
        chosen = [spec for spec in pool if (spec.name, spec.horizon, spec.source) in chosen_keys]
        scheduled = _schedule(_events_with_specs(frame, chosen, scope_start, scope_end))
        train_values.extend(_event_values(frame, [(idx, spec) for idx, spec in scheduled if frame.index[idx] < split]))
        hold_values.extend(_event_values(frame, [(idx, spec) for idx, spec in scheduled if frame.index[idx] >= split]))
    return {
        "schema_version": "short_70k_regime_mechanism_router_v1",
        "report": "SHORT_70K_REGIME_MECHANISM_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(selected_symbols),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": split.isoformat(), "regime": regime},
        "selection": {"mode": "train_only_net_bps_per_symbol", "top_k": int(top_k), "min_train_trades": int(min_train_trades), "cost_bps": COST_BPS, "one_position_per_symbol": True},
        "target_net_bps": 70000.0,
        "selected_by_symbol": selected_by_symbol,
        "pooled": {"train": _stats(train_values), "holdout": _stats(hold_values), "full": _stats(train_values + hold_values)},
        "report_hash": canonical_hash({"scope": {"regime": regime, "scope_days": int(scope_days)}, "selected_by_symbol": selected_by_symbol}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--regime", default="SIDEWAYS_LOWVOL", choices=list(REGIMES))
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--min-train-trades", type=int, default=20)
    parser.add_argument("--symbols", nargs="+", default=list(CORE_SYMBOLS), choices=list(SYMBOLS), help="Target universe defaults to BTC/ETH/SOL; wider diagnostics must be explicit.")
    parser.add_argument("--save", default="analysis/reports/short_70k_regime_mechanism_router_sideways_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), regime=str(args.regime).upper(), top_k=max(1, int(args.top_k)), min_train_trades=max(1, int(args.min_train_trades)), symbols=tuple(args.symbols))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path}")
    print("regime", report["scope"]["regime"], "pooled", report["pooled"])
    for symbol, item in report["selected_by_symbol"].items():
        chosen = item.get("selected") or []
        if chosen:
            print(symbol, [(x["family"], x["horizon_1h"]) for x in chosen], "full", round(float(item["full"]["net_bps"]), 1), "train", round(float(item["train"]["net_bps"]), 1), "hold", round(float(item["holdout"]["net_bps"]), 1))


if __name__ == "__main__":
    main()
