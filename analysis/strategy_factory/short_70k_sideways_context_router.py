# -*- coding: utf-8 -*-
"""Explore causal context gates inside the SIDEWAYS_LOWVOL SHORT regime.

The gate is selected as a pre-registered experiment, never by mixing regime
labels.  Within each gate a family/horizon is chosen per symbol on the first
70% of the window; the final 30% and the recent 120-day slice are reported
untouched.  This is research evidence only.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_regime_mechanism_router import (  # noqa: E402
    Candidate,
    _event_values,
    _events_with_specs,
    _merge_frames,
    _schedule,
)
from analysis.strategy_factory.short_70k_wide_breadth_screen import (  # noqa: E402
    _events,
    _families as _breadth_families,
    _stats,
    _values,
)
from analysis.strategy_factory.short_70k_wide_universe_contract_search import (  # noqa: E402
    HORIZONS,
    SYMBOLS,
    _families as _wide_families,
)


SCOPE_DAYS = 730
REGIME = "SIDEWAYS_LOWVOL"
CORE_SYMBOLS = ("BTC", "ETH", "SOL")
GATES = (
    "all",
    "basket_down_24",
    "breadth_weak_24",
    "breadth_weak_6",
    "btc_down_24",
    "breadth_weak_btc_down",
    "coin_leading_24",
    "oi_not_rising",
)


def _gate_mask(gate: str, frame: pd.DataFrame, breadth_frame: pd.DataFrame, btc_return24: pd.Series) -> pd.Series:
    b = breadth_frame.reindex(frame.index)
    if gate == "all":
        return pd.Series(True, index=frame.index)
    if gate == "basket_down_24":
        return b["basket24"] < 0.0
    if gate == "breadth_weak_24":
        return b["breadth24"] <= 0.45
    if gate == "breadth_weak_6":
        return b["breadth6"] <= 0.45
    if gate == "btc_down_24":
        return btc_return24.reindex(frame.index) < 0.0
    if gate == "breadth_weak_btc_down":
        return (b["breadth24"] <= 0.45) & (btc_return24.reindex(frame.index) < 0.0)
    if gate == "coin_leading_24":
        # Short the relative leader only after the common balance state has
        # already been classified; this is not a future-ranked cross-section.
        return b["relative24"] >= 0.005
    if gate == "oi_not_rising":
        return frame["oi_not_rising"].fillna(False)
    raise ValueError(f"unknown gate: {gate}")


def _pool(
    frame: pd.DataFrame,
    breadth_frame: pd.DataFrame,
    mask: pd.Series,
    start: pd.Timestamp,
    split: pd.Timestamp,
    min_train_trades: int,
    horizons: tuple[int, ...] = HORIZONS,
) -> list[Candidate]:
    pool: list[Candidate] = []
    for family in _wide_families():
        signal = family.signal(frame).fillna(False).astype(bool) & mask
        for horizon in horizons:
            indices = _events(signal, frame.index, start, split, horizon)
            values = _values(frame, indices, horizon)
            if len(values) < int(min_train_trades):
                continue
            pool.append(
                Candidate(
                    name=family.name,
                    source="wide_ohlcv_oi",
                    description=family.description,
                    horizon=int(horizon),
                    signal=signal,
                    train_score=float(sum(values)),
                    train_trades=len(values),
                )
            )
    for family, raw in _breadth_families(breadth_frame).items():
        signal = raw.fillna(False).astype(bool) & mask.reindex(raw.index).fillna(False)
        for horizon in horizons:
            indices = _events(signal, breadth_frame.index, start, split, horizon)
            values = _values(frame, indices, horizon)
            if len(values) < int(min_train_trades):
                continue
            pool.append(
                Candidate(
                    name=family,
                    source="breadth_relative_strength",
                    description="Cross-sectional breadth/relative-strength family.",
                    horizon=int(horizon),
                    signal=signal,
                    train_score=float(sum(values)),
                    train_trades=len(values),
                )
            )
    return pool


def _stats_window(frame: pd.DataFrame, scheduled: list[tuple[int, Candidate]]) -> dict[str, Any]:
    return _stats(_event_values(frame, scheduled))


def run(*, scope_days: int = SCOPE_DAYS, min_train_trades: int = 20, extended_horizons: bool = False, symbols: tuple[str, ...] = CORE_SYMBOLS) -> dict[str, Any]:
    wide, breadth = _merge_frames()
    selected_symbols = tuple(symbol.upper() for symbol in symbols)
    unknown = [symbol for symbol in selected_symbols if symbol not in wide]
    if unknown:
        raise ValueError(f"unknown symbol(s): {', '.join(unknown)}")
    scope_end = min(wide[symbol].index.max() for symbol in selected_symbols)
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    split = scope_start + (scope_end - scope_start) * 0.70
    recent_start = scope_end - pd.Timedelta(days=120)
    horizons = (12, 24, 48, 72, 96, 120, 144) if extended_horizons else HORIZONS
    btc_return24 = wide["BTC"]["ret6"].copy()
    # The wide loader's ret6 is 6h; build the declared 24h BTC return from
    # close so the gate name and measurement agree.
    btc_return24 = wide["BTC"]["close"].pct_change(24)
    output: dict[str, Any] = {}
    for gate in GATES:
        selected_by_symbol: dict[str, Any] = {}
        train_values: list[float] = []
        hold_values: list[float] = []
        recent_values: list[float] = []
        for symbol in selected_symbols:
            frame = wide[symbol]
            regime_table = classify_regimes(frame, timeframe="1h")
            regime_mask = regime_table["regime_id"].eq(REGIME).fillna(False)
            mask = regime_mask & _gate_mask(gate, frame, breadth[symbol], btc_return24).fillna(False)
            pool = _pool(frame, breadth[symbol], mask, scope_start, split, min_train_trades, horizons)
            if not pool:
                selected_by_symbol[symbol] = {"status": "INSUFFICIENT_TRAIN", "selected": None}
                continue
            chosen = sorted(pool, key=lambda item: (-item.train_score, item.name, item.horizon))[0]
            selected_by_symbol[symbol] = {"status": "SELECTED_TRAIN_ONLY", "selected": {"family": chosen.name, "source": chosen.source, "horizon_1h": chosen.horizon, "train_score": chosen.train_score, "train_trades": chosen.train_trades}}
            scheduled = _schedule(_events_with_specs(frame, [chosen], scope_start, scope_end))
            train_values.extend(_event_values(frame, [(idx, spec) for idx, spec in scheduled if frame.index[idx] < split]))
            hold_values.extend(_event_values(frame, [(idx, spec) for idx, spec in scheduled if split <= frame.index[idx] < scope_end]))
            recent_values.extend(_event_values(frame, [(idx, spec) for idx, spec in scheduled if recent_start <= frame.index[idx] < scope_end]))
        output[gate] = {
            "selected_by_symbol": selected_by_symbol,
            "pooled": {"train": _stats(train_values), "holdout": _stats(hold_values), "recent_120d": _stats(recent_values), "full": _stats(train_values + hold_values)},
        }
    return {
        "schema_version": "short_70k_sideways_context_router_v1",
        "report": "SHORT_70K_SIDEWAYS_CONTEXT_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(selected_symbols),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "regime": REGIME, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": split.isoformat(), "recent_days": 120},
        "selection": {"mode": "train_only_per_symbol_family_horizon", "min_train_trades": int(min_train_trades), "one_position_per_symbol": True, "cost_bps": 20.0, "horizons": list(horizons)},
        "gates": list(GATES),
        "target_net_bps": 70000.0,
        "results_by_gate": output,
        "report_hash": canonical_hash(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--min-train-trades", type=int, default=20)
    parser.add_argument("--extended-horizons", action="store_true", help="Also test 96/120/144 bar exits; exploratory only.")
    parser.add_argument("--symbols", nargs="+", default=list(CORE_SYMBOLS), choices=list(SYMBOLS), help="Target universe defaults to BTC/ETH/SOL; wider diagnostics must be explicit.")
    parser.add_argument("--save", default="analysis/reports/short_70k_sideways_context_router_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), min_train_trades=max(1, int(args.min_train_trades)), extended_horizons=bool(args.extended_horizons), symbols=tuple(args.symbols))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path}")
    for gate, block in report["results_by_gate"].items():
        print(gate, block["pooled"])


if __name__ == "__main__":
    main()
