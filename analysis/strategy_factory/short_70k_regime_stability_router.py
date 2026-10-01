# -*- coding: utf-8 -*-
"""Stability-selected, regime-isolated SHORT router.

This is a discovery experiment for the 70k target.  It deliberately keeps a
final lockbox: each symbol chooses a pre-registered family/horizon using the
first 70% split into train and calibration, while the last 30% is never used
for selection.  The result is still exploratory and cannot create a bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_regime_mechanism_router import (  # noqa: E402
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
    _families as _wide_families,
)


REGIMES = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION")
SCOPE_DAYS = 730
CORE_SYMBOLS = ("BTC", "ETH", "SOL")


@dataclass(frozen=True)
class Candidate:
    name: str
    source: str
    horizon: int
    description: str
    signal: pd.Series
    train: dict[str, Any]
    calibration: dict[str, Any]
    score: float

    @property
    def train_score(self) -> float:
        """Compatibility name used by the deterministic event scheduler."""

        return float(self.score)


def _stats_window(frame: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp, horizon: int) -> dict[str, Any]:
    indices = _events(signal, frame.index, start, end, horizon)
    return _stats(_values(frame, indices, horizon))


def _candidates(
    frame: pd.DataFrame,
    breadth_frame: pd.DataFrame,
    mask: pd.Series,
    start: pd.Timestamp,
    train_end: pd.Timestamp,
    calibration_end: pd.Timestamp,
    min_train_trades: int,
    min_calibration_trades: int,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for family in _wide_families():
        raw = family.signal(frame).fillna(False).astype(bool) & mask
        for horizon in HORIZONS:
            train = _stats_window(frame, raw, start, train_end, horizon)
            calibration = _stats_window(frame, raw, train_end, calibration_end, horizon)
            if int(train.get("trades") or 0) < min_train_trades or int(calibration.get("trades") or 0) < min_calibration_trades:
                continue
            score = 0.5 * float(train.get("net_bps") or 0.0) + 0.5 * float(calibration.get("net_bps") or 0.0)
            candidates.append(Candidate(family.name, "wide_ohlcv_oi", int(horizon), family.description, raw, train, calibration, score))
    for family, raw_base in _breadth_families(breadth_frame).items():
        raw = raw_base.fillna(False).astype(bool) & mask.reindex(raw_base.index).fillna(False)
        for horizon in HORIZONS:
            train = _stats_window(frame, raw, start, train_end, horizon)
            calibration = _stats_window(frame, raw, train_end, calibration_end, horizon)
            if int(train.get("trades") or 0) < min_train_trades or int(calibration.get("trades") or 0) < min_calibration_trades:
                continue
            score = 0.5 * float(train.get("net_bps") or 0.0) + 0.5 * float(calibration.get("net_bps") or 0.0)
            candidates.append(Candidate(family, "breadth_relative_strength", int(horizon), "Cross-sectional breadth/relative-strength family.", raw, train, calibration, score))
    return sorted(candidates, key=lambda item: (-item.score, item.name, item.horizon))


def run(*, scope_days: int = SCOPE_DAYS, regime: str = "SIDEWAYS_LOWVOL", min_train_trades: int = 20, min_calibration_trades: int = 5, symbols: tuple[str, ...] = CORE_SYMBOLS) -> dict[str, Any]:
    regime = str(regime).upper()
    if regime not in REGIMES:
        raise ValueError(f"unsupported regime: {regime}")
    wide, breadth = _merge_frames()
    selected_symbols = tuple(str(symbol).upper() for symbol in symbols)
    unknown = [symbol for symbol in selected_symbols if symbol not in wide]
    if unknown:
        raise ValueError(f"unknown symbol(s): {', '.join(unknown)}")
    scope_end = min(wide[symbol].index.max() for symbol in selected_symbols)
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    train_end = scope_start + (scope_end - scope_start) * 0.50
    calibration_end = scope_start + (scope_end - scope_start) * 0.70
    selected: dict[str, Any] = {}
    train_values: list[float] = []
    calibration_values: list[float] = []
    lockbox_values: list[float] = []
    for symbol in selected_symbols:
        frame = wide[symbol]
        regime_table = classify_regimes(frame, timeframe="1h")
        mask = regime_table["regime_id"].eq(regime).fillna(False)
        candidates = _candidates(frame, breadth[symbol], mask, scope_start, train_end, calibration_end, min_train_trades, min_calibration_trades)
        if not candidates:
            selected[symbol] = {"status": "INSUFFICIENT_TRAIN_CALIBRATION", "selected": None}
            continue
        chosen = candidates[0]
        selected[symbol] = {
            "status": "SELECTED_TRAIN_CALIBRATION",
            "selected": {"family": chosen.name, "source": chosen.source, "horizon_1h": chosen.horizon, "score": chosen.score, "train": chosen.train, "calibration": chosen.calibration, "description": chosen.description},
            "alternatives": [{"family": item.name, "source": item.source, "horizon_1h": item.horizon, "score": item.score, "train_net_bps": item.train.get("net_bps"), "calibration_net_bps": item.calibration.get("net_bps")} for item in candidates[1:4]],
        }
        occurrences = _schedule(_events_with_specs(frame, [chosen], scope_start, scope_end))
        train_values.extend(_event_values(frame, [(idx, spec) for idx, spec in occurrences if frame.index[idx] < train_end]))
        calibration_values.extend(_event_values(frame, [(idx, spec) for idx, spec in occurrences if train_end <= frame.index[idx] < calibration_end]))
        lockbox_values.extend(_event_values(frame, [(idx, spec) for idx, spec in occurrences if frame.index[idx] >= calibration_end]))
    return {
        "schema_version": "short_70k_regime_stability_router_v1",
        "report": "SHORT_70K_REGIME_STABILITY_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(selected_symbols),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": train_end.isoformat(), "calibration_end": calibration_end.isoformat(), "lockbox_days": int(round(scope_days * 0.30)), "regime": regime},
        "selection": {"mode": "train_calibration_average_net_bps_per_symbol", "min_train_trades": int(min_train_trades), "min_calibration_trades": int(min_calibration_trades), "one_position_per_symbol": True, "cost_bps": 20.0},
        "target_net_bps": 70000.0,
        "selected_by_symbol": selected,
        "pooled": {"train": _stats(train_values), "calibration": _stats(calibration_values), "lockbox": _stats(lockbox_values), "full": _stats(train_values + calibration_values + lockbox_values)},
        "report_hash": canonical_hash({"scope": {"regime": regime, "scope_days": int(scope_days)}, "selected_by_symbol": selected}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--regime", default="SIDEWAYS_LOWVOL", choices=list(REGIMES))
    parser.add_argument("--min-train-trades", type=int, default=20)
    parser.add_argument("--min-calibration-trades", type=int, default=5)
    parser.add_argument("--symbols", nargs="+", default=list(CORE_SYMBOLS), choices=list(CORE_SYMBOLS), help="Target universe; defaults to BTC/ETH/SOL.")
    parser.add_argument("--save", default="analysis/reports/short_70k_regime_stability_router_sideways_3coin_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), regime=str(args.regime).upper(), min_train_trades=max(1, int(args.min_train_trades)), min_calibration_trades=max(1, int(args.min_calibration_trades)), symbols=tuple(args.symbols))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path}")
    print("regime", report["scope"]["regime"], "pooled", report["pooled"])
    for symbol, item in report["selected_by_symbol"].items():
        chosen = item.get("selected")
        if chosen:
            print(symbol, chosen["family"], chosen["horizon_1h"], "train", round(float(chosen["train"]["net_bps"]), 1), "cal", round(float(chosen["calibration"]["net_bps"]), 1))


if __name__ == "__main__":
    main()
