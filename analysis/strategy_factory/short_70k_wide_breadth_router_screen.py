# -*- coding: utf-8 -*-
"""Train-only per-symbol router for regime-filtered breadth SHORT families.

This is a research screen, not a strategy candidate.  A single family and
horizon is selected for each symbol using only the first 70% of the declared
window inside one explicit regime.  The untouched holdout is then reported
separately so a broad-universe result cannot be mistaken for a validated
alpha.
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
from analysis.strategy_factory.short_70k_wide_breadth_screen import (  # noqa: E402
    HORIZONS,
    SYMBOLS,
    _families,
    _load,
    _stats,
    _values,
    _events,
)


SCOPE_DAYS = 730
REGIMES = ("SIDEWAYS_LOWVOL", "HIGH_VOL_TREND", "TRANSITION")


def _window_indices(signal: pd.Series, frame: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, horizon: int) -> list[int]:
    return _events(signal, frame.index, start, end, horizon)


def _stats_with_context(values: list[float]) -> dict[str, Any]:
    return _stats(values)


def run(*, scope_days: int = SCOPE_DAYS, regime: str = "SIDEWAYS_LOWVOL", min_train_trades: int = 20) -> dict[str, Any]:
    regime = str(regime).upper()
    if regime not in REGIMES:
        raise ValueError(f"unsupported regime: {regime}")
    frames = _load()
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    selected: dict[str, Any] = {}
    pooled_train: list[float] = []
    pooled_hold: list[float] = []

    for symbol, frame in frames.items():
        regime_table = classify_regimes(frame, timeframe="1h")
        mask = regime_table["regime_id"].eq(regime).fillna(False)
        best: dict[str, Any] | None = None
        for family, signal in _families(frame).items():
            signal = signal.fillna(False).astype(bool) & mask
            for horizon in HORIZONS:
                train_idx = _window_indices(signal, frame, start, split, horizon)
                hold_idx = _window_indices(signal, frame, split, end, horizon)
                train_values = _values(frame, train_idx, horizon)
                if len(train_values) < int(min_train_trades):
                    continue
                hold_values = _values(frame, hold_idx, horizon)
                candidate = {
                    "family": family,
                    "horizon_1h": int(horizon),
                    "train": _stats_with_context(train_values),
                    "holdout": _stats_with_context(hold_values),
                    "full": _stats_with_context(train_values + hold_values),
                }
                score = float(candidate["train"].get("net_bps") or -1e18)
                if best is None or score > float(best["train"].get("net_bps") or -1e18):
                    best = candidate
        if best is None:
            selected[symbol] = {"status": "INSUFFICIENT_TRAIN", "selected": None}
            continue
        selected[symbol] = {"status": "SELECTED_TRAIN_ONLY", "selected": best}
        # Reconstruct values for pooled summaries from the selected family.
        signal = _families(frame)[best["family"]].fillna(False).astype(bool) & mask
        train_idx = _window_indices(signal, frame, start, split, int(best["horizon_1h"]))
        hold_idx = _window_indices(signal, frame, split, end, int(best["horizon_1h"]))
        pooled_train.extend(_values(frame, train_idx, int(best["horizon_1h"])))
        pooled_hold.extend(_values(frame, hold_idx, int(best["horizon_1h"])))

    pooled_full = pooled_train + pooled_hold
    pooled = {
        "train": _stats_with_context(pooled_train),
        "holdout": _stats_with_context(pooled_hold),
        "full": _stats_with_context(pooled_full),
    }
    selected_rows = [item["selected"] for item in selected.values() if item.get("selected")]
    return {
        "schema_version": "short_70k_wide_breadth_router_screen_v1",
        "report": "SHORT_70K_WIDE_BREADTH_ROUTER_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": start.isoformat(),
            "scope_end": end.isoformat(),
            "train_end": split.isoformat(),
            "regime": regime,
        },
        "selection": "train_only_net_bps_per_symbol_family_horizon",
        "min_train_trades": int(min_train_trades),
        "target_net_bps": 70000.0,
        "selected_by_symbol": selected,
        "pooled": pooled,
        "selected_symbol_count": len(selected_rows),
        "holdout_positive_symbols": sum(1 for row in selected_rows if float(row["holdout"].get("net_bps") or 0.0) > 0),
        "report_hash": canonical_hash({"scope": {"regime": regime, "scope_days": int(scope_days)}, "selected": selected, "pooled": pooled}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--regime", default="SIDEWAYS_LOWVOL", choices=list(REGIMES))
    parser.add_argument("--min-train-trades", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_wide_breadth_router_sideways_1h_730d_20260831.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), regime=str(args.regime).upper(), min_train_trades=max(1, int(args.min_train_trades)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path}")
    print("regime", report["scope"]["regime"], "pooled", report["pooled"], "selected", report["selected_symbol_count"], "holdout_positive", report["holdout_positive_symbols"])
    for symbol, item in report["selected_by_symbol"].items():
        chosen = item.get("selected")
        if chosen:
            print(symbol, chosen["family"], chosen["horizon_1h"], "full", round(float(chosen["full"]["net_bps"]), 1), "train", round(float(chosen["train"]["net_bps"]), 1), "hold", round(float(chosen["holdout"]["net_bps"]), 1))


if __name__ == "__main__":
    main()
