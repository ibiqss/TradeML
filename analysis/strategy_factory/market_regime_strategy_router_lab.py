# -*- coding: utf-8 -*-
"""Regime-to-strategy router audit for the requested 9-month research scope.

The purpose is to make market context explicit.  It does not search a global
parameter space and it never promotes a result.  Every feature is causal at
the closed 1h decision candle.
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

from analysis.strategy_factory.high_vol_continuation_short_lab import (  # noqa: E402
    _features,
    _signals,
)
from analysis.strategy_factory.sideways_absorption_long_short_lab import (  # noqa: E402
    FROZEN_LONG_DELAYS,
    SYMBOLS,
    _evaluate,
)
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


SCOPE_DAYS = 270


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _router_labels(frame: pd.DataFrame) -> pd.Series:
    high_vol = frame["high_vol_directional"].fillna(False).astype(bool)
    sideways = (frame["sideways_loose"] & ~high_vol).fillna(False).astype(bool)
    return pd.Series(
        np.select(
            [high_vol, sideways],
            ["HIGH_VOL_DIRECTIONAL", "SIDEWAYS"],
            default="OTHER_TRANSITION",
        ),
        index=frame.index,
        dtype="string",
    )


def _occupancy(labels: pd.Series, end: pd.Timestamp) -> dict[str, Any]:
    latest = labels[labels.index >= end - pd.Timedelta(days=120)]
    return {
        "scope_bars": int(len(labels)),
        "scope_occupancy": {str(key): float((labels == key).mean()) for key in labels.dropna().unique()},
        "latest_120d_occupancy": {str(key): float((latest == key).mean()) for key in labels.dropna().unique()},
        "transitions": int((labels != labels.shift(1)).sum() - 1),
    }


def _strategy_signals(frame: pd.DataFrame, symbol: str) -> dict[str, pd.Series]:
    side = _signals(frame)
    labels = _router_labels(frame)
    sideways = labels == "SIDEWAYS"
    high_vol = labels == "HIGH_VOL_DIRECTIONAL"
    long_absorption = (
        _absorption_base_long(frame).shift(FROZEN_LONG_DELAYS[symbol]).fillna(False)
        & sideways
    ).fillna(False)
    return {
        "SIDEWAYS_LONG_ABSORPTION": long_absorption,
        "HIGH_VOL_LONG_CONTINUATION": (side["high_vol_buy_acceptance_long"][0] & high_vol).fillna(False),
        "HIGH_VOL_SHORT_CONTINUATION": (side["high_vol_sell_acceptance_short"][0] & high_vol).fillna(False),
        "SIDEWAYS_SHORT_UPPER_REJECTION": (side["sideways_upper_buy_rejection_short"][0] & sideways).fillna(False),
        "SIDEWAYS_SHORT_DELTA_FLIP": (side["sideways_upper_delta_flip_short"][0] & sideways).fillna(False),
    }


def build_report() -> dict[str, Any]:
    asset_rows: list[dict[str, Any]] = []
    for symbol in SYMBOLS:
        full = _features(symbol)
        scope_start = full.index.max() - pd.Timedelta(days=SCOPE_DAYS)
        frame = full.loc[full.index >= scope_start].copy()
        labels = _router_labels(frame)
        occupancy = _occupancy(labels, frame.index.max())
        signals = _strategy_signals(frame, symbol)
        strategies: list[dict[str, Any]] = []
        for name, signal in signals.items():
            side = "LONG" if "LONG" in name else "SHORT"
            strategies.append(
                {
                    "name": name,
                    "side": side,
                    **_evaluate(frame, signal, side=side, name=f"{symbol}_{name}"),
                }
            )
        asset_rows.append(
            {
                "symbol": symbol,
                "data": {
                    "scope_start": frame.index.min(),
                    "scope_end": frame.index.max(),
                    "bars": int(len(frame)),
                },
                "router_occupancy": occupancy,
                "strategies": strategies,
            }
        )
    return {
        "schema_version": "market_regime_strategy_router_lab_v1",
        "report": "MARKET_REGIME_TO_STRATEGY_ROUTER_AUDIT",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "scope": {
            "days": SCOPE_DAYS,
            "description": "Last approximately 9 months from the latest available 1h candle, with separate latest-120d and last-30%-holdout slices.",
            "entry": "closed 1h decision -> next 1h open",
            "exit": "fixed 16h",
        },
        "router_policy": {
            "HIGH_VOL_DIRECTIONAL": "Allow only high-vol continuation sleeves; never send sideways absorption signals.",
            "SIDEWAYS": "Allow frozen sell-absorption LONG; SHORT remains research-only until controls pass.",
            "OTHER_TRANSITION": "No trade; wait for a regime confirmation.",
            "precedence": "HIGH_VOL_DIRECTIONAL before SIDEWAYS; overlap is resolved without future information.",
        },
        "frozen_long_delays": FROZEN_LONG_DELAYS,
        "assets": asset_rows,
        "interpretation": [
            "A strategy result is only relevant inside its intended router state.",
            "Positive full-period PnL outside the latest-120d/holdout slices is not sufficient for acceptance.",
            "The router is research-only and does not alter live configs.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/market_regime_strategy_router_lab_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(report["report"])
    for asset in report["assets"]:
        print(asset["symbol"], asset["router_occupancy"])
        for row in asset["strategies"]:
            print(
                f"  {row['name']}: {row['decision']} n={row['events']} "
                f"full={row['full']['total_pnl_bps']} recent120={row['recent_120d']['total_pnl_bps']}"
            )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
