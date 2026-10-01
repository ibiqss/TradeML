# -*- coding: utf-8 -*-
"""Research-only search for new SIDEWAYS_LOWVOL SHORT mechanisms.

The existing low-volatility SHORT families are deliberately not reused here.
This lab tests four causal stories with fixed, pre-registered definitions:

* a failed upper auction followed by a *next closed-bar* flow confirmation;
* large-buy effort with no price acceptance and a subsequent rejection;
* positive funding/positioning exhaustion at a failed upper extension; and
* cross-asset leader exhaustion at the upper range.

It uses the canonical 730-day scope and the existing candle/replay contract.
The output is diagnostic only: no blueprint, candidate, shadow bundle or live
pointer is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import (
    Hypothesis,
    _coarse_one,
    _exit_grid,
    _load_frames,
)
from analysis.strategy_factory.research_experiment import save_report


REPORT_VERSION = "sideways_lowvol_short_new_mechanism_lab_v1"
REGIME = "SIDEWAYS_LOWVOL"
DEFAULT_SYMBOLS = ("BTC", "ETH", "SOL")


def _new_hypotheses() -> list[Hypothesis]:
    """Return distinct mechanisms, not threshold variants of old families."""

    def failed_auction_confirmation(frame: pd.DataFrame) -> pd.Series:
        failed = (frame["high"].shift(1) > frame["high48_prev"].shift(1)) & (
            frame["close"].shift(1) < frame["high48_prev"].shift(1)
        )
        return (
            failed
            & (frame["close"] < frame["close"].shift(1))
            & (frame["flow_delta"] <= -0.02)
            & (frame["flow_z48"] <= -0.50)
            & (frame["close_location"] <= 0.45)
            & (frame["rvol20"] >= 0.90)
        )

    def effort_result_rejection(frame: pd.DataFrame) -> pd.Series:
        effort = (
            (frame["agg_large_buy_quote_50k"] > frame["large_buy_p95_240"])
            & (frame["large_delta_ratio_50k"] >= 0.02)
        )
        return (
            effort
            & (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["close_location"] <= 0.45)
            & (frame["flow_delta"] < frame["flow_delta"].shift(1))
            & (frame["close"] < frame["close"].shift(1))
        )

    def funding_exhaustion(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["funding_z_48"] >= 1.0)
            & (frame["funding_rate"] > 0.0)
            & (frame["flow_delta"] <= 0.0)
            & (frame["close_location"] <= 0.50)
            & (frame["rvol20"] >= 0.90)
        )

    def leader_exhaustion(frame: pd.DataFrame) -> pd.Series:
        return (
            (frame["high"] > frame["high48_prev"])
            & (frame["close"] < frame["high48_prev"])
            & (frame["relative_strength_24"] >= 0.006)
            & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
            & (frame["peer_basket_return_24"] >= 0.0)
            & (frame["flow_delta"] <= 0.0)
            & (frame["close_location"] <= 0.50)
        )

    return [
        Hypothesis(
            "upper_failed_auction_next_flow_short",
            "SHORT",
            REGIME,
            "Upper auction fails, then the next closed candle confirms negative flow before entry.",
            {"confirmation_delay": 1.0, "flow_delta_max": -0.02, "flow_z_max": -0.50},
            failed_auction_confirmation,
        ),
        Hypothesis(
            "buy_effort_no_acceptance_short",
            "SHORT",
            REGIME,
            "Large aggressive buy effort produces no upper-range acceptance and is followed by rejection.",
            {"large_buy_quantile": 0.95, "large_delta_min": 0.02, "flow_turn": True},
            effort_result_rejection,
        ),
        Hypothesis(
            "funding_exhaustion_upper_reject_short",
            "SHORT",
            REGIME,
            "Positive funding/positioning is stretched at an upper failed auction and flow turns down.",
            {"funding_z_min": 1.0, "flow_delta_max": 0.0, "rvol_min": 0.90},
            funding_exhaustion,
        ),
        Hypothesis(
            "cross_asset_leader_exhaustion_short",
            "SHORT",
            REGIME,
            "A temporary relative-strength leader makes an upper extension but cannot hold it while peers remain firm.",
            {"relative_strength_min": 0.006, "peer_return_min": 0.0, "flow_delta_max": 0.0},
            leader_exhaustion,
        ),
    ]


def run_lab(
    *,
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS,
    scope_days: int = 730,
    data_dir: str = "data/historical",
    micro_dir: str = "data/microstructure",
    context_dir: str = "data/futures_context",
) -> dict:
    frames = _load_frames(symbols, data_dir, micro_dir, context_dir, allow_derived_oi=False)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    # Keep warm-up data for indicators but prevent pre-scope regime events.
    for frame in frames.values():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        frame.attrs["_contract_regime_table"] = table

    hypotheses = _new_hypotheses()
    results: list[dict] = []
    for hypothesis in hypotheses:
        for exit_spec in _exit_grid():
            row = _coarse_one(
                hypothesis,
                exit_spec,
                frames,
                scope_start,
                holdout_days=max(1, int(round(scope_days * 0.30))),
            )
            row.pop("trades", None)
            results.append(row)

    return {
        "schema_version": REPORT_VERSION,
        "report": "SIDEWAYS_LOWVOL_SHORT_NEW_MECHANISM_LAB",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "symbols": list(symbols),
        "scope": {
            "timeframe": "1h",
            "scope_days": int(scope_days),
            "scope_start": scope_start.isoformat(),
            "scope_end": scope_end.isoformat(),
            "recent_days": 120,
            "holdout_days": max(1, int(round(scope_days * 0.30))),
            "regime": REGIME,
        },
        "lineage": {
            symbol: {"oi_source": frames[symbol].attrs.get("oi_source", "unknown")}
            for symbol in symbols
        },
        "mechanisms": [
            {"family": item.family, "mechanism": item.mechanism, "params": item.params}
            for item in hypotheses
        ],
        "search_policy": {
            "selection": "diagnostic_only",
            "exit_grid": [item.to_dict() for item in _exit_grid()],
            "no_promotion": True,
            "no_shadow": True,
        },
        "results": results,
        "report_hash": canonical_hash(results),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/sideways_lowvol_short_new_mechanism_lab_20260826_v1.json")
    args = parser.parse_args()
    report = run_lab(
        symbols=tuple(str(item).upper() for item in args.symbols),
        scope_days=max(60, int(args.scope_days)),
    )
    path = save_report(report, args.save)
    print(f"{report['report']} | results={len(report['results'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
