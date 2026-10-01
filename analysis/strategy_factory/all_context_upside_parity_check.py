# -*- coding: utf-8 -*-
"""Independent fixed-horizon parity check for the upside-acceptance LONG lead.

The canonical research evaluator remains the source of the contract report;
this module intentionally replays the same eligible signal set with a small,
separate fixed-horizon implementation.  It reports mismatched lifecycle keys
and return totals without promoting anything.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    _non_overlapping_signal_indices,
    _signal_indices,
    replay_events,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
ENTRY_LATENCY = 2
SLOPE_FLOOR = 0.005
FEE_BPS = 10.0
SLIPPAGE_BPS = 10.0


def _signals(frame: pd.DataFrame) -> pd.Series:
    slope = frame["ema24"] / frame["ema24"].shift(12) - 1.0
    return (
        (frame["range_position48"] >= 0.60)
        & (frame["return24"] >= 0.0)
        & (frame["close"] > frame["ema24"])
        & (frame["flow_delta"] >= 0.02)
        & (frame["rvol20"] >= 1.0)
        & (frame["peer_basket_return_24"] >= 0.0)
        & (slope >= SLOPE_FLOOR)
    ).fillna(False).astype(bool)


def _independent_fixed_long(frame: pd.DataFrame, indices: list[int]) -> list[dict[str, Any]]:
    value = frame.sort_index()
    rows: list[dict[str, Any]] = []
    for signal_index in indices:
        entry_index = int(signal_index) + 1 + ENTRY_LATENCY
        exit_index = entry_index + HORIZON - 1
        if exit_index >= len(value):
            continue
        expected = pd.Timedelta(hours=1)
        if (value.index[entry_index + 1 : exit_index + 1].to_series().diff().dropna() != expected).any():
            continue
        entry = float(value["open"].iloc[entry_index])
        exit_price = float(value["close"].iloc[exit_index])
        gross = (exit_price - entry) / entry * 10000.0
        rows.append({
            "signal_time": value.index[signal_index].isoformat(),
            "entry_time": value.index[entry_index].isoformat(),
            "exit_time": value.index[exit_index].isoformat(),
            "signal_index": int(signal_index),
            "entry_index": int(entry_index),
            "exit_index": int(exit_index),
            "gross_return_bps": float(gross),
            "net_return_bps": float(gross - FEE_BPS - SLIPPAGE_BPS),
        })
    return rows


def run(*, scope_days: int = 730) -> dict[str, Any]:
    from analysis.pipeline_contracts import ExecutionProfile
    from analysis.strategy_factory.research_experiment import ExitSpec

    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    profile = ExecutionProfile(
        profile_id="parity_closed_candle_next_open_fixed48_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=ENTRY_LATENCY,
    )
    exit_spec = ExitSpec("fixed_48", HORIZON)
    symbols: dict[str, Any] = {}
    total_expected = total_independent = 0
    total_expected_net = total_independent_net = 0.0
    mismatches: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table.loc[table.index >= scope_start, "regime_id"] = "ALL_CONTEXT"
        frame.attrs["_contract_regime_table"] = table
        raw = _signal_indices(frame, _signals(frame), table["regime_id"].eq("ALL_CONTEXT"), timeframe="1h")
        eligible = _non_overlapping_signal_indices(frame, raw, horizon_bars=HORIZON + ENTRY_LATENCY)
        expected = replay_events(frame, eligible, side="LONG", profile=profile, exit_spec=exit_spec, timeframe="1h")
        independent = _independent_fixed_long(frame, eligible)
        expected_keys = {(x["signal_time"], x["entry_time"], x["exit_time"]): x for x in expected}
        independent_keys = {(x["signal_time"], x["entry_time"], x["exit_time"]): x for x in independent}
        for key in sorted(set(expected_keys) ^ set(independent_keys)):
            mismatches.append({"symbol": symbol, "key": key, "kind": "missing_or_extra"})
        for key in sorted(set(expected_keys) & set(independent_keys)):
            a = float(expected_keys[key]["net_return_bps"])
            b = float(independent_keys[key]["net_return_bps"])
            if abs(a - b) > 1e-9:
                mismatches.append({"symbol": symbol, "key": key, "kind": "return_mismatch", "canonical": a, "independent": b})
        expected_net = sum(float(x["net_return_bps"]) for x in expected)
        independent_net = sum(float(x["net_return_bps"]) for x in independent)
        symbols[symbol] = {
            "raw_signal_count": len(raw),
            "eligible_signal_count": len(eligible),
            "canonical_count": len(expected),
            "independent_count": len(independent),
            "canonical_net_bps": expected_net,
            "independent_net_bps": independent_net,
            "value_delta_bps": expected_net - independent_net,
        }
        total_expected += len(expected)
        total_independent += len(independent)
        total_expected_net += expected_net
        total_independent_net += independent_net
    return {
        "schema_version": "long_parity_check_v1",
        "report": "ALL_CONTEXT_UPSIDE_ACCEPTANCE_LONG_PARITY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "candidate_id": "ALL_CONTEXT_UPSIDE_ACCEPTANCE_LONG",
        "scope": {"days": scope_days, "start": scope_start.isoformat(), "end": scope_end.isoformat(), "symbols": list(SYMBOLS)},
        "profile": {"horizon_bars": HORIZON, "entry_rule": "N+1+2_bars_open", "entry_latency_bars": ENTRY_LATENCY, "slope_floor": SLOPE_FLOOR, "fee_bps_round_trip": FEE_BPS, "slippage_bps_round_trip": SLIPPAGE_BPS},
        "symbols": symbols,
        "comparison": {
            "canonical_trade_count": total_expected,
            "independent_trade_count": total_independent,
            "canonical_net_bps": total_expected_net,
            "independent_net_bps": total_independent_net,
            "value_delta_bps": total_expected_net - total_independent_net,
            "mismatch_count": len(mismatches),
            "status": "PASS" if total_expected == total_independent and not mismatches and abs(total_expected_net - total_independent_net) <= 1e-9 else "FAIL",
        },
        "mismatches": mismatches[:100],
        "source": "all_context_upside_latency_long_research_v2.json",
        "report_hash": canonical_hash({"symbols": symbols, "mismatches": mismatches}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/all_context_upside_acceptance_long_parity_slope05_lat2_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"{report['report']} | status={report['comparison']['status']} mismatches={report['comparison']['mismatch_count']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
