# -*- coding: utf-8 -*-
"""Independent parity check for the selected low-volatility impulse SHORT.

The canonical evaluator remains authoritative for research metrics.  This
small fixed-horizon replay independently recomputes the exact signal,
N+1-entry and N+48 exit keys, so a near-20k discovery result cannot be treated
as execution-clean without an explicit comparison artifact.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    _non_overlapping_signal_indices,
    _signal_indices,
    replay_events,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "SIDEWAYS_LOWVOL"
HORIZON = 48
ENTRY_LATENCY = 0
FEE_BPS_PER_SIDE = 5.0
SLIPPAGE_BPS_PER_SIDE = 5.0
ROUND_TRIP_COST_BPS = 2.0 * (FEE_BPS_PER_SIDE + SLIPPAGE_BPS_PER_SIDE)


def _signals(frame: pd.DataFrame) -> pd.Series:
    return (
        (frame["range_position48"] <= 0.40)
        & (frame["return24"] <= 0.0)
        & (frame["close"] < frame["ema24"])
        & (frame["flow_delta"] <= -0.05)
        & (frame["rvol20"] >= 1.20)
        & (frame["compression_ratio96"] <= 1.00)
        & (frame["efficiency_96"] >= 0.10)
        & (frame["shock_ratio"] >= 1.00)
        & (frame["atr_rank_240"] <= 0.65)
        & (frame["peer_basket_return_24"] <= 0.0)
    ).fillna(False).astype(bool)


def _independent_fixed_short(frame: pd.DataFrame, indices: list[int]) -> list[dict[str, Any]]:
    value = frame.sort_index()
    rows: list[dict[str, Any]] = []
    expected_delta = pd.Timedelta(hours=1)
    for signal_index in indices:
        entry_index = int(signal_index) + 1 + ENTRY_LATENCY
        exit_index = entry_index + HORIZON - 1
        if exit_index >= len(value):
            continue
        if (value.index[entry_index + 1 : exit_index + 1].to_series().diff().dropna() != expected_delta).any():
            continue
        entry = float(value["open"].iloc[entry_index])
        exit_price = float(value["close"].iloc[exit_index])
        gross = (entry - exit_price) / entry * 10000.0
        rows.append(
            {
                "signal_time": value.index[signal_index].isoformat(),
                "entry_time": value.index[entry_index].isoformat(),
                "exit_time": value.index[exit_index].isoformat(),
                "signal_index": int(signal_index),
                "entry_index": int(entry_index),
                "exit_index": int(exit_index),
                "gross_return_bps": float(gross),
                "net_return_bps": float(gross - ROUND_TRIP_COST_BPS),
            }
        )
    return rows


def run(*, scope_days: int = 730) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    profile = ExecutionProfile(
        profile_id="closed_candle_next_open_10x_lowvol_downside_persistence_short_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=FEE_BPS_PER_SIDE,
        slippage_bps_per_side=SLIPPAGE_BPS_PER_SIDE,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
        entry_latency_bars=ENTRY_LATENCY,
    )
    exit_spec = ExitSpec("fixed_48", HORIZON)
    symbols: dict[str, Any] = {}
    mismatches: list[dict[str, Any]] = []
    total_expected = total_independent = 0
    total_expected_net = total_independent_net = 0.0
    for symbol, frame in frames.items():
        table = frame.attrs["_contract_regime_table"].copy()
        table.loc[table.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
        table["regime_id"] = table["regime_id"].where(table["regime_id"].eq(REGIME), "OUT_OF_SCOPE")
        frame.attrs["_contract_regime_table"] = table
        raw = _signal_indices(frame, _signals(frame), table["regime_id"].eq(REGIME), timeframe="1h")
        eligible = _non_overlapping_signal_indices(frame, raw, horizon_bars=HORIZON + ENTRY_LATENCY)
        expected = replay_events(frame, eligible, side="SHORT", profile=profile, exit_spec=exit_spec, timeframe="1h")
        independent = _independent_fixed_short(frame, eligible)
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
    status = "PASS" if total_expected == total_independent and not mismatches and abs(total_expected_net - total_independent_net) <= 1e-9 else "FAIL"
    return {
        "schema_version": "lowvol_impulse_short_parity_v1",
        "report": "LOWVOL_DOWNSIDE_IMPULSE_SHORT_PARITY",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "candidate_id": "LOWVOL_DOWNSIDE_PERSISTENCE_SHORT",
        "candidate_version": "lowvol_downside_persistence_short_research_v1",
        "mechanism_family": "downside_impulse_boundary_e10_s100",
        "scope": {"days": scope_days, "start": scope_start.isoformat(), "end": scope_end.isoformat(), "symbols": list(SYMBOLS), "regime": REGIME},
        "profile": {"horizon_bars": HORIZON, "entry_rule": "closed_N_to_N_plus_1_open", "entry_latency_bars": ENTRY_LATENCY, "fee_bps_per_side": FEE_BPS_PER_SIDE, "slippage_bps_per_side": SLIPPAGE_BPS_PER_SIDE, "round_trip_cost_bps": ROUND_TRIP_COST_BPS, "leverage": 10.0},
        "symbols": symbols,
        "comparison": {"canonical_trade_count": total_expected, "independent_trade_count": total_independent, "canonical_net_bps": total_expected_net, "independent_net_bps": total_independent_net, "value_delta_bps": total_expected_net - total_independent_net, "mismatch_count": len(mismatches), "status": status},
        "mismatches": mismatches[:100],
        "source": "lowvol_downside_impulse_boundary_deep_v1.json",
        "report_hash": canonical_hash({"symbols": symbols, "mismatches": mismatches, "status": status}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/lowvol_downside_impulse_short_parity_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"{report['report']} | status={report['comparison']['status']} mismatches={report['comparison']['mismatch_count']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
