# -*- coding: utf-8 -*-
"""Five-minute portfolio-equity circuit-breaker research for LONG 69k parent.

The replay marks every open BTC/ETH/SOL parent position to the closed 5m bar.
A hard account drawdown signal flattens at the next 5m open and pauses entries.
The source strategy and its individual 6% catastrophe stop remain unchanged.
Adds are excluded.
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
from analysis.strategy_factory.long_69k_parent_portfolio_frontier import _parent_only  # noqa: E402
from analysis.strategy_factory.long_69k_risk_sized_compound_v18 import (  # noqa: E402
    COST_BUFFER_PCT,
    _prepare_rows,
)


VERSION = "long_69k_parent_account_circuit_5m_v1"
INITIAL_EQUITY_USD = 100.0
STOP_PCT = 6.0
WALLET_UTILIZATION = 0.85
ROUND_TRIP_COST_BPS = 20.0
AUTOPSY = ROOT / "analysis/reports/long_69k_raw_parent_trade_autopsy_20260831.csv"
DEFAULT_JSON = ROOT / "analysis/reports/long_69k_parent_account_circuit_5m_v1_20260901.json"
DEFAULT_CSV = ROOT / "analysis/reports/long_69k_parent_account_circuit_5m_v1_20260901.csv"


@dataclass(frozen=True)
class Circuit:
    name: str
    soft_pct: float | None
    hard_pct: float | None
    pause_hours: int


CIRCUITS = (
    Circuit("baseline_no_account_circuit", None, None, 0),
    Circuit("soft7p5_hard12_pause48h", 7.5, 12.0, 48),
    Circuit("soft5_hard10_pause48h", 5.0, 10.0, 48),
    Circuit("soft7p5_hard10_pause48h", 7.5, 10.0, 48),
    Circuit("hard10_pause48h", None, 10.0, 48),
    Circuit("hard12_pause48h", None, 12.0, 48),
    Circuit("hard15_pause48h", None, 15.0, 48),
    Circuit("hard18_pause48h", None, 18.0, 48),
    Circuit("hard20_pause48h", None, 20.0, 48),
    Circuit("hard25_pause48h", None, 25.0, 48),
    Circuit("soft7p5_hard12_pause24h", 7.5, 12.0, 24),
    Circuit("soft7p5_hard12_pause72h", 7.5, 12.0, 72),
)

RISK_PROFILES = (
    {"risk_pct": 7.0, "leverage": 4.0, "global_cap_pct": 21.0},
    {"risk_pct": 8.0, "leverage": 4.0, "global_cap_pct": 24.0},
    {"risk_pct": 10.0, "leverage": 5.0, "global_cap_pct": 30.0},
)


def _utc_naive(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _load_inputs() -> tuple[list[dict[str, Any]], pd.DatetimeIndex, dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    prepared, _, diagnostics = _prepare_rows(parent_stop_pct=STOP_PCT / 100.0)
    trades = _parent_only(prepared)
    autopsy = pd.read_csv(AUTOPSY, usecols=["trade_id", "entry_price"])
    entry_prices = dict(zip(autopsy["trade_id"].astype(str), autopsy["entry_price"].astype(float)))
    for trade in trades:
        trade["entry_time"] = _utc_naive(trade["entry_time"])
        trade["exit_time"] = _utc_naive(trade["exit_time"])
        trade["entry_price"] = float(entry_prices[trade["trade_id"]])

    start = min(trade["entry_time"] for trade in trades).floor("5min")
    end = max(trade["exit_time"] for trade in trades).ceil("5min")
    timeline = pd.date_range(start, end, freq="5min")
    market: dict[str, dict[str, np.ndarray]] = {}
    missing: dict[str, int] = {}
    for symbol in ("BTC", "ETH", "SOL"):
        path = ROOT / "data/historical" / f"{symbol}USDT_5m.parquet"
        frame = pd.read_parquet(path, columns=["timestamp", "open", "close"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.tz_localize(None)
        frame = frame.set_index("timestamp").sort_index().reindex(timeline)
        missing[symbol] = int(frame[["open", "close"]].isna().any(axis=1).sum())
        if missing[symbol]:
            raise RuntimeError(f"{symbol} has {missing[symbol]} missing 5m price rows in replay window")
        market[symbol] = {
            "open": frame["open"].to_numpy(dtype=float),
            "close": frame["close"].to_numpy(dtype=float),
        }
    return trades, timeline, market, {"source": diagnostics, "missing_5m_rows": missing}


def _mark_equity(cash: float, positions: dict[str, dict[str, Any]], market: dict[str, dict[str, np.ndarray]], index: int, field: str) -> float:
    equity = float(cash)
    for position in positions.values():
        price = float(market[position["symbol"]][field][index])
        gross_bps = (price / position["entry_price"] - 1.0) * 10000.0
        marked_bps = gross_bps - ROUND_TRIP_COST_BPS
        equity += position["margin"] + position["notional"] * marked_bps / 10000.0
    return equity


def _simulate(
    trades: list[dict[str, Any]],
    timeline: pd.DatetimeIndex,
    market: dict[str, dict[str, np.ndarray]],
    *,
    risk_pct: float,
    leverage: float,
    global_cap_pct: float,
    circuit: Circuit,
) -> dict[str, Any]:
    entry_events: dict[int, list[dict[str, Any]]] = {}
    exit_events: dict[int, list[dict[str, Any]]] = {}
    locations = pd.Series(np.arange(len(timeline)), index=timeline)
    for trade in trades:
        entry_index = int(locations.loc[trade["entry_time"]])
        exit_index = int(locations.loc[trade["exit_time"]])
        entry_events.setdefault(entry_index, []).append(trade)
        exit_events.setdefault(exit_index, []).append(trade)

    cash = INITIAL_EQUITY_USD
    positions: dict[str, dict[str, Any]] = {}
    high_watermark = cash
    max_dd_pct = 0.0
    max_dd_usd = 0.0
    max_dd_peak = cash
    max_dd_trough = cash
    max_open_risk_pct = 0.0
    max_margin_pct = 0.0
    pause_until_index = -1
    soft_active = False
    soft_release_index = -1
    pending_hard_flatten = False
    hard_events = 0
    soft_events = 0
    skipped_pause = 0
    skipped_soft = 0
    scaled_entries = 0
    scheduled_exits = 0
    circuit_exits = 0
    saved_loser_bps = 0.0
    harmed_winner_bps = 0.0
    circuit_delta_bps = 0.0
    circuit_exit_details: list[dict[str, Any]] = []
    declared_distance = STOP_PCT / 100.0 + COST_BUFFER_PCT

    def close_position(trade_id: str, return_bps: float, *, reason: str, when: pd.Timestamp) -> None:
        nonlocal cash, scheduled_exits, circuit_exits, saved_loser_bps, harmed_winner_bps, circuit_delta_bps
        position = positions.pop(trade_id, None)
        if position is None:
            return
        pnl = position["notional"] * float(return_bps) / 10000.0
        cash += position["margin"] + pnl
        if reason == "ACCOUNT_CIRCUIT":
            circuit_exits += 1
            delta = float(return_bps) - float(position["source_return_bps"])
            circuit_delta_bps += delta
            if position["source_return_bps"] < 0.0 and delta > 0.0:
                saved_loser_bps += delta
            if position["source_return_bps"] > 0.0 and delta < 0.0:
                harmed_winner_bps += delta
            circuit_exit_details.append({
                "trade_id": trade_id,
                "symbol": position["symbol"],
                "time": when.isoformat(),
                "circuit_return_bps": float(return_bps),
                "source_return_bps": float(position["source_return_bps"]),
                "delta_bps": delta,
            })
        else:
            scheduled_exits += 1

    for index, timestamp in enumerate(timeline):
        # A hard breach observed at the previous close is executed at this open.
        if pending_hard_flatten:
            for trade_id, position in list(positions.items()):
                price = float(market[position["symbol"]]["open"][index])
                return_bps = (price / position["entry_price"] - 1.0) * 10000.0 - ROUND_TRIP_COST_BPS
                close_position(trade_id, return_bps, reason="ACCOUNT_CIRCUIT", when=timestamp)
            hard_events += 1
            pending_hard_flatten = False
            pause_until_index = index + int(circuit.pause_hours * 12)
            soft_active = False
            soft_release_index = -1
            high_watermark = cash

        for trade in sorted(exit_events.get(index, []), key=lambda item: item["trade_id"]):
            close_position(trade["trade_id"], trade["return_bps"], reason="SOURCE_EXIT", when=timestamp)

        if index >= pause_until_index and pause_until_index >= 0:
            pause_until_index = -1
            high_watermark = _mark_equity(cash, positions, market, index, "open")

        if soft_active and not positions and index >= soft_release_index:
            soft_active = False
            high_watermark = cash

        for trade in sorted(entry_events.get(index, []), key=lambda item: item["trade_id"]):
            if index < pause_until_index:
                skipped_pause += 1
                continue
            if soft_active:
                skipped_soft += 1
                continue
            equity = _mark_equity(cash, positions, market, index, "open")
            open_risk_usd = sum(position["risk_usd"] for position in positions.values())
            wanted_risk_usd = equity * risk_pct / 100.0
            risk_room_usd = max(0.0, equity * global_cap_pct / 100.0 - open_risk_usd)
            admitted_risk_usd = min(wanted_risk_usd, risk_room_usd)
            wanted_notional = admitted_risk_usd / declared_distance if admitted_risk_usd > 0.0 else 0.0
            admitted_notional = min(wanted_notional, max(0.0, cash * WALLET_UTILIZATION) * leverage)
            if admitted_notional <= 1e-12:
                skipped_pause += 1
                continue
            admitted_risk_usd = admitted_notional * declared_distance
            if admitted_risk_usd + 1e-9 < wanted_risk_usd:
                scaled_entries += 1
            margin = admitted_notional / leverage
            cash -= margin
            positions[trade["trade_id"]] = {
                "symbol": trade["symbol"],
                "entry_price": trade["entry_price"],
                "notional": admitted_notional,
                "margin": margin,
                "risk_usd": admitted_risk_usd,
                "source_return_bps": trade["return_bps"],
            }

        equity = _mark_equity(cash, positions, market, index, "close")
        high_watermark = max(high_watermark, equity)
        dd_usd = max(0.0, high_watermark - equity)
        dd_pct = dd_usd / high_watermark * 100.0 if high_watermark > 0.0 else 0.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
            max_dd_usd = dd_usd
            max_dd_peak = high_watermark
            max_dd_trough = equity
        open_risk = sum(position["risk_usd"] for position in positions.values())
        open_margin = sum(position["margin"] for position in positions.values())
        max_open_risk_pct = max(max_open_risk_pct, open_risk / equity * 100.0 if equity > 0.0 else float("inf"))
        max_margin_pct = max(max_margin_pct, open_margin / equity * 100.0 if equity > 0.0 else float("inf"))

        if circuit.hard_pct is not None and dd_pct >= circuit.hard_pct and positions:
            pending_hard_flatten = True
        elif circuit.soft_pct is not None and dd_pct >= circuit.soft_pct and not soft_active:
            soft_active = True
            soft_release_index = index + int(circuit.pause_hours * 12)
            soft_events += 1

    final_equity = cash + sum(position["margin"] for position in positions.values())
    return {
        "circuit": circuit.name,
        "soft_pct": circuit.soft_pct,
        "hard_pct": circuit.hard_pct,
        "pause_hours": circuit.pause_hours,
        "risk_pct": risk_pct,
        "leverage": leverage,
        "global_cap_pct": global_cap_pct,
        "final_equity_usd": final_equity,
        "return_pct": (final_equity / INITIAL_EQUITY_USD - 1.0) * 100.0,
        "max_mtm_dd_pct": max_dd_pct,
        "max_mtm_dd_usd": max_dd_usd,
        "max_dd_peak_equity_usd": max_dd_peak,
        "max_dd_trough_equity_usd": max_dd_trough,
        "max_open_declared_risk_pct": max_open_risk_pct,
        "max_margin_used_pct": max_margin_pct,
        "hard_event_count": hard_events,
        "soft_event_count": soft_events,
        "scheduled_exit_count": scheduled_exits,
        "circuit_exit_count": circuit_exits,
        "skipped_pause_entries": skipped_pause,
        "skipped_soft_entries": skipped_soft,
        "scaled_entries": scaled_entries,
        "saved_loser_bps": saved_loser_bps,
        "harmed_winner_bps": harmed_winner_bps,
        "circuit_delta_bps": circuit_delta_bps,
        "unresolved_positions": len(positions),
        "circuit_exit_details": circuit_exit_details,
    }


def run() -> tuple[dict[str, Any], pd.DataFrame]:
    trades, timeline, market, diagnostics = _load_inputs()
    results: list[dict[str, Any]] = []
    details: dict[str, list[dict[str, Any]]] = {}
    for profile in RISK_PROFILES:
        for circuit in CIRCUITS:
            result = _simulate(trades, timeline, market, circuit=circuit, **profile)
            key = f"risk{int(profile['risk_pct'])}_{circuit.name}"
            details[key] = result.pop("circuit_exit_details")
            results.append(result)
    frame = pd.DataFrame(results)
    report: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_PARENT_ACCOUNT_CIRCUIT_5M",
        "research_only": True,
        "adds_included": False,
        "execution": "closed 5m equity observation; hard breach flattens at next 5m open",
        "input_trades": len(trades),
        "timeline": {"start": timeline[0].isoformat(), "end": timeline[-1].isoformat(), "bars": len(timeline)},
        "profiles": list(RISK_PROFILES),
        "circuits": [circuit.__dict__ for circuit in CIRCUITS],
        "results": results,
        "circuit_exit_details": details,
        "diagnostics": diagnostics,
        "limitations": [
            "Portfolio MTM uses 5m closes and circuit execution uses the next 5m open; sub-5m gaps remain possible.",
            "Exact Binance maintenance-margin tiers and liquidation fees are not simulated.",
            "A circuit reset after pause starts a new high-watermark epoch for research comparability.",
            "The source 6% catastrophe-stop lifecycle is retained from the parent replay.",
        ],
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_JSON))
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    args = parser.parse_args()
    report, frame = run()
    json_path = Path(args.save).resolve()
    csv_path = Path(args.csv).resolve()
    json_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["csv"] = str(csv_path.relative_to(ROOT)).replace("\\", "/")
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    columns = [
        "risk_pct", "circuit", "final_equity_usd", "return_pct", "max_mtm_dd_pct",
        "max_mtm_dd_usd", "hard_event_count", "soft_event_count", "circuit_exit_count",
        "skipped_pause_entries", "skipped_soft_entries", "saved_loser_bps",
        "harmed_winner_bps", "circuit_delta_bps",
    ]
    print(frame[columns].to_string(index=False))
    print(json.dumps({"json": str(json_path), "csv": str(csv_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
