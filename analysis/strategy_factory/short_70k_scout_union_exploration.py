# -*- coding: utf-8 -*-
"""Exploratory union of frozen 730d SHORT core and per-coin scout motifs.

The per-coin scout was previously selected on recent windows with a different
engine.  This file replays only the declared motifs on the canonical OHLCV
frames, with a uniform closed-candle/next-open contract, to measure whether
they add independent return.  It is explicitly exploratory: no promotion and
no candidate/bundle writes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, save_report, summarize_rows  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZON = 32


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    value = frame.copy()
    table = frame.attrs.get("_contract_regime_table")
    if isinstance(table, pd.DataFrame):
        value["_is_sideways_lowvol"] = table["regime_id"].reindex(value.index).eq("SIDEWAYS_LOWVOL").fillna(False)
    else:
        value["_is_sideways_lowvol"] = False
    value["ema55"] = value["close"].ewm(span=55, adjust=False, min_periods=55).mean()
    value["ema200"] = value["close"].ewm(span=200, adjust=False, min_periods=200).mean()
    rng = (value["high20_prev"] - value["low20_prev"]).replace(0.0, np.nan)
    value["position20"] = (value["close"] - value["low20_prev"]) / rng
    value["range_expansion"] = value["range"] / value["range"].rolling(20, min_periods=5).mean()
    value["dist_mid_atr"] = (value["close"] - (value["high20_prev"] + value["low20_prev"]) / 2.0) / value["atr14"].replace(0.0, np.nan)
    value["trend_down"] = (value["ema55"] < value["ema200"]) & (value["close"] < value["ema55"])
    value["break_down"] = (value["close"] < value["low20_prev"]) & (value["close_location"] <= 0.45) & (value["range_expansion"] >= 1.0)
    # These are the exact scout motifs, evaluated on closed signal candles.
    value["btc_trend_break"] = value["trend_down"] & value["break_down"]
    value["eth_sell_accept"] = (
        (value["agg_large_sell_quote_50k"] > value["large_sell_p95_240"])
        & (value["close"] < value["low20_prev"])
        & (value["range_expansion"] >= 1.05)
        & (value["close_location"] <= 0.40)
        & (value["taker_buy_ratio"] <= 0.48)
    )
    value["sol_upper_reject"] = (
        (value["agg_large_buy_quote_50k"] > value["large_buy_p95_240"])
        & (value["high"] > value["high20_prev"])
        & (value["close"] < value["high20_prev"])
        & (value["close_location"] <= 0.45)
    )
    # Frozen 730d core, included only to measure additive/non-overlap return.
    value["core_impulse"] = (
        value["_is_sideways_lowvol"]
        &
        (value["range_position48"] <= 0.40)
        & (value["return24"] <= 0.00)
        & (value["close"] < value["ema24"])
        & (value["flow_delta"] <= -0.05)
        & (value["rvol20"] >= 1.20)
        & (value["compression_ratio96"] <= 1.00)
        & (value["efficiency_96"] >= 0.08)
        & (value["shock_ratio"] >= 1.00)
        & (value["atr_rank_240"] <= 0.65)
        & (value["peer_basket_return_24"] <= 0.0)
    )
    value["core_persistence"] = (
        value["_is_sideways_lowvol"]
        &
        (value["range_position48"] <= 0.40)
        & (value["return24"] <= 0.00)
        & (value["close"] < value["ema24"])
        & (value["flow_delta"] <= -0.05)
        & (value["rvol20"] >= 1.20)
        & (value["compression_ratio96"] <= 1.00)
        & (value["peer_basket_return_24"] <= 0.0)
    )
    table = frame.attrs.get("_contract_regime_table")
    if isinstance(table, pd.DataFrame):
        value.attrs["_contract_regime_table"] = table.copy()
    value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
    return value


def _profile() -> ExecutionProfile:
    return ExecutionProfile(profile_id="closed_candle_next_open_short_scout_union_exploration_v1", timeframe="1h", horizon_bars=HORIZON, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _event_positions(frame: pd.DataFrame, signal: pd.Series, delay: int = 4) -> list[int]:
    delayed = signal.shift(int(delay)).fillna(False).astype(bool)
    selected = non_overlapping_event_index(frame, delayed, HORIZON)
    return [int(frame.index.get_loc(ts)) for ts in selected]


def _rows(frame: pd.DataFrame, symbol: str, signal: pd.Series, family: str, delay: int = 4) -> list[dict[str, Any]]:
    profile = _profile()
    rows = replay_events(frame, _event_positions(frame, signal, delay), side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_32", HORIZON), scenario="base", timeframe="1h")
    for row in rows:
        row["symbol"] = symbol
        row["family"] = family
    return rows


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    return [r for r in rows if pd.Timestamp(r["signal_time"]) >= end - pd.Timedelta(days=int(days))]


def _wf(rows: list[dict[str, Any]], windows: int = 6) -> dict[str, Any]:
    if not rows:
        return {"status": "INSUFFICIENT", "positive_windows": 0, "windows": []}
    ordered = sorted(rows, key=lambda r: r["signal_time"])
    start, end = pd.Timestamp(ordered[0]["signal_time"]), pd.Timestamp(ordered[-1]["signal_time"])
    edges = pd.date_range(start, end + pd.Timedelta(hours=1), periods=windows + 1)
    parts, positive = [], 0
    for i in range(windows):
        sub = [r for r in ordered if edges[i] <= pd.Timestamp(r["signal_time"]) < edges[i + 1]]
        summary = summarize_rows(sub)
        ok = len(sub) >= 10 and float(summary.get("net_return_bps") or -1e18) > 0 and float(summary.get("pf") or 0.0) >= 1.0
        positive += int(ok)
        parts.append({"start": edges[i].isoformat(), "end": edges[i + 1].isoformat(), "trades": len(sub), "net_bps": summary.get("net_return_bps"), "pf": summary.get("pf"), "positive": ok})
    return {"status": "PASS" if positive >= 5 else "FAIL", "positive_windows": positive, "windows": parts}


def _union_for_symbol(frame: pd.DataFrame, symbol: str, families: tuple[str, ...], scope_start: pd.Timestamp, scope_end: pd.Timestamp) -> list[dict[str, Any]]:
    mapping = {
        "scout": ("btc_trend_break" if symbol == "BTC" else "eth_sell_accept" if symbol == "ETH" else "sol_upper_reject", 4),
        "core_impulse": ("core_impulse", 0),
        "core_persistence": ("core_persistence", 0),
    }
    candidates: list[dict[str, Any]] = []
    for family in families:
        col, delay = mapping[family]
        signal = frame[col].fillna(False).astype(bool)
        for row in _rows(frame, symbol, signal, family, delay):
            if scope_start <= pd.Timestamp(row["signal_time"]) <= scope_end:
                candidates.append(row)
    candidates.sort(key=lambda r: (pd.Timestamp(r["signal_time"]), str(r["family"])))
    selected: list[dict[str, Any]] = []
    last_exit = pd.Timestamp.min.tz_localize("UTC")
    for row in candidates:
        ts = pd.Timestamp(row["signal_time"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        if ts < last_exit:
            continue
        selected.append(row)
        last_exit = ts + pd.Timedelta(hours=HORIZON)
    return selected


def run(*, scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    frames = {s: _prep(f) for s, f in _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True).items()}
    scope_end = min(f.index.max() for f in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    portfolios = {
        "scout_selected": ("scout",),
        "core_impulse": ("core_impulse",),
        "scout_plus_core_impulse": ("scout", "core_impulse"),
        "scout_plus_core_persistence": ("scout", "core_persistence"),
        "scout_plus_both_core": ("scout", "core_impulse", "core_persistence"),
    }
    profile = _profile()
    results: list[dict[str, Any]] = []
    for name, families in portfolios.items():
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            rows.extend(_union_for_symbol(frame, symbol, families, scope_start, scope_end))
        rows.sort(key=lambda r: r["signal_time"])
        stress = []
        # Cost stress is cost-only on the exact selected event set.
        for symbol, frame in frames.items():
            for row in _union_for_symbol(frame, symbol, families, scope_start, scope_end):
                idx = int(frame.index.get_loc(pd.Timestamp(row["signal_time"])))
                # Replaying a single row with the same profile avoids mixing
                # stress sample selection with base event selection.
                fam = str(row["family"])
                col, delay = {
                    "scout": ("btc_trend_break" if symbol == "BTC" else "eth_sell_accept" if symbol == "ETH" else "sol_upper_reject", 4),
                    "core_impulse": ("core_impulse", 0),
                    "core_persistence": ("core_persistence", 0),
                }[fam]
                sig = frame[col].fillna(False).astype(bool)
                raw = replay_events(frame, [idx], side="SHORT", profile=profile, exit_spec=ExitSpec("fixed_32", HORIZON), scenario="stress", stress_bps_override=30.0, timeframe="1h")
                stress.extend(raw)
        full = summarize_rows(rows)
        recent = summarize_rows(_period(rows, scope_end, 120))
        holdout = summarize_rows(_period(rows, scope_end, max(1, int(round(scope_days * 0.30)))))
        stress_summary = summarize_rows(stress)
        results.append({"portfolio": name, "families": list(families), "full": full, "recent_120d": recent, "holdout": holdout, "stress": stress_summary, "walk_forward": _wf(rows), "trades": rows, "per_symbol": {s: summarize_rows([r for r in rows if r.get("symbol") == s]) for s in SYMBOLS}})
    return {"schema_version": "short_70k_scout_union_exploration_v1", "report": "SHORT_70K_SCOUT_UNION_EXPLORATION", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "horizon_bars": HORIZON}, "execution_contract": {"entry": "closed signal N shifted confirmation -> next 1h open", "exit": "fixed 32 bars", "cost_base_bps": 20.0, "cost_stress_bps": 60.0, "no_promotion": True}, "portfolios": results, "report_hash": canonical_hash({"portfolios": results, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat()})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--save", default="analysis/reports/short_70k_scout_union_exploration_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = save_report(report, args.save)
    print(f"Saved: {path}")
    for row in report["portfolios"]:
        print(row["portfolio"], row["full"].get("trade_count"), round(float(row["full"].get("net_return_bps") or 0.0), 1), "holdout", round(float(row["holdout"].get("net_return_bps") or 0.0), 1), "stress", round(float(row["stress"].get("net_return_bps") or 0.0), 1), row["walk_forward"].get("status"))


if __name__ == "__main__":
    main()
