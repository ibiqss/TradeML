# -*- coding: utf-8 -*-
"""Exit and timing diagnostics for frozen SOLUSDT 1h sniper motifs.

The motifs already beat random controls but failed shifted-control identity.
This script asks where the path actually pays: fixed horizons, MFE/MAE timing,
and a small set of frozen dynamic exits. It is research-only and does not create
blueprints, strategy candidates, or live configs.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    cost_series,
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.sniper_motif_validation import motifs  # noqa: E402


HORIZONS = (4, 8, 12, 16, 24)
MAX_DYNAMIC_BARS = 24


@dataclass(frozen=True)
class ExitProfile:
    name: str
    description: str
    fn: Callable[[pd.DataFrame, pd.Index, str], np.ndarray]


def _ensure_exit_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    if "atr14" not in out.columns:
        out["atr14"] = tr.rolling(14, min_periods=14).mean()
    if "vwap96" not in out.columns:
        out["vwap96"] = (out["close"] * out["volume"]).rolling(96, min_periods=20).sum() / out["volume"].rolling(96, min_periods=20).sum()
    if "ema21" not in out.columns:
        out["ema21"] = out["close"].ewm(span=21, adjust=False, min_periods=21).mean()
    return out


def _direction(side: str) -> float:
    return 1.0 if side.upper() == "LONG" else -1.0


def _cost_at(frame: pd.DataFrame, loc: int, exit_loc: int) -> float:
    costs = cost_series(frame, EventStudyConfig(horizon=max(exit_loc - loc, 1), side="LONG", cost_model="dynamic"))
    value = costs.iloc[loc] if loc < len(costs) else np.nan
    return float(value) if np.isfinite(value) else 30.0


def _pnl(entry: float, exit_price: float, side: str, cost_bps: float) -> float:
    return ((exit_price - entry) / entry) * 10000.0 * _direction(side) - cost_bps


def _profile_fixed(horizon: int) -> ExitProfile:
    def run(frame: pd.DataFrame, events: pd.Index, side: str) -> np.ndarray:
        config = EventStudyConfig(horizon=horizon, side=side, cost_model="dynamic")
        return pnl_for_events(frame, events, config)

    return ExitProfile(f"fixed_{horizon}h", f"Exit exactly after {horizon} closed 1h bars", run)


def _profile_atr_stop_time(stop_atr: float, max_bars: int) -> ExitProfile:
    def run(frame: pd.DataFrame, events: pd.Index, side: str) -> np.ndarray:
        rows = []
        direction = _direction(side)
        for loc in frame.index.get_indexer(events):
            if loc < 0 or loc + max_bars >= len(frame):
                continue
            entry = float(frame["open"].iloc[loc + 1])
            atr = float(frame["atr14"].iloc[loc])
            if not np.isfinite(entry) or not np.isfinite(atr) or atr <= 0:
                continue
            stop = entry - direction * stop_atr * atr
            exit_price = float(frame["close"].iloc[loc + max_bars])
            exit_loc = loc + max_bars
            for j in range(loc + 1, loc + max_bars + 1):
                high = float(frame["high"].iloc[j])
                low = float(frame["low"].iloc[j])
                hit = low <= stop if side.upper() == "LONG" else high >= stop
                if hit:
                    exit_price = stop
                    exit_loc = j
                    break
            rows.append(_pnl(entry, exit_price, side, _cost_at(frame, loc, exit_loc)))
        return np.asarray(rows, dtype=float)

    return ExitProfile(f"atr_stop_{stop_atr:g}_max_{max_bars}h", f"{stop_atr:g} ATR stop, otherwise max {max_bars}h", run)


def _profile_retrace_after_1atr(retrace: float, max_bars: int) -> ExitProfile:
    def run(frame: pd.DataFrame, events: pd.Index, side: str) -> np.ndarray:
        rows = []
        direction = _direction(side)
        for loc in frame.index.get_indexer(events):
            if loc < 0 or loc + max_bars >= len(frame):
                continue
            entry = float(frame["open"].iloc[loc + 1])
            atr = float(frame["atr14"].iloc[loc])
            if not np.isfinite(entry) or not np.isfinite(atr) or atr <= 0:
                continue
            best_fav = 0.0
            activated = False
            exit_price = float(frame["close"].iloc[loc + max_bars])
            exit_loc = loc + max_bars
            for j in range(loc + 1, loc + max_bars + 1):
                high = float(frame["high"].iloc[j])
                low = float(frame["low"].iloc[j])
                close = float(frame["close"].iloc[j])
                fav = (high - entry) if side.upper() == "LONG" else (entry - low)
                best_fav = max(best_fav, fav)
                if best_fav >= atr:
                    activated = True
                if activated:
                    current_fav = (close - entry) if side.upper() == "LONG" else (entry - close)
                    if current_fav <= best_fav * (1.0 - retrace):
                        exit_price = close
                        exit_loc = j
                        break
            rows.append(_pnl(entry, exit_price, side, _cost_at(frame, loc, exit_loc)))
        return np.asarray(rows, dtype=float)

    pct = int(retrace * 100)
    return ExitProfile(f"retrace_{pct}_after_1atr_max_{max_bars}h", f"After +1ATR, exit on {pct}% favorable retrace or max {max_bars}h", run)


def _profile_vwap_snap(max_bars: int) -> ExitProfile:
    def run(frame: pd.DataFrame, events: pd.Index, side: str) -> np.ndarray:
        rows = []
        for loc in frame.index.get_indexer(events):
            if loc < 0 or loc + max_bars >= len(frame):
                continue
            entry = float(frame["open"].iloc[loc + 1])
            exit_price = float(frame["close"].iloc[loc + max_bars])
            exit_loc = loc + max_bars
            for j in range(loc + 1, loc + max_bars + 1):
                close = float(frame["close"].iloc[j])
                vwap = float(frame["vwap96"].iloc[j])
                if not np.isfinite(vwap):
                    continue
                reached = close >= vwap if side.upper() == "LONG" else close <= vwap
                if reached:
                    exit_price = close
                    exit_loc = j
                    break
            rows.append(_pnl(entry, exit_price, side, _cost_at(frame, loc, exit_loc)))
        return np.asarray(rows, dtype=float)

    return ExitProfile(f"vwap_snap_max_{max_bars}h", f"Exit when close reaches 96h VWAP or max {max_bars}h", run)


def _profile_momentum_fade(max_bars: int) -> ExitProfile:
    def run(frame: pd.DataFrame, events: pd.Index, side: str) -> np.ndarray:
        rows = []
        for loc in frame.index.get_indexer(events):
            if loc < 0 or loc + max_bars >= len(frame):
                continue
            entry = float(frame["open"].iloc[loc + 1])
            exit_price = float(frame["close"].iloc[loc + max_bars])
            exit_loc = loc + max_bars
            for j in range(loc + 4, loc + max_bars + 1):
                close = float(frame["close"].iloc[j])
                ema21 = float(frame["ema21"].iloc[j])
                prev_close = float(frame["close"].iloc[j - 1])
                if not np.isfinite(ema21):
                    continue
                if side.upper() == "LONG":
                    fade = close < prev_close and close < ema21
                else:
                    fade = close > prev_close and close > ema21
                if fade:
                    exit_price = close
                    exit_loc = j
                    break
            rows.append(_pnl(entry, exit_price, side, _cost_at(frame, loc, exit_loc)))
        return np.asarray(rows, dtype=float)

    return ExitProfile(f"momentum_fade_max_{max_bars}h", f"Exit on EMA21 momentum fade after 4h or max {max_bars}h", run)


def exit_profiles() -> list[ExitProfile]:
    return [
        *[_profile_fixed(h) for h in HORIZONS],
        _profile_atr_stop_time(1.5, 16),
        _profile_atr_stop_time(2.0, 16),
        _profile_retrace_after_1atr(0.35, 24),
        _profile_retrace_after_1atr(0.50, 24),
        _profile_vwap_snap(24),
        _profile_momentum_fade(24),
    ]


def path_diagnostics(frame: pd.DataFrame, events: pd.Index, side: str, max_bars: int = MAX_DYNAMIC_BARS) -> dict[str, Any]:
    direction = _direction(side)
    rows = []
    hourly = {str(h): {"mfe": [], "mae": [], "close_ret": []} for h in range(1, max_bars + 1)}
    for loc in frame.index.get_indexer(events):
        if loc < 0 or loc + max_bars >= len(frame):
            continue
        entry = float(frame["open"].iloc[loc + 1])
        if not np.isfinite(entry) or entry <= 0:
            continue
        best_mfe = -np.inf
        best_mae = -np.inf
        time_to_mfe = None
        time_to_mae = None
        for h in range(1, max_bars + 1):
            window = frame.iloc[loc + 1 : loc + h + 1]
            if side.upper() == "LONG":
                mfe = (float(window["high"].max()) - entry) / entry * 10000.0
                mae = (entry - float(window["low"].min())) / entry * 10000.0
            else:
                mfe = (entry - float(window["low"].min())) / entry * 10000.0
                mae = (float(window["high"].max()) - entry) / entry * 10000.0
            close_ret = ((float(frame["close"].iloc[loc + h]) - entry) / entry) * 10000.0 * direction
            hourly[str(h)]["mfe"].append(max(0.0, mfe))
            hourly[str(h)]["mae"].append(max(0.0, mae))
            hourly[str(h)]["close_ret"].append(close_ret)
            if mfe > best_mfe:
                best_mfe = mfe
                time_to_mfe = h
            if mae > best_mae:
                best_mae = mae
                time_to_mae = h
        rows.append({"time_to_mfe": time_to_mfe, "time_to_mae": time_to_mae})

    hourly_summary = {}
    for h, values in hourly.items():
        mfe = np.asarray(values["mfe"], dtype=float)
        mae = np.asarray(values["mae"], dtype=float)
        close_ret = np.asarray(values["close_ret"], dtype=float)
        hourly_summary[h] = {
            "avg_mfe_bps": float(np.nanmean(mfe)) if len(mfe) else None,
            "avg_mae_bps": float(np.nanmean(mae)) if len(mae) else None,
            "mfe_mae_ratio": float(np.nanmean(mfe) / np.nanmean(mae)) if len(mfe) and np.nanmean(mae) > 0 else None,
            "avg_close_ret_bps": float(np.nanmean(close_ret)) if len(close_ret) else None,
            "hit_rate_close": float(np.nanmean(close_ret > 0)) if len(close_ret) else None,
        }
    t_mfe = [row["time_to_mfe"] for row in rows if row["time_to_mfe"] is not None]
    t_mae = [row["time_to_mae"] for row in rows if row["time_to_mae"] is not None]
    return {
        "events": int(len(rows)),
        "time_to_mfe_median_bars": float(np.median(t_mfe)) if t_mfe else None,
        "time_to_mae_median_bars": float(np.median(t_mae)) if t_mae else None,
        "hourly": hourly_summary,
    }


def _classify_exit(stats: dict[str, Any], baseline: dict[str, Any]) -> str:
    pf = stats.get("profit_factor")
    pnl = stats.get("total_pnl_bps")
    dd = stats.get("max_drawdown_bps")
    if pf is None or pnl is None or pnl <= 0:
        return "EXIT_REJECT"
    if pf >= 1.4 and pnl > 0 and dd is not None and dd <= baseline.get("max_drawdown_bps", 10**9):
        return "EXIT_IMPROVES_OR_MATCHES"
    if pf >= 1.2 and pnl > 0:
        return "EXIT_RESEARCH_MORE"
    return "EXIT_WEAK"


def analyze_motif(motif) -> dict[str, Any]:
    frame = _ensure_exit_features(motif.frame_builder())
    signal = motif.signal_builder(frame)
    events = event_index(frame, signal, MAX_DYNAMIC_BARS)
    profiles = exit_profiles()
    exit_results = {}
    for profile in profiles:
        pnl = profile.fn(frame, events, motif.side)
        exit_results[profile.name] = {
            "description": profile.description,
            **summarize_pnl(pnl),
        }
    baseline_key = f"fixed_{motif.fixed_exit_bars}h"
    baseline = exit_results.get(baseline_key, {})
    for result in exit_results.values():
        result["decision"] = _classify_exit(result, baseline)
    ranked = sorted(
        [
            {"name": name, **stats}
            for name, stats in exit_results.items()
            if stats.get("profit_factor") is not None
        ],
        key=lambda item: (item.get("profit_factor") or -1, item.get("total_pnl_bps") or -10**9),
        reverse=True,
    )
    return {
        "name": motif.name,
        "side": motif.side,
        "mechanism": motif.mechanism,
        "events": int(len(events)),
        "baseline_exit": baseline_key,
        "path_diagnostics": path_diagnostics(frame, events, motif.side),
        "exit_results": exit_results,
        "ranked_exits": ranked,
        "recommendation": ranked[0]["name"] if ranked else None,
    }


def build_report() -> dict[str, Any]:
    results = [analyze_motif(motif) for motif in motifs()]
    return {
        "schema_version": "exit_diagnostics_study_v1",
        "report": "SOL_1H_EXIT_DIAGNOSTICS_STUDY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "profiles": [profile.name for profile in exit_profiles()],
        "results": results,
        "summary": {
            "best_exit_by_motif": {item["name"]: item["recommendation"] for item in results},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/exit_diagnostics_study_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | motifs={len(report['results'])}")
    for result in report["results"]:
        best = result["ranked_exits"][0] if result["ranked_exits"] else {}
        print(
            f"{result['name']}: events={result['events']} | best={best.get('name')} "
            f"PF={best.get('profit_factor')} pnl={best.get('total_pnl_bps')} "
            f"dd={best.get('max_drawdown_bps')}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
