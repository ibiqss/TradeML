# -*- coding: utf-8 -*-
"""Reversible de-risk overlay for LONG late maturity vs short transition.

A causal acceptance alarm reduces only part of the parent.  The reduced slice
is restored after a closed-5m reclaim of entry or trigger AVWAP.  This tests the
hypothesis that binary exits harm recovery winners while temporary de-risking
can retain their later expansion.
"""

from __future__ import annotations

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


VERSION = "long_69k_reversible_short_transition_derisk_v1"
REPORTS = ROOT / "analysis/reports"
TRADES = REPORTS / "long_69k_raw_parent_trade_autopsy_20260831.csv"
FEATURES = REPORTS / "long_69k_late_maturity_short_transition_features_v1_20260901.csv"
REPORT = REPORTS / "long_69k_reversible_short_transition_derisk_v1_20260901.json"
CSV = REPORTS / "long_69k_reversible_short_transition_derisk_v1_20260901.csv"
COST_BPS = 20.0

HOURS = (18, 24)
FRACTIONS = (0.25, 0.50)
RECLAIM_WINDOWS = (12, 24)
RECLAIM_MODES = ("entry", "avwap")
RULES = (
    "accept90_sellflow",
    "accept90_weak_breadth",
    "accept90_sellflow_weak_breadth",
)


def _utc_naive(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _load_price(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frame = pd.read_parquet(
        ROOT / "data/historical" / f"{symbol}USDT_5m.parquet",
        columns=["timestamp", "open", "close"],
    )
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    return frame.set_index("timestamp").sort_index().loc[start:end]


def _condition(frame: pd.DataFrame, rule: str) -> pd.Series:
    base = frame["below_entry_fraction_6h"] >= 0.90
    if "sellflow" in rule:
        base &= frame["delta_ratio_6h"] < 0.0
    if "weak_breadth" in rule:
        base &= frame["peer_positive_count_6h"] <= 1
    return base


def _summary(series: pd.Series) -> dict[str, Any]:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    winners = values[values > 0.0]
    losers = values[values < 0.0]
    equity = np.cumsum(values)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])
    return {
        "n": int(len(values)),
        "net_bps": float(values.sum()),
        "pf": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "dd_bps": float(np.max(peaks[1:] - equity)) if len(values) else 0.0,
    }


def _period(frame: pd.DataFrame) -> dict[str, Any]:
    delta = frame["alt_bps"] - frame["base_bps"]
    win = frame["outcome"] == "WIN"
    loss = ~win
    fired = frame["fired"]
    saved = float(delta.loc[loss & (delta > 0.0)].sum())
    sacrificed = float(delta.loc[win & (delta < 0.0)].sum())
    return {
        "base": _summary(frame["base_bps"]),
        "alternative": _summary(frame["alt_bps"]),
        "delta_bps": float(delta.sum()),
        "triggers": int(fired.sum()),
        "reentries": int(frame["reentered"].sum()),
        "loser_saved_bps": saved,
        "winner_sacrificed_bps": sacrificed,
        "saved_to_sacrificed": saved / abs(sacrificed) if sacrificed < 0.0 else None,
        "winner_improved_bps": float(delta.loc[win & (delta > 0.0)].sum()),
        "loser_harmed_bps": float(delta.loc[loss & (delta < 0.0)].sum()),
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    ordered = frame.sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    folds = [_period(ordered.iloc[index]) for index in np.array_split(np.arange(len(ordered)), 5)]
    return {
        "full": _period(ordered),
        "train": _period(ordered.iloc[:150]),
        "tune": _period(ordered.iloc[150:200]),
        "lockbox": _period(ordered.iloc[200:250]),
        "positive_folds": int(sum(fold["delta_bps"] > 0.0 for fold in folds)),
        "folds": folds,
        "by_symbol": {symbol: _period(group) for symbol, group in ordered.groupby("symbol", sort=True)},
    }


def _scenario_ledger(
    trades: pd.DataFrame,
    features: pd.DataFrame,
    frames: dict[str, pd.DataFrame],
    *,
    hour: int,
    rule: str,
    fraction: float,
    reclaim_mode: str,
    reclaim_window: int,
) -> pd.DataFrame:
    snapshot = features[features["checkpoint_hour"] == hour].copy()
    alarms = snapshot.loc[_condition(snapshot, rule)].set_index("trade_id")
    rows: list[dict[str, Any]] = []
    for trade in trades.to_dict(orient="records"):
        base_bps = float(trade["source_net_bps"])
        result = {
            "trade_id": trade["trade_id"], "symbol": trade["symbol"], "signal_time": trade["signal_time"],
            "outcome": trade["outcome"], "path_family": trade["path_family"], "base_bps": base_bps,
            "alt_bps": base_bps, "fired": False, "reentered": False, "reentry_delay_hours": None,
        }
        if trade["trade_id"] not in alarms.index:
            rows.append(result)
            continue
        alarm = alarms.loc[trade["trade_id"]]
        decision = _utc_naive(alarm["decision_time"])
        source_exit = _utc_naive(trade["exit_time"])
        entry_price = float(trade["entry_price"])
        derisk_net_bps = float(alarm["next_open_net_bps"])
        derisk_price = entry_price * (1.0 + (derisk_net_bps + COST_BPS) / 10000.0)
        source_exit_price = entry_price * (1.0 + (base_bps + COST_BPS) / 10000.0)
        alarm_close = entry_price * (1.0 + float(alarm["close_return_bps"]) / 10000.0)
        trigger_avwap = alarm_close / (1.0 + float(alarm["close_vs_avwap_bps"]) / 10000.0)
        reclaim_level = entry_price if reclaim_mode == "entry" else trigger_avwap
        search_end = min(source_exit, decision + pd.Timedelta(hours=reclaim_window))
        path = frames[str(trade["symbol"])].loc[(frames[str(trade["symbol"])].index >= decision) & (frames[str(trade["symbol"])].index < search_end)]
        reclaimed = path[path["close"].astype(float) > reclaim_level]
        slice_bps = derisk_net_bps
        if not reclaimed.empty:
            reclaim_close_time = reclaimed.index[0]
            following = frames[str(trade["symbol"])].loc[frames[str(trade["symbol"])].index > reclaim_close_time]
            if not following.empty and following.index[0] < source_exit:
                reentry_time = following.index[0]
                reentry_price = float(following["open"].iloc[0])
                second_leg_bps = (source_exit_price / reentry_price - 1.0) * 10000.0 - COST_BPS
                slice_bps += second_leg_bps
                result["reentered"] = True
                result["reentry_delay_hours"] = float((reentry_time - decision).total_seconds() / 3600.0)
        result["fired"] = True
        result["alt_bps"] = (1.0 - fraction) * base_bps + fraction * slice_bps
        rows.append(result)
    return pd.DataFrame(rows)


def run() -> dict[str, Any]:
    trades = pd.read_csv(TRADES).sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    features = pd.read_csv(FEATURES)
    if len(trades) != 250 or not np.isclose(trades["source_net_bps"].sum(), 69255.74988684537, atol=1e-6):
        raise RuntimeError("Frozen parent mismatch")
    start = _utc_naive(trades["entry_time"].min()) - pd.Timedelta(hours=1)
    end = _utc_naive(trades["exit_time"].max()) + pd.Timedelta(hours=1)
    frames = {symbol: _load_price(symbol, start, end) for symbol in ("BTC", "ETH", "SOL")}
    results: list[dict[str, Any]] = []
    ledgers: list[pd.DataFrame] = []
    for hour in HOURS:
        for rule in RULES:
            for fraction in FRACTIONS:
                for reclaim_mode in RECLAIM_MODES:
                    for reclaim_window in RECLAIM_WINDOWS:
                        ledger = _scenario_ledger(
                            trades, features, frames, hour=hour, rule=rule, fraction=fraction,
                            reclaim_mode=reclaim_mode, reclaim_window=reclaim_window,
                        )
                        metrics = _evaluate(ledger)
                        name = f"h{hour}_{rule}_cut{int(fraction*100)}_{reclaim_mode}_w{reclaim_window}h"
                        results.append({
                            "name": name, "hour": hour, "rule": rule, "fraction": fraction,
                            "reclaim_mode": reclaim_mode, "reclaim_window_hours": reclaim_window, "metrics": metrics,
                        })
                        ledger.insert(0, "scenario", name)
                        ledgers.append(ledger)
    eligible = [
        item for item in results
        if item["metrics"]["train"]["delta_bps"] > 0.0
        and item["metrics"]["tune"]["delta_bps"] > 0.0
        and item["metrics"]["train"]["triggers"] >= 3
        and item["metrics"]["tune"]["triggers"] >= 1
    ]
    eligible.sort(key=lambda item: min(item["metrics"]["train"]["delta_bps"], item["metrics"]["tune"]["delta_bps"]), reverse=True)
    selected = eligible[0] if eligible else None
    lockbox_pass = bool(
        selected
        and selected["metrics"]["lockbox"]["delta_bps"] > 0.0
        and (selected["metrics"]["lockbox"]["saved_to_sacrificed"] or 0.0) > 1.0
    )
    payload: dict[str, Any] = {
        "schema_version": VERSION,
        "report": "LONG_69K_REVERSIBLE_SHORT_TRANSITION_DERISK",
        "research_only": True,
        "parent_core": {"trades": len(trades), "net_bps": float(trades["source_net_bps"].sum()), "status": "FROZEN"},
        "grid": {"hours": HOURS, "rules": RULES, "fractions": FRACTIONS, "reclaim_modes": RECLAIM_MODES, "reclaim_windows": RECLAIM_WINDOWS},
        "scenario_count": len(results),
        "results": results,
        "selected_pre_lockbox": selected,
        "selected_lockbox_pass": lockbox_pass,
        "decision": "RAW_SCHEDULER_REPLAY_REQUIRED" if lockbox_pass else "NO_ROBUST_REVERSIBLE_DERISK",
        "ledger": str(CSV.relative_to(ROOT)).replace("\\", "/"),
    }
    pd.concat(ledgers, ignore_index=True).to_csv(CSV, index=False, encoding="utf-8-sig", float_format="%.12g")
    payload["report_hash"] = canonical_hash({**payload, "report_hash": None})
    REPORT.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run()
    top = sorted(
        [
            {
                "name": item["name"], "full": item["metrics"]["full"]["delta_bps"],
                "train": item["metrics"]["train"]["delta_bps"], "tune": item["metrics"]["tune"]["delta_bps"],
                "lockbox": item["metrics"]["lockbox"]["delta_bps"], "triggers": item["metrics"]["full"]["triggers"],
                "reentries": item["metrics"]["full"]["reentries"], "saved_ratio": item["metrics"]["full"]["saved_to_sacrificed"],
            }
            for item in result["results"]
        ],
        key=lambda item: item["full"], reverse=True,
    )[:12]
    print(json.dumps({"decision": result["decision"], "selected": result["selected_pre_lockbox"], "top": top}, indent=2, ensure_ascii=False, default=str))
