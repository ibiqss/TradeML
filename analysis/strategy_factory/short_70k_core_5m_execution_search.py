# -*- coding: utf-8 -*-
"""Research-only 5m execution overlay for the frozen 1h SHORT core.

The 1h signal is frozen and selected before this screen.  Only the entry
timing/confirmation inside the following 5m bars changes.  This is not a new
alpha claim and it never writes a candidate or runtime configuration.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZON_5M = 576  # 48 hours from the actual 5m entry
CONFIRM_WINDOW = 12  # one hour after the closed 1h signal
COST_BPS = 20.0
TARGET_BPS = 70_000.0


def _regime(frame: pd.DataFrame) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False)


def _persistence(frame: pd.DataFrame) -> pd.Series:
    return (
        _regime(frame)
        & (frame["range_position48"] <= 0.40)
        & (frame["return24"] <= 0.0)
        & (frame["close"] < frame["ema24"])
        & (frame["flow_delta"] <= -0.05)
        & (frame["rvol20"] >= 1.20)
        & (frame["compression_ratio96"] <= 1.00)
        & (frame["peer_basket_return_24"] <= 0.0)
    )


def _core_signal(frame: pd.DataFrame, symbol: str) -> pd.Series:
    base = (
        _persistence(frame)
        & (frame["efficiency_96"] >= 0.08)
        & (frame["shock_ratio"] >= 1.00)
        & (frame["atr_rank_240"] <= 0.65)
    )
    if symbol == "BTC":
        return base & (frame["range_position48"] <= 0.30)
    if symbol == "SOL":
        return _persistence(frame) & (frame["close"] < frame["ema96"])
    return base


def _load_5m(symbol: str) -> pd.DataFrame:
    hist = pd.read_parquet(Path("data/historical") / f"{symbol}USDT_5m.parquet")
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], unit="ms", utc=True)
    hist = hist.set_index("timestamp").sort_index()
    metrics_path = Path("data/futures_context") / f"{symbol}USDT_metrics_5m.parquet"
    if metrics_path.exists():
        metrics = pd.read_parquet(metrics_path)
        metrics["create_time"] = pd.to_datetime(metrics["create_time"], unit="ms", utc=True)
        metrics = metrics.set_index("create_time").sort_index()
        keep = [c for c in ("sum_open_interest", "sum_taker_long_short_vol_ratio") if c in metrics.columns]
        if keep:
            hist = hist.join(metrics[keep], how="left")
    hist["flow5"] = pd.to_numeric(hist.get("delta_ratio"), errors="coerce")
    hist["taker5"] = pd.to_numeric(hist.get("sum_taker_long_short_vol_ratio"), errors="coerce")
    hist["oi5"] = pd.to_numeric(hist.get("sum_open_interest"), errors="coerce")
    hist["oi_ret12"] = hist["oi5"].pct_change(12)
    hist["close_loc5"] = (hist["close"] - hist["low"]) / (hist["high"] - hist["low"]).replace(0.0, np.nan)
    hist["rvol48"] = hist["quote_volume"] / hist["quote_volume"].rolling(48, min_periods=24).mean()
    hist["range"] = hist["high"] - hist["low"]
    hist["range_mean48"] = hist["range"].rolling(48, min_periods=24).mean()
    return hist


def _first_trigger(window: pd.DataFrame, rule: str, anchor: float | None) -> int | None:
    n = min(CONFIRM_WINDOW, len(window))
    if rule.startswith("fixed_"):
        return int(rule.split("_")[-1]) if int(rule.split("_")[-1]) < len(window) else None
    for j in range(n):
        row = window.iloc[j]
        prev_close = float(window["close"].iloc[j - 1]) if j else float(row["open"])
        flow = float(row.get("flow5", np.nan))
        if rule == "bearish_flow" and row["close"] < row["open"] and row["close"] < prev_close and flow <= -0.10:
            return j + 1
        if rule == "failed_reclaim" and anchor is not None and row["high"] >= anchor and row["close"] < anchor and flow <= 0.0:
            return j + 1
        if rule == "downside_break" and j >= 2 and row["close"] < float(window["low"].iloc[max(0, j - 3):j].min()) and flow <= -0.05:
            return j + 1
        if rule == "flow_oi_rollover" and row["close"] < prev_close and flow <= -0.05 and float(row.get("oi_ret12", np.nan)) <= -0.002:
            return j + 1
        if rule == "weak_retest" and row["close"] < row["open"] and row["close_loc5"] <= 0.35 and float(row.get("rvol48", np.nan)) >= 1.0:
            return j + 1
    return None


def _trade_return(frame5: pd.DataFrame, entry_idx: int) -> float | None:
    exit_idx = entry_idx + HORIZON_5M
    if entry_idx >= len(frame5) or exit_idx >= len(frame5):
        return None
    entry = float(frame5["open"].iloc[entry_idx]); exit_price = float(frame5["close"].iloc[exit_idx])
    if not np.isfinite(entry) or entry <= 0.0 or not np.isfinite(exit_price):
        return None
    return (entry - exit_price) / entry * 10000.0 - COST_BPS


def _stats(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=float)
    if not len(arr):
        return {"trades": 0, "net_bps": None, "pf": None, "avg_bps": None, "win_rate": None}
    wins = float(arr[arr > 0].sum()); losses = float(-arr[arr < 0].sum())
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()), "pf": float(wins / losses) if losses else None, "avg_bps": float(arr.mean()), "win_rate": float((arr > 0).mean())}


def run(scope_days: int = SCOPE_DAYS) -> dict[str, object]:
    frames1h = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames5m = {s: _load_5m(s) for s in SYMBOLS}
    end = min(x.index.max() for x in frames1h.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    rules = ("fixed_0", "fixed_1", "fixed_3", "fixed_6", "fixed_12", "bearish_flow", "failed_reclaim", "downside_break", "flow_oi_rollover", "weak_retest")
    rows: list[dict[str, object]] = []
    for rule in rules:
        full_values: list[float] = []; train_values: list[float] = []; hold_values: list[float] = []; counts: dict[str, int] = {}
        for symbol in SYMBOLS:
            f1 = frames1h[symbol]; f5 = frames5m[symbol]; signal = _core_signal(f1, symbol).fillna(False).astype(bool)
            signal &= f1.index >= start; signal &= f1.index <= end
            events = [ts for ts in non_overlapping_event_index(f1, signal, 48) if ts + pd.Timedelta(hours=1) in f5.index]
            vals: list[tuple[pd.Timestamp, float]] = []
            for ts in events:
                decision = ts + pd.Timedelta(hours=1)
                decision_idx = int(f5.index.get_loc(decision))
                window = f5.iloc[decision_idx: decision_idx + CONFIRM_WINDOW + 2]
                anchor_val = float(f1.loc[ts, "high48_prev"]) if np.isfinite(f1.loc[ts, "high48_prev"]) else None
                delay = _first_trigger(window, rule, anchor_val)
                if delay is None:
                    continue
                ret = _trade_return(f5, decision_idx + delay)
                if ret is not None:
                    vals.append((ts, ret))
            counts[symbol] = len(vals); full_values.extend(v for _, v in vals); train_values.extend(v for ts, v in vals if ts < split); hold_values.extend(v for ts, v in vals if ts >= split)
        tr = _stats(train_values); ho = _stats(hold_values); fu = _stats(full_values)
        rows.append({"rule": rule, "horizon_5m": HORIZON_5M, "confirm_window_5m": CONFIRM_WINDOW, "counts": counts, "train": tr, "holdout": ho, "full": fu, "selection_score": float(tr["net_bps"] or -1e18) if int(tr["trades"] or 0) >= 20 else -1e18})
    rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    return {
        "schema_version": "short_70k_core_5m_execution_search_v1", "report": "SHORT_70K_CORE_5M_EXECUTION_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS),
        "scope": {"signal_timeframe": "1h", "execution_timeframe": "5m", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()},
        "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "execution": {"signal": "frozen symbol-adaptive 1h core", "entry": "decision at signal close; optional next 5m open after causal confirmation", "exit": "48h / 576 5m bars", "cost_bps": COST_BPS},
        "search_policy": {"rules": list(rules), "selection": "train-only net bps, minimum 20 train trades", "no_future_data": True}, "rows": rows, "report_hash": canonical_hash(rows),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=SCOPE_DAYS); p.add_argument("--save", default="analysis/reports/short_70k_core_5m_execution_search_1h_730d_20260831.json"); args = p.parse_args()
    r = run(scope_days=max(60, int(args.scope_days))); path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} | rows={len(r['rows'])}")
    for x in r["rows"]: print(x["rule"], x["full"]["trades"], round(float(x["full"]["net_bps"] or 0), 1), "train", round(float(x["train"]["net_bps"] or 0), 1), "hold", round(float(x["holdout"]["net_bps"] or 0), 1))


if __name__ == "__main__":
    main()
