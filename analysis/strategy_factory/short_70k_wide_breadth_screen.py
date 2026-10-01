# -*- coding: utf-8 -*-
"""Research-only wider-universe breadth/relative-strength SHORT screen.

The mechanism is a market-state transition, not a per-coin threshold search:
breadth collapses or a coin loses/gains relative strength while accepting
below a local floor.  Signals are closed 1h candles with next-open entry and
fixed horizons.  This is an exploratory screen only; no candidate or runtime
configuration is written.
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


SYMBOLS = ("BTC", "ETH", "SOL", "ADA", "AVAX", "BNB", "DOGE", "DOT", "LINK", "LTC", "XRP")
HORIZONS = (12, 24, 48, 72)
SCOPE_DAYS = 730
COST_BPS = 20.0


def _load() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for symbol in SYMBOLS:
        table = pd.read_parquet(Path("data/historical") / f"{symbol}USDT_1h.parquet", columns=["timestamp", "open", "high", "low", "close", "volume", "delta_ratio"])
        table["timestamp"] = pd.to_datetime(table["timestamp"], unit="ms", utc=True)
        table = table.set_index("timestamp").sort_index()
        table["ret3"] = table["close"].pct_change(3)
        table["ret6"] = table["close"].pct_change(6)
        table["ret24"] = table["close"].pct_change(24)
        table["low12_prev"] = table["low"].rolling(12, min_periods=12).min().shift(1)
        table["low24_prev"] = table["low"].rolling(24, min_periods=24).min().shift(1)
        rng = (table["high"] - table["low"]).replace(0.0, np.nan)
        table["close_loc"] = ((table["close"] - table["low"]) / rng).clip(0.0, 1.0).fillna(0.5)
        table["volume_ratio"] = table["volume"] / table["volume"].rolling(24, min_periods=12).mean()
        frames[symbol] = table
    close = pd.DataFrame({s: f["close"] for s, f in frames.items()})
    ret6 = close.pct_change(6)
    ret24 = close.pct_change(24)
    breadth6 = (ret6 > 0.0).mean(axis=1)
    breadth24 = (ret24 > 0.0).mean(axis=1)
    basket6 = ret6.median(axis=1)
    basket24 = ret24.median(axis=1)
    for symbol, frame in frames.items():
        frame["breadth6"] = breadth6.reindex(frame.index)
        frame["breadth24"] = breadth24.reindex(frame.index)
        frame["breadth6_change"] = breadth6.diff(6).reindex(frame.index)
        frame["basket6"] = basket6.reindex(frame.index)
        frame["basket24"] = basket24.reindex(frame.index)
        frame["relative6"] = frame["ret6"] - frame["basket6"]
        frame["relative24"] = frame["ret24"] - frame["basket24"]
    return frames


def _state_entry(condition: pd.Series, cooldown: int) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    return value & ~value.shift(1).rolling(int(cooldown), min_periods=1).max().fillna(False).astype(bool)


def _families(f: pd.DataFrame) -> dict[str, pd.Series]:
    floor = f["close"] < f["low12_prev"]
    weak_flow = (f["delta_ratio"] <= -0.02) | (f["ret3"] <= -0.001)
    return {
        "breadth_collapse_break": _state_entry((f["breadth24"] <= 0.35) & (f["breadth6_change"] <= -0.18) & floor & (f["close_loc"] <= 0.45) & weak_flow, 24),
        "breadth_downtrend_acceptance": _state_entry((f["breadth6"] <= 0.35) & (f["breadth24"] <= 0.45) & floor & (f["ret6"] <= -0.003) & weak_flow, 24),
        "relative_weakness_break": _state_entry((f["relative6"] <= -0.006) & floor & (f["close_loc"] <= 0.45) & weak_flow, 24),
        "relative_leader_exhaustion": _state_entry((f["relative24"] >= 0.012) & (f["ret3"] <= -0.001) & floor & (f["close_loc"] <= 0.45), 24),
        "btc_lead_breadth_catchdown": _state_entry((f["breadth6"] <= 0.45) & (f["breadth6_change"] <= -0.12) & floor & (f["ret6"] <= -0.002), 24),
    }


def _events(signal: pd.Series, index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp, horizon: int) -> list[int]:
    mask = signal.reindex(index).fillna(False).astype(bool) & (index >= start) & (index < end)
    selected = np.flatnonzero(mask.to_numpy())
    out: list[int] = []; last = -10**12
    for item in selected:
        item = int(item)
        if item - last < int(horizon):
            continue
        if item + int(horizon) < len(index):
            out.append(item); last = item
    return out


def _stats(values: list[float]) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None, "win_rate": None}
    win = float(a[a > 0].sum()); loss = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "avg_bps": float(a.mean()), "pf": float(win / loss) if loss else None, "win_rate": float((a > 0).mean())}


def _values(frame: pd.DataFrame, indices: list[int], horizon: int) -> list[float]:
    opens = frame["open"].to_numpy(dtype=float); closes = frame["close"].to_numpy(dtype=float); out: list[float] = []
    for idx in indices:
        entry = opens[idx + 1]; exit_price = closes[idx + int(horizon)]
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            out.append((entry - exit_price) / entry * 10000.0 - COST_BPS)
    return out


def run(*, scope_days: int = SCOPE_DAYS, min_trades: int = 20, regime: str = "ALL_CONTEXT") -> dict[str, Any]:
    frames = _load(); end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        regime_table = classify_regimes(frame, timeframe="1h")
        regime_mask = pd.Series(True, index=frame.index) if regime == "ALL_CONTEXT" else (regime_table["regime_id"] == regime)
        for family, signal in _families(frame).items():
            signal = signal & regime_mask.fillna(False)
            for horizon in HORIZONS:
                train_idx = _events(signal, frame.index, start, split, horizon); hold_idx = _events(signal, frame.index, split, end, horizon)
                train = _stats(_values(frame, train_idx, horizon)); hold = _stats(_values(frame, hold_idx, horizon)); full = _stats(_values(frame, train_idx + hold_idx, horizon))
                rows.append({"symbol": symbol, "family": family, "horizon_1h": horizon, "train": train, "holdout": hold, "full": full, "selection_score": float(train["net_bps"]) if int(train["trades"]) >= int(min_trades) else -1e18})
    ranked = sorted(rows, key=lambda x: float(x["selection_score"]), reverse=True)
    return {"schema_version": "short_70k_wide_breadth_screen_v2", "report": "SHORT_70K_WIDE_BREADTH_SCREEN", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat(), "regime": regime}, "cost_bps": COST_BPS, "target_net_bps": 70000.0, "rows": rows, "top_results": ranked[:50], "report_hash": canonical_hash(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--min-trades", type=int, default=20); parser.add_argument("--regime", default="ALL_CONTEXT", choices=["ALL_CONTEXT", "HIGH_VOL_TREND", "SIDEWAYS_LOWVOL", "TRANSITION"]); parser.add_argument("--save", default="analysis/reports/short_70k_wide_breadth_screen_1h_730d_20260831.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days)), min_trades=max(1, int(args.min_trades)), regime=str(args.regime).upper()); path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} | rows={len(report['rows'])}"); [print(x['symbol'], x['family'], x['horizon_1h'], x['full']['trades'], round(float(x['full']['net_bps']), 1), 'train', round(float(x['train']['net_bps']), 1), 'hold', round(float(x['holdout']['net_bps']), 1)) for x in report['top_results'][:30]]


if __name__ == "__main__":
    main()
