# -*- coding: utf-8 -*-
"""Bounded, research-only SHORT search for an exhaustion -> breakdown sequence.

This is intentionally not another threshold sweep of the frozen downside
impulse core.  A signal is emitted only when a causal upside auction failure is
followed by a bearish acceptance/rollover condition on a closed candle.  The
screen is a cheap pre-filter; any promising row must still pass the canonical
execution evaluator before it can be considered an observation bundle.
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
HORIZONS = (4, 8, 12, 24, 48, 96)
COST_BPS = 20.0
TARGET_BPS = 70_000.0


def _scope_regime(frame: pd.DataFrame, regime: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame) or "regime_id" not in table:
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(regime).fillna(False)


def _state_entry(condition: pd.Series, cooldown: int = 24) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    previous = value.shift(1).rolling(cooldown, min_periods=1).max().fillna(False)
    return value & ~previous.astype(bool)


def _families() -> dict[str, tuple[str, Callable[[pd.DataFrame], pd.Series]]]:
    """Pre-register distinct causal stories before reading any result."""

    def derived(f: pd.DataFrame) -> pd.DataFrame:
        x = f.copy()
        x["upper_wick_pct"] = (x["high"] - x[["open", "close"]].max(axis=1)) / x["close"].replace(0.0, np.nan)
        x["range_pct"] = x["range"] / x["close"].replace(0.0, np.nan)
        x["failure_low"] = x["low"].shift(1)
        x["failure_high"] = x["high"].shift(1)
        x["failure_close"] = x["close"].shift(1)
        return x

    def upper_failure(f: pd.DataFrame) -> pd.Series:
        x = derived(f)
        setup = (
            _scope_regime(x, "SIDEWAYS_LOWVOL")
            & (x["high"] > x["high48_prev"])
            & (x["close"] < x["high48_prev"])
            & (x["close_location"] <= 0.45)
            & (x["upper_wick_pct"] >= 0.002)
        )
        confirm = (x["close"] < x["low"].shift(1)) & (x["flow_delta"] <= -0.01)
        return _state_entry(setup.shift(1).fillna(False) & confirm, cooldown=24)

    def crowded_rollover(f: pd.DataFrame) -> pd.Series:
        x = derived(f)
        setup = (
            _scope_regime(x, "SIDEWAYS_LOWVOL")
            & (x["high"] > x["high48_prev"])
            & (x["return24"] >= 0.01)
            & (x["oi_pct_6"] >= 0.005)
            & (x["funding_z_48"] >= 0.0)
        )
        confirm = (x["close"] < x["ema12"]) & (x["flow_delta"] <= 0.0) & (x["oi_pct_6"] < x["oi_pct_6"].shift(1))
        return _state_entry(setup.shift(1).fillna(False) & confirm, cooldown=24)

    def leader_failure(f: pd.DataFrame) -> pd.Series:
        x = derived(f)
        setup = (
            _scope_regime(x, "SIDEWAYS_LOWVOL")
            & (x["relative_strength_24"] >= 0.005)
            & (x["peer_basket_return_24"] <= 0.0)
            & (x["high"] >= x["high48_prev"])
        )
        confirm = (
            (x["relative_strength_24"] < x["relative_strength_24"].shift(1))
            & (x["close"] < x["ema12"])
            & (x["flow_delta"] <= -0.01)
        )
        return _state_entry(setup.shift(1).fillna(False) & confirm, cooldown=24)

    def shock_reject(f: pd.DataFrame) -> pd.Series:
        x = derived(f)
        setup = (
            (_scope_regime(x, "SIDEWAYS_SHOCK") | _scope_regime(x, "HIGH_VOL_TREND"))
            & (x["shock_ratio"] >= 1.35)
            & (x["high"] > x["high48_prev"])
            & (x["close"] < x["high48_prev"])
            & (x["upper_wick_pct"] >= 0.003)
        )
        confirm = (x["close"] < x["low"].shift(1)) & (x["flow_delta"] <= -0.02)
        return _state_entry(setup.shift(1).fillna(False) & confirm, cooldown=24)

    def trend_retest(f: pd.DataFrame) -> pd.Series:
        x = derived(f)
        setup = (
            (_scope_regime(x, "HIGH_VOL_TREND") | _scope_regime(x, "TRANSITION"))
            & (x["ema24"] < x["ema96"])
            & (x["high"] >= x["ema24"])
            & (x["close"] < x["ema24"])
            & (x["flow_delta"] <= -0.01)
        )
        confirm = (x["close"] < x["low"].shift(1)) & (x["range"] >= x["range20_mean"])
        return _state_entry(setup & confirm, cooldown=24)

    def funding_unwind(f: pd.DataFrame) -> pd.Series:
        x = derived(f)
        setup = (
            _scope_regime(x, "SIDEWAYS_LOWVOL")
            & (x["funding_z_48"] >= 1.0)
            & (x["oi_pct_6"] >= 0.005)
            & (x["return24"] >= 0.005)
        )
        confirm = (x["oi_pct_6"] < 0.0) & (x["flow_delta"] <= -0.01) & (x["close"] < x["ema12"])
        return _state_entry(setup.shift(1).fillna(False) & confirm, cooldown=24)

    return {
        "upper_failure_breakdown": ("SIDEWAYS_LOWVOL", upper_failure),
        "crowded_long_rollover": ("SIDEWAYS_LOWVOL", crowded_rollover),
        "leader_failure": ("SIDEWAYS_LOWVOL", leader_failure),
        "shock_rejection_breakdown": ("SIDEWAYS_SHOCK|HIGH_VOL_TREND", shock_reject),
        "trend_retest_breakdown": ("HIGH_VOL_TREND|TRANSITION", trend_retest),
        "funding_oi_unwind": ("SIDEWAYS_LOWVOL", funding_unwind),
    }


def _stats(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "avg_bps": None}
    wins = float(arr[arr > 0].sum()); losses = float(-arr[arr < 0].sum())
    return {
        "trades": int(len(arr)), "net_bps": float(arr.sum()),
        "pf": float(wins / losses) if losses else None,
        "win_rate": float((arr > 0).mean()), "avg_bps": float(arr.mean()),
    }


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    s = signal.reindex(frame.index).fillna(False).astype(bool)
    s &= frame.index >= start; s &= frame.index <= end
    return [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, s, horizon)]


def _returns(frame: pd.DataFrame, events: list[int], horizon: int) -> list[float]:
    out: list[float] = []
    for i in events:
        if i + horizon >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1]); exit_price = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            out.append((entry - exit_price) / entry * 10000.0 - COST_BPS)
    return out


def run(scope_days: int = 730) -> dict[str, object]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(x.index.max() for x in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    rows: list[dict[str, object]] = []
    for name, (regime, fn) in _families().items():
        for horizon in HORIZONS:
            train: list[float] = []; hold: list[float] = []; full: list[float] = []; counts: dict[str, int] = {}
            for symbol, frame in frames.items():
                events = _events(frame, fn(frame), horizon, start, end); counts[symbol] = len(events)
                train_events = [i for i in events if frame.index[i] < split]; hold_events = [i for i in events if frame.index[i] >= split]
                train.extend(_returns(frame, train_events, horizon)); hold.extend(_returns(frame, hold_events, horizon)); full.extend(_returns(frame, events, horizon))
            tr = _stats(train); ho = _stats(hold); fu = _stats(full)
            rows.append({"family": name, "declared_regime": regime, "horizon_bars": horizon, "counts": counts, "train": tr, "holdout": ho, "full": fu, "selection_score": float(tr["net_bps"] or -1e18) if int(tr["trades"] or 0) >= 20 else -1e18})
    rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    return {
        "schema_version": "short_70k_exhaustion_sequence_search_v1", "report": "SHORT_70K_EXHAUSTION_SEQUENCE_SEARCH",
        "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()},
        "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"},
        "search_policy": {"families": list(_families()), "horizons": list(HORIZONS), "entry": "closed signal N -> next open N+1", "cost_bps": COST_BPS, "selection": "train-only net bps, minimum 20 train events"},
        "rows": rows, "report_hash": canonical_hash(rows),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--save", default="analysis/reports/short_70k_exhaustion_sequence_search_1h_730d_20260831.json"); args = p.parse_args()
    report = run(scope_days=max(60, int(args.scope_days))); path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} | rows={len(report['rows'])}")
    for row in report["rows"][:25]:
        full = row["full"]; train = row["train"]; hold = row["holdout"]
        print(row["family"], row["horizon_bars"], full["trades"], round(float(full["net_bps"] or 0), 1), "train", round(float(train["net_bps"] or 0), 1), "hold", round(float(hold["net_bps"] or 0), 1))


if __name__ == "__main__":
    main()
