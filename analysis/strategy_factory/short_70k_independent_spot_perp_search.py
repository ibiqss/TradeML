# -*- coding: utf-8 -*-
"""Bounded independent spot/perpetual SHORT mechanism screen.

This screen deliberately does *not* require the frozen downside-impulse core.
It tests whether a spot/perp basis state (premium/rollover or perp-led
selling) is itself a repeatable short setup.  It is train/holdout research
only; no candidate or runtime artefact is created.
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
from analysis.strategy_factory.short_70k_spot_basis_search import _join_spot  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZONS = (4, 8, 12, 24, 48, 96)
COST_BPS = 20.0
TARGET_BPS = 70_000.0


def _state_entry(condition: pd.Series, cooldown: int = 48) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    recent = value.shift(1).rolling(cooldown, min_periods=1).max().fillna(False)
    return value & ~recent.astype(bool)


def _families() -> dict[str, tuple[str, Callable[[pd.DataFrame], pd.Series]]]:
    def premium_rollover(f: pd.DataFrame) -> pd.Series:
        return _state_entry(
            (f["basis_z240"] >= 1.0)
            & (f["basis_change6"] <= -5.0)
            & (f["close"] < f["ema12"])
            & (f["flow_delta"] <= 0.0)
        )

    def premium_rejection(f: pd.DataFrame) -> pd.Series:
        return _state_entry(
            (f["basis_bps"] >= 5.0)
            & (f["high"] > f["high48_prev"])
            & (f["close"] < f["high48_prev"])
            & (f["close_location"] <= 0.45)
            & (f["basis_change6"] <= 0.0)
        )

    def perp_leads_down(f: pd.DataFrame) -> pd.Series:
        return _state_entry(
            (f["basis_bps"] >= 5.0)
            & ((f["futures_return24"] - f["spot_return24"]) <= -0.0025)
            & (f["close"] < f["ema24"])
            & (f["flow_delta"] <= -0.02)
        )

    def spot_buy_absorption_fails(f: pd.DataFrame) -> pd.Series:
        return _state_entry(
            (f["basis_bps"] >= 5.0)
            & (f["spot_taker_buy_ratio"] <= 0.48)
            & (f["high"] > f["high48_prev"])
            & (f["close"] < f["high48_prev"])
            & (f["close_location"] <= 0.40)
        )

    def premium_extension_break(f: pd.DataFrame) -> pd.Series:
        return _state_entry(
            (f["basis_change6"] >= 5.0)
            & (f["basis_bps"] >= 5.0)
            & (f["return24"] >= 0.005)
            & (f["close"] < f["ema12"])
            & (f["flow_delta"] <= 0.0)
        )

    def basis_z_reversal(f: pd.DataFrame) -> pd.Series:
        return _state_entry(
            (f["basis_z240"] >= 1.5)
            & (f["basis_change6"] <= -10.0)
            & (f["return24"] <= 0.0)
            & (f["flow_delta"] <= 0.0)
        )

    return {
        "premium_rollover": ("basis premium + rollover", premium_rollover),
        "premium_rejection": ("premium upper rejection", premium_rejection),
        "perp_leads_down": ("perpetual leads spot downside", perp_leads_down),
        "spot_absorption_failure": ("weak spot taker support at premium rejection", spot_buy_absorption_fails),
        "premium_extension_break": ("premium extension then bearish break", premium_extension_break),
        "basis_z_reversal": ("extreme basis z-score reversal", basis_z_reversal),
    }


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    value = signal.reindex(frame.index).fillna(False).astype(bool); value &= frame.index >= start; value &= frame.index <= end
    return [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, value, horizon)]


def _returns(frame: pd.DataFrame, indices: list[int], horizon: int) -> list[float]:
    out: list[float] = []
    for i in indices:
        if i + horizon >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1]); close = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0.0 and np.isfinite(close):
            out.append((entry - close) / entry * 10000.0 - COST_BPS)
    return out


def _stats(values: list[float]) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=float)
    if not len(arr):
        return {"trades": 0, "net_bps": None, "pf": None, "avg_bps": None, "win_rate": None}
    wins = float(arr[arr > 0].sum()); losses = float(-arr[arr < 0].sum())
    return {"trades": int(len(arr)), "net_bps": float(arr.sum()), "pf": float(wins / losses) if losses else None, "avg_bps": float(arr.mean()), "win_rate": float((arr > 0).mean())}


def run(scope_days: int = SCOPE_DAYS) -> dict[str, object]:
    frames = _join_spot(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    end = min(f["spot_close"].dropna().index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    rows: list[dict[str, object]] = []
    for name, (description, fn) in _families().items():
        for horizon in HORIZONS:
            train: list[float] = []; hold: list[float] = []; full: list[float] = []; counts: dict[str, int] = {}
            for symbol, frame in frames.items():
                events = _events(frame, fn(frame), horizon, start, end); counts[symbol] = len(events)
                tr = [i for i in events if frame.index[i] < split]; ho = [i for i in events if frame.index[i] >= split]
                train.extend(_returns(frame, tr, horizon)); hold.extend(_returns(frame, ho, horizon)); full.extend(_returns(frame, events, horizon))
            tr_s = _stats(train); ho_s = _stats(hold); fu_s = _stats(full)
            rows.append({"family": name, "description": description, "horizon_bars": horizon, "counts": counts, "train": tr_s, "holdout": ho_s, "full": fu_s, "selection_score": float(tr_s["net_bps"] or -1e18) if int(tr_s["trades"] or 0) >= 20 else -1e18})
    rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    return {
        "schema_version": "short_70k_independent_spot_perp_search_v1", "report": "SHORT_70K_INDEPENDENT_SPOT_PERP_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()},
        "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "cost_bps": COST_BPS, "no_promotion": True},
        "data_sources": {"futures_1h": "data/historical", "spot_1h": "data/spot_historical", "basis": "futures_close/spot_close", "context": "flow/OI/funding"}, "search_policy": {"families": list(_families()), "horizons": list(HORIZONS), "selection": "train-only net bps, cooldown 48 bars, no core dependency"}, "rows": rows, "report_hash": canonical_hash(rows),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=SCOPE_DAYS); p.add_argument("--save", default="analysis/reports/short_70k_independent_spot_perp_search_1h_730d_20260831.json"); a = p.parse_args(); r = run(scope_days=max(60, int(a.scope_days))); path = Path(a.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8"); print(f"Saved: {path} | rows={len(r['rows'])}");
    for x in r["rows"]: print(x["family"],x["horizon_bars"],x["full"]["trades"],round(float(x["full"]["net_bps"] or 0),1),"train",round(float(x["train"]["net_bps"] or 0),1),"hold",round(float(x["holdout"]["net_bps"] or 0),1))


if __name__ == "__main__":
    main()
