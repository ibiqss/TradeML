# -*- coding: utf-8 -*-
"""Train/holdout search of the pre-registered all-regime SHORT motifs.

This is an exploratory bridge for motifs that were previously selected on
short recent windows.  It uses the canonical 1h OHLCV/context frames and the
same closed-candle -> next-open fixed-horizon return definition.  No candidate
or runtime artifact is created; only a report is written.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
DELAYS = (0, 1, 2, 3, 4, 5, 6)
HORIZONS = (8, 12, 16, 20, 24, 32, 48, 72)
COST_BPS = 20.0


@dataclass(frozen=True)
class Motif:
    name: str
    description: str
    fn: Callable[[pd.DataFrame], pd.Series]


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ema21"] = out["close"].ewm(span=21, adjust=False, min_periods=21).mean()
    out["ema55"] = out["close"].ewm(span=55, adjust=False, min_periods=55).mean()
    out["ema200"] = out["close"].ewm(span=200, adjust=False, min_periods=200).mean()
    rng20 = (out["high20_prev"] - out["low20_prev"]).replace(0.0, np.nan)
    out["position20"] = (out["close"] - out["low20_prev"]) / rng20
    out["range_expansion"] = out["range"] / out["range"].rolling(20, min_periods=5).mean()
    out["dist_mid_atr"] = (out["close"] - (out["high20_prev"] + out["low20_prev"]) / 2.0) / out["atr14"].replace(0.0, np.nan)
    out["prior6_low"] = out["low"].rolling(6, min_periods=4).min().shift(1)
    out["large_delta_6"] = out["large_delta_ratio_50k"].rolling(6, min_periods=3).sum()
    out["trend_down"] = (out["ema55"] < out["ema200"]) & (out["close"] < out["ema55"])
    out["break_down"] = (out["close"] < out["low20_prev"]) & (out["close_location"] <= 0.45) & (out["range_expansion"] >= 1.0)
    out["delta_reversal_short"] = (out["delta_ratio"].rolling(3, min_periods=3).sum().shift(1) > 0.25) & (out["delta_ratio"] < 0.0) & (out["close"] < out["open"])
    return out


def _motifs() -> tuple[Motif, ...]:
    return (
        Motif("upper_range_weak_close_short", "Upper-range stretch fails with a weak close.", lambda f: (f["dist_mid_atr"] >= 1.0) & (f["close_location"] <= 0.35)),
        Motif("upper_range_hidden_distribution_short", "Green-looking rally has large-flow distribution and weak taker participation.", lambda f: (f["close"] > f["open"]) & (f["close_location"] >= 0.50) & (f["large_delta_ratio_50k"] <= -0.10) & (f["taker_buy_ratio"] <= 0.48) & ((f["session"] == "Asia") | (f["position20"] > 0.60))),
        Motif("upper_reject_large_buy_exhaustion_short", "Large buyers sweep the top but fail to hold the breakout.", lambda f: (f["agg_large_buy_quote_50k"] > f["large_buy_p95_240"]) & (f["high"] > f["high20_prev"]) & (f["close"] < f["high20_prev"]) & (f["close_location"] <= 0.45)),
        Motif("quiet_upper_reversion_short", "Quiet upper-range stretch fades without range expansion.", lambda f: (f["position20"] >= 0.70) & (f["range_expansion"] <= 0.75) & (f["close_location"] <= 0.55)),
        Motif("delta_reversal_short", "Prior buy-pressure burst flips into a red close.", lambda f: f["delta_reversal_short"]),
        Motif("trend_break_down_short", "Downtrend accepts a local-low break.", lambda f: f["trend_down"] & f["break_down"]),
        Motif("sell_acceptance_breakdown_short", "Large sell flow is accepted below a local low.", lambda f: (f["agg_large_sell_quote_50k"] > f["large_sell_p95_240"]) & (f["close"] < f["low20_prev"]) & (f["range_expansion"] >= 1.05) & (f["close_location"] <= 0.40) & (f["taker_buy_ratio"] <= 0.48)),
        Motif("early6_sell_pressure_short", "Multi-hour large-flow deterioration precedes a lower close.", lambda f: (f["close"] <= f["prior6_low"]) & (f["close_location"] <= 0.50) & (f["large_delta_6"] <= -0.06)),
    )


def _events(frame: pd.DataFrame, signal: pd.Series, delay: int, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    value = signal.shift(int(delay)).fillna(False).astype(bool).to_numpy()
    positions = np.flatnonzero(value)
    if not len(positions):
        return np.asarray([], dtype=int)
    index = frame.index
    positions = np.asarray([i for i in positions if start <= index[i] <= end and i + 1 < len(frame) and i + horizon < len(frame)], dtype=int)
    if not len(positions):
        return positions
    kept: list[int] = []
    last = -(int(horizon) + 1)
    for i in positions:
        if int(i) - last >= int(horizon) + 1:
            kept.append(int(i)); last = int(i)
    return np.asarray(kept, dtype=int)


def _values(frame: pd.DataFrame, events: np.ndarray, horizon: int, extra_cost: float = 0.0) -> np.ndarray:
    if not len(events):
        return np.asarray([], dtype=float)
    entry = pd.to_numeric(frame["open"].iloc[events + 1], errors="coerce").to_numpy(dtype=float)
    exit_price = pd.to_numeric(frame["close"].iloc[events + horizon], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(entry) & (entry > 0.0) & np.isfinite(exit_price)
    return ((entry[valid] - exit_price[valid]) / entry[valid] * 10000.0) - COST_BPS - float(extra_cost)


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    if not len(values):
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "max_dd_bps": None}
    wins = float(values[values > 0.0].sum()); losses = float(-values[values < 0.0].sum())
    curve = np.cumsum(values); dd = np.maximum.accumulate(curve) - curve
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "pf": float(wins / losses) if losses > 0 else None, "win_rate": float((values > 0.0).mean()), "max_dd_bps": float(dd.max()) if len(dd) else 0.0}


def run(*, scope_days: int = SCOPE_DAYS) -> dict[str, Any]:
    base = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(f) for s, f in base.items()}
    scope_end = min(f.index.max() for f in frames.values()); scope_start = scope_end - pd.Timedelta(days=int(scope_days)); split = scope_start + (scope_end - scope_start) * 0.70
    motifs = _motifs()
    rows: list[dict[str, Any]] = []
    per_symbol: dict[str, list[dict[str, Any]]] = {s: [] for s in SYMBOLS}
    for symbol, frame in frames.items():
        for motif in motifs:
            raw = motif.fn(frame).fillna(False).astype(bool)
            for delay in DELAYS:
                for horizon in HORIZONS:
                    events = _events(frame, raw, delay, horizon, scope_start, scope_end)
                    train_events = np.asarray([i for i in events if frame.index[i] < split], dtype=int)
                    hold_events = np.asarray([i for i in events if frame.index[i] >= split], dtype=int)
                    train, hold, full = _values(frame, train_events, horizon), _values(frame, hold_events, horizon), _values(frame, events, horizon)
                    row = {"symbol": symbol, "motif": motif.name, "description": motif.description, "delay": int(delay), "horizon": int(horizon), "train": _stats(train), "holdout": _stats(hold), "full": _stats(full)}
                    # Train ranking demands at least 20 events; holdout is
                    # reported untouched and is never used in selection.
                    row["train_score"] = float(row["train"]["net_bps"] or -1e18) if int(row["train"]["trades"] or 0) >= 20 else -1e18
                    per_symbol[symbol].append(row)
                    rows.append(row)
    selected: dict[str, dict[str, Any]] = {}
    for symbol in SYMBOLS:
        ranked = sorted(per_symbol[symbol], key=lambda r: float(r["train_score"]), reverse=True)
        selected[symbol] = ranked[0] if ranked else {}
    adaptive_rows: list[dict[str, Any]] = []
    for symbol, row in selected.items():
        if not row: continue
        f = frames[symbol]; motif = next(m for m in motifs if m.name == row["motif"]); events = _events(f, motif.fn(f).fillna(False), int(row["delay"]), int(row["horizon"]), scope_start, scope_end)
        adaptive_rows.extend([{**{"symbol": symbol, "motif": row["motif"], "delay": row["delay"], "horizon": row["horizon"]}, "signal_time": f.index[i].isoformat(), "net_bps": float(v)} for i, v in zip(events, _values(f, events, int(row["horizon"])))])
    adaptive_rows.sort(key=lambda r: r["signal_time"])
    def union_stats(extra_cost: float = 0.0) -> dict[str, Any]:
        values = np.asarray([r["net_bps"] - extra_cost for r in adaptive_rows], dtype=float)
        train = np.asarray([r["net_bps"] - extra_cost for r in adaptive_rows if pd.Timestamp(r["signal_time"]) < split], dtype=float)
        hold = np.asarray([r["net_bps"] - extra_cost for r in adaptive_rows if pd.Timestamp(r["signal_time"]) >= split], dtype=float)
        return {"full": _stats(values), "train": _stats(train), "holdout": _stats(hold), "stress": _stats(values - 30.0), "selected": selected}
    # Common variants are ranked on train sum across all coins.  This provides
    # a less flexible comparator to the per-symbol adaptive upper bound.
    common: list[dict[str, Any]] = []
    for motif in motifs:
        for delay in DELAYS:
            for horizon in HORIZONS:
                vals_train: list[float] = []; vals_hold: list[float] = []; vals_full: list[float] = []
                for symbol, frame in frames.items():
                    sig = motif.fn(frame).fillna(False); ev = _events(frame, sig, delay, horizon, scope_start, scope_end)
                    vals_train.extend(_values(frame, np.asarray([i for i in ev if frame.index[i] < split], dtype=int), horizon)); vals_hold.extend(_values(frame, np.asarray([i for i in ev if frame.index[i] >= split], dtype=int), horizon)); vals_full.extend(_values(frame, ev, horizon))
                st, sh, sf = _stats(np.asarray(vals_train)), _stats(np.asarray(vals_hold)), _stats(np.asarray(vals_full))
                common.append({"motif": motif.name, "delay": delay, "horizon": horizon, "train": st, "holdout": sh, "full": sf, "train_score": float(st["net_bps"] or -1e18) if int(st["trades"] or 0) >= 60 else -1e18})
    common_top = sorted(common, key=lambda r: float(r["train_score"]), reverse=True)[:30]
    return {"schema_version": "short_70k_all_regime_motif_search_v1", "report": "SHORT_70K_ALL_REGIME_MOTIF_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_end": split.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "execution_contract": {"entry": "closed signal N shifted by delay -> next 1h open", "exit": "fixed horizon", "base_cost_bps": COST_BPS, "stress_extra_bps": 30.0, "no_promotion": True}, "motifs": [{"name": m.name, "description": m.description} for m in motifs], "common_top": common_top, "per_symbol_train_rank": {s: sorted(per_symbol[s], key=lambda r: float(r["train_score"]), reverse=True)[:20] for s in SYMBOLS}, "symbol_adaptive": union_stats(), "report_hash": canonical_hash({"common_top": common_top, "selected": selected, "adaptive_rows": adaptive_rows})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--save", default="analysis/reports/short_70k_all_regime_motif_search_1h_730d_20260830.json"); args = parser.parse_args(); report = run(scope_days=max(60, int(args.scope_days))); path = save_report(report, args.save); print(f"Saved: {path}")
    for row in report["common_top"][:12]: print("common", row["motif"], row["delay"], row["horizon"], row["full"]["trades"], round(float(row["full"]["net_bps"] or 0.0), 1), "hold", round(float(row["holdout"]["net_bps"] or 0.0), 1))
    print("adaptive", report["symbol_adaptive"]["full"], "hold", report["symbol_adaptive"]["holdout"], "stress", report["symbol_adaptive"]["stress"])


if __name__ == "__main__": main()
