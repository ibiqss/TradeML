# -*- coding: utf-8 -*-
"""Fast causal SHORT mechanism screen using price-action/participation structure.

This is a discovery-only screen.  It deliberately computes a small,
pre-registered family of price/volume/OI stories with closed-candle inputs and
does not create candidates, bundles, live configs, or orders.  Top rows are
intended for a later canonical contract replay.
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
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (24, 48, 96)
COST_BPS = 20.0
TARGET_BPS = 70_000.0


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(days))
    return start, end


def _prepare(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol, raw in frames.items():
        f = raw.copy()
        f["body_pct"] = (f["close"] - f["open"]) / f["open"]
        f["upper_wick_pct"] = (f["high"] - f[["open", "close"]].max(axis=1)) / f["open"]
        f["lower_wick_pct"] = (f[["open", "close"]].min(axis=1) - f["low"]) / f["open"]
        f["range_pct"] = f["range"] / f["open"]
        f["quote_z24"] = (f["quote_volume"] - f["quote_volume"].rolling(24, min_periods=12).mean()) / f["quote_volume"].rolling(24, min_periods=12).std()
        f["trade_z24"] = (f["num_trades"] - f["num_trades"].rolling(24, min_periods=12).mean()) / f["num_trades"].rolling(24, min_periods=12).std()
        f["volume_efficiency"] = f["close"].pct_change(6) / (f["quote_volume"].pct_change(6).abs() + 1e-9)
        f["ret1"] = f["close"].pct_change(1)
        f["ret3"] = f["close"].pct_change(3)
        f["ret6"] = f["close"].pct_change(6)
        f["ret12"] = f["close"].pct_change(12)
        f["ret24"] = f["close"].pct_change(24)
        f["high20_break"] = f["high"] > f["high20_prev"]
        f["low20_break"] = f["close"] < f["low20_prev"]
        f["range_expansion"] = f["range"] / f["range20_mean"].replace(0.0, np.nan)
        f["flow_accel"] = f["flow_delta"] - f["flow_delta"].rolling(24, min_periods=12).mean()
        f["oi_funding_crowd"] = (f["oi_pct_6"] >= 0.005) & (f["funding_z_48"] >= 0.5)
        f["oi_unwind"] = f["oi_pct_6"] <= -0.005
        table = raw.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            f.attrs["_contract_regime_table"] = table.copy()
        f.attrs["oi_source"] = raw.attrs.get("oi_source", "unknown")
        out[symbol] = f
    return out


def _regime(frame: pd.DataFrame, name: str) -> pd.Series:
    if name == "ALL_CONTEXT":
        return pd.Series(True, index=frame.index)
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(name).fillna(False)


def _families() -> dict[str, dict[str, Any]]:
    # Every expression uses current/lagged columns only.  Thresholds are
    # deliberately broad; no future return enters the signal definition.
    return {
        "upper_wick_volume_failure": {
            "description": "20h high sweep with upper rejection, weak flow and participation exhaustion",
            "regimes": ("SIDEWAYS_LOWVOL", "ALL_CONTEXT"),
            "fn": lambda f: (f["high20_break"] & (f["close_location"] <= 0.40) & (f["upper_wick_pct"] >= f["range_pct"] * 0.35) & (f["flow_delta"] <= 0.0) & (f["quote_z24"] <= 0.5)),
        },
        "upper_wick_crowded_long_failure": {
            "description": "20h high sweep fails while funding/OI are crowded long",
            "regimes": ("SIDEWAYS_LOWVOL", "HIGH_VOL_TREND", "ALL_CONTEXT"),
            "fn": lambda f: (f["high20_break"] & (f["close"] < f["high20_prev"]) & (f["close_location"] <= 0.50) & f["oi_funding_crowd"] & (f["flow_delta"] < 0.0)),
        },
        "participation_divergence_breakdown": {
            "description": "20h floor breakdown with expanding range but sub-normal participation",
            "regimes": ("SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "ALL_CONTEXT"),
            "fn": lambda f: (f["low20_break"] & (f["close_location"] <= 0.35) & (f["range_expansion"] >= 1.05) & (f["quote_z24"] <= 0.0) & (f["flow_delta"] <= -0.01)),
        },
        "breakdown_flow_acceleration": {
            "description": "floor breakdown with negative flow accelerating into the close",
            "regimes": ("SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "ALL_CONTEXT"),
            "fn": lambda f: (f["low20_break"] & (f["close_location"] <= 0.45) & (f["flow_accel"] <= -0.01) & (f["large_delta_ratio_50k"] <= 0.0)),
        },
        "relative_weakness_short": {
            "description": "coin underperforms a stable/rising peer basket while price remains below EMA24",
            "regimes": ("SIDEWAYS_LOWVOL", "HIGH_VOL_TREND", "ALL_CONTEXT"),
            "fn": lambda f: ((f["relative_strength_24"] <= -0.005) & (f["peer_basket_return_24"] >= -0.002) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= 0.0)),
        },
        "crowded_long_rollover": {
            "description": "long crowd (funding/OI) rolls over with price losing short-term momentum",
            "regimes": ("SIDEWAYS_LOWVOL", "HIGH_VOL_TREND", "ALL_CONTEXT"),
            "fn": lambda f: (f["oi_funding_crowd"] & (f["ret3"] <= 0.0) & (f["flow_delta"] <= 0.0) & (f["close"] < f["ema24"])),
        },
        "downside_efficiency_break": {
            "description": "negative six-hour move with unusually efficient downside and weak close",
            "regimes": ("HIGH_VOL_TREND", "SIDEWAYS_SHOCK", "ALL_CONTEXT"),
            "fn": lambda f: ((f["ret6"] <= -0.01) & (f["efficiency_96"] >= 0.20) & (f["close_location"] <= 0.45) & (f["taker_buy_ratio"] <= 0.48)),
        },
        "oi_unwind_breakdown": {
            "description": "floor break accompanied by open-interest unwinding and negative flow",
            "regimes": ("SIDEWAYS_SHOCK", "ALL_CONTEXT"),
            "fn": lambda f: (f["low20_break"] & f["oi_unwind"] & (f["flow_delta"] <= 0.0) & (f["close_location"] <= 0.45)),
        },
    }


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    value = signal.reindex(frame.index).fillna(False).astype(bool)
    value &= frame.index >= start
    value &= frame.index <= end
    idx = non_overlapping_event_index(frame, value, int(horizon))
    return [int(frame.index.get_loc(ts)) for ts in idx]


def _returns(frame: pd.DataFrame, events: list[int], horizon: int) -> np.ndarray:
    values: list[float] = []
    for i in events:
        if i + horizon >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1]); close = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            values.append((entry - close) / entry * 10000.0 - COST_BPS)
    return np.asarray(values, dtype=float)


def _stats(values: np.ndarray) -> dict[str, Any]:
    if not len(values):
        return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "avg_bps": None}
    wins = float(values[values > 0].sum()); losses = float(-values[values < 0].sum())
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0).mean()), "avg_bps": float(values.mean())}


def run(*, scope_days: int = 730, top_n: int = 30) -> dict[str, Any]:
    frames = _prepare(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    start, end = _scope(frames, scope_days)
    split = start + (end - start) * 0.70
    families = _families()
    rows: list[dict[str, Any]] = []
    for family, meta in families.items():
        for regime in meta["regimes"]:
            for horizon in HORIZONS:
                train_values: list[float] = []; hold_values: list[float] = []; full_values: list[float] = []; counts: dict[str, int] = {}
                for symbol, frame in frames.items():
                    signal = _regime(frame, regime) & meta["fn"](frame).fillna(False)
                    events = _events(frame, signal, horizon, start, end)
                    train_events = [i for i in events if frame.index[i] < split]
                    hold_events = [i for i in events if frame.index[i] >= split]
                    values = _returns(frame, events, horizon)
                    train_values.extend(_returns(frame, train_events, horizon)); hold_values.extend(_returns(frame, hold_events, horizon)); full_values.extend(values); counts[symbol] = len(events)
                train = _stats(np.asarray(train_values)); hold = _stats(np.asarray(hold_values)); full = _stats(np.asarray(full_values))
                rows.append({"family": family, "regime": regime, "horizon_bars": horizon, "description": meta["description"], "counts": counts, "train": train, "holdout": hold, "full": full, "selection_score": float(train["net_bps"] or -1e18) if int(train["trades"] or 0) >= 20 else -1e18})
    rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    return {"schema_version": "short_70k_price_action_research_v1", "report": "SHORT_70K_PRICE_ACTION_RESEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()}, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "search_policy": {"families": list(families), "horizons": list(HORIZONS), "selection": "train-only net bps, no future features", "cost_bps": COST_BPS}, "coarse_count": len(rows), "rows": rows[: max(1, int(top_n))], "all_rows": rows, "report_hash": canonical_hash({"rows": rows, "scope": [start.isoformat(), end.isoformat()]})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=730); parser.add_argument("--top-n", type=int, default=30); parser.add_argument("--save", default="analysis/reports/short_70k_price_action_research_1h_730d_20260831.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_n=max(1, int(args.top_n)))
    path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Saved: {path} | rows={len(report['all_rows'])}")
    for row in report["rows"]:
        print(row["family"], row["regime"], row["horizon_bars"], row["full"].get("trades"), round(float(row["full"].get("net_bps") or 0.0), 1), "train", round(float(row["train"].get("net_bps") or 0.0), 1), "hold", round(float(row["holdout"].get("net_bps") or 0.0), 1))


if __name__ == "__main__": main()
