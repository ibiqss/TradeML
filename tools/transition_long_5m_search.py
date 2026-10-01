# -*- coding: utf-8 -*-
"""Research-only 5m execution search inside a causal 1h TRANSITION regime.

This is deliberately a separate experiment from the frozen Sideways LONG
parent.  A 1h regime label becomes usable only when that 1h candle closes;
the first usable 5m candle is therefore the next 5m bar.  No candidate,
shadow, live or strategy pointer is written by this module.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.independent_5m_mechanism_screen import (
    SYMBOLS,
    ROUND_TRIP_COST_BPS,
    STRESS_EXTRA_COST_BPS,
    _attach_cross_asset,
    _build_frame,
    _non_overlapping,
    _read_symbol,
    _summary,
)
from analysis.strategy_factory.research_experiment import classify_regimes


HORIZONS = (12, 24, 48, 96, 192)  # 1h, 2h, 4h, 8h, 16h on 5m bars
SCOPE_DAYS = 730


def _entry_state(condition: pd.Series) -> pd.Series:
    value = condition.fillna(False).astype(bool)
    return value & ~value.shift(1).fillna(False)


def _load_regime(symbol: str, data_dir: str | Path) -> pd.DataFrame:
    path = Path(data_dir) / f"{symbol}USDT_1h.parquet"
    raw = pd.read_parquet(path)
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
    raw = raw.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()
    table = classify_regimes(raw, timeframe="1h")
    close = raw["close"].astype(float)
    ema24 = close.ewm(span=24, adjust=False, min_periods=24).mean()
    ema96 = close.ewm(span=96, adjust=False, min_periods=96).mean()
    result = pd.DataFrame({
        "regime_id": table["regime_id"].astype("string"),
        "ret24_1h": close.pct_change(24),
        "ema24_gap_1h": ema24 / ema96 - 1.0,
    }, index=raw.index)
    return result


def _add_features(frames: dict[str, pd.DataFrame], data_dir: str | Path) -> None:
    hourly = {symbol: _load_regime(symbol, data_dir) for symbol in frames}
    returns = pd.DataFrame({symbol: value["ret24_1h"] for symbol, value in hourly.items()})
    peer_ret = returns.median(axis=1, skipna=True)
    for symbol, frame in frames.items():
        value = hourly[symbol]
        # A label at 11:00 describes a candle which closes at 12:00.  Shifting
        # the effective index by one hour prevents a 5m signal from seeing
        # the label or direction of an unclosed 1h candle.  The bull substate
        # is intentionally causal: positive 24h slope, price above its EMA24,
        # and peer basket not falling.  This is a mechanism partition, not a
        # fit to the result of this search.
        effective = value.copy()
        effective["bull_transition"] = (
            effective["regime_id"].eq("TRANSITION")
            & (effective["ret24_1h"] > 0.0)
            & (effective["ema24_gap_1h"] > 0.0)
            & (effective["ret24_1h"] - peer_ret.reindex(effective.index) >= 0.0)
        )
        effective["transition_onset"] = (
            effective["regime_id"].eq("TRANSITION")
            & effective["regime_id"].shift(1).eq("SIDEWAYS_LOWVOL")
        )
        effective["bull_transition_onset"] = effective["transition_onset"] & effective["bull_transition"]
        effective.index = effective.index + pd.Timedelta(hours=1)
        mapped = effective.reindex(frame.index, method="ffill")
        frame["regime_1h"] = mapped["regime_id"].astype("string")
        frame["transition_ok"] = frame["regime_1h"].eq("TRANSITION")
        frame["bull_transition_ok"] = mapped["bull_transition"].fillna(False).astype(bool)
        frame["transition_onset_ok"] = mapped["transition_onset"].fillna(False).astype(bool)
        frame["bull_transition_onset_ok"] = mapped["bull_transition_onset"].fillna(False).astype(bool)


def _families() -> list[dict[str, Any]]:
    """Predeclared, causal transition mechanisms; no post-result thresholds."""

    out: list[dict[str, Any]] = []
    for lookback in (48, 288):
        for wick, loc in ((0.25, 0.60), (0.40, 0.70)):
            p = {"lookback": lookback, "wick": wick, "close_loc": loc}
            out.append({
                "family": "transition_5m_sweep_reclaim",
                "params": p,
                "signal": lambda f, p=p: _entry_state(
                    f["transition_ok"]
                    & (f["low"] < f[f"prior_low{p['lookback']}"])
                    & (f["close"] > f[f"prior_low{p['lookback']}"])
                    & (f["lower_wick"] >= p["wick"])
                    & (f["close_loc"] >= p["close_loc"])
                    & (f["flow_ratio"] >= 0.0)
                ),
            })

    for pulse in (1.25, 1.50, 1.80):
        for loc in (0.60, 0.70):
            p = {"pulse": pulse, "close_loc": loc}
            out.append({
                "family": "transition_5m_impulse_retest",
                "params": p,
                "signal": lambda f, p=p: _entry_state(
                    f["transition_ok"]
                    & (f["close"].shift(1) > f["prior_high48"].shift(1))
                    & (f["range_expansion48"].shift(1) >= p["pulse"])
                    & (f["low"] >= ((f["open"].shift(1) + f["close"].shift(1)) / 2.0))
                    & (f["close"] > f["close"].shift(1))
                    & (f["close_loc"] >= p["close_loc"])
                    & (f["vol_ratio48"] >= 1.0)
                ),
            })

    for lookback in (48, 288):
        for slope in (0.0, 0.0005):
            p = {"lookback": lookback, "slope": slope}
            out.append({
                "family": "transition_5m_vwap_reclaim",
                "params": p,
                "signal": lambda f, p=p: _entry_state(
                    f["transition_ok"]
                    & (f["close"] > f[f"vwap{p['lookback']}"])
                    & (f["close"].shift(1) <= f[f"vwap{p['lookback']}"].shift(1))
                    & (f[f"vwap_slope{p['lookback']}"] >= p["slope"])
                    & (f["close_loc"] >= 0.55)
                    & (f["flow_ratio"] >= 0.0)
                ),
            })

    for fast, slow in ((12, 48), (24, 96)):
        for ret_floor in (0.0, 0.0025, 0.005):
            p = {"fast": fast, "slow": slow, "ret_floor": ret_floor}
            out.append({
                "family": "transition_5m_pullback_reclaim",
                "params": p,
                "signal": lambda f, p=p: _entry_state(
                    f["transition_ok"]
                    & (f[f"ema{p['fast']}"] > f[f"ema{p['slow']}"])
                    & (f[f"ret{p['slow']}"] >= p["ret_floor"])
                    & (f["low"] <= f[f"ema{p['fast']}"] + 0.35 * f["atr14"])
                    & (f["close"] > f[f"ema{p['fast']}"])
                    & (f["close_loc"] >= 0.55)
                    & (f["flow_ratio"] >= 0.0)
                ),
            })

    for oi_drop in (-0.005, -0.010, -0.020):
        for shock in (-0.005, -0.010):
            p = {"oi_drop_6": oi_drop, "price_shock_12": shock}
            out.append({
                "family": "transition_5m_oi_flush_reclaim",
                "params": p,
                "signal": lambda f, p=p: _entry_state(
                    f["transition_ok"]
                    & (f["ret12"] <= p["price_shock_12"])
                    & (f["oi_pct6"] <= p["oi_drop_6"])
                    & (f["low"] < f["prior_low48"])
                    & (f["close"] > f["prior_low48"])
                    & (f["lower_wick"] >= 0.25)
                    & (f["close_loc"] >= 0.60)
                ),
            })

    for threshold in (0.0, 0.0025, 0.005):
        p = {"rs_floor": threshold}
        out.append({
            "family": "transition_5m_relative_strength_leader",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["transition_ok"]
                & (f["rs48"] >= p["rs_floor"])
                & (f["rs48"] > f["rs48"].shift(1))
                & (f["peer_ret48"] > 0.0)
                & (f["close"] > f["ema48"])
                & (f["flow_ratio"] >= 0.0)
            ),
        })

    for expansion in (1.10, 1.35, 1.60):
        p = {"expansion": expansion}
        out.append({
            "family": "transition_5m_flow_acceptance_breakout",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["transition_ok"]
                & (f["close"] > f["prior_high48"])
                & (f["range_expansion48"] >= p["expansion"])
                & (f["close_loc"] >= 0.60)
                & (f["vol_ratio48"] >= 1.20)
                & (f["flow_ratio"] >= 0.05)
            ),
            })

    # A broad TRANSITION label is not directional.  This second, explicitly
    # declared partition asks a narrower question: does a transition candle
    # already have causal upside leadership (positive 24h slope, above EMA24,
    # and at least as strong as the peer basket)?  It is still a 1h state and
    # is only usable on 5m bars after that 1h candle closes.
    for wick, loc in ((0.25, 0.60), (0.40, 0.70)):
        p = {"wick": wick, "close_loc": loc}
        out.append({
            "family": "bull_transition_5m_sweep_reclaim",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["bull_transition_ok"]
                & (f["low"] < f["prior_low48"])
                & (f["close"] > f["prior_low48"])
                & (f["lower_wick"] >= p["wick"])
                & (f["close_loc"] >= p["close_loc"])
                & (f["flow_ratio"] >= 0.0)
            ),
        })
    for pulse in (1.25, 1.50, 1.80):
        p = {"pulse": pulse}
        out.append({
            "family": "bull_transition_5m_impulse_retest",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["bull_transition_ok"]
                & (f["close"].shift(1) > f["prior_high48"].shift(1))
                & (f["range_expansion48"].shift(1) >= p["pulse"])
                & (f["low"] >= ((f["open"].shift(1) + f["close"].shift(1)) / 2.0))
                & (f["close"] > f["close"].shift(1))
                & (f["close_loc"] >= 0.60)
                & (f["vol_ratio48"] >= 1.0)
            ),
        })
    for rs_floor in (0.0, 0.0025, 0.005):
        p = {"rs_floor": rs_floor}
        out.append({
            "family": "bull_transition_5m_leader_acceptance",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["bull_transition_ok"]
                & (f["rs48"] >= p["rs_floor"])
                & (f["rs48"] > f["rs48"].shift(1))
                & (f["close"] > f["ema48"])
                & (f["close_loc"] >= 0.55)
                & (f["flow_ratio"] >= 0.0)
            ),
        })
    for expansion in (1.10, 1.35, 1.60):
        p = {"expansion": expansion}
        out.append({
            "family": "bull_transition_5m_flow_breakout",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["bull_transition_ok"]
                & (f["close"] > f["prior_high48"])
                & (f["range_expansion48"] >= p["expansion"])
                & (f["close_loc"] >= 0.60)
                & (f["vol_ratio48"] >= 1.20)
                & (f["flow_ratio"] >= 0.05)
            ),
        })

    # Onset-only variants test whether the broad transition bucket is being
    # diluted by its later, directionless hours.  The gate is the first
    # confirmed TRANSITION hour after SIDEWAYS_LOWVOL, never a future label.
    for pulse in (1.25, 1.50, 1.80):
        p = {"pulse": pulse}
        out.append({
            "family": "transition_onset_5m_impulse_retest",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["transition_onset_ok"]
                & (f["close"].shift(1) > f["prior_high48"].shift(1))
                & (f["range_expansion48"].shift(1) >= p["pulse"])
                & (f["low"] >= ((f["open"].shift(1) + f["close"].shift(1)) / 2.0))
                & (f["close"] > f["close"].shift(1))
                & (f["close_loc"] >= 0.60)
                & (f["vol_ratio48"] >= 1.0)
            ),
        })
    for expansion in (1.10, 1.35, 1.60):
        p = {"expansion": expansion}
        out.append({
            "family": "transition_onset_5m_flow_breakout",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["transition_onset_ok"]
                & (f["close"] > f["prior_high48"])
                & (f["range_expansion48"] >= p["expansion"])
                & (f["close_loc"] >= 0.60)
                & (f["vol_ratio48"] >= 1.20)
                & (f["flow_ratio"] >= 0.05)
            ),
        })
    for expansion in (1.10, 1.35, 1.60):
        p = {"expansion": expansion}
        out.append({
            "family": "bull_transition_onset_5m_flow_breakout",
            "params": p,
            "signal": lambda f, p=p: _entry_state(
                f["bull_transition_onset_ok"]
                & (f["close"] > f["prior_high48"])
                & (f["range_expansion48"] >= p["expansion"])
                & (f["close_loc"] >= 0.60)
                & (f["vol_ratio48"] >= 1.20)
                & (f["flow_ratio"] >= 0.05)
            ),
        })
    return out


def _trade_values(frame: pd.DataFrame, positions: np.ndarray, horizon: int, cost_bps: float = ROUND_TRIP_COST_BPS) -> np.ndarray:
    if len(positions) == 0:
        return np.empty(0, dtype=float)
    entry = positions + 1
    exit_pos = positions + horizon
    valid = (entry < len(frame)) & (exit_pos < len(frame))
    entry, exit_pos = entry[valid], exit_pos[valid]
    if len(entry) == 0:
        return np.empty(0, dtype=float)
    op = frame["open"].to_numpy(dtype=float)[entry]
    cp = frame["close"].to_numpy(dtype=float)[exit_pos]
    return ((cp - op) / op * 10000.0 - float(cost_bps)).astype(float)


def _controls(frame: pd.DataFrame, signal: pd.Series, positions: np.ndarray, horizon: int, holdout_start: pd.Timestamp, scope_end: pd.Timestamp) -> dict[str, Any]:
    actual = _trade_values(frame, positions, horizon)
    times = frame.index[positions[: len(actual)]] if len(actual) else pd.DatetimeIndex([], tz="UTC")
    rng = np.random.default_rng(20260902)
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_positions = _non_overlapping(signal.shift(shift).fillna(False), horizon)
        shifted[ str(shift)] = _summary(_trade_values(frame, shifted_positions, horizon))
    allowed = frame["transition_ok"].fillna(False).to_numpy(dtype=bool)
    eligible = np.flatnonzero(allowed)
    eligible = eligible[(eligible + horizon < len(frame)) & (eligible + 1 < len(frame))]
    eligible_values = _trade_values(frame, eligible, horizon)
    random_totals: list[float] = []
    if len(actual) and len(eligible_values) >= len(actual):
        for _ in range(300):
            random_totals.append(float(rng.choice(eligible_values, size=len(actual), replace=False).sum()))
    folds: list[dict[str, Any]] = []
    if len(actual):
        edges = np.linspace(0, len(actual), 7, dtype=int)
        for i in range(6):
            folds.append({"fold": i + 1, **_summary(actual[edges[i]:edges[i + 1]])})
    mc = None
    if len(actual) >= 5:
        samples = rng.choice(actual, size=(1000, len(actual)), replace=True).sum(axis=1)
        mc = float((samples > 0).mean())
    return {
        "full": _summary(actual),
        "train": _summary(actual[times < holdout_start]),
        "recent_120d": _summary(actual[times >= scope_end - pd.Timedelta(days=120)]),
        "holdout": _summary(actual[times >= holdout_start]),
        "stress": _summary(actual - STRESS_EXTRA_COST_BPS),
        "shifted": shifted,
        "random": {"runs": len(random_totals), "p90_total_bps": float(np.percentile(random_totals, 90)) if random_totals else None, "actual_total_bps": float(actual.sum()) if len(actual) else None, "beaten": bool(random_totals and actual.sum() > np.percentile(random_totals, 90))},
        "walk_forward": {"folds": folds, "positive_fold_count": int(sum((x.get("net_return_bps") or 0) > 0 for x in folds))},
        "monte_carlo": {"runs": 1000 if mc is not None else 0, "terminal_positive_rate": mc},
    }


def run_search(*, scope_days: int = SCOPE_DAYS, data_dir: str | Path = "data/historical", futures_dir: str | Path = "data/futures_context", top_n: int = 25) -> dict[str, Any]:
    latest_1h = []
    latest_5m = []
    for symbol in SYMBOLS:
        d1 = pd.read_parquet(Path(data_dir) / f"{symbol}USDT_1h.parquet", columns=["timestamp"])
        d5 = pd.read_parquet(Path(data_dir) / f"{symbol}USDT_5m.parquet", columns=["timestamp"])
        latest_1h.append(pd.to_datetime(d1["timestamp"], utc=True).max())
        latest_5m.append(pd.to_datetime(d5["timestamp"], utc=True).max())
    scope_end = min(min(latest_1h), min(latest_5m))
    raw = {s: _read_symbol(s, data_dir, scope_end, scope_days, futures_dir) for s in SYMBOLS}
    frames = {s: _build_frame(x) for s, x in raw.items()}
    _attach_cross_asset(frames)
    _add_features(frames, data_dir)
    holdout_start = scope_end - pd.Timedelta(days=round(scope_days * 0.30))
    specs = _families()
    cache = [{s: spec["signal"](f).fillna(False).astype(bool) for s, f in frames.items()} for spec in specs]
    rows: list[dict[str, Any]] = []
    for i, spec in enumerate(specs):
        for horizon in HORIZONS:
            pooled_values: list[np.ndarray] = []
            pooled_times: list[pd.DatetimeIndex] = []
            by_symbol: dict[str, Any] = {}
            for symbol, frame in frames.items():
                sig = cache[i][symbol]
                pos = _non_overlapping(sig, horizon)
                vals = _trade_values(frame, pos, horizon)
                pos = pos[: len(vals)]
                pooled_values.append(vals)
                pooled_times.append(frame.index[pos] if len(vals) else pd.DatetimeIndex([], tz="UTC"))
                by_symbol[symbol] = {"signals": int(sig.sum()), "trades": int(len(vals)), "summary": _summary(vals)}
            values = np.concatenate(pooled_values) if pooled_values else np.empty(0, dtype=float)
            times = pooled_times[0].append(pooled_times[1:]) if pooled_times else pd.DatetimeIndex([], tz="UTC")
            if len(times):
                order = np.argsort(times.to_numpy())
                values, times = values[order], times[order]
            full = _summary(values)
            train = _summary(values[times < holdout_start]) if len(values) else _summary(values)
            holdout = _summary(values[times >= holdout_start]) if len(values) else _summary(values)
            rows.append({"family": spec["family"], "params": spec["params"], "horizon_bars": horizon, "full": full, "train": train, "holdout": holdout, "by_symbol": by_symbol, "signal_count": int(sum(v["signals"] for v in by_symbol.values()))})
    ranked = sorted(rows, key=lambda x: ((x["train"].get("net_return_bps") if x["train"].get("net_return_bps") is not None else -math.inf), (x["train"].get("pf") or -math.inf)), reverse=True)
    shortlist = ranked[: max(20, int(top_n))]
    for item in shortlist:
        spec = next(s for s in specs if s["family"] == item["family"] and s["params"] == item["params"])
        controls = []
        for symbol, frame in frames.items():
            sig = spec["signal"](frame).fillna(False).astype(bool)
            pos = _non_overlapping(sig, int(item["horizon_bars"]))
            controls.append({"symbol": symbol, **_controls(frame, sig, pos, int(item["horizon_bars"]), holdout_start, scope_end)})
        item["controls"] = controls
    ranked_full = sorted(shortlist, key=lambda x: ((x["full"].get("net_return_bps") or -math.inf), (x["full"].get("pf") or -math.inf)), reverse=True)
    return {
        "schema_version": "transition_long_5m_search_v1",
        "report": "TRANSITION_LONG_5M_EXECUTION_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "side": "LONG_ONLY",
        "timeframe": "5m",
        "regime_scope": "TRANSITION_1H_LABEL_AVAILABLE_AFTER_CLOSE",
        "scope": {"scope_days": scope_days, "scope_start": (scope_end - pd.Timedelta(days=scope_days)).isoformat(), "scope_end": scope_end.isoformat(), "holdout_start": holdout_start.isoformat()},
        "execution_contract": {"regime_label": "1h candle N label usable from N+1 1h open", "entry": "closed 5m signal N -> next 5m open", "exit": "fixed horizon", "round_trip_cost_bps": ROUND_TRIP_COST_BPS, "stress_extra_cost_bps": STRESS_EXTRA_COST_BPS, "horizons": list(HORIZONS)},
        "selection_policy": "train-first discovery; controls only on compact shortlist; no promotion",
        "candidate_count": len(rows),
        "ranked": ranked_full,
        "all_candidates": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--data-dir", default="data/historical")
    parser.add_argument("--futures-dir", default="data/futures_context")
    parser.add_argument("--top-n", type=int, default=25)
    parser.add_argument("--save", default="analysis/reports/transition_long_5m_search_730d_20260902.json")
    args = parser.parse_args()
    report = run_search(scope_days=max(180, args.scope_days), data_dir=args.data_dir, futures_dir=args.futures_dir, top_n=max(20, args.top_n))
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "candidate_count": report["candidate_count"], "shortlist": len(report["ranked"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
