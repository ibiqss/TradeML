# -*- coding: utf-8 -*-
"""Research-only screen for genuinely independent 1h long mechanisms.

This lab is deliberately separate from the frozen ``long_50k`` core.  It does
not read the core trade ledger, does not mutate a candidate/active registry and
does not emit shadow/live configuration.  The screen only ranks pre-registered
mechanism families on the shared closed-candle/next-open contract.  A result
from this file is exploratory until it is sent through the full contract
validator (shifted/random controls, walk-forward, Monte Carlo and stress).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash
from analysis.strategy_factory.event_study_core import non_overlapping_event_index
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, save_report, summarize_rows


SYMBOLS = ("SOL", "BTC", "ETH")
HORIZONS = (8, 12, 16, 24, 48, 96)
REGIMES = ("SIDEWAYS_LOWVOL", "SIDEWAYS_SHOCK", "HIGH_VOL_TREND", "TRANSITION")


def _prep(frame: pd.DataFrame, scope_start: pd.Timestamp) -> pd.DataFrame:
    value = frame.copy()
    value["regime_id"] = value.attrs["_contract_regime_table"]["regime_id"].reindex(value.index)
    value["range_atr"] = value["range"] / value["atr14"].replace(0.0, np.nan)
    value["ret6"] = value["close"].pct_change(6)
    value["ret12"] = value["close"].pct_change(12)
    value["ret24"] = value["close"].pct_change(24)
    value["ema12_up"] = value["ema12"] > value["ema24"]
    value["ema24_up"] = value["ema24"] > value["ema96"]
    value["scope"] = value.index >= scope_start
    value["vwap48"] = (
        (value["close"] * value["volume"]).rolling(48, min_periods=24).sum()
        / value["volume"].rolling(48, min_periods=24).sum().replace(0.0, np.nan)
    )
    value["vwap48_slope"] = value["vwap48"].pct_change(6)
    value["prior_vwap48"] = value["vwap48"].shift(1)
    value["mid48"] = (value["high48_prev"] + value["low48_prev"]) / 2.0
    value["range_pos"] = ((value["close"] - value["low48_prev"]) / (value["high48_prev"] - value["low48_prev"]).replace(0.0, np.nan)).clip(0.0, 1.0)
    value["impulse_prev"] = (value["range_atr"].shift(1) >= 1.35) & (value["close"].shift(1) > value["high20_prev"].shift(1))
    value["impulse_mid_prev"] = (value["open"].shift(1) + value["close"].shift(1)) / 2.0
    return value


def _state_entry(condition: pd.Series, cooldown: int = 24) -> pd.Series:
    state = condition.fillna(False).astype(bool)
    was_recent = state.shift(1).rolling(cooldown, min_periods=1).max().fillna(False).astype(bool)
    return state & ~was_recent


def _families() -> list[dict[str, Any]]:
    """Fixed causal families; parameter grids are intentionally small."""
    out: list[dict[str, Any]] = []
    for regime in REGIMES:
        for loc in (0.55, 0.65, 0.75):
            for flow in (-0.02, 0.0, 0.02):
                out.append({
                    "family": "vwap_reclaim_acceptance_long",
                    "regime": regime,
                    "side": "LONG",
                    "params": {"close_location": loc, "flow_floor": flow},
                    "description": "Closed candle reclaims rolling 48h VWAP with positive VWAP slope and aligned flow.",
                    "signal": lambda f, r=regime, loc=loc, flow=flow: (
                        f.scope & (f.regime_id == r) & (f.close > f.vwap48) & (f.close.shift(1) <= f.prior_vwap48)
                        & (f.vwap48_slope > 0.0) & (f.close_location >= loc) & (f.flow_delta >= flow)
                    ),
                })
        for ema in ("ema12", "ema24"):
            for ret_floor in (0.0, 0.005, 0.01):
                for loc in (0.50, 0.60):
                    out.append({
                        "family": "trend_pullback_reclaim_long",
                        "regime": regime,
                        "side": "LONG",
                        "params": {"ema": ema, "ret24_floor": ret_floor, "close_location": loc},
                        "description": "Uptrend pulls into a fast/medium EMA and reclaims it before continuation.",
                        "signal": lambda f, r=regime, ema=ema, ret_floor=ret_floor, loc=loc: (
                            f.scope & (f.regime_id == r) & f.ema24_up & (f.low <= f[ema]) & (f.close > f[ema])
                            & (f.ret24 >= ret_floor) & (f.close_location >= loc) & (f.flow_delta >= 0.0)
                        ),
                    })
        for pulse in (1.20, 1.50, 1.80):
            for loc in (0.60, 0.70):
                out.append({
                    "family": "impulse_retest_continuation_long",
                    "regime": regime,
                    "side": "LONG",
                    "params": {"pulse_range_atr": pulse, "close_location": loc},
                    "description": "A closed expansion candle breaks structure, the next candle holds its midpoint and resumes upward.",
                    "signal": lambda f, r=regime, pulse=pulse, loc=loc: (
                        f.scope & (f.regime_id == r) & (f.range_atr.shift(1) >= pulse)
                        & (f.close.shift(1) > f.high20_prev.shift(1)) & (f.low >= f.impulse_mid_prev)
                        & (f.close > f.close.shift(1)) & (f.close_location >= loc) & (f.flow_delta >= 0.0)
                    ),
                })
        for rs in (0.003, 0.006, 0.010):
            out.append({
                "family": "relative_strength_leadership_long",
                "regime": regime,
                "side": "LONG",
                "params": {"relative_strength_floor": rs},
                "description": "Coin leads its peer basket, leadership is improving, and price is accepted above EMA12.",
                "signal": lambda f, r=regime, rs=rs: (
                    f.scope & (f.regime_id == r) & (f.relative_strength_24 >= rs)
                    & (f.relative_strength_24 > f.relative_strength_24.shift(1))
                    & (f.peer_basket_return_24 > 0.0) & (f.close > f.ema12) & f.ema12_up & (f.flow_delta >= 0.0)
                ),
            })
        for z in (0.75, 1.0, 1.25):
            for loc in (0.45, 0.55):
                out.append({
                    "family": "lower_extension_midrange_reclaim_long",
                    "regime": regime,
                    "side": "LONG",
                    "params": {"z_floor": z, "close_location": loc},
                    "description": "Lower statistical extension reclaims the prior balance midpoint with positive flow.",
                    "signal": lambda f, r=regime, z=z, loc=loc: (
                        f.scope & (f.regime_id == r) & (f.z48 <= -z) & (f.close.shift(1) <= f.mid48.shift(1))
                        & (f.close > f.mid48) & (f.close_location >= loc) & (f.flow_delta >= 0.0)
                    ),
                })
    return out


def _replay_config(frames: dict[str, pd.DataFrame], spec: dict[str, Any], horizon: int) -> list[dict[str, Any]]:
    profile = ExecutionProfile(
        profile_id="independent_mechanism_screen_closed_next_open_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        required_context=("ohlcv",),
    )
    exit_spec = ExitSpec(name=f"fixed_{horizon}", horizon_bars=horizon)
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        signal = spec["signal"](frame).fillna(False).astype(bool)
        timestamps = frame.index[signal]
        series = pd.Series(False, index=frame.index)
        series.loc[timestamps] = True
        selected = non_overlapping_event_index(frame, series, horizon)
        positions = [int(frame.index.get_loc(ts)) for ts in selected]
        replayed = replay_events(frame, positions, side="LONG", profile=profile, exit_spec=exit_spec, timeframe="1h")
        for row in replayed:
            row["symbol"] = symbol
            row["mechanism_family"] = spec["family"]
            row["regime_id"] = spec["regime"]
        rows.extend(replayed)
    rows.sort(key=lambda row: row["signal_time"])
    return rows


def run_screen(*, scope_days: int = 730, top_n: int = 50) -> dict[str, Any]:
    base = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in base.values())
    scope_start = scope_end - pd.Timedelta(days=scope_days)
    frames = {symbol: _prep(frame, scope_start) for symbol, frame in base.items()}
    holdout_start = scope_end - pd.Timedelta(days=max(1, round(scope_days * 0.30)))
    candidates: list[dict[str, Any]] = []
    for spec in _families():
        # This lab is intentionally LONG-only.  Keep the invariant executable
        # so a future family edit cannot silently introduce a SHORT candidate.
        if spec.get("side") != "LONG":
            raise ValueError("independent_mechanism_screen is LONG-only")
        for horizon in HORIZONS:
            rows = _replay_config(frames, spec, horizon)
            if not rows:
                continue
            full = summarize_rows(rows)
            train_rows = [row for row in rows if pd.Timestamp(row["signal_time"]) < holdout_start]
            holdout_rows = [row for row in rows if pd.Timestamp(row["signal_time"]) >= holdout_start]
            train = summarize_rows(train_rows)
            holdout = summarize_rows(holdout_rows)
            candidates.append({
                "family": spec["family"], "regime": spec["regime"], "side": spec["side"],
                "params": spec["params"], "horizon_bars": horizon,
                "description": spec["description"],
                "full": full, "train": train, "holdout": holdout,
                "signal_count": len(rows),
            })
    # Discovery is train-first.  Holdout is displayed but never used to select
    # a production/shadow candidate in this screen.
    ranked = sorted(candidates, key=lambda x: (x["train"].get("net_return_bps", -np.inf), x["train"].get("pf", -np.inf)), reverse=True)
    for rank, row in enumerate(ranked, 1):
        row["train_rank"] = rank
    return {
        "schema_version": "independent_mechanism_screen_v1",
        "report": "INDEPENDENT_MECHANISM_SCREEN",
        # This report is an alternative strategy search, not a feature/exit
        # overlay for the frozen long_50k core.  Keep the distinction explicit
        # in the artifact so dashboard consumers cannot infer a core link from
        # shared data or indicator names.
        "strategy_role": "INDEPENDENT_ALTERNATIVE",
        "core_link": None,
        "entry_exit_owned": True,
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "symbols": list(SYMBOLS),
        "side_scope": "LONG_ONLY",
        "timeframe": "1h",
        "scope": {"scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_start": holdout_start.isoformat()},
        "execution_contract": {
            "entry": "closed signal N -> next 1h open",
            "exit": "fixed horizon owned by this mechanism (no core exit reuse)",
            "fee_bps_per_side": 5.0,
            "slippage_bps_per_side": 5.0,
            "horizons": list(HORIZONS),
        },
        "selection_policy": "train_net_then_holdout_display; no candidate or shadow mutation",
        "candidate_count": len(candidates),
        "ranked": ranked[: max(1, int(top_n))],
        "all_candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--save", default="analysis/reports/independent_mechanism_screen_1h_730d_20260829.json")
    args = parser.parse_args()
    report = run_screen(scope_days=max(180, int(args.scope_days)), top_n=max(1, int(args.top_n)))
    path = save_report(report, args.save)
    print(json.dumps({"saved": str(path), "candidate_count": report["candidate_count"], "top_n": len(report["ranked"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
