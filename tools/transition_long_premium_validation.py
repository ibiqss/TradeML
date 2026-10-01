# -*- coding: utf-8 -*-
"""Research-only Transition LONG validation for perp premium normalization.

This is an independent mechanism from breakout/short-cover and from the
existing price/flow acceptance families: the setup is a futures premium
dislocation that begins normalizing while the local transition accepts demand.
Only closed-candle information is used.  No candidate, shadow bundle or live
configuration is produced.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402
from tools.transition_episode_long_search import SYMBOLS, _load_frames, _prepare  # noqa: E402


REPORT_VERSION = "transition_long_premium_validation_v1"
REGIME = "TRANSITION"
HORIZONS = (720, 1440)
WINDOWS = (24, 48)


def _join_premium(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    path = Path("data/futures_context") / f"{symbol}USDT_premium_index_1h.parquet"
    out = frame.copy()
    if not path.exists():
        out["premium_z96"] = np.nan
        out["premium_delta4"] = np.nan
        out["premium_delta8"] = np.nan
        return out
    premium = pd.read_parquet(path)
    ts = "timestamp" if "timestamp" in premium.columns else "create_time"
    premium[ts] = pd.to_datetime(premium[ts], utc=True)
    premium = premium.set_index(ts).sort_index()
    series = pd.to_numeric(premium["premium_index_close"], errors="coerce")
    aligned = series.reindex(out.index, method="ffill")
    mean = aligned.shift(1).rolling(96, min_periods=48).mean()
    std = aligned.shift(1).rolling(96, min_periods=48).std().replace(0.0, np.nan)
    out["premium_z96"] = ((aligned - mean) / std).replace([np.inf, -np.inf], np.nan)
    out["premium_delta4"] = aligned.diff(4)
    out["premium_delta8"] = aligned.diff(8)
    return out


def _scope_frames(scope_days: int) -> tuple[dict[str, pd.DataFrame], pd.Timestamp, pd.Timestamp]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    for symbol in SYMBOLS:
        frame = _prepare(frames[symbol])
        frame["high24_prev"] = frame["high"].shift(1).rolling(24, min_periods=24).max()
        frames[symbol] = _join_premium(frame, symbol)
    end = min(f.index.max() for f in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    for f in frames.values():
        table = f.attrs["_contract_regime_table"].copy()
        table.loc[table.index < start, "regime_id"] = "OUT_OF_SCOPE"
        f.attrs["_contract_regime_table"] = table
    return frames, start, end


def _signals(frame: pd.DataFrame, family: str, window: int, start: pd.Timestamp) -> pd.Series:
    age = frame["transition_age"].between(6, int(window))
    if family == "discount_recovery":
        # A discount begins normalizing, but the close has not yet become an
        # overextended chase; the peer basket and taker flow must agree.
        condition = (
            age
            & (frame["premium_z96"] <= -1.0)
            & (frame["premium_delta4"] > 0.0)
            & (frame["close"] > frame["ema24"])
            & (frame["close_location"] >= 0.55)
            & (frame["flow_delta"] >= 0.0)
            & (frame["peer_basket_return_24"] >= 0.0)
        )
    elif family == "discount_reclaim":
        # The premium crosses back through its recent dislocation mean while
        # price reclaims rolling VWAP; this is a value normalization trigger.
        condition = (
            age
            & (frame["premium_z96"].shift(1) <= -0.5)
            & (frame["premium_z96"] > -0.5)
            & (frame["premium_delta8"] > 0.0)
            & (frame["close"] > frame["vwap24"])
            & (frame["close"].shift(1) <= frame["vwap24"].shift(1))
            & (frame["flow_delta"] >= 0.0)
        )
    elif family == "premium_flip_sponsorship":
        # Premium is still below neutral but improving, while OI and flow
        # indicate that the reclaim is being sponsored rather than only a
        # mark-price print.
        condition = (
            age
            & (frame["premium_z96"] < 0.0)
            & (frame["premium_delta4"] > 0.0)
            & (frame["oi_pct_6"] >= 0.0)
            & (frame["flow_delta"] >= 0.0)
            & (frame["close"] > frame["high24_prev"])
            & (frame["close_location"] >= 0.55)
        )
    else:
        raise ValueError(f"unknown family: {family}")
    return (condition.fillna(False) & ~condition.shift(1).fillna(False) & (frame.index >= start)).astype(bool)


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_transition_premium_h{horizon}_v1",
        timeframe="1h",
        horizon_bars=int(horizon),
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=40.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "premium_index", "aggtrade_large_flow", "oi", "funding"),
    )


def run(scope_days: int = 730, random_runs: int = 30) -> dict[str, Any]:
    frames, start, end = _scope_frames(scope_days)
    holdout_days = max(1, int(round(scope_days * 0.30)))
    data_snapshot = canonical_hash({s: {"rows": len(f), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: "premium_index_oi_funding_aggtrade_1h" for s in SYMBOLS})
    results: list[dict[str, Any]] = []
    families = ("discount_recovery", "discount_reclaim", "premium_flip_sponsorship")
    for family in families:
        for window in WINDOWS:
            for horizon in HORIZONS:
                signals = {s: _signals(frames[s], family, window, start) for s in SYMBOLS}
                spec = ExperimentSpec(
                    experiment_id=f"transition_long_{family}_w{window}_h{horizon}",
                    candidate_id="TRANSITION_LONG_PREMIUM_VALIDATION",
                    candidate_version=REPORT_VERSION,
                    sleeve="transition_long_research",
                    side="LONG",
                    timeframe="1h",
                    regime_id=REGIME,
                    symbols=SYMBOLS,
                    execution_profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    data_snapshot_id=data_snapshot,
                    context_snapshot_id=context_snapshot,
                    holdout_days=holdout_days,
                    random_runs=max(10, int(random_runs)),
                    random_seed=20260902,
                    latency_grid=(0, 1, 2, 4),
                )
                result = evaluate_experiment(frames, signals, spec)
                result["mechanism_research"] = {
                    "mechanism": family,
                    "params": {"transition_age_window": window, "horizon_bars": horizon},
                    "regime": REGIME,
                    "scope_days": int(scope_days),
                    "selection": "pre-declared premium/basis mechanism; no holdout selection",
                }
                results.append(result)
                full = result.get("pooled", {}).get("full", {})
                hold = result.get("pooled", {}).get("holdout", {})
                print(family, "w", window, "h", horizon, "status", result.get("status"), "n", full.get("trade_count"), "net", round(float(full.get("net_return_bps") or 0.0), 1), "pf", full.get("pf"), "hold", round(float(hold.get("net_return_bps") or 0.0), 1), flush=True)
    results.sort(key=lambda r: float(r.get("pooled", {}).get("full", {}).get("net_return_bps") or 0.0), reverse=True)
    report = {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_PREMIUM_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": REGIME,
        "side": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"scope_days": int(scope_days), "start": start.isoformat(), "end": end.isoformat(), "holdout_days": holdout_days},
        "selection_policy": "pre-declared premium normalization mechanisms; canonical controls; no promotion",
        "grid": {"families": list(families), "windows": list(WINDOWS), "horizons": list(HORIZONS)},
        "results": results,
    }
    report["report_hash"] = canonical_hash(report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--save", default="analysis/reports/transition_long_premium_validation_730d_20260902.json")
    args = parser.parse_args()
    path = save_report(run(max(180, int(args.scope_days)), max(10, int(args.random_runs))), args.save)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
