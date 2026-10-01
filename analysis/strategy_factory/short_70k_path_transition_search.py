# -*- coding: utf-8 -*-
"""Research-only SHORT search for multi-candle path transitions.

The existing 730-day SHORT core mostly fires on a state already in progress
(a downside impulse).  This lab tests a different mechanism: a *sequence* in
which an apparently accepted upside move fails on the next closed candle, or
in which a leverage/flow build-up rolls over before the breakdown.  All
features are read at the closed signal candle and the common next-open
execution contract is used.  It never creates a strategy or runtime bundle.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, evaluate_experiment, save_report  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZONS = (24, 48, 96)


@dataclass(frozen=True)
class Hypothesis:
    name: str
    regime: str
    description: str
    signal: Callable[[pd.DataFrame], pd.Series]


def _regime(frame: pd.DataFrame, name: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if not isinstance(table, pd.DataFrame):
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(name).fillna(False)


def _prep(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for symbol, frame in frames.items():
        value = frame.copy()
        value["range_expansion20"] = value["range"] / value["range20_mean"].replace(0.0, np.nan)
        value["delta3"] = value["flow_delta"].rolling(3, min_periods=3).sum()
        value["delta6"] = value["flow_delta"].rolling(6, min_periods=3).sum()
        value["price6"] = value["close"].pct_change(6)
        value["price12"] = value["close"].pct_change(12)
        value["oi_accel"] = value["oi_pct_6"].diff(3)
        value["funding_rollover"] = value["funding_z_48"].diff(3)
        value["upper_wick"] = (value["high"] - value["close"]) / value["range"].replace(0.0, np.nan)
        value["lower_wick"] = (value["close"] - value["low"]) / value["range"].replace(0.0, np.nan)
        # The previous candle's breakout level is explicitly shifted.  The
        # current signal therefore cannot see its own future outcome.
        value["prev_breakout_up"] = value["close"].shift(1) > value["high48_prev"].shift(1)
        value["prev_breakout_down"] = value["close"].shift(1) < value["low48_prev"].shift(1)
        value["prev_close_location"] = value["close_location"].shift(1)
        value["prev_flow"] = value["flow_delta"].shift(1)
        value["prev_high20"] = value["high20_prev"].shift(1)
        value["prev_low20"] = value["low20_prev"].shift(1)
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            value.attrs["_contract_regime_table"] = table.copy()
        value.attrs["oi_source"] = frame.attrs.get("oi_source", "unknown")
        value.attrs["symbol"] = symbol
        value.attrs["timeframe"] = frame.attrs.get("timeframe", "1h")
        out[symbol] = value
    return out


def _families() -> tuple[Hypothesis, ...]:
    # These are mechanism definitions, not a post-hoc threshold grid.  The
    # small number of variants is fixed before the replay is run.
    def failed_breakout(f: pd.DataFrame) -> pd.Series:
        return (
            _regime(f, "SIDEWAYS_LOWVOL")
            & f["prev_breakout_up"]
            & (f["close"] < f["prev_high20"])
            & (f["close"] < f["close"].shift(1))
            & (f["flow_delta"] <= -0.02)
            & (f["close_location"] <= 0.45)
        )

    def failed_breakout_oi(f: pd.DataFrame) -> pd.Series:
        return failed_breakout(f) & (f["oi_pct_6"] >= 0.005) & (f["funding_z_48"] >= 0.0)

    def failed_breakout_wick(f: pd.DataFrame) -> pd.Series:
        return failed_breakout(f) & (f["upper_wick"] >= 0.40) & (f["rvol20"] >= 1.0)

    def buy_burst_rollover(f: pd.DataFrame) -> pd.Series:
        return (
            _regime(f, "SIDEWAYS_LOWVOL")
            & (f["price6"] >= 0.005)
            & (f["delta3"].shift(1) >= 0.06)
            & (f["flow_delta"] <= -0.02)
            & (f["close"] < f["ema12"])
            & (f["close_location"] <= 0.45)
        )

    def crowded_rollover(f: pd.DataFrame) -> pd.Series:
        return (
            _regime(f, "SIDEWAYS_SHOCK")
            & (f["high"] > f["high20_prev"])
            & (f["close"] < f["high20_prev"])
            & (f["oi_pct_6"] >= 0.01)
            & (f["funding_z_48"] >= 0.5)
            & (f["funding_rollover"] <= 0.0)
            & (f["flow_delta"] <= 0.0)
            & (f["close_location"] <= 0.45)
        )

    def crowded_rollover_all(f: pd.DataFrame) -> pd.Series:
        return (
            (f["high"] > f["high20_prev"])
            & (f["close"] < f["high20_prev"])
            & (f["oi_pct_6"] >= 0.01)
            & (f["funding_z_48"] >= 0.5)
            & (f["funding_rollover"] <= 0.0)
            & (f["flow_delta"] <= 0.0)
            & (f["close_location"] <= 0.45)
        )

    def breakdown_retest(f: pd.DataFrame) -> pd.Series:
        return (
            (_regime(f, "HIGH_VOL_TREND") | _regime(f, "SIDEWAYS_SHOCK"))
            & (f["ema24"] < f["ema96"])
            & (f["low"].shift(1) < f["low20_prev"].shift(1))
            & (f["high"] >= f["low20_prev"])
            & (f["close"] < f["low20_prev"])
            & (f["flow_delta"] <= 0.0)
            & (f["close_location"] <= 0.45)
        )

    def downside_flow_acceleration(f: pd.DataFrame) -> pd.Series:
        return (
            (_regime(f, "HIGH_VOL_TREND") | _regime(f, "SIDEWAYS_SHOCK"))
            & (f["close"] < f["ema24"])
            & (f["price6"] <= -0.01)
            & (f["delta6"] <= -0.10)
            & (f["flow_delta"] <= f["flow_delta"].rolling(24, min_periods=12).mean())
            & (f["range_expansion20"] >= 1.0)
            & (f["close_location"] <= 0.45)
        )

    return (
        Hypothesis("prior_breakout_next_bar_failure_short", "SIDEWAYS_LOWVOL", "A prior candle closes above the 48h ceiling, then the next candle rejects below that ceiling with negative flow.", failed_breakout),
        Hypothesis("prior_breakout_crowded_failure_short", "SIDEWAYS_LOWVOL", "The same two-stage failure occurs while OI and funding still show crowded longs.", failed_breakout_oi),
        Hypothesis("prior_breakout_wick_failure_short", "SIDEWAYS_LOWVOL", "A failed prior breakout leaves an upper wick and elevated participation before the short trigger.", failed_breakout_wick),
        Hypothesis("buy_burst_flow_rollover_short", "SIDEWAYS_LOWVOL", "A six-hour upside move and prior buy-flow burst roll over into a closed bearish flow candle.", buy_burst_rollover),
        Hypothesis("shock_crowded_long_rollover_short", "SIDEWAYS_SHOCK", "A shock-range upper sweep with rising OI/high funding fails while funding rolls over.", crowded_rollover),
        Hypothesis("all_regime_crowded_long_rollover_short", "ALL_CONTEXT", "The same crowded-long rollover is tested across every regime label.", crowded_rollover_all),
        Hypothesis("breakdown_retest_rejection_short", "SIDEWAYS_SHOCK", "A prior floor break is retested from below and rejected in a downtrend.", breakdown_retest),
        Hypothesis("downside_flow_acceleration_short", "HIGH_VOL_TREND", "Price and multi-hour flow accelerate lower while a high-volatility trend is active.", downside_flow_acceleration),
    )


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_path_transition_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 20) -> dict[str, Any]:
    frames = _prep(_load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True))
    scope_end = min(f.index.max() for f in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    for frame in frames.values():
        table = frame.attrs.get("_contract_regime_table")
        if isinstance(table, pd.DataFrame):
            scoped = table.copy()
            scoped.loc[scoped.index < scope_start, "regime_id"] = "OUT_OF_SCOPE"
            frame.attrs["_contract_regime_table"] = scoped
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({s: {"oi_source": f.attrs.get("oi_source", "unknown"), "path_transition": True} for s, f in frames.items()})
    results: list[dict[str, Any]] = []
    families = _families()
    for family in families:
        for horizon in HORIZONS:
            spec = ExperimentSpec(
                experiment_id=f"short_70k_path_transition_{family.name}_h{horizon}",
                candidate_id="SHORT_70K_PATH_TRANSITION_RESEARCH",
                candidate_version="short_70k_path_transition_v1",
                sleeve="regime_short_research",
                side="SHORT",
                timeframe="1h",
                regime_id=family.regime,
                symbols=SYMBOLS,
                execution_profile=_profile(horizon),
                exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                data_snapshot_id=data_snapshot,
                context_snapshot_id=context_snapshot,
                holdout_days=max(1, int(round(scope_days * 0.30))),
                random_runs=max(10, int(random_runs)),
            )
            signals = {s: family.signal(f).fillna(False).astype(bool) for s, f in frames.items()}
            result = evaluate_experiment(frames, signals, spec)
            result["mechanism_research"] = {"family": family.name, "regime": family.regime, "description": family.description, "horizon_bars": horizon, "selection": "pre_registered_path_transition_set", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
            results.append(result)
    return {"schema_version": "short_70k_path_transition_search_v1", "report": "SHORT_70K_PATH_TRANSITION_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "holdout_days": max(1, int(round(scope_days * 0.30)))}, "execution_contract": {"entry": "closed signal N -> next 1h open", "exit": "fixed horizon", "path_features_asof": "closed signal candle", "no_promotion": True}, "families": [{"name": f.name, "regime": f.regime, "description": f.description} for f in families], "results": results, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--save", default="analysis/reports/short_70k_path_transition_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | experiments={len(report['results'])}")
    for result in sorted(report["results"], key=lambda x: float(x.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        full = result.get("pooled", {}).get("full", {})
        mr = result.get("mechanism_research", {})
        print(mr.get("family"), mr.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
