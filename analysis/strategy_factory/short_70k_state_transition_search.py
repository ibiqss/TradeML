# -*- coding: utf-8 -*-
"""Discovery and validation of pre-registered SHORT state transitions.

The existing SHORT studies mostly test a single candle (upper rejection or
downside acceptance).  This lab tests a different causal story: a crowded
up-move first loses its state (flow/OI/funding/relative-strength rollover),
then confirms the failure on a closed candle.  Discovery is time-split: the
train half ranks the fixed hypothesis grid and only the top few are sent to
the contract-native evaluator.  This module is research-only.
"""

from __future__ import annotations

import argparse
import json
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
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    evaluate_experiment,
    save_report,
)


SYMBOLS = ("BTC", "ETH", "SOL")
SCOPE_DAYS = 730
HORIZONS = (8, 16, 24, 48)
BASE_COST_BPS = 20.0


@dataclass(frozen=True)
class Hypothesis:
    name: str
    family: str
    regime: str
    horizon: int
    build: Callable[[pd.DataFrame], pd.Series]
    description: str


def _regime(frame: pd.DataFrame, regime: str) -> pd.Series:
    table = frame.attrs.get("_contract_regime_table")
    if table is None:
        return pd.Series(False, index=frame.index)
    return table["regime_id"].reindex(frame.index).eq(regime).fillna(False)


def _specs() -> list[Hypothesis]:
    out: list[Hypothesis] = []
    # Crowded upside impulse -> closed-candle rollover.  This is not an upper
    # wick fade: the prior move and positioning are explicit state variables.
    for horizon in HORIZONS:
        for ret_min, oi_min, flow_max in ((0.03, 0.005, -0.01), (0.05, 0.02, -0.03)):
            name = f"crowded_up_rollover_r{int(ret_min*100):02d}_oi{int(oi_min*1000):03d}_f{int(abs(flow_max)*100):02d}_h{horizon}"

            def build(frame: pd.DataFrame, r=ret_min, oi=oi_min, flow=flow_max) -> pd.Series:
                return (
                    _regime(frame, "SIDEWAYS_SHOCK")
                    & (frame["return24"] >= r)
                    & (frame["oi_pct_6"] >= oi)
                    & (frame["high"] > frame["high48_prev"])
                    & (frame["close"] < frame["high48_prev"])
                    & (frame["close_location"] <= 0.45)
                    & (frame["flow_delta"] <= flow)
                )

            out.append(Hypothesis(name, "crowded_up_rollover_short", "SIDEWAYS_SHOCK", horizon, build, "Positive impulse with OI build loses the prior ceiling and closes weak with negative flow."))

    # Funding crowding is tested separately from OI crowding so a positive
    # result cannot be attributed to the same feature twice.
    for horizon in HORIZONS:
        for funding_z, flow_max in ((1.0, -0.01), (1.5, -0.02)):
            name = f"funding_rollover_fz{int(funding_z*10):02d}_f{int(abs(flow_max)*100):02d}_h{horizon}"

            def build(frame: pd.DataFrame, fz=funding_z, flow=flow_max) -> pd.Series:
                return (
                    _regime(frame, "SIDEWAYS_SHOCK")
                    & (frame["return24"] >= 0.03)
                    & (frame["funding_z_48"] >= fz)
                    & (frame["high"] > frame["high48_prev"])
                    & (frame["close"] < frame["high48_prev"])
                    & (frame["close_location"] <= 0.45)
                    & (frame["flow_delta"] <= flow)
                )

            out.append(Hypothesis(name, "funding_crowding_rollover_short", "SIDEWAYS_SHOCK", horizon, build, "Crowded positive funding and impulse fail the prior ceiling with negative flow."))

    # Price/OI divergence: price makes a new local high while OI is already
    # leaving, then the candle closes back below the level.
    for horizon in HORIZONS:
        for oi_drop in (-0.005, -0.01):
            name = f"price_oi_divergence_drop{int(abs(oi_drop)*1000):03d}_h{horizon}"

            def build(frame: pd.DataFrame, drop=oi_drop) -> pd.Series:
                return (
                    _regime(frame, "SIDEWAYS_LOWVOL")
                    & (frame["high"] > frame["high48_prev"])
                    & (frame["close"] < frame["high48_prev"])
                    & (frame["oi_pct_6"] <= drop)
                    & (frame["flow_delta"] <= -0.01)
                    & (frame["close_location"] <= 0.45)
                )

            out.append(Hypothesis(name, "price_oi_divergence_short", "SIDEWAYS_LOWVOL", horizon, build, "A local high is not accompanied by OI; negative flow confirms the divergence."))

    # Relative leader failure adds a cross-asset state transition rather than
    # another local range threshold.
    for horizon in HORIZONS:
        for rs_min in (0.01, 0.02):
            name = f"leader_failure_rs{int(rs_min*1000):03d}_h{horizon}"

            def build(frame: pd.DataFrame, rs=rs_min) -> pd.Series:
                return (
                    _regime(frame, "SIDEWAYS_LOWVOL")
                    & (frame["relative_strength_24"] >= rs)
                    & (frame["relative_strength_24"] < frame["relative_strength_24"].shift(1))
                    & (frame["peer_basket_return_24"] <= 0.0)
                    & (frame["high"] > frame["high48_prev"])
                    & (frame["close"] < frame["high48_prev"])
                    & (frame["flow_delta"] <= -0.01)
                )

            out.append(Hypothesis(name, "cross_asset_leader_failure_short", "SIDEWAYS_LOWVOL", horizon, build, "A temporarily leading coin loses relative strength while peers weaken and local acceptance fails."))

    # High-volatility continuation on a pullback: a new mechanism distinct
    # from the already-tested one-candle sell-acceptance event.
    for horizon in HORIZONS:
        for shock in (1.10, 1.30):
            name = f"trend_pullback_rejection_s{int(shock*100):03d}_h{horizon}"

            def build(frame: pd.DataFrame, sr=shock) -> pd.Series:
                return (
                    _regime(frame, "HIGH_VOL_TREND")
                    & (frame["ema24"] < frame["ema96"])
                    & (frame["high"] >= frame["ema24"])
                    & (frame["close"] < frame["ema24"])
                    & (frame["shock_ratio"] >= sr)
                    & (frame["flow_delta"] <= -0.01)
                    & (frame["close_location"] <= 0.45)
                )

            out.append(Hypothesis(name, "highvol_pullback_rejection_short", "HIGH_VOL_TREND", horizon, build, "Downtrend pullback into EMA24 rejects with a negative-flow expansion candle."))
    return out


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    idx = np.flatnonzero(mask.to_numpy())
    chosen: list[int] = []
    last = -10**9
    for i in idx:
        ts = frame.index[int(i)]
        if ts < start or ts > end or int(i) <= 0 or int(i) + horizon >= len(frame):
            continue
        if int(i) - last >= horizon:
            chosen.append(int(i))
            last = int(i)
    return chosen


def _returns(frame: pd.DataFrame, events: list[int], horizon: int) -> np.ndarray:
    out: list[float] = []
    for i in events:
        entry = float(frame["open"].iloc[i + 1])
        exit_price = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            out.append((entry - exit_price) / entry * 10000.0 - BASE_COST_BPS)
    return np.asarray(out, dtype=float)


def _coarse(frames: dict[str, pd.DataFrame], hypothesis: Hypothesis, scope_start: pd.Timestamp, scope_end: pd.Timestamp) -> dict[str, Any]:
    split = scope_start + (scope_end - scope_start) * 0.70
    train_values: list[np.ndarray] = []
    hold_values: list[np.ndarray] = []
    counts: dict[str, int] = {}
    for symbol, frame in frames.items():
        events = _events(frame, hypothesis.build(frame), hypothesis.horizon, scope_start, scope_end)
        counts[symbol] = len(events)
        train_values.append(_returns(frame, [i for i in events if frame.index[i] < split], hypothesis.horizon))
        hold_values.append(_returns(frame, [i for i in events if frame.index[i] >= split], hypothesis.horizon))
    train = np.concatenate(train_values) if train_values else np.asarray([], dtype=float)
    hold = np.concatenate(hold_values) if hold_values else np.asarray([], dtype=float)
    def stats(values: np.ndarray) -> dict[str, Any]:
        if values.size == 0:
            return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None}
        wins = values[values > 0].sum()
        losses = -values[values < 0].sum()
        return {"trades": int(values.size), "net_bps": float(values.sum()), "pf": float(wins / losses) if losses else None, "win_rate": float((values > 0).mean())}
    return {"train": stats(train), "holdout": stats(hold), "counts": counts, "rank_score": float(train.sum()) if train.size >= 10 else -1e18}


def _profile(exit_spec: ExitSpec) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_short_state_transition_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        stress_bps=0.0,
        leverage=1.0,
        sizing_mode="fixed_notional",
        required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _validate_top(frames: dict[str, pd.DataFrame], hypotheses: list[Hypothesis], scope_start: pd.Timestamp, scope_end: pd.Timestamp, random_runs: int) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    data_snapshot = canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({symbol: {"oi_source": frame.attrs.get("oi_source", "unknown")} for symbol, frame in frames.items()})
    for hypothesis in hypotheses:
        exit_spec = ExitSpec(f"fixed_{hypothesis.horizon}", hypothesis.horizon)
        spec = ExperimentSpec(
            experiment_id=f"short_70k_state_{hypothesis.name}",
            candidate_id="SHORT_70K_STATE_TRANSITION_RESEARCH",
            candidate_version="short_70k_state_transition_v1",
            sleeve="regime_short_research",
            side="SHORT",
            timeframe="1h",
            regime_id=hypothesis.regime,
            symbols=SYMBOLS,
            execution_profile=_profile(exit_spec),
            exit_spec=exit_spec,
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            holdout_days=max(1, int(round((scope_end - scope_start).days * 0.30))),
            random_runs=max(10, int(random_runs)),
        )
        signals = {symbol: hypothesis.build(frame).fillna(False).astype(bool) for symbol, frame in frames.items()}
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": hypothesis.family,
            "hypothesis": hypothesis.name,
            "description": hypothesis.description,
            "regime": hypothesis.regime,
            "horizon_bars": hypothesis.horizon,
            "selection": "train_70_percent_rank_then_contract_validation",
            "target_net_return_bps": 70000.0,
            "target_is_not_acceptance_gate": True,
        }
        results.append(result)
    return results


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50, top_n: int = 8) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    scope_end = min(frame.index.max() for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=int(scope_days))
    hypotheses = _specs()
    coarse_rows = []
    for hypothesis in hypotheses:
        row = _coarse(frames, hypothesis, scope_start, scope_end)
        row.update({"hypothesis": hypothesis.name, "family": hypothesis.family, "regime": hypothesis.regime, "horizon_bars": hypothesis.horizon, "description": hypothesis.description})
        coarse_rows.append(row)
    selected_names = {row["hypothesis"] for row in sorted(coarse_rows, key=lambda item: item["rank_score"], reverse=True)[:max(1, int(top_n))]}
    selected = [item for item in hypotheses if item.name in selected_names]
    validation = _validate_top(frames, selected, scope_start, scope_end, random_runs)
    return {
        "schema_version": "short_70k_state_transition_search_v1",
        "report": "SHORT_70K_STATE_TRANSITION_SEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": scope_start.isoformat(), "scope_end": scope_end.isoformat(), "train_fraction": 0.70, "holdout_days": max(1, int(round(scope_days * 0.30)))},
        "search_policy": {"families": sorted({item.family for item in hypotheses}), "horizons": list(HORIZONS), "base_cost_bps": BASE_COST_BPS, "selection": "train-only rank; top_n contract validation", "no_promotion": True},
        "coarse_discovery": coarse_rows,
        "selected_hypotheses": [item.name for item in selected],
        "full_validation": validation,
        "target": {"net_return_bps": 70000.0, "meaning": "research target, not acceptance gate"},
        "report_hash": canonical_hash({"coarse": coarse_rows, "validation": validation}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--top-n", type=int, default=8)
    parser.add_argument("--save", default="analysis/reports/short_70k_state_transition_search_1h_730d_20260830.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)), top_n=max(1, int(args.top_n)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | coarse={len(report['coarse_discovery'])} selected={len(report['selected_hypotheses'])} full={len(report['full_validation'])}")
    for result in sorted(report["full_validation"], key=lambda item: float(item.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True):
        p = result["pooled"]["full"]
        print(result["mechanism_research"]["hypothesis"], p.get("trade_count"), round(float(p.get("net_return_bps") or 0.0), 1), result.get("status"))


if __name__ == "__main__":
    main()
