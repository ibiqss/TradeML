# -*- coding: utf-8 -*-
"""Causal rolling-score threshold for the SHORT ranker.

The HGB score is trained on the first 70% only.  Unlike the fixed-threshold
ranker, the signal threshold is a percentile of *past scores* in a bounded
lookback window, never of future returns.  This tests whether distribution
shift in the current regime, rather than a new alpha, explains the recent
weakness.  Every variant is still sent through all common validation gates.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES, SYMBOLS, _features, _scope, _target, _train_model  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (48, 96)
LOOKBACKS = (720, 2160, 4320)  # 30/90/180 days of prior closed 1h scores
QUANTILES = (0.70, 0.80)
SCOPE_DAYS = 730
TARGET_BPS = 70_000.0


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_rolling_score_h{int(horizon)}_v1",
        timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def _rolling_signal(scores: pd.Series, regime_mask: pd.Series, *, lookback: int, quantile: float, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Use only score history strictly before the current closed candle."""

    history = scores.where(regime_mask.astype(bool))
    threshold = history.rolling(int(lookback), min_periods=30).quantile(float(quantile)).shift(1)
    signal = regime_mask.astype(bool) & scores.ge(threshold) & threshold.notna()
    signal &= (scores.index >= start) & (scores.index < end)
    return signal.fillna(False).astype(bool)


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 50) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    scores: dict[tuple[str, int, str], pd.Series] = {}
    base_meta: dict[str, Any] = {}
    for regime in REGIMES:
        for horizon in HORIZONS:
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                x = _features(frame)
                y = _target(frame, horizon)
                train_mask = mask & (frame.index >= start) & (frame.index < split) & y.notna()
                try:
                    _, score, _ = _train_model(x, y, train_mask)
                except ValueError:
                    score = pd.Series(np.nan, index=frame.index, dtype=float)
                scores[(regime, horizon, symbol)] = score
                base_meta[f"{regime}:{horizon}:{symbol}"] = {"train_rows": int(train_mask.sum()), "model": "HistGradientBoostingRegressor", "features": list(BASE_FEATURES) + ["close_ema24_gap", "ema24_ema96_gap", "range_ratio"]}
    data_snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    context_snapshot = canonical_hash({"model": "train_only_hgb", "threshold": "past_score_quantile", "lookbacks": list(LOOKBACKS), "quantiles": list(QUANTILES)})
    validations: list[dict[str, Any]] = []
    for regime in REGIMES:
        for horizon in HORIZONS:
            for lookback in LOOKBACKS:
                for quantile in QUANTILES:
                    signals: dict[str, pd.Series] = {}
                    counts: dict[str, int] = {}
                    for symbol, frame in frames.items():
                        mask = tables[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                        signal = _rolling_signal(scores[(regime, horizon, symbol)], mask, lookback=lookback, quantile=quantile, start=start, end=end)
                        signals[symbol] = signal
                        counts[symbol] = int(signal.sum())
                    spec = ExperimentSpec(
                        experiment_id=f"short_70k_rolling_score_{regime}_{horizon}_{lookback}_{quantile}", candidate_id="SHORT_70K_ROLLING_SCORE_RANKER_RESEARCH", candidate_version="short_70k_rolling_score_ranker_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=regime, symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=data_snapshot, context_snapshot_id=context_snapshot, recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901, base_latency_bars=0, latency_grid=(0, 1, 2, 4),
                    )
                    result = evaluate_experiment(frames, signals, spec)
                    result["mechanism_research"] = {"family": "causal_hgb_rolling_score_threshold", "regime": regime, "horizon_bars": int(horizon), "score_lookback_bars": int(lookback), "score_quantile": float(quantile), "signal_counts": counts, "selection": "model_and_features_train_only; threshold_past_scores_only", "train_model_meta": base_meta, "target_net_return_bps": TARGET_BPS, "target_is_not_acceptance_gate": True}
                    validations.append(result)
    return {"schema_version": "short_70k_rolling_score_ranker_v1", "report": "SHORT_70K_ROLLING_SCORE_RANKER", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)}, "search_policy": {"model": "HistGradientBoostingRegressor", "threshold": "past_score_quantile", "lookbacks": list(LOOKBACKS), "quantiles": list(QUANTILES), "horizons": list(HORIZONS), "target_bps_per_regime": TARGET_BPS, "no_promotion": True}, "canonical_validation": validations, "target": {"net_return_bps_per_regime": TARGET_BPS, "meaning": "research target, not an acceptance gate"}, "report_hash": canonical_hash({"validation": [(x.get("status"), x.get("mechanism_research", {}).get("regime"), x.get("mechanism_research", {}).get("horizon_bars"), x.get("mechanism_research", {}).get("score_lookback_bars"), x.get("mechanism_research", {}).get("score_quantile")) for x in validations], "data_snapshot": data_snapshot})}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS); parser.add_argument("--random-runs", type=int, default=50); parser.add_argument("--save", default="analysis/reports/short_70k_rolling_score_ranker_1h_730d_20260901.json"); args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs))); path = save_report(report, args.save); print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        m = result.get("mechanism_research", {}); full = result.get("pooled", {}).get("full", {}); recent = result.get("pooled", {}).get("recent_120d", {}); hold = result.get("pooled", {}).get("holdout", {}); print(m.get("regime"),m.get("horizon_bars"),"lb",m.get("score_lookback_bars"),"q",m.get("score_quantile"),full.get("trade_count"),round(float(full.get("net_return_bps") or 0),1),round(float(recent.get("net_return_bps") or 0),1),round(float(hold.get("net_return_bps") or 0),1),result.get("status"),result.get("hard_failures"))


if __name__ == "__main__": main()
