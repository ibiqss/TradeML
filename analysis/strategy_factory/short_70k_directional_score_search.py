# -*- coding: utf-8 -*-
"""Low-capacity, causal directional score search for the SHORT program.

The existing HGB rankers are useful discovery tools, but they can concentrate
the full result in a handful of old events.  This research-only lab tests a
small, pre-registered set of interpretable directional scores.  Feature
locations/scales are fitted on the training segment only; thresholds are
selected by chronological train folds and then frozen for untouched recent,
holdout, latency, random, walk-forward and Monte Carlo validation.

No candidate, bundle or runtime configuration is written.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    classify_regimes,
    evaluate_experiment,
    save_report,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
REGIMES = SHORT_ACTIVE_REGIMES
HORIZONS = (48, 96, 144)
QUANTILES = (0.55, 0.65, 0.75, 0.85)
SCOPE_DAYS = 730
MIN_TRAIN_EVENTS = 12


@dataclass(frozen=True)
class ScoreFamily:
    name: str
    regime: str
    description: str
    signs: tuple[tuple[str, float], ...]


def _families() -> tuple[ScoreFamily, ...]:
    """Pre-register distinct causal stories, not post-hoc thresholds."""

    return (
        ScoreFamily(
            "transition_bearish_acceptance",
            "TRANSITION",
            "Downtrend acceptance: below EMA structure, lower range location, negative drift, OI support and weak flow.",
            (("ema24_ema96_gap", -1.0), ("range_position48", -1.0), ("return24", -1.0), ("oi_pct_6", 1.0), ("flow_delta", -1.0)),
        ),
        ScoreFamily(
            "transition_weak_retest",
            "TRANSITION",
            "Failed rebound in a downtrend: lower EMA gap, weak relative/peer state, high-range rejection and negative flow.",
            (("ema24_ema96_gap", -1.0), ("close_ema24_gap", -1.0), ("relative_strength_24", -1.0), ("close_location", -1.0), ("flow_z48", -1.0)),
        ),
        ScoreFamily(
            "transition_volatility_followthrough",
            "TRANSITION",
            "Transition follow-through: negative drift and OI build during elevated, but not explosive, volatility.",
            (("return24", -1.0), ("oi_pct_6", 1.0), ("oi_pct_24", 1.0), ("atr_rank_240", 1.0), ("rvol20", -1.0)),
        ),
        ScoreFamily(
            "lowvol_upper_exhaustion",
            "SIDEWAYS_LOWVOL",
            "Upper-half exhaustion in balance: relative leader loses flow while price remains extended above the balance midpoint.",
            (("range_position48", 1.0), ("relative_strength_24", 1.0), ("return24", 1.0), ("flow_delta", -1.0), ("close_ema24_gap", 1.0)),
        ),
        ScoreFamily(
            "lowvol_compression_rollover",
            "SIDEWAYS_LOWVOL",
            "Compressed balance rolls over: high location/extension, weakening flow and a mild volatility release.",
            (("range_position48", 1.0), ("z48", 1.0), ("compression_ratio96", -1.0), ("flow_z48", -1.0), ("range_ratio", 1.0)),
        ),
        ScoreFamily(
            "lowvol_relative_fade",
            "SIDEWAYS_LOWVOL",
            "Cross-asset relative fade: a temporary leader fades against a weak peer basket with negative flow.",
            (("relative_strength_24", 1.0), ("peer_basket_return_24", -1.0), ("return24", 1.0), ("flow_delta", -1.0), ("ema24_ema96_gap", -1.0)),
        ),
    )


def _scope(frames: dict[str, pd.DataFrame], days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(days))
    return start, start + (end - start) * 0.70, end


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    close = pd.to_numeric(frame["close"], errors="coerce")
    ema24 = pd.to_numeric(frame.get("ema24"), errors="coerce")
    ema96 = pd.to_numeric(frame.get("ema96"), errors="coerce")
    value = pd.DataFrame(index=frame.index)
    for name in (
        "range_position48", "return24", "oi_pct_6", "oi_pct_24", "flow_delta",
        "relative_strength_24", "peer_basket_return_24", "close_location",
        "flow_z48", "compression_ratio96", "z48", "range_ratio", "atr_rank_240",
        "rvol20",
    ):
        value[name] = pd.to_numeric(frame.get(name, np.nan), errors="coerce")
    value["ema24_ema96_gap"] = ema24 / ema96 - 1.0
    value["close_ema24_gap"] = close / ema24 - 1.0
    return value.replace([np.inf, -np.inf], np.nan)


def _fit_score(x: pd.DataFrame, train_mask: pd.Series, family: ScoreFamily) -> tuple[pd.Series, dict[str, float]]:
    train = x.loc[train_mask].copy()
    med = train.median().fillna(0.0)
    q25 = train.quantile(0.25).fillna(med)
    q75 = train.quantile(0.75).fillna(med)
    scale = (q75 - q25).replace(0.0, np.nan).fillna(1.0)
    z = ((x - med) / scale).clip(-4.0, 4.0).fillna(0.0)
    score = pd.Series(0.0, index=x.index)
    for feature, sign in family.signs:
        score = score + float(sign) * z[feature]
    return score, {"median": med.to_dict(), "iqr": scale.to_dict()}


def _events(frame: pd.DataFrame, signal: pd.Series, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, int(horizon)))


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> np.ndarray:
    out: list[float] = []
    for event in events:
        pos = int(frame.index.get_loc(event))
        if pos + int(horizon) >= len(frame):
            continue
        entry = float(frame["open"].iloc[pos + 1])
        exit_price = float(frame["close"].iloc[pos + int(horizon)])
        if np.isfinite(entry) and entry > 0 and np.isfinite(exit_price):
            out.append((entry - exit_price) / entry * 10000.0 - 20.0)
    return np.asarray(out, dtype=float)


def _stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"trades": 0, "net_bps": 0.0, "avg_bps": None, "pf": None}
    pos = float(values[values > 0].sum())
    neg = float(-values[values < 0].sum())
    return {"trades": int(len(values)), "net_bps": float(values.sum()), "avg_bps": float(values.mean()), "pf": float(pos / neg) if neg else None}


def _choose_quantile(frame: pd.DataFrame, score: pd.Series, regime_mask: pd.Series, horizon: int, start: pd.Timestamp, split: pd.Timestamp) -> dict[str, Any] | None:
    train_index = frame.index[regime_mask & (frame.index >= start) & (frame.index < split)]
    if len(train_index) < 60:
        return None
    choices: list[dict[str, Any]] = []
    edges = pd.date_range(train_index.min(), split, periods=4)
    for quantile in QUANTILES:
        threshold = float(score.loc[train_index].quantile(float(quantile)))
        signal = regime_mask & (score >= threshold)
        folds: list[dict[str, Any]] = []
        for left, right in zip(edges[:-1], edges[1:]):
            ev = _events(frame, signal, horizon, max(start, left), min(split, right))
            folds.append(_stats(_values(frame, ev, horizon)))
        valid = [f for f in folds if int(f["trades"]) >= MIN_TRAIN_EVENTS]
        if len(valid) < 3:
            continue
        avgs = np.asarray([float(f["avg_bps"]) for f in valid], dtype=float)
        choices.append({"quantile": float(quantile), "threshold": threshold, "folds": folds, "stability_score": float(np.median(avgs) + 0.25 * np.min(avgs))})
    return max(choices, key=lambda item: (item["stability_score"], item["quantile"])) if choices else None


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"closed_candle_next_open_short_directional_score_h{int(horizon)}_v1",
        timeframe="1h", horizon_bars=int(horizon), fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0,
        sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"),
    )


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = 250) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(f, s) for s, f in raw.items()}
    tables = {s: classify_regimes(f, timeframe="1h") for s, f in frames.items()}
    start, split, end = _scope(frames, scope_days)
    models: dict[tuple[str, str, int], tuple[pd.Series, pd.Series, dict[str, Any], dict[str, Any]]] = {}
    selected: list[dict[str, Any]] = []
    for family in _families():
        for horizon in HORIZONS:
            all_choices: dict[str, Any] = {}
            for symbol, frame in frames.items():
                mask = tables[symbol]["regime_id"].eq(family.regime).reindex(frame.index).fillna(False)
                x = _features(frame)
                train_mask = mask & (frame.index >= start) & (frame.index < split)
                score, fit = _fit_score(x, train_mask, family)
                choice = _choose_quantile(frame, score, mask, horizon, start, split)
                if choice is not None:
                    models[(family.name, symbol, int(horizon))] = (score, mask, choice, fit)
                    all_choices[symbol] = choice
            if len(all_choices) == len(SYMBOLS):
                selected.append({"family": family, "horizon": int(horizon), "choices": all_choices})

    validations: list[dict[str, Any]] = []
    for item in selected:
        family: ScoreFamily = item["family"]
        horizon = int(item["horizon"])
        signals: dict[str, pd.Series] = {}
        choice_meta: dict[str, Any] = {}
        for symbol, frame in frames.items():
            score, mask, choice, fit = models[(family.name, symbol, horizon)]
            signals[symbol] = (mask & (score >= float(choice["threshold"])) & (frame.index >= start) & (frame.index < end)).fillna(False)
            choice_meta[symbol] = {"quantile": choice["quantile"], "threshold": choice["threshold"], "folds": choice["folds"], "stability_score": choice["stability_score"], "fit": fit}
        spec = ExperimentSpec(
            experiment_id=f"short_70k_directional_score_{family.name}_{horizon}",
            candidate_id="SHORT_70K_DIRECTIONAL_SCORE_RESEARCH",
            candidate_version="short_70k_directional_score_v1",
            sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id=family.regime,
            symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
            data_snapshot_id=canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()}),
            context_snapshot_id=canonical_hash({"family": family.name, "features": list(_features(frames[SYMBOLS[0]]).columns), "fit": "train_only_median_iqr"}),
            recent_days=120, holdout_days=max(1, int(round(scope_days * 0.30))), random_runs=max(10, int(random_runs)), random_seed=20260901,
            base_latency_bars=0, latency_grid=(0, 1, 2, 4),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": family.name, "description": family.description, "regime": family.regime,
            "horizon_bars": horizon, "selected_by_symbol": choice_meta,
            "selection": "fixed_directional_score_plus_train_chronological_fold_stability",
            "features": [name for name, _ in family.signs], "target_net_return_bps": 70000.0,
            "target_is_not_acceptance_gate": True,
        }
        validations.append(result)
    return {
        "schema_version": "short_70k_directional_score_v1", "report": "SHORT_70K_DIRECTIONAL_SCORE_SEARCH",
        "research_only": True, "strategy_candidate_generation": False, "live_promotion": False,
        "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regimes": list(REGIMES)},
        "search_policy": {"families": [f.name for f in _families()], "horizons": list(HORIZONS), "quantiles": list(QUANTILES), "min_train_events": MIN_TRAIN_EVENTS, "selection": "train_only", "target_bps_per_regime": 70000.0, "no_promotion": True},
        "canonical_validation": validations,
        "target": {"net_return_bps_per_regime": 70000.0, "meaning": "research target, not an acceptance gate"},
        "report_hash": canonical_hash({"validation": [(r.get("status"), r.get("mechanism_research", {}).get("family"), r.get("mechanism_research", {}).get("horizon_bars")) for r in validations]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=250)
    parser.add_argument("--save", default="analysis/reports/short_70k_directional_score_1h_730d_20260901.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(10, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for result in report["canonical_validation"]:
        meta = result["mechanism_research"]; full = result.get("pooled", {}).get("full", {}); recent = result.get("pooled", {}).get("recent_120d", {}); hold = result.get("pooled", {}).get("holdout", {})
        print(meta["regime"], meta["family"], meta["horizon_bars"], "n", full.get("trade_count"), "full", round(float(full.get("net_return_bps") or 0), 1), "recent", round(float(recent.get("net_return_bps") or 0), 1), "hold", round(float(hold.get("net_return_bps") or 0), 1), "status", result.get("status"), "fails", result.get("hard_failures"))


if __name__ == "__main__":
    main()
