"""Train-only stability selection for the SIDEWAYS SHORT ranker + context guard.

This deliberately selects both the score quantile and peer guard quantile from
chronological folds inside the training segment.  It is a bounded experiment,
not a promotion path.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import ExperimentSpec, ExitSpec, classify_regimes, evaluate_experiment, save_report  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL")
SETUP_SHIFT = {"BTC": 0, "ETH": 0, "SOL": 1}


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(profile_id=f"closed_candle_next_open_short_sideways_stability_guard_h{horizon}_v1", timeframe="1h", horizon_bars=horizon, fee_bps_per_side=5.0, slippage_bps_per_side=5.0, stress_bps=0.0, leverage=1.0, sizing_mode="fixed_notional", required_context=("ohlcv", "aggtrade_large_flow", "oi", "funding"))


def _events(frame: pd.DataFrame, signal: pd.Series, left: pd.Timestamp, right: pd.Timestamp, horizon: int) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= left) & (frame.index < right)
    return list(non_overlapping_event_index(frame, mask, horizon))


def _returns(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> np.ndarray:
    out: list[float] = []
    for ts in events:
        i = int(frame.index.get_loc(ts))
        if i + horizon >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1]); close = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            out.append((entry - close) / entry * 10000.0 - 20.0)
    return np.asarray(out, dtype=float)


def _choice(frame: pd.DataFrame, mask: pd.Series, score: pd.Series, peer: pd.Series, *, start: pd.Timestamp, split: pd.Timestamp, horizon: int) -> dict[str, object]:
    train_index = frame.index[mask & (frame.index >= start) & (frame.index < split)]
    edges = pd.date_range(train_index.min(), split, periods=5)
    choices: list[dict[str, object]] = []
    for rq in (0.70, 0.80, 0.90):
        rt = float(score.loc[train_index].quantile(rq))
        base = mask & (score >= rt)
        for pq in (0.10, 0.20, 0.30, 0.50):
            pt = float(peer.loc[train_index].quantile(pq))
            signal = base & peer.ge(pt).fillna(False)
            folds: list[dict[str, float]] = []
            for left, right in zip(edges[:-1], edges[1:]):
                values = _returns(frame, _events(frame, signal, max(start, left), min(split, right), horizon), horizon)
                folds.append({"trades": int(len(values)), "net_bps": float(values.sum()) if len(values) else 0.0, "avg_bps": float(values.mean()) if len(values) else 0.0})
            valid = [x for x in folds if x["trades"] >= 8]
            if len(valid) < 3:
                continue
            avgs = np.asarray([x["avg_bps"] for x in valid], dtype=float)
            choices.append({"rank_quantile": rq, "rank_threshold": rt, "peer_quantile": pq, "peer_threshold": pt, "folds": folds, "stability_score": float(np.median(avgs) + 0.25 * np.min(avgs)), "train_events": int(len(_events(frame, signal, start, split, horizon))), "train_net_bps": float(_returns(frame, _events(frame, signal, start, split, horizon), horizon).sum())})
    if not choices:
        raise ValueError("no stable train choice")
    return max(choices, key=lambda x: (float(x["stability_score"]), float(x["train_net_bps"]), int(x["train_events"])))


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--horizon", type=int, default=72); ap.add_argument("--latency-map", default="BTC:5,ETH:5,SOL:4"); ap.add_argument("--random-runs", type=int, default=1000); ap.add_argument("--save", required=True); args = ap.parse_args()
    horizon = int(args.horizon); latency = {x.split(":", 1)[0].upper(): int(x.split(":", 1)[1]) for x in args.latency_map.split(",") if ":" in x}
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True); frames = {s: _prep(raw[s], s) for s in SYMBOLS}; tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}; start, split, end = _scope(frames, 730)
    signals: dict[str, pd.Series] = {}; selected: dict[str, object] = {}
    for s, frame in frames.items():
        mask = tables[s]["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False); x = _features(frame); y = _target(frame, horizon); train = mask & (frame.index >= start) & (frame.index < split) & y.notna(); _, scores, med = _train_model(x, y, train); scores = scores.shift(SETUP_SHIFT[s], fill_value=np.nan); peer = x["peer_basket_return_24"].shift(SETUP_SHIFT[s], fill_value=np.nan); mask = mask.shift(SETUP_SHIFT[s], fill_value=False); choice = _choice(frame, mask, scores, peer, start=start, split=split, horizon=horizon); signal = mask & scores.ge(float(choice["rank_threshold"])) & peer.ge(float(choice["peer_threshold"])) & (frame.index >= start) & (frame.index < end); signals[s] = signal.fillna(False); selected[s] = {**choice, "setup_shift_bars": SETUP_SHIFT[s], "medians": med}
    spec = ExperimentSpec(experiment_id=f"short_70k_sideways_stability_guard_h{horizon}", candidate_id="SHORT_70K_SIDEWAYS_STABILITY_GUARD", candidate_version="stability_guard_train_only_v1", sleeve="regime_short_research", side="SHORT", timeframe="1h", regime_id="SIDEWAYS_LOWVOL", symbols=SYMBOLS, execution_profile=_profile(horizon), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), data_snapshot_id=canonical_hash({s: len(f) for s, f in frames.items()}), context_snapshot_id=canonical_hash({"selection": "train_chronological_stability", "selected": selected}), recent_days=120, holdout_days=219, random_runs=max(10, int(args.random_runs)), random_seed=20260902, base_latency_bars=0, symbol_latency_bars=latency, latency_grid=(0, 1, 2, 4))
    result = evaluate_experiment(frames, signals, spec); result["mechanism_research"] = {"family": "causal_ranker_train_stability_peer_guard", "regime": "SIDEWAYS_LOWVOL", "horizon_bars": horizon, "setup_shifts": SETUP_SHIFT, "selected_by_symbol": selected, "signal_wait_bars_by_symbol": latency, "selection": "train_only_chronological_fold_stability", "target_net_return_bps": 70000.0, "target_is_not_acceptance_gate": True}
    report = {"schema_version": "short_70k_sideways_stability_guard_v1", "report": "SHORT_70K_SIDEWAYS_STABILITY_GUARD", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "scope": {"timeframe": "1h", "scope_days": 730, "regime": "SIDEWAYS_LOWVOL", "symbols": list(SYMBOLS)}, "result": result, "report_hash": canonical_hash(result)}; path = save_report(report, args.save); p = result["pooled"]; print("Saved", path, "status", result["status"], "full", p["full"], "recent", p["recent_120d"], "holdout", p["holdout"], "wf", result["walk_forward"], "mc", result["monte_carlo"], "fails", result["hard_failures"])


if __name__ == "__main__":
    main()
