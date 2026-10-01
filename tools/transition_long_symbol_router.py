# -*- coding: utf-8 -*-
"""Research-only symbol/family router for a dedicated TRANSITION LONG sleeve.

The frozen Sideways LONG parent contains a profitable but small Transition
slice.  This experiment asks a narrower question: can a *pre-registered* set
of Transition mechanisms be selected per coin on the first 70% of a 730-day
window and retain its edge on the untouched tail?  Family, parameter and
horizon selection are train-only; the canonical evaluator then replays the
selected stream with its normal latency, random-timing, walk-forward,
Monte-Carlo and stress controls.

This is evidence only.  It never writes a candidate, shadow bundle or runtime
configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import (  # noqa: E402
    _hypotheses,
    _load_frames,
    _profile,
)
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExperimentSpec,
    ExitSpec,
    _non_overlapping_signal_indices,
    _signal_indices,
    evaluate_experiment,
    replay_events,
    save_report,
    summarize_rows,
)


SYMBOLS = ("BTC", "ETH", "SOL")
REGIME = "TRANSITION"
SCOPE_DAYS = 730
HORIZONS = (24, 48, 72, 96, 120, 144)
REPORT_VERSION = "transition_long_symbol_router_v1"


def _scope(frames: dict[str, pd.DataFrame], scope_days: int) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    end = min(pd.Timestamp(frame.index.max()) for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    return start, split, end


def _transition_hypotheses() -> list[Any]:
    return [
        item
        for item in _hypotheses()
        if str(item.side).upper() == "LONG" and str(item.regime).upper() == REGIME
    ]


def _event_rows(frame: pd.DataFrame, hypothesis: Any, horizon: int, start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    table = frame.attrs["_contract_regime_table"]
    signal = hypothesis.signal_fn(frame).fillna(False).astype(bool)
    signal &= (frame.index >= start) & (frame.index <= end)
    raw = _signal_indices(frame, signal, table["regime_id"].eq(REGIME), timeframe="1h")
    eligible = _non_overlapping_signal_indices(frame, raw, horizon_bars=int(horizon))
    rows = replay_events(frame, eligible, side="LONG", profile=_profile(ExitSpec(f"fixed_{horizon}", horizon)), exit_spec=ExitSpec(f"fixed_{horizon}", horizon), timeframe="1h")
    for row in rows:
        row["family"] = hypothesis.family
        row["hypothesis_id"] = hypothesis.hypothesis_id
        row["params"] = dict(hypothesis.params)
        row["regime_id"] = REGIME
    return rows


def _select_for_symbol(
    frame: pd.DataFrame,
    hypotheses: list[Any],
    horizon: int,
    start: pd.Timestamp,
    split: pd.Timestamp,
    end: pd.Timestamp,
    min_train_trades: int,
    top_k: int,
) -> tuple[list[Any], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    rankings: list[dict[str, Any]] = []
    rows_by_key: dict[str, list[dict[str, Any]]] = {}
    for hypothesis in hypotheses:
        rows = _event_rows(frame, hypothesis, horizon, start, end)
        key = hypothesis.hypothesis_id
        rows_by_key[key] = rows
        train = [row for row in rows if pd.Timestamp(row["signal_time"]) < split]
        rankings.append({
            "hypothesis_id": key,
            "family": hypothesis.family,
            "params": dict(hypothesis.params),
            "train": summarize_rows(train),
            "full": summarize_rows(rows),
            "train_score_net_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in train)),
        })
    eligible = [item for item in rankings if int(item["train"].get("trade_count") or 0) >= int(min_train_trades)]
    ranked = sorted(eligible or rankings, key=lambda item: (-float(item["train_score_net_bps"]), item["hypothesis_id"]))
    selected_ids = {item["hypothesis_id"] for item in ranked[: max(1, int(top_k))]}
    selected = [hypothesis for hypothesis in hypotheses if hypothesis.hypothesis_id in selected_ids]
    return selected, ranked, rows_by_key


def _union_signal(frame: pd.DataFrame, selected: list[Any], start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    value = pd.Series(False, index=frame.index)
    table = frame.attrs["_contract_regime_table"]
    for hypothesis in selected:
        signal = hypothesis.signal_fn(frame).fillna(False).astype(bool)
        value |= signal
    value &= frame.index.to_series().between(start, end).to_numpy()
    value &= table["regime_id"].eq(REGIME).fillna(False)
    return value


def run(*, scope_days: int = SCOPE_DAYS, top_k: int = 1, min_train_trades: int = 6, random_runs: int = 100) -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    start, split, end = _scope(frames, scope_days)
    hypotheses = _transition_hypotheses()
    data_snapshot = canonical_hash({symbol: {"rows": len(frame), "start": frame.index.min().isoformat(), "end": frame.index.max().isoformat()} for symbol, frame in frames.items()})
    context_snapshot = canonical_hash({symbol: {"oi_source": frames[symbol].attrs.get("oi_source"), "feature_set": "transition_router_v1"} for symbol in SYMBOLS})
    results: list[dict[str, Any]] = []

    for horizon in HORIZONS:
        selected_by_symbol: dict[str, Any] = {}
        signals: dict[str, pd.Series] = {}
        for symbol in SYMBOLS:
            selected, ranking, _rows_by_key = _select_for_symbol(frames[symbol], hypotheses, horizon, start, split, end, min_train_trades, top_k)
            signals[symbol] = _union_signal(frames[symbol], selected, start, end)
            selected_by_symbol[symbol] = {
                "selected": [{"hypothesis_id": h.hypothesis_id, "family": h.family, "params": dict(h.params)} for h in selected],
                "ranking": ranking,
            }
        spec = ExperimentSpec(
            experiment_id=f"transition_long_symbol_router_h{horizon}_{scope_days}d_k{top_k}",
            candidate_id="TRANSITION_LONG_SYMBOL_ROUTER_RESEARCH",
            candidate_version=REPORT_VERSION,
            sleeve="regime_long_research",
            side="LONG",
            timeframe="1h",
            regime_id=REGIME,
            symbols=SYMBOLS,
            execution_profile=_profile(ExitSpec(f"fixed_{horizon}", horizon)),
            exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
            data_snapshot_id=data_snapshot,
            context_snapshot_id=context_snapshot,
            recent_days=120,
            holdout_days=max(1, int(round(scope_days * 0.30))),
            random_runs=max(10, int(random_runs)),
            random_seed=20260902,
            base_latency_bars=0,
            latency_grid=(0, 1, 2, 4),
        )
        result = evaluate_experiment(frames, signals, spec)
        result["mechanism_research"] = {
            "family": "train_only_symbol_transition_router",
            "regime": REGIME,
            "horizon_bars": horizon,
            "selection": "pre_registered_transition_hypotheses; train-only net bps per symbol",
            "top_k": top_k,
            "min_train_trades": min_train_trades,
            "selected_by_symbol": selected_by_symbol,
            "target_net_return_bps": 70000.0,
            "target_is_not_acceptance_gate": True,
            "no_promotion": True,
        }
        results.append(result)

    ranked = sorted(results, key=lambda item: float(item.get("pooled", {}).get("full", {}).get("net_return_bps") or -1e18), reverse=True)
    return {
        "schema_version": REPORT_VERSION,
        "report": "TRANSITION_LONG_SYMBOL_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "LONG_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regime": REGIME},
        "hypotheses": [{"hypothesis_id": h.hypothesis_id, "family": h.family, "params": dict(h.params), "mechanism": h.mechanism} for h in hypotheses],
        "selection_policy": {"mode": "train_only_per_symbol", "top_k": int(top_k), "min_train_trades": int(min_train_trades), "horizons": list(HORIZONS), "no_holdout_selection": True},
        "results": results,
        "top_results": ranked,
        "report_hash": canonical_hash({"results": results, "scope": {"start": start.isoformat(), "end": end.isoformat()}, "policy": {"top_k": top_k, "min_train_trades": min_train_trades}}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--min-train-trades", type=int, default=6)
    parser.add_argument("--random-runs", type=int, default=100)
    parser.add_argument("--save", default="analysis/reports/transition_long_symbol_router_730d_20260902.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_k=max(1, int(args.top_k)), min_train_trades=max(1, int(args.min_train_trades)), random_runs=max(10, int(args.random_runs)))
    output = save_report(report, args.save)
    print(f"Saved: {output} | results={len(report['results'])} | hypotheses={len(report['hypotheses'])}")
    for item in report["top_results"]:
        full = item.get("pooled", {}).get("full", {})
        recent = item.get("pooled", {}).get("recent_120d", {})
        holdout = item.get("pooled", {}).get("holdout", {})
        meta = item.get("mechanism_research", {})
        print(meta.get("horizon_bars"), full.get("trade_count"), round(float(full.get("net_return_bps") or 0.0), 1), round(float(full.get("pf") or 0.0), 2), round(float(recent.get("net_return_bps") or 0.0), 1), round(float(holdout.get("net_return_bps") or 0.0), 1), item.get("status"), item.get("hard_failures"))


if __name__ == "__main__":
    main()
