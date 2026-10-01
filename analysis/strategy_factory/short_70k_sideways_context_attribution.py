# -*- coding: utf-8 -*-
"""Attribute the combined SIDEWAYS short router by context, branch, symbol and period.

This is an audit, not a new signal search.  It replays the pre-registered
combined router with the causal, train-selected symbol latency and reports
where the edge is made or lost.  The purpose is to distinguish an upper-range
failed-auction fade from a bearish-drift continuation instead of treating the
SIDEWAYS label as one homogeneous mechanism.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    replay_events,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_causal_ranker import (  # noqa: E402
    _scope,
    classify_regimes,
)
from analysis.strategy_factory.short_70k_sideways_context_router_combined import (  # noqa: E402
    HORIZON,
    REGIME,
    SYMBOLS,
    _bear_drift_signal,
    _events,
    _fade_mask,
    _fade_ranker,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402


FEATURES = (
    "range_position48",
    "shock_ratio",
    "relative_strength_24",
    "peer_basket_return_24",
    "flow_delta",
    "rvol20",
    "compression_ratio96",
    "efficiency_96",
    "atr_pct",
    "atr_rank_240",
    "z48",
    "return24",
)


def _stats(rows: list[dict]) -> dict:
    if not rows:
        return {"trade_count": 0, "net_return_bps": 0.0, "gross_return_bps": 0.0, "pf": None}
    return summarize_rows(rows)


def _period_buckets(rows: list[dict], count: int = 6) -> list[dict]:
    if not rows:
        return []
    ordered = sorted(rows, key=lambda r: pd.Timestamp(r["signal_time"]))
    chunks = np.array_split(np.arange(len(ordered)), count)
    result = []
    for i, chunk in enumerate(chunks, 1):
        bucket = [ordered[int(j)] for j in chunk]
        if not bucket:
            continue
        result.append({"window": i, "start": bucket[0]["signal_time"], "end": bucket[-1]["signal_time"], **_stats(bucket)})
    return result


def _quantile_loss_table(rows: list[dict], feature: str, train_end: pd.Timestamp, *, evaluation_start: pd.Timestamp | None = None, evaluation_end: pd.Timestamp | None = None) -> list[dict]:
    values = pd.to_numeric(pd.Series([r.get("features", {}).get(feature) for r in rows]), errors="coerce")
    train_values = values[[pd.Timestamp(r["signal_time"]) < train_end for r in rows]].dropna()
    if len(train_values) < 20:
        return []
    edges = np.unique(train_values.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy())
    if len(edges) < 2:
        return []
    out = []
    for q in range(1, len(edges) + 2):
        group = []
        for row, value in zip(rows, values):
            ts = pd.Timestamp(row["signal_time"])
            if evaluation_start is not None and ts < evaluation_start:
                continue
            if evaluation_end is not None and ts > evaluation_end:
                continue
            if pd.isna(value):
                continue
            bucket = int(np.searchsorted(edges, float(value), side="right")) + 1
            if bucket == q:
                group.append(row)
        if group:
            s = _stats(group)
            out.append({"feature": feature, "quantile": q, "count": len(group), "loss_rate": round(sum(float(r["net_return_bps"]) < 0 for r in group) / len(group), 6), "net_return_bps": s["net_return_bps"], "pf": s["pf"]})
    return out


def run(*, hard_stop_bps: float | None = 700.0, random_report: str | None = None) -> dict:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    regimes = {s: classify_regimes(frames[s], timeframe="1h")["regime_id"].reindex(frames[s].index).fillna("UNKNOWN") for s in SYMBOLS}
    start, split, end = _scope(frames, 730)
    if not random_report:
        raise ValueError("--source-report is required so attribution cannot silently change the canonical trade sample")
    source = json.loads(Path(random_report).read_text(encoding="utf-8"))
    source_rows = list(source["canonical_validation"][0].get("trades", []))
    rows: list[dict] = []
    selection: dict = {}
    for symbol, frame in frames.items():
        regime = regimes[symbol]
        fade, fade_meta = _fade_ranker(frame, _fade_mask(frame, regime), start=start, split=split, end=end)
        drift = _bear_drift_signal(frame, regime)
        fade_events = _events(frame, fade, start, end)
        drift_events = _events(frame, drift, start, end)
        union_events = _events(frame, (fade | drift).fillna(False).astype(bool), start, end)
        symbol_source = [dict(row) for row in source_rows if row.get("symbol") == symbol]
        latency = int(source["canonical_validation"][0].get("mechanism_research", {}).get("symbol_latency_bars", {}).get(symbol, 0))
        selection[symbol] = {"fade": fade_meta, "latency_bars": latency, "signal_count": len(symbol_source), "fade_events": len(fade_events), "drift_events": len(drift_events), "union_events": len(union_events), "source_report": random_report}
        # Use the canonical evaluator's already-replayed rows verbatim.  This
        # prevents the audit from accidentally changing overlap, latency, or
        # horizon semantics while it attaches causal signal-time context.
        for row in symbol_source:
            signal_time = pd.Timestamp(row["signal_time"])
            if signal_time not in frame.index:
                continue
            signal_index = int(frame.index.get_loc(signal_time))
            is_fade = bool(fade.reindex(frame.index).fillna(False).iloc[signal_index])
            is_drift = bool(drift.reindex(frame.index).fillna(False).iloc[signal_index])
            row["branch"] = "SIDEWAYS_FADE_AND_DRIFT" if is_fade and is_drift else ("SIDEWAYS_FADE" if is_fade else "SIDEWAYS_BEAR_DRIFT")
            row["features"] = {name: (float(frame[name].iloc[signal_index]) if name in frame.columns and pd.notna(frame[name].iloc[signal_index]) else None) for name in FEATURES}
            rows.append(row)

    branch_rows = {name: [r for r in rows if r["branch"] == name] for name in ("SIDEWAYS_FADE", "SIDEWAYS_BEAR_DRIFT", "SIDEWAYS_FADE_AND_DRIFT")}
    symbol_rows = {name: [r for r in rows if r["symbol"] == name] for name in SYMBOLS}
    recent_start = end - pd.Timedelta(days=120)
    holdout_start = split
    recent_rows = [r for r in rows if recent_start <= pd.Timestamp(r["signal_time"]) <= end]
    holdout_rows = [r for r in rows if holdout_start <= pd.Timestamp(r["signal_time"]) <= end]
    quantiles = {feature: _quantile_loss_table(rows, feature, split, evaluation_start=recent_start, evaluation_end=end) for feature in FEATURES}
    recent_by_branch = {name: _stats([r for r in group if recent_start <= pd.Timestamp(r["signal_time"]) <= end]) for name, group in branch_rows.items() if group}
    holdout_by_branch = {name: _stats([r for r in group if holdout_start <= pd.Timestamp(r["signal_time"]) <= end]) for name, group in branch_rows.items() if group}
    worst = sorted(rows, key=lambda r: float(r["net_return_bps"]))[:30]
    best = sorted(rows, key=lambda r: float(r["net_return_bps"]), reverse=True)[:30]
    return {
        "schema_version": "short_70k_sideways_context_attribution_v1",
        "report": "SHORT_70K_SIDEWAYS_CONTEXT_ATTRIBUTION",
        "scope": {"regime": REGIME, "timeframe": "1h", "scope_days": 730, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "hard_stop_bps": hard_stop_bps},
        "selection": selection,
        "pooled": _stats(rows),
        "recent_120d": _stats(recent_rows),
        "holdout": _stats(holdout_rows),
        "by_branch": {name: {"summary": _stats(group), "periods": _period_buckets(group)} for name, group in branch_rows.items() if group},
        "recent_by_branch": recent_by_branch,
        "holdout_by_branch": holdout_by_branch,
        "by_symbol": {name: {"summary": _stats(group), "periods": _period_buckets(group)} for name, group in symbol_rows.items()},
        "recent_quantile_loss_tables": quantiles,
        "worst_30": [{"symbol": r["symbol"], "branch": r["branch"], "signal_time": r["signal_time"], "net_return_bps": r["net_return_bps"], "mfe_bps": r["mfe_bps"], "mae_bps": r["mae_bps"], "time_to_mfe_bars": r["time_to_mfe_bars"], "time_to_mae_bars": r["time_to_mae_bars"], "features": r["features"]} for r in worst],
        "best_30": [{"symbol": r["symbol"], "branch": r["branch"], "signal_time": r["signal_time"], "net_return_bps": r["net_return_bps"], "mfe_bps": r["mfe_bps"], "mae_bps": r["mae_bps"], "time_to_mfe_bars": r["time_to_mfe_bars"], "time_to_mae_bars": r["time_to_mae_bars"], "features": r["features"]} for r in best],
        "lineage_hash": canonical_hash({"rows": len(rows), "scope": [start.isoformat(), split.isoformat(), end.isoformat()], "hard_stop_bps": hard_stop_bps}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-stop-bps", type=float, default=700.0)
    parser.add_argument("--source-report", default="analysis/reports/short_70k_sideways_context_router_combined_hard700_1h_730d_20260902.json")
    parser.add_argument("--save", default="analysis/reports/short_70k_sideways_context_attribution_1h_730d_20260902.json")
    args = parser.parse_args()
    report = run(hard_stop_bps=args.hard_stop_bps, random_report=args.source_report)
    path = save_report(report, args.save)
    print(f"Saved: {path}")
    print(json.dumps({"pooled": report["pooled"], "recent": report["recent_120d"], "holdout": report["holdout"], "by_branch": {k: v["summary"] for k, v in report["by_branch"].items()}, "by_symbol": {k: v["summary"] for k, v in report["by_symbol"].items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
