"""Causal diagnostics for a SIDEWAYS_LOWVOL SHORT signal family.

This is a research-only report: it reconstructs a train-fitted ranker/guard,
labels the most recent chronological evaluation chunks, and prints feature
drift/expectancy.  No candidate or runtime configuration is written.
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

from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL")
FEATURES = (
    "peer_basket_return_24", "relative_strength_24", "flow_delta", "flow_z48",
    "oi_pct_6", "funding_z_48", "close_location", "range_ratio", "shock_ratio",
    "range_position48", "efficiency_96", "rvol20", "atr_rank_240",
)


def _events(frame: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp, horizon: int) -> list[int]:
    from analysis.strategy_factory.event_study_core import non_overlapping_event_index

    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return [int(frame.index.get_loc(ts)) for ts in non_overlapping_event_index(frame, mask, horizon)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=72)
    ap.add_argument("--rank-quantile", type=float, default=0.80)
    ap.add_argument("--guard-quantile", type=float, default=0.20)
    ap.add_argument("--direction", choices=("ge", "le"), default="ge")
    ap.add_argument("--latency-map", default="BTC:5,ETH:5,SOL:4")
    ap.add_argument("--scope-days", type=int, default=730)
    ap.add_argument("--save", default=None)
    ap.add_argument("--extra-guard", action="append", default=[], help="feature:direction:quantile, applied train-only")
    args = ap.parse_args()
    extra_guards = []
    for raw_guard in args.extra_guard:
        bits = raw_guard.split(":")
        if len(bits) != 3 or bits[1] not in {"ge", "le"}:
            raise SystemExit(f"invalid --extra-guard {raw_guard!r}")
        extra_guards.append((bits[0], bits[1], float(bits[2])))
    lat = {x.split(":", 1)[0].upper(): int(x.split(":", 1)[1]) for x in args.latency_map.split(",") if ":" in x}
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, args.scope_days)
    rows: list[dict[str, object]] = []
    for symbol, frame in frames.items():
        mask = tables[symbol]["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False)
        x = _features(frame)
        train_mask = mask & (frame.index >= start) & (frame.index < split)
        _, scores, _ = _train_model(x, _target(frame, args.horizon), train_mask)
        rank_threshold = float(scores.loc[train_mask].quantile(args.rank_quantile))
        base = mask & scores.ge(rank_threshold).fillna(False)
        # The feature-guard evidence applies the SOL setup shift to the
        # already ranked signal, not to the score series.
        setup = base.astype(bool).shift(1 if symbol == "SOL" else 0, fill_value=False)
        threshold = float(x["peer_basket_return_24"].loc[train_mask].quantile(args.guard_quantile))
        # The canonical feature-guard candidate uses ge for peer; retain the
        # requested primary direction and append only train-fitted filters.
        signal = setup & mask & ((x["peer_basket_return_24"].ge(threshold) if args.guard_quantile >= 0 and args.direction == "ge" else x["peer_basket_return_24"].le(threshold))).fillna(False)
        for feature, direction, quantile in extra_guards:
            col = x.get(feature, pd.Series(np.nan, index=frame.index))
            cut = float(col.loc[train_mask].quantile(quantile))
            signal = signal & ((col.ge(cut) if direction == "ge" else col.le(cut)).fillna(False))
        signal &= (frame.index >= start) & (frame.index < end)
        latency = int({"BTC": 5, "ETH": 5, "SOL": 4}.get(symbol, 0))
        for idx in _events(frame, signal, start, end, args.horizon + latency):
            if idx + args.horizon >= len(frame):
                continue
            entry_index = idx + 1 + latency
            exit_index = entry_index + args.horizon - 1
            if exit_index >= len(frame):
                continue
            entry = float(frame["open"].iloc[entry_index]); close = float(frame["close"].iloc[exit_index])
            if not np.isfinite(entry) or entry <= 0 or not np.isfinite(close):
                continue
            row = {"symbol": symbol, "signal_time": frame.index[idx].isoformat(), "return_bps": (entry - close) / entry * 10000.0 - 20.0, "latency_bars": latency, "rank_score": float(scores.iloc[idx]), "rank_threshold": rank_threshold, "peer_threshold": threshold}
            for feat in FEATURES:
                row[feat] = float(x[feat].iloc[idx]) if np.isfinite(x[feat].iloc[idx]) else None
            rows.append(row)
    rows.sort(key=lambda r: r["signal_time"])
    # Same six chronological blocks used by canonical walk-forward.
    recent_start = end - pd.Timedelta(days=120)
    recent_rows = [r for r in rows if pd.Timestamp(r["signal_time"]) >= recent_start]
    chunks = np.array_split(np.arange(len(recent_rows)), 6)
    report = {"spec": vars(args), "scope": {"start": start.isoformat(), "split": split.isoformat(), "end": end.isoformat(), "recent_start": recent_start.isoformat()}, "rows": rows, "recent_rows": recent_rows, "chunks": []}
    for number, chunk in enumerate(chunks, 1):
        part = [recent_rows[int(i)] for i in chunk]
        vals = np.asarray([float(r["return_bps"]) for r in part], dtype=float)
        item: dict[str, object] = {"chunk": number, "trades": len(part), "net_bps": float(vals.sum()) if len(vals) else 0.0, "positive": int((vals > 0).sum()) if len(vals) else 0}
        for feat in FEATURES:
            v = np.asarray([r[feat] for r in part if r.get(feat) is not None], dtype=float)
            item[feat] = float(np.median(v)) if len(v) else None
        report["chunks"].append(item)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scope": report["scope"], "chunks": report["chunks"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
