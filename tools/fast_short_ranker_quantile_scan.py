from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.research_experiment import classify_regimes
from analysis.strategy_factory.short_70k_causal_ranker import _events, _features, _scope, _target, _train_model, _values
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (24, 36, 48, 60, 72, 84, 96, 120, 144)
QUANTILES = (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
SCOPE_DAYS = 730


def stats(values: list[float]) -> dict[str, float | int | None]:
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(a[a > 0].sum()); neg = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": (pos / neg if neg else None), "avg_bps": float(a.mean())}


def main() -> None:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    regimes = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, SCOPE_DAYS)
    recent_start = end - pd.Timedelta(days=120)
    rows: list[dict[str, object]] = []
    for regime in SHORT_ACTIVE_REGIMES:
        for horizon in HORIZONS:
            models: dict[str, tuple[pd.Series, pd.Series]] = {}
            for symbol, frame in frames.items():
                mask = regimes[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                x = _features(frame); y = _target(frame, horizon)
                train_mask = mask & (frame.index >= start) & (frame.index < split) & y.notna()
                try:
                    _, scores, _ = _train_model(x, y, train_mask)
                except ValueError:
                    continue
                models[symbol] = (scores, train_mask)
            for q in QUANTILES:
                values_train: list[float] = []; values_recent: list[float] = []; values_hold: list[float] = []; values_full: list[float] = []; timestamped: list[tuple[pd.Timestamp, float]] = []
                counts = {s: 0 for s in SYMBOLS}
                for symbol, frame in frames.items():
                    item = models.get(symbol)
                    if not item: continue
                    scores, train_mask = item
                    threshold = float(scores.loc[train_mask].quantile(q))
                    mask = regimes[symbol]["regime_id"].reindex(frame.index).eq(regime).fillna(False)
                    signal = mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
                    events = _events(frame, signal, horizon, start, end)
                    counts[symbol] = len(events)
                    for ts, value in zip(events, _values(frame, events, horizon)):
                        values_full.append(float(value))
                        timestamped.append((pd.Timestamp(ts), float(value)))
                        if ts < split: values_train.append(float(value))
                        else: values_hold.append(float(value))
                        if ts >= recent_start: values_recent.append(float(value))
                ordered = sorted(timestamped, key=lambda x: x[0])
                chunks = np.array_split(np.asarray([v for _, v in ordered], dtype=float), 6) if len(ordered) >= 6 else []
                wf_sums = [float(chunk.sum()) for chunk in chunks if len(chunk)]
                recent_array = np.asarray(values_recent, dtype=float)
                rng = np.random.default_rng(20260902)
                paths = rng.choice(recent_array, size=(10000, len(recent_array)), replace=True).sum(axis=1) if len(recent_array) >= 2 else np.asarray([])
                row = {"regime": regime, "horizon_bars": horizon, "quantile": q, "counts": counts, "train": stats(values_train), "recent_120d": stats(values_recent), "holdout": stats(values_hold), "full": stats(values_full), "walk_forward": {"positive_windows": int(sum(s > 0 for s in wf_sums)), "windows": 6, "required": 5}, "mc_10k": {"p05_final_bps": float(np.percentile(paths, 5)) if len(paths) else None, "runs": 10000}}
                rows.append(row)
    rows.sort(key=lambda r: float(r["full"]["net_bps"]), reverse=True)  # type: ignore[index]
    out = {"schema_version": "short_70k_fast_ranker_quantile_scan_v1", "research_only": True, "scope": {"scope_days": SCOPE_DAYS, "start": start.isoformat(), "split": split.isoformat(), "end": end.isoformat(), "recent_start": recent_start.isoformat(), "regimes": list(SHORT_ACTIVE_REGIMES), "symbols": list(SYMBOLS)}, "quantiles": list(QUANTILES), "horizons": list(HORIZONS), "rows": rows, "report_hash": canonical_hash(rows)}
    path = Path("analysis/reports/short_70k_fast_ranker_quantile_scan_1h_730d_20260902.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path} rows={len(rows)}")
    for regime in SHORT_ACTIVE_REGIMES:
        candidates = [r for r in rows if r["regime"] == regime and float(r["full"]["net_bps"]) >= 50000 and float(r["recent_120d"]["net_bps"]) > 0 and float(r["holdout"]["net_bps"]) > 0]
        print("REGIME", regime)
        for row in sorted(candidates, key=lambda r: float(r["recent_120d"]["net_bps"]), reverse=True)[:20]:
            print(row["horizon_bars"], row["quantile"], row["full"], "recent", row["recent_120d"], "hold", row["holdout"], row["counts"])


if __name__ == "__main__":
    main()
