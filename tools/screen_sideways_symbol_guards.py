from __future__ import annotations

"""Screen causal feature guards on the per-symbol SIDEWAYS ranker.

All thresholds are fitted on the train segment only.  This is deliberately a
cheap screen; rows still require a canonical replay before they can be called
robust or considered for shadow observation.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, _target, _train_model  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker  # noqa: E402

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 96
COST_BPS = 20.0
SETUP_SHIFT = {"BTC": 0, "ETH": 0, "SOL": 1}
GUARD_FEATURES = (
    "flow_delta", "flow_z48", "delta_ratio", "oi_pct_6", "oi_pct_24",
    "funding_z_48", "relative_strength_24", "peer_basket_return_24",
    "large_delta_ratio_50k", "rvol20", "shock_ratio", "atr_rank_240",
    "range_position48", "close_location", "efficiency_96", "compression_ratio96",
    "range_ratio", "return24", "z48", "close_ema24_gap", "ema24_ema96_gap",
)
GUARD_QUANTILES = (0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90)


def _values(frame: pd.DataFrame, events: list[pd.Timestamp]) -> np.ndarray:
    out: list[float] = []
    for ts in events:
        i = int(frame.index.get_loc(ts))
        if i + HORIZON >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1])
        close = float(frame["close"].iloc[i + HORIZON])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            out.append((entry - close) / entry * 10_000.0 - COST_BPS)
    return np.asarray(out, dtype=float)


def _stats(values: list[float] | np.ndarray) -> dict[str, float | int]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(a[a > 0].sum())
    neg = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(a.mean())}


def _events(frame: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, HORIZON))


def run(scope_days: int = 730, guard_symbols: set[str] | None = None) -> dict[str, object]:
    guard_symbols = set(SYMBOLS) if guard_symbols is None else {s.upper() for s in guard_symbols}
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    base_signals: dict[str, pd.Series] = {}
    train_mask_by_symbol: dict[str, pd.Series] = {}
    features: dict[str, pd.DataFrame] = {}
    rank_meta: dict[str, object] = {}
    for s, frame in frames.items():
        mask = tables[s]["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False)
        x = _features(frame)
        train_mask = mask & (frame.index >= start) & (frame.index < split)
        base, meta = _base_ranker(frame, mask, horizon=HORIZON, start=start, split=split, end=end)
        # Reproduce the preregistered SOL setup confirmation used by the
        # near-qualified H96 evidence.  The shift is causal and train-fixed.
        shifted = base.astype(bool).shift(SETUP_SHIFT[s], fill_value=False)
        base_signals[s] = shifted & mask & (frame.index >= start) & (frame.index < end)
        train_mask_by_symbol[s] = train_mask
        features[s] = x
        rank_meta[s] = {"setup_shift_bars": SETUP_SHIFT[s], **meta}

    # Precompute each symbol's event returns for every feature guard.  A guard
    # is evaluated at the (shifted) signal candle and never uses future bars.
    rows: list[dict[str, object]] = []
    for feature in GUARD_FEATURES:
        for direction in ("ge", "le"):
            for q in GUARD_QUANTILES:
                pooled = {"train": [], "holdout": [], "full": []}
                by_symbol: dict[str, object] = {}
                for s, frame in frames.items():
                    col = features[s].get(feature, pd.Series(np.nan, index=frame.index))
                    threshold = float(col.loc[train_mask_by_symbol[s]].quantile(q))
                    keep = col.ge(threshold) if direction == "ge" else col.le(threshold)
                    if s not in guard_symbols:
                        keep = pd.Series(True, index=frame.index)
                    signal = base_signals[s] & keep.fillna(False)
                    ev = _events(frame, signal, start, end)
                    parts = {
                        "train": _values(frame, [t for t in ev if t < split]),
                        "holdout": _values(frame, [t for t in ev if t >= split]),
                        "full": _values(frame, ev),
                    }
                    by_symbol[s] = {"threshold": threshold, **{k: _stats(v) for k, v in parts.items()}}
                    for k, v in parts.items():
                        pooled[k].extend(v.tolist())
                rows.append({"feature": feature, "direction": direction, "guard_quantile": q, "guard_symbols": sorted(guard_symbols), "by_symbol": by_symbol, **{k: _stats(v) for k, v in pooled.items()}})
    rows.sort(key=lambda r: (-float(r["train"]["net_bps"]), -float(r["full"]["net_bps"])))
    return {
        "schema_version": "sideways_symbol_guard_screen_v1",
        "report": "SIDEWAYS_SYMBOL_GUARD_SCREEN",
        "research_only": True,
        "scope": {"regime": "SIDEWAYS_LOWVOL", "symbols": list(SYMBOLS), "horizon_bars": HORIZON, "scope_days": scope_days, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat()},
        "ranker": rank_meta,
        "rows": rows,
        "report_hash": canonical_hash(rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True)
    ap.add_argument("--guard-symbols", default="BTC,ETH,SOL")
    args = ap.parse_args()
    guard_symbols = {x.strip().upper() for x in args.guard_symbols.split(",") if x.strip()}
    report = run(guard_symbols=guard_symbols)
    Path(args.save).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in report["rows"][:40]:
        print(row["feature"], row["direction"], row["guard_quantile"], "full", row["full"], "recent", row["holdout"], "train", row["train"])


if __name__ == "__main__":
    main()
