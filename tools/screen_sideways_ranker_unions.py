from __future__ import annotations

"""Exploratory, causal SIDEWAYS_LOWVOL SHORT ranker/family unions.

The ranker threshold is fixed from the train segment.  Fixed mechanism unions
are listed up front and are only a screen; no result is a candidate or shadow
bundle until it is replayed through the canonical evaluator with all gates.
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

SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 120
COST_BPS = 20.0


def _values(frame: pd.DataFrame, events: list[pd.Timestamp], horizon: int) -> np.ndarray:
    out: list[float] = []
    for ts in events:
        i = int(frame.index.get_loc(ts))
        if i + horizon >= len(frame):
            continue
        entry = float(frame["open"].iloc[i + 1])
        close = float(frame["close"].iloc[i + horizon])
        if np.isfinite(entry) and entry > 0 and np.isfinite(close):
            out.append((entry - close) / entry * 10_000.0 - COST_BPS)
    return np.asarray(out, dtype=float)


def _stats(values: np.ndarray) -> dict[str, float | int]:
    a = values[np.isfinite(values)]
    if len(a) == 0:
        return {"trades": 0, "net_bps": 0.0, "pf": None, "avg_bps": None}
    pos = float(a[a > 0].sum())
    neg = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(pos / neg) if neg else None, "avg_bps": float(a.mean())}


def _events(frame: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    mask = signal.reindex(frame.index).fillna(False).astype(bool)
    mask &= (frame.index >= start) & (frame.index < end)
    return list(non_overlapping_event_index(frame, mask, HORIZON))


def _families(frame: pd.DataFrame) -> dict[str, pd.Series]:
    close = pd.to_numeric(frame["close"], errors="coerce")
    flow = pd.to_numeric(frame["flow_delta"], errors="coerce")
    loc = pd.to_numeric(frame["close_location"], errors="coerce")
    return {
        "upper_sweep": (frame["high"] > frame["high48_x"]) & (close < frame["high48_x"]) & (loc <= 0.45) & (flow <= 0),
        "leader_break": (frame["relative_strength_24"] >= 0.006) & (frame["peer_basket_return_24"] <= 0) & (close < frame["low12_x"]) & (frame["return6_x"] <= -0.001),
        "rally_rollover": (frame["return24_x"] >= 0.006) & (close < frame["ema24_x"]) & (frame["return6_x"] <= -0.001) & (flow <= 0),
        "ema_retest": (frame["ema24_x"] < frame["ema96_x"]) & (frame["high"] >= frame["ema24_x"]) & (close < frame["ema24_x"]) & (loc <= 0.50) & (flow <= 0),
        "oi_break": (frame["oi_pct_6"] >= 0.005) & (close < frame["low20_x"]) & (loc <= 0.50) & (flow <= 0),
        "large_seller_break": (frame["large_delta_ratio_50k"] <= -0.03) & (close < frame["low20_x"]) & (loc <= 0.45),
    }


def run(quantile: float, scope_days: int = 730) -> dict[str, object]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    ranker: dict[str, pd.Series] = {}
    details: dict[str, object] = {}
    for s in SYMBOLS:
        frame = frames[s]
        mask = tables[s]["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False)
        x = _features(frame)
        y = _target(frame, HORIZON)
        train_mask = mask & (frame.index >= start) & (frame.index < split) & y.notna()
        _, scores, _ = _train_model(x, y, train_mask)
        threshold = float(scores.loc[train_mask].quantile(quantile))
        ranker[s] = mask & (scores >= threshold) & (frame.index >= start) & (frame.index < end)
        details[s] = {"quantile": quantile, "threshold": threshold}

    # Union order and family list are fixed; family names are not selected from
    # holdout/full returns.  This is an exploratory screen only.
    family_names = ("upper_sweep", "leader_break", "rally_rollover", "ema_retest", "oi_break", "large_seller_break")
    rows: list[dict[str, object]] = []
    for family in ("ranker_only",) + family_names + tuple(f"ranker_and_{name}" for name in family_names):
        pooled: dict[str, list[float]] = {"train": [], "holdout": [], "full": []}
        by_symbol: dict[str, object] = {}
        for s in SYMBOLS:
            frame = frames[s]
            mask = tables[s]["regime_id"].reindex(frame.index).eq("SIDEWAYS_LOWVOL").fillna(False)
            signal = ranker[s].copy()
            if family != "ranker_only":
                name = family.removeprefix("ranker_and_")
                fixed = _families(frame)[name].fillna(False).astype(bool) & mask & (frame.index >= start) & (frame.index < end)
                signal = (signal & fixed) if family.startswith("ranker_and_") else (signal | fixed)
            ev = _events(frame, signal, start, end)
            parts = {k: _values(frame, [t for t in ev if (t < split if k == "train" else t >= split if k == "holdout" else True)], HORIZON) for k in ("train", "holdout", "full")}
            # The full condition above intentionally includes all events; train
            # and holdout are disjoint by timestamp.
            by_symbol[s] = {k: _stats(v) for k, v in parts.items()}
            for k, v in parts.items():
                pooled[k].extend(v.tolist())
        rows.append({"family": family, "quantile": quantile, "by_symbol": by_symbol, **{k: _stats(np.asarray(v, dtype=float)) for k, v in pooled.items()}})
    return {"schema_version": "sideways_ranker_union_screen_v1", "scope": {"regime": "SIDEWAYS_LOWVOL", "symbols": list(SYMBOLS), "horizon_bars": HORIZON, "scope_days": scope_days, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat()}, "ranker": details, "rows": rows, "research_only": True, "report_hash": canonical_hash(rows)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quantile", type=float, required=True)
    p.add_argument("--save", required=True)
    args = p.parse_args()
    report = run(args.quantile)
    Path(args.save).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in report["rows"]:
        print(row["family"], row["full"], row["holdout"], row["train"])


if __name__ == "__main__":
    main()
