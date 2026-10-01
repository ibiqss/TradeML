# -*- coding: utf-8 -*-
"""Train-only quantile filter search over the frozen SHORT core events.

Unlike a brute-force threshold miner, this lab asks a narrow question: do
causal context features separate the existing downside-impulse events into a
higher-expectancy subset without making holdout collapse?  Quantile cutoffs
are fit only on the first 70% of event time, then frozen for the holdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
COST_BPS = 20.0
TARGET_BPS = 70_000.0


def _core(f: pd.DataFrame) -> pd.Series:
    table = f.attrs.get("_contract_regime_table")
    regime = table["regime_id"].reindex(f.index).eq("SIDEWAYS_LOWVOL").fillna(False) if isinstance(table, pd.DataFrame) else pd.Series(False, index=f.index)
    return regime & (f["range_position48"] <= 0.40) & (f["return24"] <= 0.0) & (f["close"] < f["ema24"]) & (f["flow_delta"] <= -0.05) & (f["rvol20"] >= 1.20) & (f["compression_ratio96"] <= 1.0) & (f["efficiency_96"] >= 0.08) & (f["shock_ratio"] >= 1.0) & (f["atr_rank_240"] <= 0.65) & (f["peer_basket_return_24"] <= 0.0)


def _events(f: pd.DataFrame, signal: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    s = signal.reindex(f.index).fillna(False).astype(bool); s &= f.index >= start; s &= f.index <= end
    return [int(f.index.get_loc(ts)) for ts in non_overlapping_event_index(f, s, HORIZON)]


def _value(f: pd.DataFrame, i: int) -> float | None:
    entry = float(f["open"].iloc[i + 1]); close = float(f["close"].iloc[i + HORIZON]) if i + HORIZON < len(f) else np.nan
    return ((entry - close) / entry * 10000.0 - COST_BPS) if np.isfinite(entry) and entry > 0 and np.isfinite(close) else None


def _stats(v: list[float]) -> dict[str, Any]:
    a = np.asarray(v, dtype=float)
    if not len(a): return {"trades": 0, "net_bps": None, "pf": None, "win_rate": None, "avg_bps": None}
    win = float(a[a > 0].sum()); loss = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(win / loss) if loss else None, "win_rate": float((a > 0).mean()), "avg_bps": float(a.mean())}


def run(*, scope_days: int = 730, top_n: int = 80) -> dict[str, Any]:
    frames = _load_frames(list(SYMBOLS), "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    feature_names = ["oi_pct_6", "oi_pct_24", "funding_rate", "funding_z_48", "flow_delta", "flow_z48", "delta_ratio", "delta_ratio_1h", "agg_delta_ratio_1h", "large_delta_ratio_10k", "large_delta_ratio_50k", "taker_buy_ratio", "atr_rank_240", "atr_pct", "z48", "efficiency_96", "return24", "range_position48", "relative_strength_24", "peer_basket_return_24", "rvol20", "compression_ratio96", "shock_ratio"]
    events: list[dict[str, Any]] = []
    for symbol, f in frames.items():
        for i in _events(f, _core(f), start, end):
            ret = _value(f, i)
            if ret is None: continue
            row = {"symbol": symbol, "index": i, "time": f.index[i], "ret": float(ret)}
            for feature in feature_names:
                row[feature] = float(f[feature].iloc[i]) if feature in f and np.isfinite(float(f[feature].iloc[i])) else np.nan
            events.append(row)
    event_df = pd.DataFrame(events).sort_values("time").reset_index(drop=True)
    train = event_df[event_df["time"] < split].copy(); hold = event_df[event_df["time"] >= split].copy()
    rows: list[dict[str, Any]] = []
    for feature in feature_names:
        if feature not in train: continue
        series = train[feature].dropna()
        if len(series) < 30: continue
        cuts = sorted(set(float(series.quantile(q)) for q in (0.20, 0.35, 0.50, 0.65, 0.80)))
        for cut in cuts:
            for direction in ("le", "ge"):
                pred_train = train[feature].le(cut) if direction == "le" else train[feature].ge(cut)
                pred_hold = hold[feature].le(cut) if direction == "le" else hold[feature].ge(cut)
                tr = train.loc[pred_train, "ret"].tolist(); ho = hold.loc[pred_hold, "ret"].tolist(); fu = event_df.loc[(event_df[feature].le(cut) if direction == "le" else event_df[feature].ge(cut)), "ret"].tolist()
                rows.append({"type": "single", "feature": feature, "direction": direction, "cut": cut, "train": _stats(tr), "holdout": _stats(ho), "full": _stats(fu), "selection_score": float(sum(tr)) if len(tr) >= 20 else -1e18})
    rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    # Only combine the top train-selected single filters; combinations remain
    # bounded and transparent rather than an unbounded interaction mine.
    singles = rows[: min(30, len(rows))]
    combos: list[dict[str, Any]] = []
    for a in singles:
        for b in singles:
            if a["feature"] >= b["feature"]: continue
            if a["feature"] == b["feature"]: continue
            def mask(df: pd.DataFrame, spec: dict[str, Any]) -> pd.Series:
                return df[spec["feature"]].le(spec["cut"]) if spec["direction"] == "le" else df[spec["feature"]].ge(spec["cut"])
            mt = mask(train, a) & mask(train, b); mh = mask(hold, a) & mask(hold, b); mf = mask(event_df, a) & mask(event_df, b)
            tr = train.loc[mt, "ret"].tolist(); ho = hold.loc[mh, "ret"].tolist(); fu = event_df.loc[mf, "ret"].tolist()
            combos.append({"type": "pair", "features": [a["feature"], b["feature"]], "rules": [{"direction": a["direction"], "cut": a["cut"]}, {"direction": b["direction"], "cut": b["cut"]}], "train": _stats(tr), "holdout": _stats(ho), "full": _stats(fu), "selection_score": float(sum(tr)) if len(tr) >= 15 else -1e18})
    rows.extend(combos); rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    return {"schema_version": "short_70k_core_quantile_filter_search_v1", "report": "SHORT_70K_CORE_QUANTILE_FILTER_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()}, "base_core": {"family": "downside_impulse_e08_breadth0", "horizon_bars": HORIZON, "event_count": int(len(event_df)), "train": _stats(train["ret"].tolist()), "holdout": _stats(hold["ret"].tolist()), "full": _stats(event_df["ret"].tolist())}, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "search_policy": {"features": feature_names, "quantiles": [0.20, 0.35, 0.50, 0.65, 0.80], "threshold_fit": "train_events_only", "pair_limit": 30, "cost_bps": COST_BPS}, "rows": rows[: max(1, int(top_n))], "all_rows": rows, "report_hash": canonical_hash({"rows": rows, "scope": [start.isoformat(), end.isoformat()]})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--top-n", type=int, default=80); p.add_argument("--save", default="analysis/reports/short_70k_core_quantile_filter_search_1h_730d_20260831.json"); a = p.parse_args(); r = run(scope_days=max(60, int(a.scope_days)), top_n=max(1, int(a.top_n))); path = Path(a.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str), encoding="utf-8"); print(f"Saved: {path} | events={r['base_core']['event_count']} rows={len(r['all_rows'])}"); [print(x['type'],x.get('feature',x.get('features')),x.get('direction',''),round(float(x.get('full',{}).get('net_bps') or 0.0),1),x.get('full',{}).get('trades'), 'train',round(float(x.get('train',{}).get('net_bps') or 0.0),1), 'hold',round(float(x.get('holdout',{}).get('net_bps') or 0.0),1)) for x in r['rows']]


if __name__ == "__main__": main()
