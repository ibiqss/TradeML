# -*- coding: utf-8 -*-
"""Causal UTC session/day routing test for the frozen SHORT core."""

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


def _events(f: pd.DataFrame, s: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> list[int]:
    s = s.reindex(f.index).fillna(False).astype(bool); s &= f.index >= start; s &= f.index <= end
    return [int(f.index.get_loc(ts)) for ts in non_overlapping_event_index(f, s, HORIZON)]


def _stats(v: list[float]) -> dict[str, Any]:
    a = np.asarray(v, dtype=float)
    if not len(a): return {"trades": 0, "net_bps": None, "pf": None, "avg_bps": None, "win_rate": None}
    win = float(a[a > 0].sum()); loss = float(-a[a < 0].sum())
    return {"trades": int(len(a)), "net_bps": float(a.sum()), "pf": float(win / loss) if loss else None, "avg_bps": float(a.mean()), "win_rate": float((a > 0).mean())}


def run(*, scope_days: int = 730, top_n: int = 40) -> dict[str, Any]:
    frames = _load_frames(list(SYMBOLS), "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    events: list[dict[str, Any]] = []
    for symbol, f in frames.items():
        for i in _events(f, _core(f), start, end):
            if i + HORIZON >= len(f): continue
            entry = float(f["open"].iloc[i + 1]); close = float(f["close"].iloc[i + HORIZON])
            if not np.isfinite(entry) or entry <= 0 or not np.isfinite(close): continue
            t = f.index[i]; hour = int(t.hour)
            events.append({"symbol": symbol, "time": t, "ret": (entry - close) / entry * 10000.0 - COST_BPS, "session": "Asia" if hour < 8 else ("Europe" if hour < 16 else "US"), "hour_block": hour // 4, "weekday": int(t.weekday())})
    df = pd.DataFrame(events).sort_values("time").reset_index(drop=True); train = df[df.time < split]; hold = df[df.time >= split]
    rows: list[dict[str, Any]] = []
    groups = {"session": sorted(df.session.unique()), "hour_block": sorted(df.hour_block.unique()), "weekday": sorted(df.weekday.unique())}
    for col, values in groups.items():
        for value in values:
            mt = train[col].eq(value); mh = hold[col].eq(value); mf = df[col].eq(value)
            tr = train.loc[mt, "ret"].tolist(); ho = hold.loc[mh, "ret"].tolist(); fu = df.loc[mf, "ret"].tolist()
            rows.append({"type": "include", "feature": col, "value": value, "train": _stats(tr), "holdout": _stats(ho), "full": _stats(fu), "selection_score": float(sum(tr)) if len(tr) >= 10 else -1e18})
        for excluded in values:
            mt = train[col].ne(excluded); mh = hold[col].ne(excluded); mf = df[col].ne(excluded)
            tr = train.loc[mt, "ret"].tolist(); ho = hold.loc[mh, "ret"].tolist(); fu = df.loc[mf, "ret"].tolist()
            rows.append({"type": "exclude", "feature": col, "value": excluded, "train": _stats(tr), "holdout": _stats(ho), "full": _stats(fu), "selection_score": float(sum(tr)) if len(tr) >= 20 else -1e18})
    rows.sort(key=lambda x: float(x["selection_score"]), reverse=True)
    return {"schema_version": "short_70k_core_session_search_v1", "report": "SHORT_70K_CORE_SESSION_SEARCH", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "side_scope": "SHORT_ONLY", "symbols": list(SYMBOLS), "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": start.isoformat(), "scope_end": end.isoformat(), "train_end": split.isoformat()}, "base_core": {"event_count": int(len(df)), "train": _stats(train.ret.tolist()), "holdout": _stats(hold.ret.tolist()), "full": _stats(df.ret.tolist())}, "target": {"net_return_bps": TARGET_BPS, "meaning": "research target, not acceptance gate"}, "search_policy": {"groups": groups, "selection": "train-only category score, next-open entry", "cost_bps": COST_BPS}, "rows": rows[:max(1, int(top_n))], "all_rows": rows, "report_hash": canonical_hash({"rows": rows, "scope": [start.isoformat(), end.isoformat()]})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--scope-days", type=int, default=730); p.add_argument("--top-n", type=int, default=40); p.add_argument("--save", default="analysis/reports/short_70k_core_session_search_1h_730d_20260831.json"); a = p.parse_args(); r = run(scope_days=max(60, int(a.scope_days)), top_n=max(1, int(a.top_n))); path = Path(a.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str), encoding="utf-8"); print(f"Saved: {path} | events={r['base_core']['event_count']} rows={len(r['all_rows'])}"); [print(x['type'],x['feature'],x['value'],round(float(x['full'].get('net_bps') or 0.0),1),x['full'].get('trades'),'train',round(float(x['train'].get('net_bps') or 0.0),1),'hold',round(float(x['holdout'].get('net_bps') or 0.0),1)) for x in r['rows']]


if __name__ == "__main__": main()
