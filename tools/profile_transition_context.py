# -*- coding: utf-8 -*-
"""Profile causal Transition context before searching a Transition strategy.

This is descriptive research only.  It does not pick a candidate or write any
strategy/shadow/live artifact.  All feature values are available on the closed
1h bar and returns start from the following 1h open.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.regime_mechanism_search import _load_frames


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (12, 24, 48, 96)


def _stats(values: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) == 0:
        return {"trades": 0, "net_bps": None, "avg_bps": None, "win_rate": None, "pf": None}
    wins, losses = x[x > 0], x[x < 0]
    return {
        "trades": int(len(x)),
        "net_bps": float(x.sum()),
        "avg_bps": float(x.mean()),
        "win_rate": float((x > 0).mean()),
        "pf": float(wins.sum() / abs(losses.sum())) if len(losses) else None,
    }


def _forward(frame: pd.DataFrame, horizon: int) -> pd.Series:
    entry = frame["open"].shift(-1)
    exit_price = frame["close"].shift(-horizon)
    return (exit_price / entry - 1.0) * 10000.0 - 20.0


def run(*, scope_days: int = 730, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", context_dir: str | Path = "data/futures_context") -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, data_dir, micro_dir, context_dir, allow_derived_oi=True)
    latest = min(frame.index.max() for frame in frames.values())
    scope_start = latest - pd.Timedelta(days=scope_days)
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        f = frame.loc[frame.index >= scope_start].copy()
        regimes = f.attrs["_contract_regime_table"]
        f["regime_id"] = regimes["regime_id"].reindex(f.index)
        f["ret24"] = f["close"].pct_change(24)
        f["ema_gap"] = f["ema24"] / f["ema96"] - 1.0
        f["future"] = {h: _forward(f, h) for h in HORIZONS}[HORIZONS[0]]
        for horizon in HORIZONS:
            f[f"fwd{horizon}"] = _forward(f, horizon)
        f = f.loc[f["regime_id"].eq("TRANSITION")].copy()
        # Context states are declared before seeing any outcome.  They are
        # deliberately broad enough to expose mechanism structure rather than
        # serve as fitted thresholds.
        states = {
            "all_transition": pd.Series(True, index=f.index),
            "positive_slope": f["ret24"] > 0,
            "ema_aligned": f["ema_gap"] > 0,
            "peer_supported": f["peer_basket_return_24"] > 0,
            "relative_leader": f["relative_strength_24"] > 0,
            "positive_flow": f["flow_delta"] > 0,
            "oi_building": f["oi_pct_6"] > 0,
            "bull_context": (f["ret24"] > 0) & (f["ema_gap"] > 0) & (f["peer_basket_return_24"] > 0) & (f["relative_strength_24"] > 0),
            "bull_context_flow": (f["ret24"] > 0) & (f["ema_gap"] > 0) & (f["peer_basket_return_24"] > 0) & (f["relative_strength_24"] > 0) & (f["flow_delta"] > 0),
            "bull_context_oi": (f["ret24"] > 0) & (f["ema_gap"] > 0) & (f["peer_basket_return_24"] > 0) & (f["relative_strength_24"] > 0) & (f["oi_pct_6"] > 0),
            "bear_context": (f["ret24"] < 0) & (f["ema_gap"] < 0) & (f["peer_basket_return_24"] < 0) & (f["relative_strength_24"] < 0),
            "vol_expanding": f["compression_ratio96"] > 1.0,
            "vol_compressed": f["compression_ratio96"] <= 1.0,
        }
        for state, mask in states.items():
            for horizon in HORIZONS:
                s = f.loc[mask, f"fwd{horizon}"]
                rows.append({"symbol": symbol, "state": state, "horizon_bars": horizon, **_stats(s)})
    table = pd.DataFrame(rows)
    pooled: list[dict[str, Any]] = []
    for (state, horizon), group in table.groupby(["state", "horizon_bars"], sort=False):
        # Reconstruct pooled net/mean from per-symbol values is not valid for
        # PF, so concatenate the underlying values once more from the frame
        # loop below; this table is a compact context report, not a gate.
        pooled.append({"state": state, "horizon_bars": int(horizon), "trades": int(group["trades"].sum()), "net_bps": float(group["net_bps"].fillna(0).sum()), "avg_bps_weighted": float((group["avg_bps"] * group["trades"]).fillna(0).sum() / group["trades"].sum()) if group["trades"].sum() else None})
    return {
        "schema_version": "transition_context_profile_v1",
        "report": "TRANSITION_LONG_CONTEXT_PROFILE",
        "research_only": True,
        "strategy_candidate_generation": False,
        "symbols": list(SYMBOLS),
        "regime": "TRANSITION",
        "scope": {"scope_days": scope_days, "scope_start": scope_start.isoformat(), "scope_end": latest.isoformat()},
        "execution_contract": {"signal": "closed 1h bar", "entry": "next 1h open", "cost_bps": 20.0, "horizons": list(HORIZONS)},
        "per_symbol": table.to_dict(orient="records"),
        "pooled_context_summary": pooled,
        "interpretation": "Descriptive context only; no threshold or candidate is selected from this report.",
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scope-days", type=int, default=730)
    p.add_argument("--data-dir", default="data/historical")
    p.add_argument("--micro-dir", default="data/microstructure")
    p.add_argument("--context-dir", default="data/futures_context")
    p.add_argument("--save", default="analysis/reports/transition_long_context_profile_730d_20260902.json")
    args = p.parse_args()
    report = run(scope_days=max(180, args.scope_days), data_dir=args.data_dir, micro_dir=args.micro_dir, context_dir=args.context_dir)
    target = Path(args.save)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"saved": str(target), "rows": len(report["per_symbol"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
