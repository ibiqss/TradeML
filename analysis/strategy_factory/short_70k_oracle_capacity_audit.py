# -*- coding: utf-8 -*-
"""Read-only diagnostic of downside-return capacity by active regime.

This is an oracle upper-bound diagnostic, not a strategy: it uses the future
48-bar return only to answer whether a 70k target is economically plausible in
the current 730-day BTC/ETH/SOL sample.  Its values must never enter a signal,
candidate, or shadow bundle.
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
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_regime_scope import SHORT_ACTIVE_REGIMES, SHORT_SYMBOLS, SHORT_TARGET_BPS  # noqa: E402


def _stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float); arr = arr[np.isfinite(arr)]
    if not len(arr): return {"bars": 0, "mean_bps": None, "sum_bps": 0.0, "positive_sum_bps": 0.0}
    positive = arr[arr > 0]
    return {"bars": int(len(arr)), "mean_bps": float(arr.mean()), "sum_bps": float(arr.sum()), "positive_sum_bps": float(positive.sum()), "top_quartile_sum_bps": float(np.sort(arr)[-max(1, len(arr) // 4):].sum())}


def run(scope_days: int = 730, horizon_bars: int = 48) -> dict[str, Any]:
    frames = _load_frames(SHORT_SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(f.index.max() for f in frames.values()); start = end - pd.Timedelta(days=int(scope_days)); split = start + (end - start) * 0.70
    results: dict[str, Any] = {}
    for regime in SHORT_ACTIVE_REGIMES:
        pooled: list[float] = []; train: list[float] = []; holdout: list[float] = []; by_symbol: dict[str, Any] = {}
        for symbol, frame in frames.items():
            clean = frame.copy(); clean.attrs = {"symbol": symbol, "timeframe": "1h", "oi_source": frame.attrs.get("oi_source", "unknown")}
            table = classify_regimes(clean, timeframe="1h"); close = pd.to_numeric(clean["close"], errors="coerce"); op = pd.to_numeric(clean["open"], errors="coerce")
            values: list[float] = []
            indexed_values: list[tuple[int, float]] = []
            for i in np.flatnonzero((table["regime_id"].eq(regime) & (clean.index >= start) & (clean.index < end)).to_numpy()):
                if i + int(horizon_bars) >= len(clean): continue
                entry = float(op.iloc[i + 1]); exit_price = float(close.iloc[i + int(horizon_bars)])
                if np.isfinite(entry) and entry > 0.0 and np.isfinite(exit_price):
                    value = (entry - exit_price) / entry * 10000.0 - 20.0
                    values.append(value); indexed_values.append((int(i), value))
            for i, value in indexed_values:
                (train if clean.index[i] < split else holdout).append(value)
            pooled.extend(values); by_symbol[symbol] = _stats(values)
        results[regime] = {"pooled": _stats(pooled), "train": _stats(train), "holdout": _stats(holdout), "by_symbol": by_symbol, "target_bps": SHORT_TARGET_BPS}
    return {"schema_version": "short_70k_oracle_capacity_audit_v1", "report": "SHORT_70K_ORACLE_CAPACITY_AUDIT", "research_only": True, "strategy_candidate_generation": False, "live_promotion": False, "scope": {"timeframe": "1h", "scope_days": int(scope_days), "horizon_bars": int(horizon_bars), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "symbols": list(SHORT_SYMBOLS), "regimes": list(SHORT_ACTIVE_REGIMES)}, "warning": "future returns are used only for an economic upper-bound diagnostic; this report is not a causal strategy result", "regimes": results, "report_hash": canonical_hash(results)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--scope-days", type=int, default=730); parser.add_argument("--horizon-bars", type=int, default=48); parser.add_argument("--save", default="analysis/reports/short_70k_oracle_capacity_audit_1h_730d_20260901.json"); args = parser.parse_args(); report = run(max(60, args.scope_days), max(1, args.horizon_bars)); path = Path(args.save); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps({r: v["pooled"] for r, v in report["regimes"].items()}, ensure_ascii=False)); print(f"Saved: {path}")


if __name__ == "__main__": main()
