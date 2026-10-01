# -*- coding: utf-8 -*-
"""Compact, signal-time feature audit for a declared SHORT candidate.

This is deliberately descriptive only: no holdout/recent outcomes are used to
choose thresholds.  It helps identify whether a causal context gate is worth a
separate pre-registered experiment.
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

from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import classify_regimes  # noqa: E402
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import _features, _scope, SYMBOLS  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_coin_setup_shift import SETUP_SHIFTS, _shift  # noqa: E402


FEATURES = (
    "return24", "relative_strength_24", "peer_basket_return_24", "flow_z48",
    "oi_pct_6", "oi_pct_24", "funding_z_48", "z48", "shock_ratio",
    "atr_rank_240", "close_ema24_gap", "ema24_ema96_gap", "range_position48",
)


def _trade_path(frame: pd.DataFrame, row: dict, horizon: int) -> dict:
    signal = pd.Timestamp(row["signal_time"])
    pos = int(frame.index.get_loc(signal))
    entry = float(frame["open"].iloc[pos + 1])
    future = pd.to_numeric(frame["close"].iloc[pos + 1:pos + 1 + int(horizon)], errors="coerce")
    short_bps = (entry - future) / entry * 10_000.0
    return {
        "symbol": row["symbol"], "signal_time": signal.isoformat(),
        "net_bps": float(row["net_return_bps"]), "win": bool(row["net_return_bps"] > 0),
        "mfe_bps": float(short_bps.max()), "mae_bps": float(short_bps.min()),
        "t_mfe": int(short_bps.values.argmax() + 1), "t_mae": int(short_bps.values.argmin() + 1),
    }


def run(report_path: str, *, regime: str = "SIDEWAYS_LOWVOL", horizon: int = 96) -> dict:
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    chosen = next(r for r in report["canonical_validation"] if r["mechanism_research"].get("regime") == regime and int(r["mechanism_research"].get("horizon_bars", 0)) == int(horizon) and r["mechanism_research"].get("hard_stop_bps") is None)
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, 730)
    feature_frames = {s: _features(frames[s]) for s in SYMBOLS}
    signals = {}
    for symbol in SYMBOLS:
        mask = tables[symbol]["regime_id"].reindex(frames[symbol].index).eq(regime).fillna(False)
        base, meta = _base_ranker(frames[symbol], mask, horizon=horizon, start=start, split=split, end=end)
        signals[symbol] = _shift(base, mask, int(SETUP_SHIFTS[symbol]), start, end)
    rows = []
    for trade in chosen["trades"]:
        if pd.Timestamp(trade["signal_time"]) < start or pd.Timestamp(trade["signal_time"]) >= end:
            continue
        symbol = trade["symbol"]
        frame = frames[symbol]
        ts = pd.Timestamp(trade["signal_time"])
        vals = feature_frames[symbol].loc[ts, list(FEATURES)].to_dict()
        row = _trade_path(frame, trade, horizon)
        row.update({k: (None if not np.isfinite(float(v)) else float(v)) for k, v in vals.items()})
        row["window"] = "holdout" if ts >= split else ("recent_120d" if ts >= end - pd.Timedelta(days=120) else "train")
        rows.append(row)
    rows.sort(key=lambda r: (r["window"], r["symbol"], r["signal_time"]))
    return {"schema_version": "short_70k_candidate_feature_audit_v1", "source_report": report_path, "regime": regime, "horizon_bars": int(horizon), "features": list(FEATURES), "rows": rows}


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--report", default="analysis/reports/short_70k_causal_ranker_coin_setup_shift_mc1000_1h_730d_20260901.json"); p.add_argument("--regime", default="SIDEWAYS_LOWVOL"); p.add_argument("--horizon", type=int, default=96); p.add_argument("--save", default="analysis/reports/short_70k_candidate_feature_audit_sideways_h96_20260901.json"); args = p.parse_args()
    out = run(args.report, regime=args.regime, horizon=args.horizon); Path(args.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {args.save} | rows={len(out['rows'])}")
    for r in out["rows"]:
        print(r["window"], r["symbol"], r["signal_time"], round(r["net_bps"], 1), "mfe", round(r["mfe_bps"], 1), "mae", round(r["mae_bps"], 1), "ret24", r["return24"], "rs24", r["relative_strength_24"], "flow", r["flow_z48"], "oi6", r["oi_pct_6"], "z48", r["z48"])


if __name__ == "__main__":
    main()
