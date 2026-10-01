# -*- coding: utf-8 -*-
"""Causal feature-bucket probe for TRANSITION LONG research.

The probe is deliberately not an optimizer: bin cut points are fitted on the
training segment and then reused unchanged on the holdout.  It measures which
closed-candle context variables retain the sign of the next-horizon LONG
return.  No strategy or candidate artifact is produced.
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
from analysis.strategy_factory.short_70k_causal_ranker import BASE_FEATURES, _features  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (12, 24, 48, 72, 96, 144)


def run(scope_days: int, save_path: str | Path) -> dict:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    end = min(frame.index.max() for frame in frames.values())
    start = end - pd.Timedelta(days=int(scope_days))
    split = start + (end - start) * 0.70
    feature_names = list(BASE_FEATURES) + ["close_ema24_gap", "ema24_ema96_gap", "range_ratio"]
    output = []
    for horizon in HORIZONS:
        for symbol, frame in frames.items():
            table = frame.attrs["_contract_regime_table"]
            regime = table["regime_id"].reindex(frame.index).eq("TRANSITION")
            entry = pd.to_numeric(frame["open"], errors="coerce").shift(-1)
            future = pd.to_numeric(frame["close"], errors="coerce").shift(-horizon)
            target = (future - entry) / entry * 10_000.0 - 20.0
            features = _features(frame)
            base = regime & (frame.index >= start) & target.notna()
            train = base & (frame.index < split)
            holdout = base & (frame.index >= split)
            for feature in feature_names:
                values = pd.to_numeric(features[feature], errors="coerce")
                train_values = values.loc[train].dropna()
                if len(train_values) < 80:
                    continue
                cuts = train_values.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy(dtype=float)
                cuts = np.unique(cuts)
                if len(cuts) < 2:
                    continue
                train_bucket = pd.cut(values.loc[train], bins=[-np.inf, *cuts, np.inf], labels=False, include_lowest=True)
                hold_bucket = pd.cut(values.loc[holdout], bins=[-np.inf, *cuts, np.inf], labels=False, include_lowest=True)
                train_stats = []
                hold_stats = []
                for bucket in range(len(cuts) + 1):
                    tv = target.loc[train].loc[train_bucket == bucket].dropna()
                    hv = target.loc[holdout].loc[hold_bucket == bucket].dropna()
                    train_stats.append({"bucket": bucket, "trades": int(len(tv)), "mean_bps": float(tv.mean()) if len(tv) else None, "net_bps": float(tv.sum()) if len(tv) else 0.0})
                    hold_stats.append({"bucket": bucket, "trades": int(len(hv)), "mean_bps": float(hv.mean()) if len(hv) else None, "net_bps": float(hv.sum()) if len(hv) else 0.0})
                train_means = [row["mean_bps"] for row in train_stats if row["mean_bps"] is not None]
                hold_means = [row["mean_bps"] for row in hold_stats if row["mean_bps"] is not None]
                train_direction = float(np.sign(train_means[-1] - train_means[0])) if len(train_means) >= 2 else 0.0
                hold_direction = float(np.sign(hold_means[-1] - hold_means[0])) if len(hold_means) >= 2 else 0.0
                output.append({"symbol": symbol, "horizon_bars": int(horizon), "feature": feature, "train_direction": train_direction, "holdout_direction": hold_direction, "direction_preserved": bool(train_direction == hold_direction and train_direction != 0), "train": train_stats, "holdout": hold_stats})
    preserved = [row for row in output if row["direction_preserved"]]
    preserved.sort(key=lambda row: (row["horizon_bars"], row["feature"], row["symbol"]))
    report = {
        "schema_version": "transition_long_feature_probe_v1",
        "report": "TRANSITION_LONG_FEATURE_BUCKET_PROBE",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side": "LONG",
        "regime": "TRANSITION",
        "scope": {"scope_days": int(scope_days), "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat()},
        "features": feature_names,
        "horizons": list(HORIZONS),
        "rows": output,
        "preserved_direction_rows": preserved,
        "interpretation": "A preserved bucket direction is exploratory evidence only; it is not a gate or candidate.",
    }
    Path(save_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/transition_long_feature_probe_730d_20260902.json")
    args = parser.parse_args()
    report = run(max(180, int(args.scope_days)), args.save)
    for row in report["preserved_direction_rows"][:40]:
        print(row["symbol"], row["horizon_bars"], row["feature"], row["train_direction"], row["holdout_direction"], row["train"], row["holdout"])
    print("preserved", len(report["preserved_direction_rows"]), "of", len(report["rows"]))


if __name__ == "__main__":
    main()
