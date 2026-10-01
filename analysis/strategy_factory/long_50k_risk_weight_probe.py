# -*- coding: utf-8 -*-
"""Descriptive context-weighting probe for the 50k LONG trade family.

The probe keeps every baseline trade and scales only the notional when a
closed-candle risk pocket is present.  It is useful for comparing loss control
without pretending that an entry filter and a sizing rule are the same thing.
It is research-only; the runtime contract is not changed by this script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "analysis/reports/long_50k_trade_autopsy_730d_20260828.csv"
VERSION = "long_50k_risk_weight_probe_v1"


def _summary(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    pos = values[values > 0]
    neg = values[values < 0]
    eq = np.cumsum(values)
    peak = np.maximum.accumulate(np.r_[0.0, eq])
    return {
        "trade_count": int(len(values)),
        "positive_trades": int(len(pos)),
        "negative_trades": int(len(neg)),
        "net_return_bps": float(values.sum()) if len(values) else 0.0,
        "gross_winner_bps": float(pos.sum()) if len(pos) else 0.0,
        "loss_bps_abs": float(-neg.sum()) if len(neg) else 0.0,
        "profit_factor": float(pos.sum() / abs(neg.sum())) if len(neg) else None,
        "max_drawdown_bps": float(np.max(peak[1:] - eq)) if len(values) else 0.0,
        "worst_loss_bps": float(values.min()) if len(values) else None,
        "bottom10_loss_bps": float(np.sort(values)[:10].sum()) if len(values) >= 10 else float(values.sum()) if len(values) else 0.0,
    }


def _variant(frame: pd.DataFrame, alpha: float, *, stress_extra_bps: float = 30.0) -> dict[str, Any]:
    frame = frame.sort_values("time").copy()
    risky = frame["risk_pocket"].to_numpy(dtype=bool)
    scale = np.where(risky, float(alpha), 1.0)
    values = frame["net_return_bps"].to_numpy(dtype=float) * scale
    gross = frame["gross_return_bps"].to_numpy(dtype=float) * scale
    end = frame["time"].max()
    start = pd.Timestamp("2024-08-22T09:00:00Z")
    holdout_start = start + (pd.Timestamp("2026-08-22T09:00:00Z") - start) * 0.70
    recent_start = end - pd.Timedelta(days=120)
    masks = {
        "full": np.ones(len(frame), dtype=bool),
        "recent_120d": frame["time"].to_numpy() >= recent_start,
        "holdout": frame["time"].to_numpy() >= holdout_start,
        "development": (frame["time"].to_numpy() >= start) & (frame["time"].to_numpy() < start + (pd.Timestamp("2026-08-22T09:00:00Z") - start) * 0.60),
        "validation": (frame["time"].to_numpy() >= start + (pd.Timestamp("2026-08-22T09:00:00Z") - start) * 0.60) & (frame["time"].to_numpy() < holdout_start),
        "test": frame["time"].to_numpy() >= holdout_start,
    }
    metrics = {name: _summary(values[mask]) for name, mask in masks.items()}
    stress_values = (frame["net_return_bps"].to_numpy(dtype=float) - float(stress_extra_bps)) * scale
    metrics["stress"] = _summary(stress_values)
    recent_values = values[masks["recent_120d"]]
    chunks = np.array_split(recent_values, 6)
    wf = [float(chunk.sum()) for chunk in chunks]
    rng = np.random.default_rng(20260813)
    paths = rng.choice(recent_values, size=(10000, len(recent_values)), replace=True).sum(axis=1) if len(recent_values) else np.array([])
    return {
        "alpha_for_risk_pocket": float(alpha),
        "risk_pocket_trade_count": int(risky.sum()),
        "risk_pocket_original_net_bps": float(frame.loc[frame["risk_pocket"], "net_return_bps"].sum()),
        "risk_pocket_original_loss_bps": float(-frame.loc[frame["risk_pocket"] & (frame["net_return_bps"] < 0), "net_return_bps"].sum()),
        "metrics": metrics,
        "recent_walk_forward": {"window_net_bps": wf, "positive_windows": int(sum(value > 0 for value in wf)), "windows": 6},
        "recent_monte_carlo": {"runs": 10000, "p05_final_bps": float(np.percentile(paths, 5)) if len(paths) else None, "p50_final_bps": float(np.percentile(paths, 50)) if len(paths) else None},
    }


def run(save: str) -> dict[str, Any]:
    frame = pd.read_csv(CSV_PATH)
    frame["time"] = pd.to_datetime(frame["signal_time"], utc=True)
    frame["risk_pocket"] = (frame["signal_oi24"] >= 0.01573935165636603) & (frame["signal_loc"] >= 0.6739822100581487)
    variants = [_variant(frame, alpha) for alpha in (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)]
    baseline = next(value for value in variants if value["alpha_for_risk_pocket"] == 1.0)
    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_RISK_WEIGHT_PROBE",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source_csv": str(CSV_PATH.relative_to(ROOT)),
        "risk_pocket": "signal oi_pct_24 >= 0.01573935165636603 AND signal close_location >= 0.6739822100581487",
        "risk_pocket_is_signal_time_only": True,
        "baseline": baseline,
        "variants": variants,
        "selection_warning": "descriptive sizing probe; dynamic notional must be added to the execution contract and replayed with fresh chronological selection before shadow",
    }
    target = ROOT / save
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/long_50k_risk_weight_probe_730d_20260828.json")
    args = parser.parse_args()
    report = run(args.save)
    print(json.dumps({"baseline": report["baseline"], "variants": report["variants"]}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
