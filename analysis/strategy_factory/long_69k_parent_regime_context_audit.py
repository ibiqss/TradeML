"""Context audit for the frozen LONG 69k parent before adding any new gate.

This ranks existing *causal signal-time* context features by simple low/high
bucket expectancy.  It is deliberately an audit, not a parameter search: no
threshold, candidate, bundle, or live setting is emitted.
"""
from __future__ import annotations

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
from analysis.strategy_factory.long_69k_parent_walkforward_audit import _build_rows  # noqa: E402
from analysis.strategy_factory.long_50k_trade_autopsy import _load_frames  # noqa: E402
from analysis.strategy_factory.long_alpha_mechanism_grid_research import SYMBOLS  # noqa: E402

SAVE = ROOT / "analysis/reports/long_69k_parent_regime_context_audit_20260831.json"
RAW_FEATURES = ("return24", "relative_strength_24", "peer_basket_return_24", "flow_z48", "atr_rank_240", "compression_ratio96", "oi_pct_6", "funding_z_48")


def _mean(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else 0.0


def run() -> dict[str, Any]:
    frames = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    output_rows: list[dict[str, Any]] = []
    for trade in _build_rows():
        frame = frames[str(trade["symbol"])]
        point = frame.iloc[int(trade["signal_index"])]
        row = {"symbol": trade["symbol"], "signal_time": str(trade["signal_time"]), "net_return_bps": float(trade["net_return_bps"])}
        for feature in RAW_FEATURES:
            row[feature] = float(point[feature]) if pd.notna(point[feature]) else np.nan
        row["close_vs_ema24"] = float(point["close"] / point["ema24"] - 1.0) if point["ema24"] else np.nan
        row["close_vs_ema96"] = float(point["close"] / point["ema96"] - 1.0) if point["ema96"] else np.nan
        output_rows.append(row)
    table = pd.DataFrame(output_rows).sort_values("signal_time").reset_index(drop=True)
    end = pd.Timestamp(table["signal_time"].iloc[-1])
    table["is_recent"] = pd.to_datetime(table["signal_time"]) >= end - pd.Timedelta(days=120)
    ranked: list[dict[str, Any]] = []
    for feature in [*RAW_FEATURES, "close_vs_ema24", "close_vs_ema96"]:
        valid = table.loc[table[feature].notna()].copy()
        low_cut, high_cut = valid[feature].quantile([0.25, 0.75])
        low = valid.loc[valid[feature] <= low_cut]
        high = valid.loc[valid[feature] >= high_cut]
        low_recent, high_recent = low.loc[low["is_recent"]], high.loc[high["is_recent"]]
        ranked.append({
            "feature": feature,
            "low_cut": float(low_cut), "high_cut": float(high_cut),
            "low_count": int(len(low)), "low_mean_bps": _mean(low["net_return_bps"]),
            "high_count": int(len(high)), "high_mean_bps": _mean(high["net_return_bps"]),
            "full_high_minus_low_bps": _mean(high["net_return_bps"]) - _mean(low["net_return_bps"]),
            "recent_low_count": int(len(low_recent)), "recent_low_mean_bps": _mean(low_recent["net_return_bps"]),
            "recent_high_count": int(len(high_recent)), "recent_high_mean_bps": _mean(high_recent["net_return_bps"]),
            "recent_high_minus_low_bps": _mean(high_recent["net_return_bps"]) - _mean(low_recent["net_return_bps"]),
        })
    ranked.sort(key=lambda x: min(abs(x["full_high_minus_low_bps"]), abs(x["recent_high_minus_low_bps"])), reverse=True)
    result = {
        "schema_version": "long_69k_parent_regime_context_audit_v1",
        "report": "LONG_69K_PARENT_REGIME_CONTEXT_AUDIT",
        "research_only": True, "strategy_candidate_generation": False, "shadow_bundle_generation": False,
        "trade_count": int(len(table)), "recent_trade_count": int(table["is_recent"].sum()),
        "feature_buckets": ranked,
        "interpretation": "A feature is only a future gate candidate if its direction is economically material, survives time-local validation, and is later re-tested with thresholds learned only from prior data.",
    }
    result["report_hash"] = canonical_hash(result)
    return result


if __name__ == "__main__":
    result = run()
    SAVE.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"top_features": result["feature_buckets"][:5], "report": str(SAVE)}, ensure_ascii=False))
