# -*- coding: utf-8 -*-
"""Diagnose whether non-price context separates frozen LONG losses.

This is a read-only research diagnostic.  It keeps the exact baseline signal
set and labels each trade from the canonical fixed-48 replay ledger, then
compares context known at the signal candle and at the delayed entry candle.
It does not select a gate, alter entries, or produce a strategy candidate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402


FEATURES = (
    "flow_delta",
    "delta_ratio",
    "large_delta_ratio_10k",
    "large_delta_ratio_50k",
    "oi_pct_6",
    "oi_pct_24",
    "funding_rate",
    "funding_z_48",
    "return24",
    "range_position48",
    "close_location",
    "rvol20",
    "compression_ratio96",
    "shock_ratio",
    "atr_rank_240",
    "efficiency_96",
    "relative_strength_24",
    "peer_basket_return_24",
)


def _number(value: Any) -> float:
    try:
        if isinstance(value, str):
            value = value.replace(",", ".")
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _auc_loss_higher(values: pd.Series, loss: pd.Series) -> float | None:
    """P(loss row has a higher feature value than a win row)."""

    mask = values.notna() & loss.notna()
    x = values.loc[mask]
    y = loss.loc[mask].astype(bool)
    n_loss = int(y.sum())
    n_win = int((~y).sum())
    if n_loss == 0 or n_win == 0:
        return None
    ranks = x.rank(method="average")
    rank_sum = float(ranks.loc[y].sum())
    return float((rank_sum - n_loss * (n_loss + 1) / 2.0) / (n_loss * n_win))


def _feature_summary(frame: pd.DataFrame, column: str, label: str = "net_loss") -> dict[str, Any]:
    values = pd.to_numeric(frame[column], errors="coerce")
    losses = frame[label].astype(bool)
    valid = values.notna()
    loss_values = values[valid & losses]
    win_values = values[valid & ~losses]
    result: dict[str, Any] = {
        "feature": column,
        "coverage_pct": float(valid.mean() * 100.0),
        "loss_rate_pct": float(losses[valid].mean() * 100.0) if valid.any() else None,
        "loss_median": float(loss_values.median()) if len(loss_values) else None,
        "win_median": float(win_values.median()) if len(win_values) else None,
        "loss_mean": float(loss_values.mean()) if len(loss_values) else None,
        "win_mean": float(win_values.mean()) if len(win_values) else None,
        "auc_loss_higher": _auc_loss_higher(values, losses),
        "quartiles": [],
    }
    if valid.sum() >= 20 and values[valid].nunique() >= 4:
        try:
            buckets = pd.qcut(values[valid], q=4, duplicates="drop")
            grouped = frame.loc[valid].assign(_bucket=buckets).groupby("_bucket", observed=True)
            for bucket, group in grouped:
                result["quartiles"].append(
                    {
                        "range": str(bucket),
                        "count": int(len(group)),
                        "loss_count": int(group[label].sum()),
                        "loss_rate_pct": float(group[label].mean() * 100.0),
                        "net_return_bps": float(pd.to_numeric(group["net_return_bps"], errors="coerce").sum()),
                    }
                )
        except (ValueError, TypeError):
            pass
    return result


def _condition_summary(frame: pd.DataFrame, name: str, mask: pd.Series) -> dict[str, Any]:
    selected = mask.fillna(False).astype(bool)
    return {
        "condition": name,
        "selected_count": int(selected.sum()),
        "coverage_pct": float(selected.mean() * 100.0),
        "net_loss_count": int(frame.loc[selected, "net_loss"].sum()),
        "net_loss_rate_pct": float(frame.loc[selected, "net_loss"].mean() * 100.0) if selected.any() else None,
        "net_return_bps": float(pd.to_numeric(frame.loc[selected, "net_return_bps"], errors="coerce").sum()),
        "avg_net_bps": float(pd.to_numeric(frame.loc[selected, "net_return_bps"], errors="coerce").mean()) if selected.any() else None,
    }


def run(*, scope_days: int = 730, ledger_path: Path | None = None) -> dict[str, Any]:
    frames, _, *_ = _prepare(side="LONG", scope_days=scope_days)
    if ledger_path is None:
        ledger_path = ROOT / "analysis/reports/classic_long_risk0p5pct/all_context_upside_slope05_lat2_fixed48__raw_trades.csv"
    rows = list(csv.DictReader(ledger_path.open(encoding="utf-8-sig")))
    records: list[dict[str, Any]] = []
    for row in rows:
        symbol = str(row["symbol"])
        frame = frames[symbol]
        signal_index = int(row["signal_index"])
        entry_index = int(row["entry_index"])
        record: dict[str, Any] = {
            "symbol": symbol,
            "signal_time": row["signal_time"],
            "entry_time": row["entry_time"],
            "net_return_bps": _number(row.get("net_return_bps")),
            "gross_return_bps": _number(row.get("gross_return_bps")),
        }
        record["net_loss"] = bool(record["net_return_bps"] <= 0)
        record["gross_loss"] = bool(record["gross_return_bps"] < 0)
        for location, index in (("sig", signal_index), ("entry", entry_index)):
            source = frame.iloc[index]
            for feature in FEATURES:
                record[f"{feature}_{location}"] = _number(source.get(feature))
        records.append(record)
    data = pd.DataFrame(records)
    summaries: dict[str, list[dict[str, Any]]] = {"signal": [], "entry": []}
    for location in summaries:
        source_location = "sig" if location == "signal" else location
        for feature in FEATURES:
            item = _feature_summary(data, f"{feature}_{source_location}")
            item["feature"] = feature
            item["location"] = location
            summaries[location].append(item)

    # These are pre-declared diagnostic conditions, not selected gates.  They
    # make the OI/funding/flow coverage explicit without silently promoting a
    # threshold because it happens to look good in this sample.
    conditions: list[dict[str, Any]] = []
    for location in ("sig", "entry"):
        col = lambda name: pd.to_numeric(data[f"{name}_{location}"], errors="coerce")
        condition_specs = {
            "oi_declining_6": col("oi_pct_6") <= 0.0,
            "oi_declining_24": col("oi_pct_24") <= 0.0,
            "oi_rising_6": col("oi_pct_6") >= 0.0,
            "funding_negative": col("funding_rate") < 0.0,
            "funding_z_below_minus1": col("funding_z_48") <= -1.0,
            "flow_nonpositive": col("flow_delta") <= 0.0,
            "large_flow_nonpositive": col("large_delta_ratio_50k") <= 0.0,
            "cross_asset_nonpositive": col("peer_basket_return_24") <= 0.0,
            "high_shock": col("shock_ratio") >= 1.5,
        }
        for name, mask in condition_specs.items():
            item = _condition_summary(data, f"{name}_{location}", mask)
            conditions.append(item)

    ranked: dict[str, list[dict[str, Any]]] = {}
    for location, items in summaries.items():
        ranked[location] = sorted(
            items,
            key=lambda item: abs(float(item.get("auc_loss_higher") or 0.5) - 0.5),
            reverse=True,
        )
    return {
        "schema_version": "long_loss_context_diagnostics_v1",
        "report": "LONG_LOSS_CONTEXT_DIAGNOSTICS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "timeframe": "1h", "horizon_bars": 48, "entry_latency_bars": 2},
        "ledger": {"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "row_count": int(len(data)), "net_loss_count": int(data["net_loss"].sum()), "gross_loss_count": int(data["gross_loss"].sum())},
        "label_definition": "net_loss means net_return_bps <= 0; features are read only from signal or delayed entry candle",
        "feature_summaries": summaries,
        "ranked_by_separability": ranked,
        "predeclared_conditions": conditions,
        "interpretation": "Feature separation is diagnostic only. A threshold is not accepted as a gate without paired replay, holdout, walk-forward and cost/stress validation.",
        "report_hash": canonical_hash({"scope_days": scope_days, "ledger": str(ledger_path), "summaries": summaries, "conditions": conditions}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--ledger", default="analysis/reports/classic_long_risk0p5pct/all_context_upside_slope05_lat2_fixed48__raw_trades.csv")
    parser.add_argument("--save", default="analysis/reports/long_loss_context_diagnostics_730d_20260827.json")
    args = parser.parse_args()
    ledger = Path(args.ledger)
    if not ledger.is_absolute():
        ledger = ROOT / ledger
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    report = run(scope_days=max(60, int(args.scope_days)), ledger_path=ledger)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | n={report['ledger']['row_count']} net_losses={report['ledger']['net_loss_count']}")
    for location, rows in report["ranked_by_separability"].items():
        print(f"{location}:" )
        for item in rows[:8]:
            print(f"  {item['feature']} | auc={item['auc_loss_higher']!s} coverage={item['coverage_pct']:.1f}% loss_rate={item['loss_rate_pct']:.1f}%")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
