# -*- coding: utf-8 -*-
"""Read-only attribution of the frozen LONG edge.

This diagnostic intentionally does not add filters or alter the signal.  It
answers where the observed return comes from: symbol, calendar period, entry
latency, time-to-move, tail trades and closed-candle context buckets.  The
output is evidence for the next research decision, not a candidate or a
shadow bundle.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZONS = (8, 12, 24, 36, 48)
FEE_BPS_PER_SIDE = 5.0
SLIPPAGE_BPS_PER_SIDE = 5.0
LEVERAGE = 10.0


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"long_edge_attribution_h{horizon}_10x_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=FEE_BPS_PER_SIDE,
        slippage_bps_per_side=SLIPPAGE_BPS_PER_SIDE,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=2,
    )


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row["symbol"]), str(row["signal_time"]), str(row["entry_time"]))


def _safe(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = summarize_rows(rows)
    values = sorted((float(row.get("net_return_bps", 0.0)) for row in rows), reverse=True)
    winners = [value for value in values if value > 0]
    result["median_net_return_bps"] = float(np.median(values)) if values else None
    result["p25_net_return_bps"] = float(np.percentile(values, 25)) if values else None
    result["p75_net_return_bps"] = float(np.percentile(values, 75)) if values else None
    result["top_5_winner_share_pct"] = float(sum(winners[:5]) / sum(winners) * 100.0) if winners and sum(winners) else None
    result["top_10_winner_share_pct"] = float(sum(winners[:10]) / sum(winners) * 100.0) if winners and sum(winners) else None
    return result


def _bucket(value: float | None, edges: tuple[float, ...], labels: tuple[str, ...]) -> str:
    if value is None or not math.isfinite(value):
        return "missing"
    for edge, label in zip(edges, labels):
        if value < edge:
            return label
    return labels[-1]


def _context_buckets(frame: pd.DataFrame, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_feature: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    definitions = {
        "flow_delta": ("flow_delta", (0.0, 0.02, 0.05), ("<0", "0-.02", ".02-.05", ">=.05")),
        "slope24": ("slope24", (0.0, 0.002, 0.005, 0.01), ("<0", "0-.002", ".002-.005", ".005-.01+")),
        "range_position48": ("range_position48", (0.65, 0.75, 0.85, 0.95), (".60-.65", ".65-.75", ".75-.85", ".85-.95+")),
        "rvol20": ("rvol20", (1.0, 1.2, 1.5, 2.0), ("<1", "1-1.2", "1.2-1.5", "1.5-2+")),
        "peer_basket_return_24": ("peer_basket_return_24", (0.0, 0.002, 0.01), ("<0", "0-.002", ".002-.01+")),
    }
    for row in rows:
        symbol = str(row["symbol"])
        signal_index = int(row["signal_index"])
        source = frame.attrs.get("symbol")
        # The frame is supplied per symbol by the caller; symbol is retained
        # as an explicit column in the result for auditability.
        for output_name, (column, edges, labels) in definitions.items():
            if output_name == "slope24":
                current = _safe(frame["ema24"].iloc[signal_index] / frame["ema24"].iloc[max(0, signal_index - 12)] - 1.0)
            else:
                current = _safe(frame[column].iloc[signal_index]) if column in frame.columns else None
            by_feature[output_name][_bucket(current, edges, labels)].append(row)
    return {
        feature: {bucket: _summary(values) for bucket, values in sorted(buckets.items())}
        for feature, buckets in by_feature.items()
    }


def _period(rows: list[dict[str, Any]], days: int) -> list[dict[str, Any]]:
    if not rows:
        return []
    end = max(pd.Timestamp(row["signal_time"]) for row in rows)
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def run(*, scope_days: int = 730) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    rows_by_horizon: dict[int, list[dict[str, Any]]] = {}
    for horizon in HORIZONS:
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            frame.attrs["symbol"] = symbol
            rows.extend(
                replay_events(
                    frame,
                    eligible[symbol],
                    side="LONG",
                    profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    latency_bars=2,
                    timeframe="1h",
                )
            )
        rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        rows_by_horizon[horizon] = rows
    baseline = rows_by_horizon[48]
    baseline_by_key = {_key(row): row for row in baseline}
    timing: dict[str, Any] = {}
    for horizon in HORIZONS[:-1]:
        checkpoint = {_key(row): row for row in rows_by_horizon[horizon]}
        late_winners = [k for k, row in baseline_by_key.items() if row["net_return_bps"] > 0 and checkpoint.get(k, {}).get("net_return_bps", 0.0) <= 0]
        givebacks = [k for k, row in baseline_by_key.items() if row["net_return_bps"] <= 0 and checkpoint.get(k, {}).get("net_return_bps", 0.0) > 0]
        timing[str(horizon)] = {
            "checkpoint": _summary(list(checkpoint.values())),
            "late_winner_count": len(late_winners),
            "giveback_count": len(givebacks),
            "late_winner_net_at_h48_bps": float(sum(baseline_by_key[k]["net_return_bps"] for k in late_winners)),
            "giveback_net_at_h48_bps": float(sum(baseline_by_key[k]["net_return_bps"] for k in givebacks)),
        }
    by_symbol: dict[str, Any] = {}
    for symbol in SYMBOLS:
        sb = [row for row in baseline if row["symbol"] == symbol]
        by_symbol[symbol] = {"full": _summary(sb), "recent_120d": _summary(_period(sb, 120)), "holdout": _summary(_period(sb, max(1, int(round(scope_days * 0.30)))))}
    by_month: dict[str, Any] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in baseline:
        groups[pd.Timestamp(row["signal_time"]).strftime("%Y-%m")].append(row)
    for month, values in sorted(groups.items()):
        by_month[month] = _summary(values)
    context: dict[str, Any] = {}
    for symbol, frame in frames.items():
        symbol_rows = [row for row in baseline if row["symbol"] == symbol]
        context[symbol] = _context_buckets(frame, symbol_rows)
    latency: dict[str, Any] = {}
    for value in (0, 1, 2, 4):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            rows.extend(
                replay_events(
                    frame,
                    eligible[symbol],
                    side="LONG",
                    profile=_profile(48),
                    exit_spec=ExitSpec("fixed_48", 48),
                    latency_bars=value,
                    timeframe="1h",
                )
            )
        rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
        latency[str(value)] = _summary(rows)
    return {
        "schema_version": "long_edge_attribution_diagnostic_v1",
        "report": "LONG_EDGE_ATTRIBUTION_DIAGNOSTIC",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope_days": int(scope_days),
        "regime": regime,
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "baseline": _summary(baseline),
        "horizon_path": {str(horizon): _summary(rows) for horizon, rows in rows_by_horizon.items()},
        "timing_transitions": timing,
        "by_symbol": by_symbol,
        "by_month": by_month,
        "context_buckets": context,
        "latency_controls": latency,
        "interpretation": "Attribution only. No filter, exit, signal set or strategy configuration is changed. Context buckets are descriptive and must not be promoted without a pre-registered causal hypothesis and fresh validation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_edge_attribution_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | baseline_n={report['baseline']['trade_count']} baseline_net={report['baseline']['net_return_bps']:.1f}")
    for horizon, summary in report["horizon_path"].items():
        print(f"H{horizon} n={summary['trade_count']} net={summary['net_return_bps']:.1f} pf={summary['pf'] or 0:.3f}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
