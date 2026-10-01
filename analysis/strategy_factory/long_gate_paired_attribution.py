# -*- coding: utf-8 -*-
"""Paired attribution of LONG confirmation gates on the same baseline trades.

Normal gate backtests re-run non-overlapping signal selection, so a changed
trade count can obscure whether a gate actually removed losses or merely
removed profitable trades.  This diagnostic keeps the exact baseline H48
signal keys and labels each one as accepted/rejected by an entry-time gate.
No alternate signal is replayed and no candidate/shadow state is changed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.long_mechanism_attribution import _key  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
LATENCY = 2


def _profile(horizon: int) -> ExecutionProfile:
    return ExecutionProfile(
        profile_id=f"long_gate_paired_h{horizon}_10x_v1",
        timeframe="1h",
        horizon_bars=horizon,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=LATENCY,
    )


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def _safe(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _gate_predicates(frame: pd.DataFrame) -> dict[str, Callable[[int], bool]]:
    flow = pd.to_numeric(frame["flow_delta"], errors="coerce")
    large = pd.to_numeric(frame["large_delta_ratio_50k"], errors="coerce")
    peer = pd.to_numeric(frame["peer_basket_return_24"], errors="coerce")
    rolling_flow = flow.rolling(3, min_periods=3).mean()
    prior_flow = flow.shift(1).rolling(3, min_periods=3).mean()
    candle_range = (pd.to_numeric(frame["high"], errors="coerce") - pd.to_numeric(frame["low"], errors="coerce")).replace(0.0, pd.NA)
    upper_wick = (
        pd.to_numeric(frame["high"], errors="coerce")
        - pd.concat([pd.to_numeric(frame["open"], errors="coerce"), pd.to_numeric(frame["close"], errors="coerce")], axis=1).max(axis=1)
    ) / candle_range
    close_location = pd.to_numeric(frame["close_location"], errors="coerce")
    upper_wick = pd.to_numeric(upper_wick, errors="coerce")

    def value(series: pd.Series, index: int) -> float | None:
        return _safe(series.iloc[index])

    def ge(series: pd.Series, index: int, threshold: float) -> bool:
        current = value(series, index)
        return current is not None and current >= threshold

    def lt(series: pd.Series, index: int, threshold: float) -> bool:
        current = value(series, index)
        return current is not None and current < threshold

    return {
        "strong_flow": lambda i: ge(flow, i, 0.05),
        # The base LONG setup already requires total flow >= .02.  This paired
        # gate isolates the independent large-trade participation condition so
        # we can see whether it removes no-return failures without silently
        # changing the signal universe or re-selecting later trades.
        "large_participation": lambda i: ge(large, i, 0.03),
        "strong_flow_large_participation": lambda i: ge(flow, i, 0.05) and ge(large, i, 0.03),
        "flow_not_decelerating": lambda i: ge(flow, i, 0.05) and (value(flow, i) is not None and value(prior_flow, i) is not None and value(flow, i) >= value(prior_flow, i)),
        "strong_cross_asset_confirmation": lambda i: ge(flow, i, 0.05) and ge(peer, i, 0.005),
        "strong_flow_non_exhaustion": lambda i: ge(flow, i, 0.05) and (lt(close_location, i, 0.85) or ge(upper_wick, i, 0.15)),
    }


def _path_label(h24: float, h48: float) -> str:
    if h24 > 0 and h48 > 0:
        return "fast_win"
    if h24 <= 0 and h48 > 0:
        return "late_win"
    if h24 > 0 and h48 <= 0:
        return "giveback"
    return "failure"


def _load_rows(scope_days: int) -> list[dict[str, Any]]:
    frames, eligible, *_ = _prepare(side="LONG", scope_days=scope_days)
    by_horizon: dict[int, dict[tuple[str, str, str], dict[str, Any]]] = {}
    for horizon in (24, 48):
        rows: list[dict[str, Any]] = []
        for symbol, frame in frames.items():
            rows.extend(
                replay_events(
                    frame,
                    eligible[symbol],
                    side="LONG",
                    profile=_profile(horizon),
                    exit_spec=ExitSpec(f"fixed_{horizon}", horizon),
                    latency_bars=LATENCY,
                    timeframe="1h",
                )
            )
        by_horizon[horizon] = {_key(row): row for row in rows}
    result: list[dict[str, Any]] = []
    # Rebuild the frame map because _prepare returns it as its first element.
    frames, *_ = _prepare(side="LONG", scope_days=scope_days)
    predicates = {symbol: _gate_predicates(frame) for symbol, frame in frames.items()}
    for key, row48 in by_horizon[48].items():
        row24 = by_horizon[24].get(key)
        if row24 is None:
            continue
        symbol = str(row48["symbol"])
        index = int(row48["signal_index"])
        h24 = float(row24.get("net_return_bps", 0.0))
        h48 = float(row48.get("net_return_bps", 0.0))
        result.append(
            {
                "key": key,
                "symbol": symbol,
                "signal_time": row48["signal_time"],
                "h24_net_return_bps": h24,
                "h48_net_return_bps": h48,
                "path_label": _path_label(h24, h48),
                "gate_decisions": {name: bool(predicate(index)) for name, predicate in predicates[symbol].items()},
            }
        )
    return result


def _paired(rows: list[dict[str, Any]], gate: str) -> dict[str, Any]:
    accepted = [row for row in rows if row["gate_decisions"].get(gate, False)]
    rejected = [row for row in rows if not row["gate_decisions"].get(gate, False)]
    return {
        "baseline_trade_count": len(rows),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted_summary": {
            "trade_count": len(accepted),
            "net_return_bps": float(sum(row["h48_net_return_bps"] for row in accepted)),
            "h24_net_return_bps": float(sum(row["h24_net_return_bps"] for row in accepted)),
            "path_counts": {name: sum(row["path_label"] == name for row in accepted) for name in ("fast_win", "late_win", "giveback", "failure")},
        },
        "rejected_summary": {
            "trade_count": len(rejected),
            "net_return_bps": float(sum(row["h48_net_return_bps"] for row in rejected)),
            "h24_net_return_bps": float(sum(row["h24_net_return_bps"] for row in rejected)),
            "path_counts": {name: sum(row["path_label"] == name for row in rejected) for name in ("fast_win", "late_win", "giveback", "failure")},
        },
        "rejected_winners_bps": float(sum(row["h48_net_return_bps"] for row in rejected if row["h48_net_return_bps"] > 0)),
        "rejected_losers_bps": float(sum(row["h48_net_return_bps"] for row in rejected if row["h48_net_return_bps"] <= 0)),
    }


def _soft_weight(rows: list[dict[str, Any]], gate: str, rejected_weight: float) -> dict[str, Any]:
    """Scale rejected baseline trades instead of deleting them.

    This is a sizing diagnostic, not a leverage recommendation.  The same
    baseline keys are retained, so the result shows whether a softer risk
    allocation preserves profitable trades while reducing the rejected group's
    loss contribution.
    """
    total = float(sum(row["h48_net_return_bps"] for row in rows))
    rejected = [row for row in rows if not row["gate_decisions"].get(gate, False)]
    rejected_net = float(sum(row["h48_net_return_bps"] for row in rejected))
    weighted_values = [
        float(row["h48_net_return_bps"])
        if row["gate_decisions"].get(gate, False)
        else float(row["h48_net_return_bps"]) * rejected_weight
        for row in sorted(rows, key=lambda item: (str(item["signal_time"]), str(item["symbol"])))
    ]
    weighted = float(sum(weighted_values))
    positive = [value for value in weighted_values if value > 0.0]
    negative = [value for value in weighted_values if value <= 0.0]
    gross_profit = float(sum(positive))
    gross_loss = abs(float(sum(negative)))
    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for value in weighted_values:
        equity += value
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    weighted_h24 = float(sum(row["h24_net_return_bps"] for row in rows if row["gate_decisions"].get(gate, False))) + rejected_weight * float(sum(row["h24_net_return_bps"] for row in rejected))
    return {
        "rejected_weight": float(rejected_weight),
        "weighted_h48_net_return_bps": weighted,
        "weighted_h24_net_return_bps": weighted_h24,
        "delta_vs_baseline_h48_bps": weighted - total,
        "weighted_pf": (gross_profit / gross_loss) if gross_loss else None,
        "weighted_max_dd_bps": max_dd,
        "weighted_positive_count": len(positive),
        "weighted_negative_count": len(negative),
        "rejected_unscaled_net_bps": rejected_net,
        "rejected_winners_unscaled_bps": float(sum(row["h48_net_return_bps"] for row in rejected if row["h48_net_return_bps"] > 0)),
        "rejected_losers_unscaled_bps": float(sum(row["h48_net_return_bps"] for row in rejected if row["h48_net_return_bps"] <= 0)),
        "interpretation": "Only the rejected baseline trades are scaled; accepted trades remain at 1.0. This preserves the full signal universe and is not a hard entry veto.",
    }


def run(*, scope_days: int = 730) -> dict[str, Any]:
    rows = _load_rows(scope_days)
    gates = list(next(iter(rows))["gate_decisions"].keys()) if rows else []
    soft_cross_asset = {
        str(weight): _soft_weight(rows, "strong_cross_asset_confirmation", weight)
        for weight in (0.25, 0.50, 0.75)
    } if rows else {}
    return {
        "schema_version": "long_gate_paired_attribution_v1",
        "report": "LONG_GATE_PAIRED_ATTRIBUTION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope_days": int(scope_days),
        "baseline": {
            "trade_count": len(rows),
            "net_return_bps": float(sum(row["h48_net_return_bps"] for row in rows)),
            "h24_net_return_bps": float(sum(row["h24_net_return_bps"] for row in rows)),
        },
        "paired_gates": {gate: _paired(rows, gate) for gate in gates},
        "soft_weight_scenarios": {
            "gate": "strong_cross_asset_confirmation",
            "rejected_trade_weights": soft_cross_asset,
            "selection": "pre_registered_sensitivity_not_parameter_optimization",
        },
        "interpretation": "Paired on the exact baseline signal keys. Rejected net is the profit/loss removed by the gate; positive rejected net means the gate discarded profitable baseline trades. This is attribution only and does not create a candidate.",
        "report_hash": canonical_hash({"scope_days": scope_days, "rows": rows}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_gate_paired_attribution_730d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | n={report['baseline']['trade_count']} net={report['baseline']['net_return_bps']:.1f}")
    for name, item in report["paired_gates"].items():
        print(f"{name} | accepted={item['accepted_count']} rejected={item['rejected_count']} rejected_net={item['rejected_summary']['net_return_bps']:.1f} rejected_winners={item['rejected_winners_bps']:.1f} rejected_losers={item['rejected_losers_bps']:.1f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
