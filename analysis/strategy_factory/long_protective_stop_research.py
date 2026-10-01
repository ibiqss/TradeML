# -*- coding: utf-8 -*-
"""Paired protective-stop research for the frozen LONG signal set.

The baseline signal indices never change.  Only the causal protective exit is
changed, so the report separates genuine loss protection from the cost of
cutting winners early.  It is research-only and cannot create a candidate or
shadow bundle.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 48
LATENCY = 2


@dataclass(frozen=True)
class Protection:
    name: str
    exit_spec: ExitSpec
    description: str


PROTECTIONS = (
    Protection("fixed_48_control", ExitSpec("fixed_48", HORIZON), "no protective stop; frozen baseline"),
    Protection("atr_075", ExitSpec("atr_075", HORIZON, stop_atr_mult=0.75), "initial stop at 0.75 ATR from entry"),
    Protection("atr_100", ExitSpec("atr_100", HORIZON, stop_atr_mult=1.0), "initial stop at 1.00 ATR from entry"),
    Protection("atr_125", ExitSpec("atr_125", HORIZON, stop_atr_mult=1.25), "initial stop at 1.25 ATR from entry"),
    Protection("atr_150", ExitSpec("atr_150", HORIZON, stop_atr_mult=1.50), "initial stop at 1.50 ATR from entry"),
    Protection("atr_125_break_even", ExitSpec("atr_125_break_even", HORIZON, stop_atr_mult=1.25, break_even_rr=1.0), "1.25 ATR initial stop, move to break-even after 1R"),
    Protection("atr_150_break_even", ExitSpec("atr_150_break_even", HORIZON, stop_atr_mult=1.50, break_even_rr=1.0), "1.50 ATR initial stop, move to break-even after 1R"),
)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_protection_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=LATENCY,
    )


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return summarize_rows(rows)


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _pair_delta(base: list[dict[str, Any]], variant: list[dict[str, Any]]) -> dict[str, Any]:
    base_by_key = {(str(row["symbol"]), str(row["signal_time"]), str(row["entry_time"])): row for row in base}
    variant_by_key = {(str(row["symbol"]), str(row["signal_time"]), str(row["entry_time"])): row for row in variant}
    common = sorted(set(base_by_key).intersection(variant_by_key))
    delta = []
    for key in common:
        b = float(base_by_key[key].get("net_return_bps", 0.0))
        v = float(variant_by_key[key].get("net_return_bps", 0.0))
        delta.append((key, b, v, v - b))
    base_winners = [item for item in delta if item[1] > 0]
    base_losses = [item for item in delta if item[1] <= 0]
    return {
        "common_trade_count": len(common),
        "delta_net_bps": float(sum(item[3] for item in delta)),
        "baseline_loss_delta_bps": float(sum(item[3] for item in base_losses)),
        "baseline_winner_delta_bps": float(sum(item[3] for item in base_winners)),
        "baseline_losses_improved": sum(item[3] > 0 for item in base_losses),
        "baseline_losses_worsened": sum(item[3] < 0 for item in base_losses),
        "baseline_winners_cut": sum(item[3] < 0 for item in base_winners),
        "baseline_winners_improved": sum(item[3] > 0 for item in base_winners),
        "variant_positive_from_baseline_loss": sum(item[1] <= 0 and item[2] > 0 for item in delta),
        "variant_negative_from_baseline_winner": sum(item[1] > 0 and item[2] <= 0 for item in delta),
    }


def _replay(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], protection: Protection, *, scenario: str = "base") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        replayed = replay_events(
            frame,
            eligible[symbol],
            side="LONG",
            profile=_profile(),
            exit_spec=protection.exit_spec,
            latency_bars=LATENCY,
            scenario=scenario,
            stress_bps_override=30.0 if scenario == "stress" else None,
            timeframe="1h",
        )
        for row in replayed:
            row["symbol"] = symbol
        rows.extend(replayed)
    rows.sort(key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
    return rows


def run(*, scope_days: int = 730) -> dict[str, Any]:
    frames, eligible, *_ = _prepare(side="LONG", scope_days=scope_days)
    base = _replay(frames, eligible, PROTECTIONS[0])
    end = max(pd.Timestamp(row["signal_time"]) for row in base) if base else pd.Timestamp.utcnow()
    results: list[dict[str, Any]] = []
    for protection in PROTECTIONS:
        rows = _replay(frames, eligible, protection)
        stress_rows = _replay(frames, eligible, protection, scenario="stress")
        stop_rows = [row for row in rows if str(row.get("exit_reason", "")).startswith(("STOP", "BREAK_EVEN"))]
        results.append(
            {
                "protection": protection.name,
                "description": protection.description,
                "exit_spec": protection.exit_spec.to_dict(),
                "full": _summary(rows),
                "recent_120d": _summary(_period(rows, end, 120)),
                "holdout": _summary(_period(rows, end, 54)),
                "stress_30bps": _summary(stress_rows),
                "exit_reason_counts": pd.Series([str(row.get("exit_reason", "UNKNOWN")) for row in rows]).value_counts().to_dict(),
                "stop_event_count": len(stop_rows),
                "stop_event_net_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in stop_rows)),
                "paired_vs_fixed_control": _pair_delta(base, rows),
            }
        )
    return {
        "schema_version": "long_protective_stop_research_v1",
        "report": "LONG_PROTECTIVE_STOP_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "timeframe": "1h", "horizon_bars": HORIZON, "entry_latency_bars": LATENCY},
        "execution_contract": {"profile_id": _profile().profile_id, "leverage": 10.0, "base_and_stress_separate": True, "raw_alpha_is_unlevered": True},
        "signal_universe": {"symbols": list(SYMBOLS), "eligible_trade_count": len(base), "same_baseline_indices_for_all_protections": True},
        "protections": [{"name": item.name, "description": item.description, "exit_spec": item.exit_spec.to_dict()} for item in PROTECTIONS],
        "results": results,
        "interpretation": "Protective exits are evaluated on the exact frozen LONG signal keys. A positive paired delta means the protection improved that same trade; a negative winner delta means it cut a profitable baseline trade. This is not a live stop recommendation.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_protective_stop_research_730d_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)))
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | baseline_n={report['signal_universe']['eligible_trade_count']}")
    for item in report["results"]:
        full = item["full"]
        pair = item["paired_vs_fixed_control"]
        print(f"{item['protection']} | n={full['trade_count']} net={full['net_return_bps']:.1f} pf={full['pf'] or 0:.3f} dd={full['max_dd_bps']:.1f} stop_events={item['stop_event_count']} paired_delta={pair['delta_net_bps']:.1f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
