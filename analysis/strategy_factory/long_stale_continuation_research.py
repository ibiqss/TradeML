# -*- coding: utf-8 -*-
"""Research a causal stale/failed-continuation exit on the frozen LONG set.

The entry signals are unchanged.  Every variant uses a 700 price-bps hard
stop and optionally exits after a minimum age when the running MFE has not
made a new high for ``stale_high_bars`` and the closed-candle giveback is at
least the configured fraction while price is at/below the configured floor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import ExecutionProfile, canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows  # noqa: E402


HORIZON = 48
LATENCY = 2
STRESS_BPS = 30.0
HARD_STOP_BPS = 700.0


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_stale_continuation_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=LATENCY,
    )


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (str(row.get("symbol", "")), str(row["signal_time"]), str(row["entry_time"]))


def _pair_delta(base: list[dict[str, Any]], variant: list[dict[str, Any]]) -> dict[str, Any]:
    base_by_key = {_key(row): row for row in base}
    variant_by_key = {_key(row): row for row in variant}
    common = sorted(set(base_by_key).intersection(variant_by_key))
    deltas = []
    for key in common:
        b = float(base_by_key[key].get("net_return_bps", 0.0))
        v = float(variant_by_key[key].get("net_return_bps", 0.0))
        deltas.append((key, b, v, v - b))
    losses = [item for item in deltas if item[1] <= 0]
    winners = [item for item in deltas if item[1] > 0]
    return {
        "common_trade_count": len(common),
        "delta_net_bps": float(sum(item[3] for item in deltas)),
        "baseline_loss_delta_bps": float(sum(item[3] for item in losses)),
        "baseline_winner_delta_bps": float(sum(item[3] for item in winners)),
        "baseline_losses_improved": sum(item[3] > 0 for item in losses),
        "baseline_losses_worsened": sum(item[3] < 0 for item in losses),
        "baseline_winners_cut": sum(item[3] < 0 for item in winners),
        "baseline_winners_improved": sum(item[3] > 0 for item in winners),
        "variant_positive_from_baseline_loss": sum(item[1] <= 0 and item[2] > 0 for item in deltas),
        "variant_negative_from_baseline_winner": sum(item[1] > 0 and item[2] <= 0 for item in deltas),
    }


def _spec(name: str, *, min_age: int | None = None, stale_bars: int | None = None, giveback: float | None = None) -> ExitSpec:
    return ExitSpec(
        name,
        HORIZON,
        hard_stop_bps=HARD_STOP_BPS,
        stale_high_min_age_bars=min_age,
        stale_high_bars=stale_bars,
        stale_high_giveback_fraction=giveback,
        stale_high_exit_floor_bps=0.0,
    )


def _grid() -> list[tuple[str, str, ExitSpec]]:
    items: list[tuple[str, str, ExitSpec]] = [
        ("fixed_48_control", "frozen baseline; no protective exit", ExitSpec("fixed_48", HORIZON)),
        ("hard_sl_700", "700 price-bps hard stop only", _spec("hard_sl_700")),
        (
            "stale_age12_bars8_gb75",
            "700 hard stop; age >=12, no new high for 8 bars, 75% giveback, close <=0",
            _spec("stale_age12_bars8_gb75", min_age=12, stale_bars=8, giveback=0.75),
        ),
    ]
    for min_age in (8, 12, 18):
        for stale_bars in (6, 8, 12):
            for giveback in (0.60, 0.70, 0.80):
                name = f"stale_age{min_age}_bars{stale_bars}_gb{int(giveback * 100)}"
                description = f"700 hard stop; age >={min_age}, stale {stale_bars} bars, giveback >={giveback:.0%}, close <=0"
                item = (name, description, _spec(name, min_age=min_age, stale_bars=stale_bars, giveback=giveback))
                if name not in {row[0] for row in items}:
                    items.append(item)
    return items


def _replay(frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], exit_spec: ExitSpec, *, scenario: str = "base") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        replayed = replay_events(
            frame,
            eligible[symbol],
            side="LONG",
            profile=_profile(),
            exit_spec=exit_spec,
            latency_bars=LATENCY,
            scenario=scenario,
            stress_bps_override=STRESS_BPS if scenario == "stress" else None,
            timeframe="1h",
        )
        for row in replayed:
            row["symbol"] = symbol
        rows.extend(replayed)
    rows.sort(key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
    return rows


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def run(*, scope_days: int = 730, raw_export_dir: Path | None = None) -> dict[str, Any]:
    frames, eligible, *_ = _prepare(side="LONG", scope_days=scope_days)
    grid = _grid()
    replayed = {name: _replay(frames, eligible, spec) for name, _, spec in grid}
    baseline = replayed["fixed_48_control"]
    end = max(pd.Timestamp(row["signal_time"]) for row in baseline) if baseline else pd.Timestamp.utcnow()
    results: list[dict[str, Any]] = []
    for name, description, spec in grid:
        rows = replayed[name]
        stress_rows = _replay(frames, eligible, spec, scenario="stress")
        exit_counts = pd.Series([str(row.get("exit_reason", "UNKNOWN")) for row in rows]).value_counts().to_dict()
        result: dict[str, Any] = {
            "name": name,
            "description": description,
            "exit_spec": spec.to_dict(),
            "full": summarize_rows(rows),
            "recent_120d": summarize_rows(_period(rows, end, 120)),
            "holdout_219d": summarize_rows(_period(rows, end, 219)),
            "stress_30bps": summarize_rows(stress_rows),
            "exit_reason_counts": exit_counts,
            "stale_exit_count": int(exit_counts.get("STALE_CONTINUATION", 0)),
            "hard_stop_count": int(exit_counts.get("STOP", 0)),
            "paired_vs_fixed_control": _pair_delta(baseline, rows),
        }
        if raw_export_dir is not None:
            raw_export_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(raw_export_dir / f"{name}__trades.csv", index=False)
            pd.DataFrame(stress_rows).to_csv(raw_export_dir / f"{name}__stress_trades.csv", index=False)
            result["artifacts"] = {
                "base_csv": str((raw_export_dir / f"{name}__trades.csv").as_posix()),
                "stress_csv": str((raw_export_dir / f"{name}__stress_trades.csv").as_posix()),
            }
        results.append(result)
    return {
        "schema_version": "long_stale_continuation_research_v1",
        "report": "LONG_STALE_CONTINUATION_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "timeframe": "1h", "horizon_bars": HORIZON, "entry_latency_bars": LATENCY},
        "execution_contract": {
            "profile_id": _profile().profile_id,
            "leverage": 10.0,
            "round_trip_cost_bps": 20.0,
            "stress_bps": STRESS_BPS,
            "same_frozen_signal_indices": True,
            "stale_condition_on_closed_candle": True,
            "stale_exit_fill": "next_open_when_available",
            "hard_stop_units": "unlevered_price_bps",
        },
        "signal_universe": {"symbols": ["BTC", "ETH", "SOL"], "eligible_trade_count": len(baseline), "same_baseline_indices_for_all_protections": True},
        "grid": [{"name": name, "description": description, "exit_spec": spec.to_dict()} for name, description, spec in grid],
        "results": results,
        "interpretation": "The stale-high condition uses only running MFE and closed-candle state known by that bar; it is not the final time_to_mfe diagnostic. A positive paired delta means the exit improved the same frozen trade.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_stale_continuation_research_730d_20260827.json")
    parser.add_argument("--raw-export-dir", default="analysis/reports/raw_trades/long_stale_continuation_730d_20260827")
    args = parser.parse_args()
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    export_dir = Path(args.raw_export_dir)
    if not export_dir.is_absolute():
        export_dir = ROOT / export_dir
    report = run(scope_days=max(60, int(args.scope_days)), raw_export_dir=export_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | baseline_n={report['signal_universe']['eligible_trade_count']}")
    for item in sorted(report["results"], key=lambda row: float(row["full"]["net_return_bps"]), reverse=True):
        full = item["full"]
        pair = item["paired_vs_fixed_control"]
        print(
            f"{item['name']} | net={full['net_return_bps']:.1f} pf={full['pf'] or 0:.3f} "
            f"dd={full['max_dd_bps']:.1f} stale={item['stale_exit_count']} "
            f"delta={pair['delta_net_bps']:.1f} winner_cuts={pair['baseline_winners_cut']}"
        )
    print(f"Saved: {output}")
    print(f"Raw trades: {export_dir}")


if __name__ == "__main__":
    main()
