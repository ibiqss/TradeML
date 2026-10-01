# -*- coding: utf-8 -*-
"""Research the fixed-bps profit-protection proposal on the frozen LONG set.

The signal indices are frozen and identical for every row.  Only the causal
exit state machine changes:

* ``fixed_48``: the current 48-bar control;
* ``hard_sl_700``: a 700 price-bps hard stop;
* ``hard_sl_700_be150``: the stop moves to entry after +150 price bps;
* ``hard_sl_700_be150_lock200_50``: after +200 price bps the stop locks +50
  price bps.

Protection updates happen after the current candle's stop test and become
effective on the next candle.  This avoids using the remainder of a candle
to retroactively activate a stop.  The experiment is research-only and never
creates a candidate or shadow bundle.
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


PROTECTIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "fixed_48_control",
        "description": "frozen baseline; no protective exit",
        "exit_spec": ExitSpec("fixed_48", HORIZON),
    },
    {
        "name": "hard_sl_700",
        "description": "hard stop 700 price bps below entry",
        "exit_spec": ExitSpec("hard_sl_700", HORIZON, hard_stop_bps=700.0),
    },
    {
        "name": "hard_sl_700_be150",
        "description": "700 bps hard stop; move stop to entry after +150 bps MFE",
        "exit_spec": ExitSpec(
            "hard_sl_700_be150",
            HORIZON,
            hard_stop_bps=700.0,
            break_even_trigger_bps=150.0,
        ),
    },
    {
        "name": "hard_sl_700_be150_lock200_50",
        "description": "700 bps hard stop; BE at +150; lock +50 after +200 bps MFE",
        "exit_spec": ExitSpec(
            "hard_sl_700_be150_lock200_50",
            HORIZON,
            hard_stop_bps=700.0,
            break_even_trigger_bps=150.0,
            profit_lock_trigger_bps=200.0,
            profit_lock_bps=50.0,
        ),
    },
)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_profit_protection_v1",
        timeframe="1h",
        horizon_bars=HORIZON,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        leverage=10.0,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=LATENCY,
    )


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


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


def _replay(
    frames: dict[str, pd.DataFrame],
    eligible: dict[str, list[int]],
    exit_spec: ExitSpec,
    *,
    scenario: str = "base",
) -> list[dict[str, Any]]:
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


def run(*, scope_days: int = 730, raw_export_dir: Path | None = None) -> dict[str, Any]:
    frames, eligible, *_ = _prepare(side="LONG", scope_days=scope_days)
    replayed: dict[str, list[dict[str, Any]]] = {}
    for item in PROTECTIONS:
        replayed[item["name"]] = _replay(frames, eligible, item["exit_spec"])
    baseline = replayed["fixed_48_control"]
    end = max(pd.Timestamp(row["signal_time"]) for row in baseline) if baseline else pd.Timestamp.utcnow()
    results: list[dict[str, Any]] = []
    for item in PROTECTIONS:
        name = str(item["name"])
        rows = replayed[name]
        stress_rows = _replay(frames, eligible, item["exit_spec"], scenario="stress")
        exits = pd.Series([str(row.get("exit_reason", "UNKNOWN")) for row in rows]).value_counts().to_dict()
        stop_rows = [row for row in rows if str(row.get("exit_reason", "")).startswith(("STOP", "BREAK_EVEN", "PROFIT_LOCK", "HARD_STOP"))]
        result = {
            "name": name,
            "description": item["description"],
            "exit_spec": item["exit_spec"].to_dict(),
            "full": summarize_rows(rows),
            "recent_120d": summarize_rows(_period(rows, end, 120)),
            "holdout_219d": summarize_rows(_period(rows, end, 219)),
            "stress_30bps": summarize_rows(stress_rows),
            "exit_reason_counts": exits,
            "protection_event_count": len(stop_rows),
            "protection_event_net_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in stop_rows)),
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
        "schema_version": "long_profit_protection_research_v1",
        "report": "LONG_PROFIT_PROTECTION_RESEARCH",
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
            "protection_update_effective_next_bar": True,
            "hard_stop_units": "unlevered_price_bps",
        },
        "signal_universe": {"symbols": ["BTC", "ETH", "SOL"], "eligible_trade_count": len(baseline), "same_baseline_indices_for_all_protections": True},
        "protections": [{"name": item["name"], "description": item["description"], "exit_spec": item["exit_spec"].to_dict()} for item in PROTECTIONS],
        "results": results,
        "interpretation": "A positive paired delta means protection improved the same frozen trade. MFE thresholds are not treated as realized profit; all trigger/stop ordering is resolved by causal candle replay.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_profit_protection_research_730d_20260827.json")
    parser.add_argument("--raw-export-dir", default="analysis/reports/raw_trades/long_profit_protection_730d_20260827")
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
    for item in report["results"]:
        full = item["full"]
        pair = item["paired_vs_fixed_control"]
        print(
            f"{item['name']} | n={full['trade_count']} net={full['net_return_bps']:.1f} "
            f"pf={full['pf'] or 0:.3f} dd={full['max_dd_bps']:.1f} "
            f"events={item['protection_event_count']} paired_delta={pair['delta_net_bps']:.1f}"
        )
    print(f"Saved: {output}")
    print(f"Raw trades: {export_dir}")


if __name__ == "__main__":
    main()
