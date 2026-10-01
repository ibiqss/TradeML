# -*- coding: utf-8 -*-
"""Research a causal MFE stop ladder for the frozen classic LONG signals.

The experiment keeps the signal universe, entry latency and 48-bar horizon
identical across all variants.  It compares:

* the frozen fixed-horizon control;
* a -700 price-bps hard stop;
* a four-rung MFE-to-stop ladder;
* the same ladder with a one-rung tightening after eight bars without a new
  running-MFE high.

All stop updates happen after the current closed candle is tested and are
effective on the following bar.  This is a research-only report and never
creates a candidate, bundle or live configuration.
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
MFE_STEPS: tuple[tuple[float, float], ...] = (
    (200.0, -300.0),
    (300.0, -100.0),
    (400.0, 50.0),
    (600.0, 150.0),
)


PROTECTIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "fixed_48_control",
        "description": "frozen baseline; no protective exit",
        "exit_spec": ExitSpec("fixed_48", HORIZON),
    },
    {
        "name": "hard_sl_700",
        "description": "-700 price-bps hard stop only",
        "exit_spec": ExitSpec("hard_sl_700", HORIZON, hard_stop_bps=700.0),
    },
    {
        "name": "mfe_step_sl",
        "description": "-700 base; MFE ladder +200->-300, +300->-100, +400->+50, +600->+150",
        "exit_spec": ExitSpec(
            "mfe_step_sl",
            HORIZON,
            hard_stop_bps=700.0,
            mfe_stop_steps=MFE_STEPS,
        ),
    },
    {
        "name": "mfe_step_sl_age6",
        "description": "MFE ladder only when each rung is first reached by age <=6 bars",
        "exit_spec": ExitSpec(
            "mfe_step_sl_age6",
            HORIZON,
            hard_stop_bps=700.0,
            mfe_stop_steps=MFE_STEPS,
            mfe_step_max_trigger_age_bars=6,
        ),
    },
    {
        "name": "mfe_step_sl_age8",
        "description": "MFE ladder only when each rung is first reached by age <=8 bars",
        "exit_spec": ExitSpec(
            "mfe_step_sl_age8",
            HORIZON,
            hard_stop_bps=700.0,
            mfe_stop_steps=MFE_STEPS,
            mfe_step_max_trigger_age_bars=8,
        ),
    },
    {
        "name": "mfe_step_sl_age10",
        "description": "MFE ladder only when each rung is first reached by age <=10 bars",
        "exit_spec": ExitSpec(
            "mfe_step_sl_age10",
            HORIZON,
            hard_stop_bps=700.0,
            mfe_stop_steps=MFE_STEPS,
            mfe_step_max_trigger_age_bars=10,
        ),
    },
    {
        "name": "mfe_step_sl_stale8",
        "description": "MFE ladder plus one-rung tighten after 8 bars without a new high",
        "exit_spec": ExitSpec(
            "mfe_step_sl_stale8",
            HORIZON,
            hard_stop_bps=700.0,
            mfe_stop_steps=MFE_STEPS,
            stale_high_tighten_bars=8,
        ),
    },
)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_dynamic_sl_v1",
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
    replayed: dict[str, list[dict[str, Any]]] = {
        item["name"]: _replay(frames, eligible, item["exit_spec"]) for item in PROTECTIONS
    }
    baseline = replayed["fixed_48_control"]
    end = max(pd.Timestamp(row["signal_time"]) for row in baseline) if baseline else pd.Timestamp.utcnow()
    results: list[dict[str, Any]] = []
    for item in PROTECTIONS:
        name = str(item["name"])
        rows = replayed[name]
        stress_rows = _replay(frames, eligible, item["exit_spec"], scenario="stress")
        exits = pd.Series([str(row.get("exit_reason", "UNKNOWN")) for row in rows]).value_counts().to_dict()
        protection_reasons = {"STOP", "MFE_STEP", "STALE_TIGHTEN", "BREAK_EVEN", "PROFIT_LOCK"}
        protection_rows = [row for row in rows if str(row.get("exit_reason", "")) in protection_reasons]
        stale_observed_rows = [row for row in rows if bool(row.get("stale_tighten_applied"))]
        stale_rows = [row for row in rows if bool(row.get("stale_tighten_moved"))]
        results.append(
            {
                "name": name,
                "description": item["description"],
                "exit_spec": item["exit_spec"].to_dict(),
                "full": summarize_rows(rows),
                "recent_120d": summarize_rows(_period(rows, end, 120)),
                "holdout_219d": summarize_rows(_period(rows, end, 219)),
                "stress_30bps": summarize_rows(stress_rows),
                "exit_reason_counts": exits,
                "protection_event_count": len(protection_rows),
                "protection_event_net_bps": float(sum(float(row.get("net_return_bps", 0.0)) for row in protection_rows)),
                "stale_tighten_trade_count": len(stale_rows),
                "stale_condition_observed_count": len(stale_observed_rows),
                "paired_vs_fixed_control": _pair_delta(baseline, rows),
                "artifacts": {},
            }
        )
        if raw_export_dir is not None:
            raw_export_dir.mkdir(parents=True, exist_ok=True)
            base_path = raw_export_dir / f"{name}__trades.csv"
            stress_path = raw_export_dir / f"{name}__stress_trades.csv"
            pd.DataFrame(rows).to_csv(base_path, index=False)
            pd.DataFrame(stress_rows).to_csv(stress_path, index=False)
            results[-1]["artifacts"] = {"base_csv": str(base_path.as_posix()), "stress_csv": str(stress_path.as_posix())}
    return {
        "schema_version": "long_dynamic_sl_research_v1",
        "report": "LONG_DYNAMIC_SL_RESEARCH",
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
            "stop_units": "signed_unlevered_price_bps",
            "mfe_stop_steps": [list(step) for step in MFE_STEPS],
        },
        "signal_universe": {"symbols": ["BTC", "ETH", "SOL"], "eligible_trade_count": len(baseline), "same_baseline_indices_for_all_protections": True},
        "results": results,
        "interpretation": "MFE steps and stale tightening use only closed-candle running MFE. Positive paired delta means the same frozen trade improved; MFE is not treated as realized profit.",
        "report_hash": canonical_hash({"scope_days": scope_days, "results": results}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_dynamic_sl_research_730d_20260827.json")
    parser.add_argument("--raw-export-dir", default="analysis/reports/raw_trades/long_dynamic_sl_730d_20260827")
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
            f"protection={item['protection_event_count']} stale={item['stale_tighten_trade_count']} "
            f"paired_delta={pair['delta_net_bps']:.1f}"
        )
    print(f"Saved: {output}")
    print(f"Raw trades: {export_dir}")


if __name__ == "__main__":
    main()
