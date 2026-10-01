# -*- coding: utf-8 -*-
"""Causal exit-profile replay for the shared 1h price-action states.

The earlier path study showed that breakout and pullback signals can have
large MFE while their fixed-time close is weak.  This lab tests a small,
pre-registered exit set against the same causal entries.  It is specifically
an exit/timing study, not a parameter optimizer and not a promotion path.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:  # pragma: no cover - CLI path bootstrap
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis.pipeline_contracts import ExecutionProfile
from analysis.strategy_factory.alpha_features import build_cross_asset_frames
from analysis.strategy_factory.research_experiment import ExitSpec, replay_events, summarize_rows
from analysis.strategy_factory.research_window import PRIMARY_LOOKBACK_DAYS, resolve_research_window


SYMBOLS = ("BTC", "ETH", "SOL")
HORIZON = 24
STRESS_EXTRA_BPS = 10.0


EXIT_PROFILES = (
    ExitSpec("fixed_24h", horizon_bars=HORIZON),
    ExitSpec("atr2_target1_24h", horizon_bars=HORIZON, stop_atr_mult=2.0, target_rr=1.0),
    ExitSpec("atr2_target1p5_24h", horizon_bars=HORIZON, stop_atr_mult=2.0, target_rr=1.5),
    ExitSpec("atr1p5_target1_24h", horizon_bars=HORIZON, stop_atr_mult=1.5, target_rr=1.0),
    ExitSpec("atr2_breakeven_trail_24h", horizon_bars=HORIZON, stop_atr_mult=2.0, break_even_rr=1.0, trailing_activation_rr=1.5, trailing_atr_mult=1.5),
    ExitSpec("atr2_retrace50_24h", horizon_bars=HORIZON, stop_atr_mult=2.0, retrace_fraction=0.50),
)


SIGNAL_SPECS = (
    ("long_breakout", "ENTER_LONG_BREAKOUT", "LONG"),
    ("short_breakout", "ENTER_SHORT_BREAKOUT", "SHORT"),
    ("long_pullback", "ENTER_LONG_PULLBACK", "LONG"),
    ("short_pullback", "ENTER_SHORT_PULLBACK", "SHORT"),
    ("failed_down_reclaim", "FAILED_DOWN_BREAKOUT", "LONG"),
    ("failed_up_rejection", "FAILED_UP_BREAKOUT", "SHORT"),
)


def _non_overlapping_positions(frame: pd.DataFrame, positions: np.ndarray, horizon: int) -> list[int]:
    kept: list[int] = []
    last_exit = -1
    for position in positions:
        position = int(position)
        if position <= last_exit or position + 1 + horizon - 1 >= len(frame):
            continue
        kept.append(position)
        last_exit = position + horizon
    return kept


def _period(rows: list[dict[str, Any]], start: pd.Timestamp, end: pd.Timestamp) -> list[dict[str, Any]]:
    start_utc = pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).tz_convert("UTC")
    end_utc = pd.Timestamp(end).tz_localize("UTC") if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).tz_convert("UTC")
    return [
        row
        for row in rows
        if start_utc <= pd.Timestamp(row["signal_time"]).tz_convert("UTC") <= end_utc
    ]


def _replay(frame: pd.DataFrame, positions: list[int], side: str, exit_spec: ExitSpec, *, stress: bool = False, latency: int = 0) -> list[dict[str, Any]]:
    profile = ExecutionProfile(
        profile_id="price_action_exit_research_v1",
        timeframe="1h",
        horizon_bars=exit_spec.horizon_bars,
        fee_bps_per_side=5.0,
        slippage_bps_per_side=5.0,
        entry_latency_bars=latency,
    )
    rows = replay_events(
        frame,
        positions,
        side=side,
        profile=profile,
        exit_spec=exit_spec,
        latency_bars=latency,
        scenario="stress" if stress else "base",
        stress_bps_override=STRESS_EXTRA_BPS if stress else None,
        timeframe="1h",
    )
    for row in rows:
        row["symbol"] = str(frame.attrs.get("symbol", "UNKNOWN"))
    return rows


def _score(frame: pd.DataFrame, action: str, side: str, exit_spec: ExitSpec, *, random_runs: int = 50) -> dict[str, Any]:
    action_mask = frame.get("action", pd.Series("NEUTRAL", index=frame.index)).eq(action)
    positions = _non_overlapping_positions(frame, np.flatnonzero(action_mask.to_numpy()), exit_spec.horizon_bars)
    rows = _replay(frame, positions, side, exit_spec)
    stressed = _replay(frame, positions, side, exit_spec, stress=True)
    end = pd.Timestamp(frame.index.max())
    split_1 = pd.Timestamp(frame.index[int(len(frame) * 0.60)])
    split_2 = pd.Timestamp(frame.index[int(len(frame) * 0.80)])
    signal_start = pd.Timestamp(frame.index[0])
    splits = {"train_60": summarize_rows(_period(rows, signal_start, split_1 - pd.Timedelta(seconds=1))), "validation_20": summarize_rows(_period(rows, split_1, split_2 - pd.Timedelta(seconds=1))), "holdout_20": summarize_rows(_period(rows, split_2, end))}
    recent = summarize_rows(_period(rows, end - pd.Timedelta(days=120), end))
    stress_summary = summarize_rows(stressed)
    latency_controls: dict[str, Any] = {}
    for latency in (0, 1, 2, 4):
        latency_rows = _replay(frame, positions, side, exit_spec, latency=latency)
        latency_controls[str(latency)] = summarize_rows(latency_rows)
    random_summaries: list[float] = []
    eligible = np.flatnonzero((~frame.index.to_series().isna()).to_numpy())
    if random_runs > 0 and len(positions) > 1 and len(eligible) > len(positions):
        rng = np.random.default_rng(20260823)
        for _ in range(random_runs):
            sample = sorted(int(v) for v in rng.choice(eligible[:-HORIZON], size=len(positions), replace=False))
            sample = _non_overlapping_positions(frame, np.asarray(sample), exit_spec.horizon_bars)
            random_rows = _replay(frame, sample, side, exit_spec)
            random_summaries.append(float(summarize_rows(random_rows)["net_return_bps"]))
    full = summarize_rows(rows)
    return {
        "signal_events": int(len(positions)),
        "metrics": full,
        "recent_120d": recent,
        "chronological_splits": splits,
        "stress": stress_summary,
        "latency_controls": latency_controls,
        "random_control_p90_bps": float(np.quantile(random_summaries, 0.90)) if random_summaries else None,
        "random_control_runs": len(random_summaries),
        "exit_profile": exit_spec.to_dict(),
    }


def run_lab(*, symbols: tuple[str, ...] = SYMBOLS, data_dir: str | Path = "data/historical", micro_dir: str | Path = "data/microstructure", futures_dir: str | Path = "data/futures_context", random_runs: int = 50, start: str | None = None, end: str | None = None, lookback_days: int | None = PRIMARY_LOOKBACK_DAYS) -> dict[str, Any]:
    raw = build_cross_asset_frames(symbols, timeframe="1h", data_dir=data_dir, micro_dir=micro_dir, futures_dir=futures_dir)
    frames, window = resolve_research_window(raw, start=start, end=end, lookback_days=lookback_days)
    reports: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame = frame.copy()
        frame.attrs["symbol"] = symbol
        frame.attrs["timeframe"] = "1h"
        for signal_id, action, side in SIGNAL_SPECS:
            for exit_spec in EXIT_PROFILES:
                result = _score(frame, action, side, exit_spec, random_runs=random_runs)
                result.update({"symbol": symbol, "signal": signal_id, "action": action, "side": side, "timeframe": "1h", "exit_profile_id": exit_spec.name})
                reports.append(result)
    rankings: list[dict[str, Any]] = []
    for signal_id, action, side in SIGNAL_SPECS:
        for exit_spec in EXIT_PROFILES:
            rows = [r for r in reports if r["signal"] == signal_id and r["exit_profile_id"] == exit_spec.name]
            timing_passes: list[bool] = []
            for report in rows:
                controls = report.get("latency_controls", {})
                nonzero = [
                    float(value.get("net_return_bps") or -np.inf)
                    for key, value in controls.items()
                    if key != "0" and isinstance(value, dict)
                ]
                zero = float(controls.get("0", {}).get("net_return_bps") or -np.inf) if isinstance(controls.get("0"), dict) else -np.inf
                timing_passes.append(not nonzero or zero >= max(nonzero))
            rankings.append({
                "signal": signal_id,
                "side": side,
                "exit_profile_id": exit_spec.name,
                "symbol_count": len(rows),
                "trades": sum(int(r["metrics"].get("trade_count") or 0) for r in rows),
                "full_net_bps": sum(float(r["metrics"].get("net_return_bps") or 0.0) for r in rows),
                "holdout_positive_symbols": sum(float(r["chronological_splits"]["holdout_20"].get("net_return_bps") or 0.0) > 0 for r in rows),
                "recent_positive_symbols": sum(float(r["recent_120d"].get("net_return_bps") or 0.0) > 0 for r in rows),
                "stress_positive_symbols": sum(float(r["stress"].get("net_return_bps") or 0.0) > 0 for r in rows),
                "latency_zero_beats_all_controls": bool(timing_passes) and all(timing_passes),
                "research_lead": False,
            })
    for row in rankings:
        row["research_lead"] = bool(row["symbol_count"] == len(symbols) and row["trades"] >= 80 and row["holdout_positive_symbols"] >= 2 and row["recent_positive_symbols"] >= 2 and row["stress_positive_symbols"] >= 2 and row["latency_zero_beats_all_controls"])
    return {"schema_version": "price_action_exit_lab_1h_v1", "report": "causal_price_action_exit_profile_research", "research_only": True, "live_promotion": False, "strategy_candidate_generation": False, "symbols": list(symbols), "timeframe": "1h", "date_window": window, "primary_window_policy": "latest_common_1h_window_default_730_days", "causal_policy": "closed_candle_action_next_open_explicit_exit_replay", "cost_model": {"base_round_trip_bps": 20.0, "stress_round_trip_bps": 30.0}, "signal_specs": [{"id": item[0], "action": item[1], "side": item[2]} for item in SIGNAL_SPECS], "exit_profiles": [item.to_dict() for item in EXIT_PROFILES], "reports": reports, "rankings": rankings, "promotion_status": "NO_PROMOTION_RESEARCH_ONLY"}


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default="analysis/reports/price_action_exit_lab_1h_730d_v1.json")
    parser.add_argument("--random-runs", type=int, default=50)
    parser.add_argument("--lookback-days", type=int, default=PRIMARY_LOOKBACK_DAYS)
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    report = run_lab(random_runs=args.random_runs, start=args.start, end=args.end, lookback_days=args.lookback_days)
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {path} | reports={len(report['reports'])}")
    for row in sorted(report["rankings"], key=lambda item: (item["research_lead"], item["stress_positive_symbols"], item["holdout_positive_symbols"], item["full_net_bps"]), reverse=True)[:20]:
        print(f"{row['signal']} {row['exit_profile_id']} | n={row['trades']} full={row['full_net_bps']:.1f} holdout={row['holdout_positive_symbols']}/{row['symbol_count']} recent={row['recent_positive_symbols']}/{row['symbol_count']} stress={row['stress_positive_symbols']}/{row['symbol_count']} timing={row['latency_zero_beats_all_controls']} lead={row['research_lead']}")


if __name__ == "__main__":
    main()
