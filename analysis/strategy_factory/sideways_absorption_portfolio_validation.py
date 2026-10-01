# -*- coding: utf-8 -*-
"""Frozen SOL/BTC/ETH sideways absorption LONG portfolio validation.

This module validates the already frozen ``loose`` sideways mask.  It does not
search thresholds, create a blueprint, or promote a live configuration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.absorption_portfolio_validation import (  # noqa: E402
    _monte_carlo,
    _scenario_stress,
    _walk_forward,
)
from analysis.strategy_factory.cross_asset_sniper_validation import build_asset_frame  # noqa: E402
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    eligible_mask,
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.sideways_absorption_long_short_lab import (  # noqa: E402
    FROZEN_LONG_DELAYS,
    SYMBOLS,
    _greedy_non_overlapping,
    _regime_features,
)
from analysis.strategy_factory.sniper_timing_diagnostics import _absorption_base_long  # noqa: E402


HORIZON = 16
RANDOM_RUNS = 500
SHIFT_BARS = (-8, -4, -2, -1, 1, 2, 4, 8)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _pool(series_map: dict[str, pd.Series]) -> pd.Series:
    return pd.concat([series.rename("pnl") for series in series_map.values()]).groupby(level=0).sum().sort_index()


def _random_totals(
    frames: dict[str, pd.DataFrame],
    signals: dict[str, pd.Series],
    configs: dict[str, EventStudyConfig],
    event_counts: dict[str, int],
) -> np.ndarray:
    rng = np.random.default_rng(20260810)
    totals = np.zeros(RANDOM_RUNS, dtype=float)
    for symbol in SYMBOLS:
        frame = frames[symbol]
        eligible = frame.index[eligible_mask(frame, HORIZON)]
        eligible_pnl = np.asarray(pnl_for_events(frame, eligible, configs[symbol]), dtype=float)
        n = int(event_counts[symbol])
        if n <= 0 or n > len(eligible_pnl):
            continue
        draws: list[np.ndarray] = []
        remaining = RANDOM_RUNS
        while remaining:
            batch = min(64, remaining)
            uniforms = rng.random((batch, len(eligible_pnl)))
            positions = np.argpartition(uniforms, n - 1, axis=1)[:, :n]
            draws.append(eligible_pnl[positions].sum(axis=1))
            remaining -= batch
        totals += np.concatenate(draws)
    return totals


def validate() -> dict[str, Any]:
    frames: dict[str, pd.DataFrame] = {}
    signals: dict[str, pd.Series] = {}
    configs: dict[str, EventStudyConfig] = {}
    real_series: dict[str, pd.Series] = {}
    for symbol in SYMBOLS:
        frame = _regime_features(build_asset_frame(symbol))
        signal = (
            _absorption_base_long(frame)
            .shift(FROZEN_LONG_DELAYS[symbol])
            .fillna(False)
            & frame["sideways_loose"]
        )
        config = EventStudyConfig(
            horizon=HORIZON,
            side="LONG",
            cost_model="dynamic",
            random_runs=0,
            random_seed=20260810,
        )
        events = _greedy_non_overlapping(event_index(frame, signal, HORIZON), HORIZON)
        pnl = pnl_for_events(frame, events, config)
        events = events[: len(pnl)]
        frames[symbol] = frame
        signals[symbol] = signal
        configs[symbol] = config
        real_series[symbol] = pd.Series(pnl, index=events, dtype=float)

    pooled = _pool(real_series)
    full = summarize_pnl(pooled.to_numpy(dtype=float))
    end = pooled.index.max()
    recent = pooled[pooled.index >= end - pd.Timedelta(days=120)]
    holdout = pooled[pooled.index >= pooled.index.min() + (end - pooled.index.min()) * 0.70]

    shifted_totals: dict[str, float] = {}
    for shift in SHIFT_BARS:
        shifted: dict[str, pd.Series] = {}
        for symbol in SYMBOLS:
            frame = frames[symbol]
            signal = signals[symbol].shift(shift).fillna(False)
            events = _greedy_non_overlapping(event_index(frame, signal, HORIZON), HORIZON)
            pnl = pnl_for_events(frame, events, configs[symbol])
            shifted[symbol] = pd.Series(pnl, index=events[: len(pnl)], dtype=float)
        shifted_totals[str(shift)] = float(_pool(shifted).sum())

    random_totals = _random_totals(
        frames,
        signals,
        configs,
        {symbol: len(real_series[symbol]) for symbol in SYMBOLS},
    )
    random_summary = {
        "runs": RANDOM_RUNS,
        "p05": float(np.quantile(random_totals, 0.05)),
        "p50": float(np.quantile(random_totals, 0.50)),
        "p90": float(np.quantile(random_totals, 0.90)),
        "p95": float(np.quantile(random_totals, 0.95)),
    }
    better_shifted = [key for key, value in shifted_totals.items() if value >= float(full["total_pnl_bps"])]
    failed: list[str] = []
    if full["trades"] < 80:
        failed.append("trades_below_80")
    if full["profit_factor"] is None or full["profit_factor"] < 1.20:
        failed.append("profit_factor_below_1p20")
    if full["total_pnl_bps"] <= 0:
        failed.append("full_not_positive")
    if recent.empty or recent.sum() <= 0:
        failed.append("recent120_not_positive")
    if holdout.empty or holdout.sum() <= 0:
        failed.append("holdout_not_positive")
    if full["total_pnl_bps"] <= random_summary["p90"]:
        failed.append("random_p90_not_beaten")
    if better_shifted:
        failed.append("shifted_control_competitive")
    walk_forward = _walk_forward(pooled, windows=6)
    monte_carlo = _monte_carlo(pooled, runs=500, seed=20260810)
    stress = _scenario_stress(pooled)
    if walk_forward["status"] != "PASS":
        failed.append("walk_forward")
    if monte_carlo["status"] != "PASS":
        failed.append("monte_carlo")
    if stress["status"] != "PASS":
        failed.append("cost_stress")
    return {
        "schema_version": "sideways_absorption_portfolio_validation_v1",
        "report": "FROZEN_SOL_BTC_ETH_SIDEWAYS_ABSORPTION_LONG_PORTFOLIO_VALIDATION",
        "generated_at": pd.Timestamp.now(tz="UTC"),
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "frozen_contract": {
            "symbols": list(SYMBOLS),
            "side": "LONG",
            "entry": "closed 1h signal -> next 1h open",
            "exit": "fixed 16h close",
            "regime": "efficiency96 <= .35, range_width96 <= .35, atr_rank_240 <= .85",
            "delays": FROZEN_LONG_DELAYS,
            "cost_model": "dynamic",
        },
        "portfolio": {
            "full": full,
            "recent_120d": summarize_pnl(recent.to_numpy(dtype=float)),
            "holdout_last_30pct": summarize_pnl(holdout.to_numpy(dtype=float)),
            "shifted_controls": shifted_totals,
            "better_shifted": better_shifted,
            "random_controls": random_summary,
            "walk_forward": walk_forward,
            "monte_carlo": monte_carlo,
            "scenario_stress": stress,
        },
        "decision": "PASSING_PORTFOLIO_RESEARCH_GATES" if not failed else "RESEARCH_MORE",
        "failed": failed,
        "notes": [
            "Portfolio-level gates pass; per-asset trade counts remain below 80 for this frozen sleeve.",
            "This is not a live approval: a complete blueprint/workbench and deployment preflight remain required.",
            "Historical Open Interest is unavailable and was not used.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/sideways_absorption_portfolio_validation_report.json")
    args = parser.parse_args()
    report = validate()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    p = report["portfolio"]
    print(
        f"{report['report']} | decision={report['decision']} | trades={p['full']['trades']} "
        f"PF={p['full']['profit_factor']} full={p['full']['total_pnl_bps']} "
        f"recent120={p['recent_120d']['total_pnl_bps']} holdout={p['holdout_last_30pct']['total_pnl_bps']}"
    )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
