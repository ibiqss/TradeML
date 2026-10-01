# -*- coding: utf-8 -*-
"""Pre-registered exit/risk repair grid for the H120 LONG mechanism.

The entry is frozen to the causal H120 impulse/pullback/reclaim events.  This
lab changes only the declared protective exit profile, then reports base,
stress, WF/MC and shifted diagnostics.  It is intentionally small so an exit
that happens to win a large optimizer grid is not mistaken for a mechanism.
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

from analysis.strategy_factory.high_vol_long_impulse_pullback_lab import _event_indices  # noqa: E402
from analysis.strategy_factory.high_vol_state_transition_lab import SYMBOLS, build  # noqa: E402
from analysis.strategy_factory.regime_completion_pipeline import _monte_carlo, _replay, _shifted_review, _walk_forward  # noqa: E402
from analysis.strategy_factory.risk_contract import DEFAULT_COST_BUFFER_PCT, DEFAULT_MAX_STOP_PCT, DEFAULT_WALLET_UTILIZATION, apply_risk_sizing  # noqa: E402


SCOPE_DAYS = 180
HORIZON_BARS = 120
LEVERAGE = 10.0
RISK_BUDGET_PCT = 0.05
SHIFT_GRID = (-48, -24, -12, -6, -1, 1, 6, 12, 24, 48)

# Each row is a mechanism-preserving exit hypothesis, not a fitted parameter
# sweep.  The original profile is included as the control.
PROFILES: dict[str, dict[str, float]] = {
    "control_h120_s3p5_be1p5_tr2_t1p5": {"stop": 3.5, "be": 1.5, "activation": 2.0, "trail": 1.5},
    "tighter_stop_h120_s3_be1p5_tr2_t1p5": {"stop": 3.0, "be": 1.5, "activation": 2.0, "trail": 1.5},
    "tighter_trail_h120_s3p5_be1p5_tr2_t1": {"stop": 3.5, "be": 1.5, "activation": 2.0, "trail": 1.0},
    "earlier_be_h120_s3p5_be1_tr2_t1p5": {"stop": 3.5, "be": 1.0, "activation": 2.0, "trail": 1.5},
    "earlier_trail_h120_s3p5_be1p5_tr1p5_t1p5": {"stop": 3.5, "be": 1.5, "activation": 1.5, "trail": 1.5},
    "wider_stop_h120_s4_be1p5_tr2_t1p5": {"stop": 4.0, "be": 1.5, "activation": 2.0, "trail": 1.5},
    "slower_management_h120_s3p5_be2_tr2p5_t2": {"stop": 3.5, "be": 2.0, "activation": 2.5, "trail": 2.0},
    "fast_protection_h120_s3_be1_tr1p5_t1": {"stop": 3.0, "be": 1.0, "activation": 1.5, "trail": 1.0},
}
PORTFOLIO_COOLDOWNS = {"per_symbol_only": 0, "global_12h": 144, "global_24h": 288, "global_48h": 576, "global_72h": 864, "global_96h": 1152}


def _safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    return value


def _risk(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    return apply_risk_sizing(rows, leverage=LEVERAGE, risk_budget_pct=RISK_BUDGET_PCT, wallet_utilization=DEFAULT_WALLET_UTILIZATION, cost_buffer_pct=DEFAULT_COST_BUFFER_PCT, max_stop_pct=DEFAULT_MAX_STOP_PCT)


def _rows(frames: dict[str, pd.DataFrame], events: dict[str, list[int]], profile: dict[str, float], *, scenario: str = "base", stress: float | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        rows.extend(_replay(frame, events[symbol], side="LONG", horizon=HORIZON_BARS, stop_atr_mult=profile["stop"], break_even_rr=profile["be"], trailing_activation_rr=profile["activation"], trailing_atr_mult=profile["trail"], timeframe="5m", leverage=LEVERAGE, required_context=("ohlcv", "oi", "aggtrade_flow"), scenario=scenario, stress=stress))
    return sorted(rows, key=lambda row: row["signal_time"])


def _global_cap(events: dict[str, list[int]], frames: dict[str, pd.DataFrame], cooldown_bars: int) -> dict[str, list[int]]:
    if cooldown_bars <= 0:
        return {symbol: list(indices) for symbol, indices in events.items()}
    candidates = sorted(((frames[symbol].index[index], symbol, index) for symbol, indices in events.items() for index in indices), key=lambda item: (item[0], item[1]))
    accepted: list[tuple[pd.Timestamp, str, int]] = []
    for timestamp, symbol, index in candidates:
        if accepted and timestamp - accepted[-1][0] < pd.Timedelta(minutes=5 * cooldown_bars):
            continue
        accepted.append((timestamp, symbol, index))
    out = {symbol: [] for symbol in events}
    for _, symbol, index in accepted:
        out[symbol].append(index)
    return out


def _evaluate(name: str, profile: dict[str, float], frames: dict[str, pd.DataFrame], events: dict[str, list[int]], scope_end: pd.Timestamp) -> dict[str, Any]:
    rows = _rows(frames, events, profile)
    risk_rows, risk_metrics, risk_gates = _risk(rows)
    stress_rows = _rows(frames, events, profile, scenario="stress", stress=30.0)
    _, stress_metrics, stress_gates = _risk(stress_rows)
    shifted: dict[str, Any] = {}
    for shift in SHIFT_GRID:
        shifted_events = {symbol: [i + shift for i in indices if 0 <= i + shift + HORIZON_BARS < len(frames[symbol])] for symbol, indices in events.items()}
        shifted[ str(shift)] = _risk(_rows(frames, shifted_events, profile))[1]["full"]
    recent = [row for row in risk_rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=120)]
    holdout = [row for row in risk_rows if pd.Timestamp(row["signal_time"]) >= scope_end - pd.Timedelta(days=54)]
    shifted_review = _shifted_review(shifted, risk_metrics["full"])
    return {
        "profile": profile,
        "events_by_symbol": {symbol: len(indices) for symbol, indices in events.items()},
        "metrics": {"full": risk_metrics["full"], "recent_120d": _risk(recent)[1]["full"], "holdout_54d": _risk(holdout)[1]["full"], "stress_30bps": stress_metrics["full"], "walk_forward": _walk_forward(risk_rows), "monte_carlo": _monte_carlo(risk_rows), "shifted_review": shifted_review},
        "gates": {"risk_budget": risk_gates["risk_budget"], "liquidation_safety": risk_gates["liquidation_safety"], "stress_risk_budget": stress_gates["risk_budget"], "stress_liquidation_safety": stress_gates["liquidation_safety"]},
        "decision": "SHADOW_OBSERVATION_CANDIDATE" if (not shifted_review["leaders"] and stress_metrics["full"]["max_dd_pct"] <= 10.0 and stress_metrics["full"]["net_return_bps"] > 0 and risk_metrics["full"]["max_dd_pct"] <= 10.0 and _walk_forward(risk_rows)["status"] == "PASS" and _monte_carlo(risk_rows)["status"] == "PASS") else "RESEARCH_MORE",
    }


def build_report() -> dict[str, Any]:
    frames = {symbol: build(symbol) for symbol in SYMBOLS}
    for frame in frames.values():
        frame.index = pd.to_datetime(frame.index, utc=True)
        frame.sort_index(inplace=True)
    scope_end = min(pd.Timestamp(frame.index.max()) for frame in frames.values())
    scope_start = scope_end - pd.Timedelta(days=SCOPE_DAYS)
    events = {symbol: _event_indices(frame, scope_start) for symbol, frame in frames.items()}
    results = {name: _evaluate(name, profile, frames, events, scope_end) for name, profile in PROFILES.items()}
    portfolio_results: dict[str, Any] = {}
    control = PROFILES["control_h120_s3p5_be1p5_tr2_t1p5"]
    for policy, cooldown in PORTFOLIO_COOLDOWNS.items():
        capped = _global_cap(events, frames, cooldown)
        portfolio_results[policy] = _evaluate(policy, control, frames, capped, scope_end)
    return {"schema_version": "high_vol_long_h120_exit_repair_lab_v1", "candidate_id": "HIGH_VOL_LONG_IMPULSE_PULLBACK_RECLAIM_5M_H120", "generated_at": pd.Timestamp.now(tz="UTC"), "scope": {"start": scope_start, "end": scope_end, "days": SCOPE_DAYS, "symbols": list(SYMBOLS)}, "contract": {"timeframe": "5m", "horizon_bars": HORIZON_BARS, "entry": "frozen H120 causal trigger -> next 5M open", "leverage": LEVERAGE, "risk_budget_pct": RISK_BUDGET_PCT}, "events_by_symbol": {symbol: len(indices) for symbol, indices in events.items()}, "profiles": results, "portfolio_policies": portfolio_results, "decision": "RESEARCH_MORE"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/high_vol_long_h120_exit_repair_180d_20260814.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe(report), ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", path)
    for name, result in report["profiles"].items():
        full, stress = result["metrics"]["full"], result["metrics"]["stress_30bps"]
        print(name, "full", round(full["net_return_bps"], 1), round(full["max_dd_pct"], 2), "stress", round(stress["net_return_bps"], 1), round(stress["max_dd_pct"], 2), "wf", result["metrics"]["walk_forward"]["status"], "mc", result["metrics"]["monte_carlo"]["status"], "leaders", [x["shift_bars"] for x in result["metrics"]["shifted_review"]["leaders"]], result["decision"])
    for name, result in report["portfolio_policies"].items():
        full, stress = result["metrics"]["full"], result["metrics"]["stress_30bps"]
        print("POLICY", name, result["events_by_symbol"], "full", round(full["net_return_bps"], 1), round(full["max_dd_pct"], 2), "stress", round(stress["net_return_bps"], 1), round(stress["max_dd_pct"], 2), "leaders", [x["shift_bars"] for x in result["metrics"]["shifted_review"]["leaders"]])


if __name__ == "__main__":
    main()
