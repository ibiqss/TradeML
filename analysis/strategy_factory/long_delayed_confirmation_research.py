# -*- coding: utf-8 -*-
"""Research causal delayed confirmation entries for the LONG sleeve.

The existing LONG setup is kept fixed.  Instead of entering on a fixed
latency, this lab waits a bounded number of closed 1h candles for an actual
acceptance event (breakout/reclaim plus flow), then enters the next open.
Every setup is used at most once and an extended confirmation cannot create
an impossible overlapping position.  This is research-only: it never writes
active strategy configuration, a shadow bundle, or an exchange order.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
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


HORIZON_BARS = 48
FEE_BPS_PER_SIDE = 5.0
SLIPPAGE_BPS_PER_SIDE = 5.0
STRESS_EXTRA_BPS = 30.0
LEVERAGE = 10.0


@dataclass(frozen=True)
class ConfirmationPolicy:
    name: str
    max_wait_bars: int
    trigger: str
    flow_floor: float = 0.02
    persistent_count: int = 0


def _policies() -> tuple[ConfirmationPolicy, ...]:
    policies: list[ConfirmationPolicy] = [
        ConfirmationPolicy("fixed_latency2_comparator", 2, "fixed_latency2", 0.0),
    ]
    for wait in (1, 2, 4, 8):
        policies.extend(
            (
                ConfirmationPolicy(f"breakout_flow_wait{wait}", wait, "breakout_flow"),
                ConfirmationPolicy(f"breakout_persistent_flow_wait{wait}", wait, "breakout_flow", 0.0, 2),
                ConfirmationPolicy(f"higher_close_flow_wait{wait}", wait, "higher_close_flow"),
                ConfirmationPolicy(f"reclaim_flow_wait{wait}", wait, "reclaim_flow"),
            )
        )
    return tuple(policies)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _trigger_index(frame: pd.DataFrame, setup_index: int, policy: ConfirmationPolicy) -> int | None:
    if policy.trigger == "fixed_latency2":
        candidate = setup_index + 2
        return candidate if candidate < len(frame) else None
    closes = frame["close"].to_numpy(dtype=float)
    highs = frame["high"].to_numpy(dtype=float)
    lows = frame["low"].to_numpy(dtype=float)
    flow = frame["flow_delta"].to_numpy(dtype=float)
    close_location = frame["close_location"].to_numpy(dtype=float)
    breakout_level = frame["high48_prev"].to_numpy(dtype=float)
    setup_close = float(closes[setup_index])
    if not math.isfinite(setup_close):
        return None
    for current in range(setup_index + 1, min(len(frame), setup_index + policy.max_wait_bars + 1)):
        f = _finite(flow[current])
        loc = _finite(close_location[current])
        level = _finite(breakout_level[current])
        if f is None or loc is None or level is None:
            continue
        positive_flow = f >= policy.flow_floor
        if policy.persistent_count:
            start = max(setup_index + 1, current - 2)
            positive_flow = sum((_finite(flow[i]) or -1e9) >= policy.flow_floor for i in range(start, current + 1)) >= policy.persistent_count
        if policy.trigger == "breakout_flow":
            accepted = closes[current] > level and loc >= 0.55 and positive_flow
        elif policy.trigger == "higher_close_flow":
            accepted = closes[current] > setup_close and closes[current] > closes[current - 1] and loc >= 0.55 and positive_flow
        elif policy.trigger == "reclaim_flow":
            accepted = lows[current] <= level and closes[current] > level and loc >= 0.55 and positive_flow
        else:
            raise ValueError(f"unknown trigger: {policy.trigger}")
        if accepted:
            return current
    return None


def _confirmation_indices(frame: pd.DataFrame, setup_indices: list[int], policy: ConfirmationPolicy) -> tuple[list[int], dict[int, int], int]:
    triggers: list[int] = []
    setup_by_trigger: dict[int, int] = {}
    overlap_blocked = 0
    last_exit = -1
    for setup in sorted(int(v) for v in setup_indices):
        trigger = _trigger_index(frame, setup, policy)
        if trigger is None or trigger + HORIZON_BARS >= len(frame):
            continue
        entry = trigger + 1
        exit_index = entry + HORIZON_BARS - 1
        if entry <= last_exit:
            overlap_blocked += 1
            continue
        triggers.append(trigger)
        setup_by_trigger[trigger] = setup
        last_exit = exit_index
    return triggers, setup_by_trigger, overlap_blocked


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        profile_id="closed_candle_next_open_10x_long_delayed_confirmation_v1",
        timeframe="1h",
        horizon_bars=HORIZON_BARS,
        fee_bps_per_side=FEE_BPS_PER_SIDE,
        slippage_bps_per_side=SLIPPAGE_BPS_PER_SIDE,
        leverage=LEVERAGE,
        sizing_mode="risk_budgeted_margin_projection",
        required_context=("ohlcv", "aggtrade_large_flow"),
        entry_latency_bars=0,
    )


def _replay_policy(frames: dict[str, pd.DataFrame], setups: dict[str, list[int]], policy: ConfirmationPolicy, *, stress: bool = False) -> tuple[list[dict[str, Any]], int, int]:
    profile = _profile()
    rows: list[dict[str, Any]] = []
    blocked = 0
    no_confirmation = 0
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        triggers, setup_by_trigger, overlap = _confirmation_indices(frame, setups[symbol], policy)
        blocked += overlap
        no_confirmation += max(0, len(setups[symbol]) - len(triggers) - overlap)
        replayed = replay_events(
            frame,
            triggers,
            side="LONG",
            profile=profile,
            exit_spec=ExitSpec("fixed_48", HORIZON_BARS),
            latency_bars=0,
            scenario="stress" if stress else "base",
            stress_bps_override=STRESS_EXTRA_BPS if stress else 0.0,
            timeframe="1h",
        )
        for row in replayed:
            trigger = int(row["signal_index"])
            row["setup_index"] = int(setup_by_trigger.get(trigger, trigger))
            row["trigger_delay_bars"] = int(trigger - row["setup_index"])
            row["confirmation_policy"] = policy.name
        rows.extend(replayed)
    rows.sort(key=lambda row: (row["signal_time"], row["symbol"]))
    return rows, blocked, no_confirmation


def _period(rows: list[dict[str, Any]], days: int) -> list[dict[str, Any]]:
    if not rows:
        return []
    end = pd.Timestamp(max(row["signal_time"] for row in rows))
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _controls(frames: dict[str, pd.DataFrame], setups: dict[str, list[int]], policy: ConfirmationPolicy, rows: list[dict[str, Any]]) -> dict[str, Any]:
    shifted: dict[str, Any] = {}
    for shift in (-4, -2, -1, 1, 2, 4):
        shifted_setups = {symbol: [i + shift for i in values if 0 <= i + shift < len(frames[symbol])] for symbol, values in setups.items()}
        replayed, _, _ = _replay_policy(frames, shifted_setups, policy)
        shifted[str(shift)] = summarize_rows(replayed)
    ordered = sorted(rows, key=lambda row: row["signal_time"])
    chunks = np.array_split(np.arange(len(ordered)), 6) if ordered else []
    wf = [float(sum(float(ordered[int(i)]["net_return_bps"]) for i in chunk)) for chunk in chunks if len(chunk)]
    values = np.asarray([float(row["net_return_bps"]) for row in ordered], dtype=float)
    if len(values) >= 2:
        rng = np.random.default_rng(20260827)
        paths = rng.choice(values, size=(500, len(values)), replace=True).sum(axis=1)
        mc = {"status": "PASS" if float(np.percentile(paths, 5)) > 0 else "FAIL", "p05_final_bps": float(np.percentile(paths, 5)), "p50_final_bps": float(np.percentile(paths, 50)), "runs": 500, "seed": 20260827}
    else:
        mc = {"status": "INSUFFICIENT", "p05_final_bps": None, "runs": 500, "seed": 20260827}
    base = float(summarize_rows(ordered).get("net_return_bps") or 0.0)
    return {
        "shifted_controls": shifted,
        "better_shifted_bars": [int(k) for k, v in shifted.items() if float(v.get("net_return_bps") or -1e18) > base],
        "walk_forward": {"status": "PASS" if sum(v > 0 for v in wf) >= 5 else "FAIL", "positive_windows": int(sum(v > 0 for v in wf)), "windows": len(wf), "window_net_return_bps": wf},
        "monte_carlo": mc,
    }


def run(*, scope_days: int = 730, top_n: int = 12) -> dict[str, Any]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    results: list[dict[str, Any]] = []
    for policy in _policies():
        base, blocked, no_confirmation = _replay_policy(frames, eligible, policy)
        stress, _, _ = _replay_policy(frames, eligible, policy, stress=True)
        result = {
            "policy": asdict(policy),
            "full": summarize_rows(base),
            "recent_120d": summarize_rows(_period(base, 120)),
            "holdout": summarize_rows(_period(base, max(1, int(round(scope_days * 0.30))))),
            "stress": summarize_rows(stress),
            "setup_count": int(sum(len(v) for v in eligible.values())),
            "confirmed_trade_count": int(len(base)),
            "no_confirmation_count": int(no_confirmation),
            "overlap_blocked_signals": int(blocked),
            "trades": base,
        }
        results.append(result)
    results.sort(key=lambda row: (
        float(row["stress"].get("net_return_bps") or -1e18) > 0 and float(row["holdout"].get("net_return_bps") or -1e18) > 0,
        0.4 * float(row["recent_120d"].get("net_return_bps") or -1e18) + 0.3 * float(row["holdout"].get("net_return_bps") or -1e18) + 0.3 * float(row["stress"].get("net_return_bps") or -1e18),
        float(row["full"].get("pf") or -1e18),
    ), reverse=True)
    for result in results[: max(1, int(top_n))]:
        result["controls"] = _controls(frames, eligible, ConfirmationPolicy(**result["policy"]), result["trades"])
    for result in results:
        result.pop("trades", None)
    return {
        "schema_version": "long_delayed_confirmation_research_v1",
        "report": "LONG_DELAYED_CONFIRMATION_RESEARCH",
        "scope_days": int(scope_days),
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "regime": regime,
        "source": str(source.relative_to(ROOT)).replace("\\", "/"),
        "candidate_id": source_result.get("spec", {}).get("candidate_id"),
        "candidate_version": source_result.get("spec", {}).get("candidate_version"),
        "assumptions": {
            "setup_signal_is_frozen": True,
            "confirmation_uses_only_closed_candles": True,
            "entry_is_confirmation_next_open": True,
            "horizon_bars": HORIZON_BARS,
            "fee_bps_round_trip": FEE_BPS_PER_SIDE * 2.0,
            "slippage_bps_round_trip": SLIPPAGE_BPS_PER_SIDE * 2.0,
            "stress_extra_bps": STRESS_EXTRA_BPS,
            "overlap_is_blocked": True,
        },
        "policies_tested": len(results),
        "results": results[: max(1, int(top_n))],
        "interpretation": "A delayed confirmation is a new entry mechanism, not an exit repair. It must be compared against the frozen 48-bar baseline with independent parity, shifted controls, holdout and stress before observation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--save", default="analysis/reports/long_delayed_confirmation_research_20260827.json")
    args = parser.parse_args()
    report = run(scope_days=max(60, int(args.scope_days)), top_n=max(1, int(args.top_n)))
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | policies={report['policies_tested']}")
    for result in report["results"][:8]:
        p = result["policy"]
        print(f"{p['name']} | n={result['full']['trade_count']} net={result['full']['net_return_bps']:.1f} pf={result['full']['pf'] or 0:.3f} recent={result['recent_120d']['net_return_bps']:.1f} holdout={result['holdout']['net_return_bps']:.1f} stress={result['stress']['net_return_bps']:.1f} confirmed={result['confirmed_trade_count']}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
