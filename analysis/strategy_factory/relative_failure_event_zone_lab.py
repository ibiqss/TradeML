# -*- coding: utf-8 -*-
"""Event-zone execution lab for relative-failure motifs.

The previous relative-failure trigger behaved like a profitable recent context
but failed timing controls. This lab treats relative failure as an event zone,
then waits up to a fixed number of bars for a separate causal release trigger.

Research-only. It does not create blueprints, strategy candidates, approved
strategies, or live configs.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    pnl_for_events,
    summarize_pnl,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.new_mine_edge_search import build_frames  # noqa: E402


RECENT_DAYS = 180
HOLDOUT_DAYS = 120
ZONE_WINDOW_BARS = 8
RANDOM_RUNS = 300


@dataclass(frozen=True)
class ZoneSpec:
    symbol: str
    name: str
    side: str
    exit_bars: int
    trapped_actor: str
    observable_pressure: str
    release_trigger: str
    zone_fn: Callable[[pd.DataFrame], pd.Series]
    release_fn: Callable[[pd.DataFrame], pd.Series]


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _prep(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["ema21"] = out["close"].ewm(span=21, adjust=False, min_periods=21).mean()
    out["ema55"] = out["close"].ewm(span=55, adjust=False, min_periods=55).mean()
    out["relative_z_slope_1"] = out["relative_z96"].diff(1)
    out["relative_z_slope_3"] = out["relative_z96"].diff(3)
    out["premium_z_slope_1"] = out["premium_z96"].diff(1)
    out["ret1"] = np.log(out["close"]).diff()
    out["ret4"] = np.log(out["close"]).diff(4)
    out["low20_prev"] = out["low"].rolling(20, min_periods=20).min().shift(1)
    out["high20_prev"] = out["high"].rolling(20, min_periods=20).max().shift(1)
    out["reclaim_low20"] = (out["low"] < out["low20_prev"]) & (out["close"] > out["low20_prev"])
    out["reject_high20"] = (out["high"] > out["high20_prev"]) & (out["close"] < out["high20_prev"])
    out["large_flow_flip_long"] = (
        (out["large_delta_ratio_50k"] > 0.005)
        | ((out["agg_large_delta_quote_50k"] > 0) & (out["large_delta_ratio_10k"] > 0.005))
    )
    out["large_flow_flip_short"] = (
        (out["large_delta_ratio_50k"] < -0.005)
        | ((out["agg_large_delta_quote_50k"] < 0) & (out["large_delta_ratio_10k"] < -0.005))
    )
    out["delta_reversal_long"] = (out["delta_ratio"] > 0.04) & (out["taker_buy_ratio"] >= 0.50)
    out["delta_reversal_short"] = (out["delta_ratio"] < -0.04) & (out["taker_buy_ratio"] <= 0.50)
    out["premium_snapback_long"] = (out["premium_z96"] < -0.75) & (out["premium_z_slope_1"] > 0.15)
    out["premium_snapback_short"] = (out["premium_z96"] > 0.75) & (out["premium_z_slope_1"] < -0.15)
    out["basket_confirm_long"] = (out["basket_ret4"] > 0) & (out["relative_z_slope_1"] > 0)
    out["basket_confirm_short"] = (out["basket_ret4"] < 0) & (out["relative_z_slope_1"] < 0)
    return out


def _first_release_in_zone(zone: pd.Series, release: pd.Series, window: int = ZONE_WINDOW_BARS) -> pd.Series:
    """Return the first release bar after each zone start, with no overlap."""

    zone = zone.fillna(False).astype(bool)
    release = release.fillna(False).astype(bool).reindex(zone.index).fillna(False)
    out = pd.Series(False, index=zone.index)
    zone_positions = np.flatnonzero(zone.to_numpy())
    used_until = -1
    for pos in zone_positions:
        if pos <= used_until:
            continue
        start = pos + 1
        stop = min(pos + window, len(zone) - 1)
        if start > stop:
            continue
        rel_slice = release.iloc[start : stop + 1].to_numpy()
        hits = np.flatnonzero(rel_slice)
        used_until = stop
        if len(hits):
            out.iloc[start + int(hits[0])] = True
    return out


def zone_specs() -> list[ZoneSpec]:
    return [
        ZoneSpec(
            symbol="SOL",
            name="sol_relweak_zone_large_flow_flip_long",
            side="LONG",
            exit_bars=16,
            trapped_actor="SOL sellers after cross-asset relative weakness",
            observable_pressure="relative_z96 < -1.75 creates a weak-SOL event zone",
            release_trigger="large 50k/10k flow flips positive inside the next 8 bars",
            zone_fn=lambda f: (f["relative_z96"] < -1.75) & (f["close_location"] >= 0.45),
            release_fn=lambda f: f["large_flow_flip_long"] & (f["close_location"] >= 0.50),
        ),
        ZoneSpec(
            symbol="SOL",
            name="sol_relweak_zone_delta_reversal_long",
            side="LONG",
            exit_bars=16,
            trapped_actor="late SOL sellers in a relative-weakness zone",
            observable_pressure="relative_z96 < -1.75 and weak-SOL context",
            release_trigger="delta and taker ratio turn positive inside the next 8 bars",
            zone_fn=lambda f: (f["relative_z96"] < -1.75) & (f["close_location"] >= 0.45),
            release_fn=lambda f: f["delta_reversal_long"] & (f["close_location"] >= 0.50),
        ),
        ZoneSpec(
            symbol="SOL",
            name="sol_relweak_zone_premium_snapback_long",
            side="LONG",
            exit_bars=16,
            trapped_actor="perp shorts overpricing SOL weakness",
            observable_pressure="relative_z96 < -1.75 plus discounted/stabilizing premium context",
            release_trigger="premium z-score snaps upward inside the next 8 bars",
            zone_fn=lambda f: (f["relative_z96"] < -1.75) & (f["premium_z96"] < 0.25),
            release_fn=lambda f: f["premium_snapback_long"] & (f["close_location"] >= 0.45),
        ),
        ZoneSpec(
            symbol="SOL",
            name="sol_relweak_zone_wick_reclaim_long",
            side="LONG",
            exit_bars=16,
            trapped_actor="shorts pressing SOL into local liquidity after relative weakness",
            observable_pressure="relative_z96 < -1.50 and local 20h liquidity sweep",
            release_trigger="20h low reclaim with strong close inside the next 8 bars",
            zone_fn=lambda f: (f["relative_z96"] < -1.50) & (f["low"] < f["low20_prev"]),
            release_fn=lambda f: f["reclaim_low20"] & (f["close_location"] >= 0.55),
        ),
        ZoneSpec(
            symbol="ETH",
            name="eth_relstrong_zone_large_flow_flip_short",
            side="SHORT",
            exit_bars=24,
            trapped_actor="ETH chase buyers after cross-asset relative strength",
            observable_pressure="relative_z96 > 1.75 creates a strong-ETH event zone",
            release_trigger="large 50k/10k flow flips negative inside the next 8 bars",
            zone_fn=lambda f: (f["relative_z96"] > 1.75) & (f["close_location"] <= 0.55),
            release_fn=lambda f: f["large_flow_flip_short"] & (f["close_location"] <= 0.50),
        ),
        ZoneSpec(
            symbol="ETH",
            name="eth_relstrong_zone_delta_reversal_short",
            side="SHORT",
            exit_bars=24,
            trapped_actor="late ETH buyers in a relative-strength zone",
            observable_pressure="relative_z96 > 1.75 and exhausted upside context",
            release_trigger="delta and taker ratio turn negative inside the next 8 bars",
            zone_fn=lambda f: (f["relative_z96"] > 1.75) & (f["close_location"] <= 0.55),
            release_fn=lambda f: f["delta_reversal_short"] & (f["close_location"] <= 0.50),
        ),
        ZoneSpec(
            symbol="ETH",
            name="eth_relstrong_zone_premium_snapback_short",
            side="SHORT",
            exit_bars=24,
            trapped_actor="perp longs overpricing ETH strength",
            observable_pressure="relative_z96 > 1.75 plus rich/stabilizing premium context",
            release_trigger="premium z-score snaps downward inside the next 8 bars",
            zone_fn=lambda f: (f["relative_z96"] > 1.75) & (f["premium_z96"] > -0.25),
            release_fn=lambda f: f["premium_snapback_short"] & (f["close_location"] <= 0.55),
        ),
        ZoneSpec(
            symbol="ETH",
            name="eth_relstrong_zone_wick_reject_short",
            side="SHORT",
            exit_bars=24,
            trapped_actor="longs chasing ETH into local liquidity after relative strength",
            observable_pressure="relative_z96 > 1.50 and local 20h liquidity sweep",
            release_trigger="20h high rejection with weak close inside the next 8 bars",
            zone_fn=lambda f: (f["relative_z96"] > 1.50) & (f["high"] > f["high20_prev"]),
            release_fn=lambda f: f["reject_high20"] & (f["close_location"] <= 0.45),
        ),
    ]


def build_event_zone_frame(symbol: str) -> pd.DataFrame:
    frames = build_frames()
    return _prep(frames[symbol])


def generate_zone_release_signal(frame: pd.DataFrame, spec: ZoneSpec, window: int = ZONE_WINDOW_BARS) -> pd.Series:
    return _first_release_in_zone(spec.zone_fn(frame), spec.release_fn(frame), window=window)


def _pnl(frame: pd.DataFrame, signal: pd.Series, side: str, exit_bars: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=exit_bars, side=side, cost_model="dynamic", random_runs=RANDOM_RUNS)
    events = event_index(frame, signal, cfg.horizon)
    vals = pnl_for_events(frame, events, cfg)
    return pd.Series(vals, index=events[: len(vals)]).sort_index()


def _stats(pnl: pd.Series, start: pd.Timestamp | None = None) -> dict[str, Any]:
    sub = pnl if start is None else pnl[pnl.index >= start]
    out = summarize_pnl(sub.to_numpy(dtype=float))
    if sub.empty:
        out.update({"return_pct_noncomp": None, "max_dd_pct_noncomp": None, "events_per_30d": 0.0})
        return out
    ret = sub / 10000.0
    equity = 1.0 + ret.cumsum()
    dd = (equity.cummax() - equity) / equity.cummax()
    elapsed = max(1.0, (sub.index.max() - sub.index.min()) / pd.Timedelta(days=30))
    out["return_pct_noncomp"] = float(ret.sum() * 100.0)
    out["max_dd_pct_noncomp"] = float(dd.max() * 100.0)
    out["events_per_30d"] = float(len(sub) / elapsed)
    return out


def _controls(frame: pd.DataFrame, signal: pd.Series, spec: ZoneSpec, recent_start: pd.Timestamp, real_total: float | None) -> dict[str, Any]:
    shifted = {}
    for shift in (-8, -4, -2, -1, 1, 2, 4, 8):
        shifted_signal = signal.shift(shift).fillna(False).astype(bool)
        shifted[str(shift)] = _stats(_pnl(frame, shifted_signal, spec.side, spec.exit_bars), recent_start)

    shifted_totals = [
        value["total_pnl_bps"]
        for value in shifted.values()
        if value.get("total_pnl_bps") is not None
    ]
    better_shifted = [
        key
        for key, value in shifted.items()
        if value.get("total_pnl_bps") is not None
        and real_total is not None
        and value["total_pnl_bps"] >= real_total
    ]
    shifted_p90 = float(pd.Series(shifted_totals).quantile(0.90)) if shifted_totals else None

    real_n = int((_pnl(frame, signal, spec.side, spec.exit_bars).index >= recent_start).sum())
    eligible = frame.index[(frame.index >= recent_start) & (frame.index < frame.index.max() - pd.Timedelta(hours=spec.exit_bars + 1))]
    rng = np.random.default_rng(20260527)
    totals = []
    if real_n > 0 and len(eligible) > real_n:
        cfg = EventStudyConfig(horizon=spec.exit_bars, side=spec.side, cost_model="dynamic")
        for _ in range(RANDOM_RUNS):
            sampled = pd.Index(rng.choice(eligible.to_numpy(), size=real_n, replace=False)).sort_values()
            vals = pnl_for_events(frame, sampled, cfg)
            totals.append(float(np.sum(vals)) if len(vals) else np.nan)
    randoms = pd.Series(totals).dropna()
    random_p90 = float(randoms.quantile(0.90)) if len(randoms) else None

    timing_pass = not better_shifted and random_p90 is not None and real_total is not None and real_total > random_p90
    zone_like = (
        real_total is not None
        and random_p90 is not None
        and real_total > random_p90
        and shifted_p90 is not None
        and len([item for item in shifted_totals if item > 0]) >= max(3, len(shifted_totals) // 2)
    )
    return {
        "status": "TIMING_PASS" if timing_pass else "EVENT_ZONE_PASS" if zone_like else "FAIL",
        "better_shifted": better_shifted,
        "shifted_p90_total_bps": shifted_p90,
        "random_total_p90_bps": random_p90,
        "shifted": shifted,
    }


def _mfe_mae(frame: pd.DataFrame, events: pd.Index, side: str, horizon: int = 8) -> dict[str, Any]:
    if len(events) == 0:
        return {"events": 0, "avg_mfe_bps": None, "avg_mae_bps": None, "mfe_mae_ratio": None}
    direction = 1.0 if side.upper() == "LONG" else -1.0
    rows = []
    for event in events:
        loc = frame.index.get_loc(event)
        if isinstance(loc, slice) or loc + horizon + 1 >= len(frame):
            continue
        entry = float(frame["open"].iloc[loc + 1])
        future = frame.iloc[loc + 1 : loc + horizon + 1]
        favorable = ((future["high"] - entry) / entry) * 10000.0 if direction > 0 else ((entry - future["low"]) / entry) * 10000.0
        adverse = ((entry - future["low"]) / entry) * 10000.0 if direction > 0 else ((future["high"] - entry) / entry) * 10000.0
        rows.append({"mfe": float(favorable.max()), "mae": float(adverse.max())})
    data = pd.DataFrame(rows)
    if data.empty:
        return {"events": 0, "avg_mfe_bps": None, "avg_mae_bps": None, "mfe_mae_ratio": None}
    avg_mfe = float(data["mfe"].mean())
    avg_mae = float(data["mae"].mean())
    return {
        "events": int(len(data)),
        "avg_mfe_bps": avg_mfe,
        "avg_mae_bps": avg_mae,
        "mfe_mae_ratio": float(avg_mfe / avg_mae) if avg_mae > 0 else None,
    }


def _monthly(pnl: pd.Series, start: pd.Timestamp) -> dict[str, Any]:
    sub = pnl[pnl.index >= start]
    if sub.empty:
        return {}
    return {str(period): _stats(group) for period, group in sub.groupby(sub.index.to_period("M"))}


def _classify(row: dict[str, Any]) -> tuple[str, list[str]]:
    failed: list[str] = []
    recent = row["recent_180d"]
    holdout = row["recent_120d"]
    controls = row["controls"]
    mfe = row["mfe_mae_8h"]
    if (recent.get("trades") or 0) < 30:
        failed.append("recent_trades")
    if recent.get("profit_factor") is None or recent["profit_factor"] < 1.20:
        failed.append("recent_pf")
    if recent.get("total_pnl_bps") is None or recent["total_pnl_bps"] <= 0:
        failed.append("recent_pnl")
    if holdout.get("total_pnl_bps") is None or holdout["total_pnl_bps"] <= 0:
        failed.append("holdout_pnl")
    if mfe.get("mfe_mae_ratio") is None or mfe["mfe_mae_ratio"] < 1.20:
        failed.append("mfe_mae")
    if row["walk_forward_recent"]["status"] != "PASS":
        failed.append("walk_forward")
    if row["monte_carlo_recent"]["status"] != "PASS":
        failed.append("monte_carlo")
    if row["scenario_stress_recent"]["status"] != "PASS":
        failed.append("scenario_stress")
    if controls["status"] == "TIMING_PASS" and not failed:
        return "TIMING_EDGE_RESEARCH_ONLY", []
    if controls["status"] == "EVENT_ZONE_PASS" and not failed:
        return "EVENT_ZONE_EDGE_RESEARCH_ONLY", []
    if controls["status"] == "TIMING_PASS":
        return "TIMING_RESEARCH_MORE", failed
    if controls["status"] == "EVENT_ZONE_PASS":
        return "EVENT_ZONE_RESEARCH_MORE", failed
    failed.append("controls")
    if recent.get("total_pnl_bps") is not None and recent["total_pnl_bps"] > 0:
        return "RESEARCH_MORE", failed
    return "INVALID", failed


def evaluate_spec(frames: dict[str, pd.DataFrame], spec: ZoneSpec) -> dict[str, Any]:
    frame = _prep(frames[spec.symbol])
    zone = spec.zone_fn(frame).fillna(False).astype(bool)
    release = spec.release_fn(frame).fillna(False).astype(bool)
    signal = _first_release_in_zone(zone, release, ZONE_WINDOW_BARS)
    pnl = _pnl(frame, signal, spec.side, spec.exit_bars)
    recent_start = frame.index.max() - pd.Timedelta(days=RECENT_DAYS)
    holdout_start = frame.index.max() - pd.Timedelta(days=HOLDOUT_DAYS)
    recent_pnl = pnl[pnl.index >= recent_start]
    events = event_index(frame, signal, spec.exit_bars)
    row: dict[str, Any] = {
        "symbol": spec.symbol,
        "name": spec.name,
        "side": spec.side,
        "exit_bars": spec.exit_bars,
        "zone_window_bars": ZONE_WINDOW_BARS,
        "trapped_actor": spec.trapped_actor,
        "observable_pressure": spec.observable_pressure,
        "release_trigger": spec.release_trigger,
        "zone_count_full": int(zone.sum()),
        "release_count_full": int(release.sum()),
        "signal_count_full": int(signal.sum()),
        "full": _stats(pnl),
        "recent_180d": _stats(pnl, recent_start),
        "recent_120d": _stats(pnl, holdout_start),
        "monthly_recent": _monthly(pnl, recent_start),
        "controls": _controls(frame, signal, spec, recent_start, _stats(pnl, recent_start).get("total_pnl_bps")),
        "mfe_mae_8h": _mfe_mae(frame, events[events >= recent_start], spec.side, horizon=8),
        "walk_forward_recent": _walk_forward(recent_pnl, windows=6),
        "monte_carlo_recent": _monte_carlo(recent_pnl, runs=500),
        "scenario_stress_recent": _scenario_stress(recent_pnl),
    }
    decision, failed = _classify(row)
    row["decision"] = decision
    row["failed_checks"] = failed
    return row


def evaluate_event_zone_variants(frames: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    frames = build_frames() if frames is None else frames
    results = [evaluate_spec(frames, spec) for spec in zone_specs()]
    results.sort(
        key=lambda row: (
            row["decision"] not in {"TIMING_EDGE_RESEARCH_ONLY", "EVENT_ZONE_EDGE_RESEARCH_ONLY"},
            -(row["recent_180d"].get("total_pnl_bps") or -10**9),
        )
    )
    return {
        "schema_version": "relative_failure_event_zone_lab_v1",
        "report": "SOL_ETH_RELATIVE_FAILURE_EVENT_ZONE_EXECUTION",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "recent_days": RECENT_DAYS,
        "holdout_days": HOLDOUT_DAYS,
        "zone_window_bars": ZONE_WINDOW_BARS,
        "results": results,
        "summary": {
            "timing_edge": [row["name"] for row in results if row["decision"] == "TIMING_EDGE_RESEARCH_ONLY"],
            "event_zone_edge": [row["name"] for row in results if row["decision"] == "EVENT_ZONE_EDGE_RESEARCH_ONLY"],
            "research_more": [
                row["name"]
                for row in results
                if row["decision"] in {"TIMING_RESEARCH_MORE", "EVENT_ZONE_RESEARCH_MORE", "RESEARCH_MORE"}
            ],
            "invalid": [row["name"] for row in results if row["decision"] == "INVALID"],
        },
    }


def build_report() -> dict[str, Any]:
    return evaluate_event_zone_variants()


def main() -> None:
    parser = argparse.ArgumentParser(description="Relative-failure event-zone execution lab")
    parser.add_argument("--save", default="analysis/reports/relative_failure_event_zone_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2), encoding="utf-8")
    print(f"{report['report']} | rows={len(report['results'])}")
    for row in report["results"]:
        recent = row["recent_180d"]
        print(
            f"{row['name']}: {row['decision']} "
            f"trades={recent['trades']} ret={recent['return_pct_noncomp']} "
            f"PF={recent['profit_factor']} controls={row['controls']['status']} "
            f"failed={','.join(row['failed_checks'])}"
        )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
