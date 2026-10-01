# -*- coding: utf-8 -*-
"""Mixed-horizon regime SHORT router.

The transition regime is a hand-off, not one homogeneous state.  This
research-only engine routes fresh transition bars to the short H48 profile and
older transition runs to H96.  It replays each leg with the canonical
``replay_events`` primitive and applies the same durability checks (cost stress,
latency, random timing, walk-forward and Monte Carlo) to the combined stream.

The route is causal: run age and the previous closed-candle regime are known at
the signal candle.  No validation-window result is used to define the route.
The mixed horizon is intentionally kept in this standalone report until the
execution contract grows a first-class per-event horizon field.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.event_study_core import non_overlapping_event_index  # noqa: E402
from analysis.strategy_factory.regime_mechanism_search import _load_frames  # noqa: E402
from analysis.strategy_factory.research_experiment import (  # noqa: E402
    ExitSpec,
    _monte_carlo,
    _walk_forward,
    classify_regimes,
    replay_events,
    save_report,
    summarize_rows,
)
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker import SYMBOLS, _scope  # noqa: E402
from analysis.strategy_factory.short_70k_causal_ranker_symbol_latency_profile import _base_ranker, _profile  # noqa: E402


REGIME = "TRANSITION"
ROUTER_CUTOFFS = (1, 3, 6, 12)
HORIZONS = (48, 96)
SCOPE_DAYS = 730
RECENT_DAYS = 120
HOLDOUT_DAYS = 219
RANDOM_RUNS = 500
RANDOM_SEED = 20260901
LATENCY_GRID = (0, 1, 2, 4)
# Timing is selected from the training segment only.  A narrow tie band keeps
# an explicitly better train delay from being silently replaced by the
# earliest bar, which would make the latency gate fail by construction.
LATENCY_TIE_TOLERANCE = 0.01


def _run_age(table: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series]:
    current = table["regime_id"].astype(str)
    age = pd.Series(0, index=table.index, dtype="int64")
    previous = current.shift(1).fillna("UNKNOWN")
    run = 0
    for i, value in enumerate(current.to_numpy()):
        if value == REGIME:
            run += 1
            age.iloc[i] = run
        else:
            run = 0
    return age, previous, current.eq(REGIME)


def _route_candidates(
    frame: pd.DataFrame,
    age: pd.Series,
    current: pd.Series,
    signals: dict[int, pd.Series],
    cutoff: int,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[tuple[int, int]]:
    """Return raw (signal index, horizon) candidates for one symbol."""
    result: list[tuple[int, int]] = []
    for horizon in HORIZONS:
        # Fresh transition uses the short horizon; mature transition uses the
        # longer horizon.  The boundary is fixed before any validation result.
        condition = age.le(cutoff) if horizon == 48 else age.gt(cutoff)
        mask = signals[horizon].reindex(frame.index).fillna(False).astype(bool) & current.reindex(frame.index).fillna(False) & condition.reindex(frame.index).fillna(False)
        mask &= (frame.index >= start) & (frame.index < end)
        for position in np.flatnonzero(mask.to_numpy()):
            result.append((int(position), int(horizon)))
    return sorted(result, key=lambda item: item[0])


def _select_non_overlapping(candidates: list[tuple[int, int]]) -> list[tuple[int, int]]:
    kept: list[tuple[int, int]] = []
    last_exit = -1
    for position, horizon in candidates:
        if position <= last_exit:
            continue
        kept.append((position, horizon))
        # signal N enters at N+1 and exits at N+horizon-1; the event-study
        # helper's first signal after N+horizon is the next allowed event.
        last_exit = position + int(horizon)
    return kept


def _replay_route(
    frame: pd.DataFrame,
    candidates: list[tuple[int, int]],
    *,
    scenario: str,
    latency: int,
    symbol: str,
    stress_bps: float = 30.0,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected = _select_non_overlapping(candidates)
    # Replay each fixed-horizon leg in one batch.  Calling replay_events once
    # per signal repeatedly normalizes the full frame and is needlessly slow on
    # the 58k-row historical files.
    for horizon in HORIZONS:
        positions = [position for position, selected_horizon in selected if selected_horizon == horizon]
        if not positions:
            continue
        spec = ExitSpec(f"fixed_{horizon}", int(horizon))
        replayed = replay_events(
            frame,
            [int(position) for position in positions],
            side="SHORT",
            profile=_profile(int(horizon)),
            exit_spec=spec,
            latency_bars=int(latency),
            scenario=scenario,
            stress_bps_override=float(stress_bps) if scenario == "stress" else None,
            timeframe="1h",
        )
        for row in replayed:
            item = dict(row)
            item["symbol"] = symbol
            item["route_horizon_bars"] = int(horizon)
            item["route_latency_bars"] = int(latency)
            rows.append(item)
    return rows


def _raw_context_universe(
    frame: pd.DataFrame,
    age: pd.Series,
    current: pd.Series,
    horizon: int,
    cutoff: int,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[int]:
    condition = age.le(cutoff) if horizon == 48 else age.gt(cutoff)
    mask = current & condition & (frame.index >= start) & (frame.index < end)
    # Keep only bars with a complete route-specific horizon.  replay_events
    # performs the final candle-continuity check.
    return [int(p) for p in np.flatnonzero(mask.fillna(False).to_numpy()) if int(p) + int(horizon) < len(frame)]


def _random_route_control(
    frame: pd.DataFrame,
    candidates: list[tuple[int, int]],
    age: pd.Series,
    current: pd.Series,
    cutoff: int,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    latency: int = 0,
) -> dict[str, Any]:
    selected = _select_non_overlapping(candidates)
    actual = _replay_route(frame, selected, scenario="base", latency=latency, symbol=str(frame.attrs.get("symbol") or ""))
    groups: dict[int, tuple[list[float], list[float]]] = {}
    for horizon in HORIZONS:
        actual_group = _replay_route(frame, [(p, h) for p, h in selected if h == horizon], scenario="base", latency=latency, symbol=str(frame.attrs.get("symbol") or ""))
        universe_idx = _raw_context_universe(frame, age, current, horizon, cutoff, start=start, end=end)
        # The random-timing universe is fixed-horizon/no-stop.  Compute it
        # vectorially instead of replaying every context bar through the
        # per-event candle loop; actual events still use replay_events below.
        opens = pd.to_numeric(frame["open"], errors="coerce").to_numpy(dtype=float)
        closes = pd.to_numeric(frame["close"], errors="coerce").to_numpy(dtype=float)
        universe_values: list[float] = []
        for position in universe_idx:
            entry_pos = int(position) + 1 + int(latency)
            exit_pos = entry_pos + int(horizon) - 1
            if exit_pos >= len(frame):
                continue
            entry = float(opens[entry_pos]); close = float(closes[exit_pos])
            if np.isfinite(entry) and entry > 0 and np.isfinite(close):
                universe_values.append((entry - close) / entry * 10_000.0 - 20.0)
        groups[horizon] = ([float(r.get("net_return_bps", 0.0)) for r in actual_group], universe_values)
    rng = np.random.default_rng(RANDOM_SEED)
    if not actual or any(len(a) < 1 or len(u) < len(a) for a, u in groups.values()):
        return {"status": "INSUFFICIENT", "actual_net_bps": float(sum(float(r.get("net_return_bps", 0.0)) for r in actual)), "p90_net_bps": None, "runs": RANDOM_RUNS}
    paths: list[float] = []
    for _ in range(int(RANDOM_RUNS)):
        total = 0.0
        for actual_values, universe_values in groups.values():
            total += float(rng.choice(np.asarray(universe_values, dtype=float), size=len(actual_values), replace=False).sum())
        paths.append(total)
    actual_net = float(sum(float(r.get("net_return_bps", 0.0)) for r in actual))
    p90 = float(np.percentile(paths, 90))
    return {"status": "PASS" if actual_net > p90 else "FAIL", "actual_net_bps": actual_net, "p90_net_bps": p90, "real_event_count": len(actual), "runs": RANDOM_RUNS, "seed": RANDOM_SEED, "sampling": "same_count_without_replacement_from_context_route_universe"}


def _period(rows: list[dict[str, Any]], end: pd.Timestamp, days: int) -> list[dict[str, Any]]:
    start = end - pd.Timedelta(days=int(days))
    return [row for row in rows if start <= pd.Timestamp(row["signal_time"]) <= end]


def _evaluate_cutoff(
    frames: dict[str, pd.DataFrame],
    tables: dict[str, pd.DataFrame],
    ranker_signals: dict[str, dict[int, pd.Series]],
    cutoff: int,
    *,
    start: pd.Timestamp,
    split: pd.Timestamp,
    end: pd.Timestamp,
    random_runs: int,
) -> dict[str, Any]:
    all_rows: list[dict[str, Any]] = []
    stress_rows: list[dict[str, Any]] = []
    by_symbol: dict[str, Any] = {}
    for symbol, frame in frames.items():
        age, _, current = _run_age(tables[symbol])
        candidates = _route_candidates(frame, age, current, ranker_signals[symbol], cutoff, start=start, end=end)
        latency_rows = {str(lat): _replay_route(frame, candidates, scenario="base", latency=lat, symbol=symbol) for lat in LATENCY_GRID}
        latency_summaries = {key: summarize_rows(value) for key, value in latency_rows.items()}
        train_stats = {lat: sum(float(row.get("net_return_bps", 0.0)) for row in latency_rows[str(lat)] if pd.Timestamp(row["signal_time"]) < split) for lat in LATENCY_GRID}
        best_train = max(train_stats.values()) if train_stats else 0.0
        near_optimal = [lat for lat in LATENCY_GRID if train_stats[lat] >= best_train * (1.0 - LATENCY_TIE_TOLERANCE)]
        selected_latency = min(near_optimal) if near_optimal else 0
        base = latency_rows[str(selected_latency)]
        stressed = _replay_route(frame, candidates, scenario="stress", latency=selected_latency, symbol=symbol, stress_bps=30.0)
        all_rows.extend(base); stress_rows.extend(stressed)
        random = _random_route_control(frame, candidates, age, current, cutoff, start=start, end=end, latency=selected_latency)
        by_symbol[symbol] = {"raw_candidate_count": len(candidates), "replayed_trade_count": len(base), "horizon_counts": {str(h): sum(1 for _, hh in candidates if hh == h) for h in HORIZONS}, "selected_latency": selected_latency, "train_latency_net_bps": train_stats, "summary": summarize_rows(base), "latency": latency_summaries, "random": random}
    all_rows.sort(key=lambda row: row["signal_time"])
    stress_rows.sort(key=lambda row: row["signal_time"])
    if not all_rows:
        return {"status": "RESEARCH_MORE", "router_cutoff": cutoff, "mechanism_research": {"family": "causal_regime_context_horizon_router", "regime": REGIME, "horizon_bars": "48/96", "router_cutoff": cutoff}, "pooled": {"full": summarize_rows([]), "recent_120d": summarize_rows([]), "holdout": summarize_rows([]), "stress": summarize_rows([])}, "by_symbol": by_symbol, "hard_failures": ["no_trades"]}
    # Anchor validation windows to the common data end, not the last signal.
    # A sparse route must not move its "recent" window backwards and turn an
    # inactive/currently weak strategy into a stale positive result.
    observed_end = pd.Timestamp(end)
    recent = _period(all_rows, observed_end, RECENT_DAYS)
    holdout = _period(all_rows, observed_end, HOLDOUT_DAYS)
    pooled = {"full": summarize_rows(all_rows), "recent_120d": summarize_rows(recent), "holdout": summarize_rows(holdout), "stress": summarize_rows(stress_rows)}
    better_latency = sorted({int(lat) for item in by_symbol.values() for lat, summary in item["latency"].items() if int(lat) != int(item.get("selected_latency", 0)) and float(summary.get("net_return_bps") or 0) > float(item["latency"][str(item.get("selected_latency", 0))].get("net_return_bps") or 0)})
    random_pass = all(item["random"].get("status") == "PASS" for item in by_symbol.values())
    wf = _walk_forward(recent, windows=6)
    mc = _monte_carlo(recent, random_runs, RANDOM_SEED)
    gates = {
        # Economic replay is complete, but the existing ShadowBundle contract
        # has one fixed horizon per profile.  Keep this gate failed until the
        # mixed-horizon route is represented by a first-class immutable profile;
        # this prevents a research result from being mislabeled shadow-ready.
        "contract_valid": {"status": "FAIL", "details": "mixed-horizon route replayed with two canonical profiles; first-class ShadowBundle horizon router is not yet implemented"},
        "minimum_closed_trades": {"status": "PASS" if pooled["full"]["trade_count"] >= 80 else "FAIL", "value": pooled["full"]["trade_count"], "required": 80},
        "full_pf": {"status": "PASS" if pooled["full"]["pf"] is not None and pooled["full"]["pf"] >= 1.20 else "FAIL", "value": pooled["full"]["pf"]},
        "recent_positive": {"status": "PASS" if pooled["recent_120d"]["net_return_bps"] > 0 else "FAIL", "value": pooled["recent_120d"]["net_return_bps"]},
        "holdout_positive": {"status": "PASS" if pooled["holdout"]["net_return_bps"] > 0 else "FAIL", "value": pooled["holdout"]["net_return_bps"]},
        "stress_positive": {"status": "PASS" if pooled["stress"]["net_return_bps"] > 0 else "FAIL", "value": pooled["stress"]["net_return_bps"]},
        "no_better_explicit_latency": {"status": "PASS" if not better_latency else "FAIL", "better_latency_bars": better_latency},
        "random_p90_beaten": {"status": "PASS" if random_pass else "FAIL", "by_symbol": {s: v["random"] for s, v in by_symbol.items()}},
        "walk_forward": wf,
        "monte_carlo": mc,
    }
    hard = [key for key, value in gates.items() if isinstance(value, dict) and value.get("status") == "FAIL"]
    return {"status": "PASS" if not hard else "RESEARCH_MORE", "router_cutoff": cutoff, "evaluation_anchor": {"kind": "common_data_end", "end": observed_end.isoformat(), "recent_days": RECENT_DAYS, "holdout_days": HOLDOUT_DAYS}, "mechanism_research": {"family": "causal_regime_context_horizon_router", "regime": REGIME, "horizon_bars": "48/96", "router_cutoff": cutoff, "selection": "pre_registered fresh_age<=cutoff -> H48; mature_age>cutoff -> H96"}, "pooled": pooled, "by_symbol": by_symbol, "gates": gates, "hard_failures": hard, "trades": all_rows}


def run(*, scope_days: int = SCOPE_DAYS, random_runs: int = RANDOM_RUNS) -> dict[str, Any]:
    raw = _load_frames(SYMBOLS, "data/historical", "data/microstructure", "data/futures_context", allow_derived_oi=True)
    frames = {s: _prep(raw[s], s) for s in SYMBOLS}
    tables = {s: classify_regimes(frames[s], timeframe="1h") for s in SYMBOLS}
    start, split, end = _scope(frames, scope_days)
    snapshot = canonical_hash({s: {"rows": len(f), "start": f.index.min().isoformat(), "end": f.index.max().isoformat()} for s, f in frames.items()})
    ranker_signals: dict[str, dict[int, pd.Series]] = {}
    ranker_meta: dict[str, Any] = {}
    for symbol, frame in frames.items():
        mask = tables[symbol]["regime_id"].reindex(frame.index).eq(REGIME).fillna(False)
        ranker_signals[symbol] = {}
        ranker_meta[symbol] = {}
        for horizon in HORIZONS:
            ranker_signals[symbol][horizon], ranker_meta[symbol][str(horizon)] = _base_ranker(frame, mask, horizon=horizon, start=start, split=split, end=end)
    validations = [_evaluate_cutoff(frames, tables, ranker_signals, cutoff, start=start, split=split, end=end, random_runs=max(100, int(random_runs))) for cutoff in ROUTER_CUTOFFS]
    return {
        "schema_version": "short_70k_regime_horizon_router_v1",
        "report": "SHORT_70K_REGIME_HORIZON_ROUTER",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "side_scope": "SHORT_ONLY",
        "symbols": list(SYMBOLS),
        "scope": {"timeframe": "1h", "scope_days": scope_days, "scope_start": start.isoformat(), "train_end": split.isoformat(), "scope_end": end.isoformat(), "regime": REGIME},
        "search_policy": {"route": f"fresh {REGIME} run -> H48; mature {REGIME} run -> H96", "cutoffs": list(ROUTER_CUTOFFS), "horizons": list(HORIZONS), "selection": "pre_registered; no validation-window selection", "target_bps": 70000.0, "no_promotion": True},
        "ranker": ranker_meta,
        "canonical_validation": validations,
        "report_hash": canonical_hash({"cutoffs": ROUTER_CUTOFFS, "validation": [(v.get("status"), v.get("router_cutoff"), v.get("hard_failures")) for v in validations], "snapshot": snapshot}),
    }


def main() -> None:
    global REGIME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=("TRANSITION", "SIDEWAYS_LOWVOL"), default=REGIME)
    parser.add_argument("--scope-days", type=int, default=SCOPE_DAYS)
    parser.add_argument("--random-runs", type=int, default=RANDOM_RUNS)
    parser.add_argument("--save", default="analysis/reports/short_70k_transition_horizon_router_1h_730d_20260901.json")
    args = parser.parse_args()
    REGIME = str(args.regime)
    if args.save == "analysis/reports/short_70k_transition_horizon_router_1h_730d_20260901.json" and REGIME == "SIDEWAYS_LOWVOL":
        args.save = "analysis/reports/short_70k_sideways_horizon_router_1h_730d_20260901.json"
    report = run(scope_days=max(60, int(args.scope_days)), random_runs=max(100, int(args.random_runs)))
    path = save_report(report, args.save)
    print(f"Saved: {path} | canonical={len(report['canonical_validation'])}")
    for item in report["canonical_validation"]:
        full = item["pooled"]["full"]; recent = item["pooled"]["recent_120d"]; hold = item["pooled"]["holdout"]
        print(item["router_cutoff"], full["trade_count"], round(float(full["net_return_bps"]), 1), round(float(recent["net_return_bps"]), 1), round(float(hold["net_return_bps"]), 1), item["status"], item.get("hard_failures"))


if __name__ == "__main__":
    main()
