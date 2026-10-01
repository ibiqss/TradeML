# -*- coding: utf-8 -*-
"""Canonical validation gauntlet for cross-asset sell absorption timing motif.

Research-only. Validates the delayed-entry absorption motif on SOL/BTC/ETH and
as an equal-weight event portfolio. Does not create blueprints, strategies, or
live configs.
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

from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    cost_summary,
    event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
    year_stats,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.sniper_timing_diagnostics import (  # noqa: E402
    _absorption_base_long,
    build_asset_frame,
)


ASSET_DELAYS = {"SOL": 4, "BTC": 1, "ETH": 2}
EXIT_BARS = 16
MIN_TRADES = 80
MIN_PF = 1.20
MAX_DD_BPS = 3000.0
MC_RUNS = 1000


def _signal_for(symbol: str, frame: pd.DataFrame) -> pd.Series:
    delay = ASSET_DELAYS[symbol]
    return _absorption_base_long(frame).shift(delay).fillna(False).astype(bool)


def _asset_events(symbol: str) -> tuple[pd.DataFrame, pd.Index, EventStudyConfig]:
    frame = build_asset_frame(symbol)
    signal = _signal_for(symbol, frame)
    cfg = EventStudyConfig(horizon=EXIT_BARS, side="LONG", cost_model="dynamic", random_runs=500)
    return frame, event_index(frame, signal, cfg.horizon), cfg


def _pnl_series(frame: pd.DataFrame, events: pd.Index, cfg: EventStudyConfig) -> pd.Series:
    pnl = pnl_for_events(frame, events, cfg)
    return pd.Series(pnl, index=events[: len(pnl)])


def _recent_and_holdout(pnl: pd.Series, frame: pd.DataFrame) -> dict[str, Any]:
    end = frame.index.max()
    recent_120 = pnl[pnl.index >= end - pd.Timedelta(days=120)]
    cutoff = pnl.index.min() + (pnl.index.max() - pnl.index.min()) * 0.70 if len(pnl) else None
    holdout = pnl[pnl.index >= cutoff] if cutoff is not None else pnl.iloc[0:0]
    return {
        "recent_120d": summarize_pnl(recent_120.to_numpy(dtype=float)),
        "holdout_last_30pct": summarize_pnl(holdout.to_numpy(dtype=float)),
    }


def _walk_forward(pnl: pd.Series, windows: int = 6) -> dict[str, Any]:
    if pnl.empty:
        return {"status": "FAIL", "windows": []}
    ordered = pnl.sort_index()
    chunks = np.array_split(np.arange(len(ordered)), windows)
    rows = []
    positive = 0
    for idx, chunk in enumerate(chunks, start=1):
        chunk_series = ordered.iloc[chunk].dropna()
        if chunk_series.empty:
            continue
        stats = summarize_pnl(chunk_series.to_numpy(dtype=float))
        if stats["total_pnl_bps"] is not None and stats["total_pnl_bps"] > 0:
            positive += 1
        rows.append({"window": idx, "start": chunk_series.index.min().isoformat(), "end": chunk_series.index.max().isoformat(), **stats})
    return {
        "status": "PASS" if positive >= max(4, windows - 1) else "FAIL",
        "positive_windows": positive,
        "window_count": windows,
        "windows": rows,
    }


def _monte_carlo(pnl: pd.Series, runs: int = MC_RUNS, seed: int = 20260526) -> dict[str, Any]:
    vals = pnl.to_numpy(dtype=float)
    if len(vals) == 0:
        return {"status": "FAIL", "runs": 0}
    rng = np.random.default_rng(seed)
    permutation_max_dds = []
    bootstrap_final_totals = []
    bootstrap_max_dds = []
    for _ in range(runs):
        shuffled = rng.permutation(vals)
        shuffled_equity = np.cumsum(shuffled)
        shuffled_dd = np.maximum.accumulate(shuffled_equity) - shuffled_equity
        permutation_max_dds.append(float(shuffled_dd.max()) if len(shuffled_dd) else 0.0)

        bootstrap = rng.choice(vals, size=len(vals), replace=True)
        bootstrap_equity = np.cumsum(bootstrap)
        bootstrap_dd = np.maximum.accumulate(bootstrap_equity) - bootstrap_equity
        bootstrap_final_totals.append(float(bootstrap_equity[-1]))
        bootstrap_max_dds.append(float(bootstrap_dd.max()) if len(bootstrap_dd) else 0.0)

    totals = pd.Series(bootstrap_final_totals)
    permutation_dds = pd.Series(permutation_max_dds)
    bootstrap_dds = pd.Series(bootstrap_max_dds)
    return {
        "status": "PASS"
        if totals.quantile(0.05) > 0
        and permutation_dds.quantile(0.95) <= MAX_DD_BPS * 1.5
        and bootstrap_dds.quantile(0.95) <= MAX_DD_BPS * 1.75
        else "FAIL",
        "runs": runs,
        "bootstrap_final_total_bps": {
            "p05": float(totals.quantile(0.05)),
            "p50": float(totals.quantile(0.50)),
            "p95": float(totals.quantile(0.95)),
        },
        "permutation_max_drawdown_bps": {
            "p50": float(permutation_dds.quantile(0.50)),
            "p95": float(permutation_dds.quantile(0.95)),
        },
        "bootstrap_max_drawdown_bps": {
            "p50": float(bootstrap_dds.quantile(0.50)),
            "p95": float(bootstrap_dds.quantile(0.95)),
        },
    }


def _scenario_stress(pnl: pd.Series, cost_scale: float = 1.0) -> dict[str, Any]:
    scenarios = {
        "base": 0.0,
        "extra_10bps_cost": 10.0,
        "extra_20bps_cost": 20.0,
        "extra_30bps_cost": 30.0,
    }
    rows = []
    for name, extra_cost in scenarios.items():
        stressed = pnl - (extra_cost * cost_scale)
        stats = summarize_pnl(stressed.to_numpy(dtype=float))
        rows.append({"scenario": name, "portfolio_cost_scale": cost_scale, **stats})
    positive_stress = sum(1 for row in rows if row["scenario"] != "base" and row["total_pnl_bps"] is not None and row["total_pnl_bps"] > 0)
    return {
        "status": "PASS" if positive_stress == len(scenarios) - 1 else "FAIL",
        "rows": rows,
    }


def _shifted_random_lift(frame: pd.DataFrame, signal: pd.Series, cfg: EventStudyConfig, real: dict[str, Any]) -> dict[str, Any]:
    shifted = shifted_controls(frame, signal, cfg)
    randoms = random_controls(frame, signal, cfg)
    better_shifted = [
        key for key, value in shifted.items()
        if value.get("total_pnl_bps") is not None and real["total_pnl_bps"] is not None and value["total_pnl_bps"] >= real["total_pnl_bps"]
    ]
    random_p90 = randoms.get("total_pnl_bps", {}).get("p90")
    return {
        "status": "PASS" if not better_shifted and random_p90 is not None and real["total_pnl_bps"] > random_p90 else "FAIL",
        "better_shifted": better_shifted,
        "random_p90_total_bps": random_p90,
        "shifted_controls": shifted,
        "random_controls": randoms,
    }


def validate_asset(symbol: str) -> dict[str, Any]:
    frame, events, cfg = _asset_events(symbol)
    signal = _signal_for(symbol, frame)
    pnl = _pnl_series(frame, events, cfg)
    real = summarize_pnl(pnl.to_numpy(dtype=float))
    recent = _recent_and_holdout(pnl, frame)
    wf = _walk_forward(pnl)
    mc = _monte_carlo(pnl)
    stress = _scenario_stress(pnl)
    controls = _shifted_random_lift(frame, signal, cfg, real)
    failed = []
    if real["trades"] < MIN_TRADES:
        failed.append("min_trades")
    if real["profit_factor"] is None or real["profit_factor"] < MIN_PF:
        failed.append("min_profit_factor")
    if real["max_drawdown_bps"] is None or real["max_drawdown_bps"] > MAX_DD_BPS:
        failed.append("max_drawdown")
    if recent["recent_120d"]["total_pnl_bps"] is None or recent["recent_120d"]["total_pnl_bps"] <= 0:
        failed.append("recent_120d_positive")
    if recent["holdout_last_30pct"]["total_pnl_bps"] is None or recent["holdout_last_30pct"]["total_pnl_bps"] <= 0:
        failed.append("holdout_positive")
    if wf["status"] != "PASS":
        failed.append("walk_forward")
    if mc["status"] != "PASS":
        failed.append("monte_carlo")
    if stress["status"] != "PASS":
        failed.append("scenario_stress")
    if controls["status"] != "PASS":
        failed.append("shifted_random_control_lift")
    return {
        "symbol": symbol,
        "delay_bars": ASSET_DELAYS[symbol],
        "exit_bars": EXIT_BARS,
        "events": int(len(events)),
        "cost_model": cost_summary(frame, events, cfg),
        "real": real,
        "recent_holdout": recent,
        "year_stats": year_stats(frame, events, cfg),
        "walk_forward": wf,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "controls": controls,
        "decision": "VALIDATION_READY_RESEARCH_ONLY" if not failed else "RESEARCH_MORE" if real["total_pnl_bps"] and real["total_pnl_bps"] > 0 else "KILL",
        "failed": failed,
        "pnl_series": [{"timestamp": idx.isoformat(), "pnl_bps": float(value)} for idx, value in pnl.items()],
    }


def validate_portfolio(asset_results: list[dict[str, Any]]) -> dict[str, Any]:
    rows = []
    for result in asset_results:
        for item in result["pnl_series"]:
            rows.append({"timestamp": pd.Timestamp(item["timestamp"]), "symbol": result["symbol"], "pnl_bps": item["pnl_bps"] / len(ASSET_DELAYS)})
    pnl = pd.DataFrame(rows)
    if pnl.empty:
        return {"decision": "KILL", "failed": ["no_events"]}
    portfolio_pnl = pnl.groupby("timestamp")["pnl_bps"].sum().sort_index()
    stats = summarize_pnl(portfolio_pnl.to_numpy(dtype=float))
    wf = _walk_forward(portfolio_pnl)
    mc = _monte_carlo(portfolio_pnl)
    stress = _scenario_stress(portfolio_pnl, cost_scale=1.0 / len(ASSET_DELAYS))
    failed = []
    if stats["profit_factor"] is None or stats["profit_factor"] < MIN_PF:
        failed.append("min_profit_factor")
    if stats["max_drawdown_bps"] is None or stats["max_drawdown_bps"] > MAX_DD_BPS:
        failed.append("max_drawdown")
    if wf["status"] != "PASS":
        failed.append("walk_forward")
    if mc["status"] != "PASS":
        failed.append("monte_carlo")
    if stress["status"] != "PASS":
        failed.append("scenario_stress")
    return {
        "weighting": "equal_weight_per_asset_event_pnl_divided_by_3",
        "events": int(len(portfolio_pnl)),
        "real": stats,
        "walk_forward": wf,
        "monte_carlo": mc,
        "scenario_stress": stress,
        "decision": "VALIDATION_READY_RESEARCH_ONLY" if not failed else "RESEARCH_MORE",
        "failed": failed,
    }


def build_report() -> dict[str, Any]:
    assets = [validate_asset(symbol) for symbol in ASSET_DELAYS]
    portfolio = validate_portfolio(assets)
    return {
        "schema_version": "absorption_portfolio_validation_v1",
        "report": "CROSS_ASSET_ABSORPTION_PORTFOLIO_VALIDATION",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "motif": "sell_absorption_reclaim_long_delayed",
        "asset_delays": ASSET_DELAYS,
        "exit_bars": EXIT_BARS,
        "asset_results": assets,
        "portfolio_result": portfolio,
        "summary": {
            "asset_decisions": {item["symbol"]: item["decision"] for item in assets},
            "portfolio_decision": portfolio["decision"],
            "portfolio_failed": portfolio["failed"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/absorption_portfolio_validation_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | portfolio={report['portfolio_result']['decision']}")
    for item in report["asset_results"]:
        print(
            f"{item['symbol']}: {item['decision']} | events={item['events']} PF={item['real']['profit_factor']} "
            f"pnl={item['real']['total_pnl_bps']} failed={','.join(item['failed'])}"
        )
    p = report["portfolio_result"]
    print(f"PORTFOLIO: {p['decision']} | events={p['events']} PF={p['real']['profit_factor']} pnl={p['real']['total_pnl_bps']} failed={','.join(p['failed'])}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
