# -*- coding: utf-8 -*-
"""Asset-specific sensitivity study for the delayed absorption motif.

Research-only. This script does not create blueprints, live configs, approved
strategies, or strategy candidates. It checks whether the cross-asset sell
absorption motif is robust to small asset-specific delay/exit choices and
whether simple portfolio risk weights improve the validated research result.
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
from analysis.strategy_factory.event_study_core import (  # noqa: E402
    EventStudyConfig,
    event_index,
    pnl_for_events,
    random_controls,
    shifted_controls,
    summarize_pnl,
)
from analysis.strategy_factory.forced_flow_edge_discovery import _json_safe  # noqa: E402
from analysis.strategy_factory.sniper_timing_diagnostics import (  # noqa: E402
    _absorption_base_long,
    build_asset_frame,
)


SYMBOLS = ("SOL", "BTC", "ETH")
DELAY_GRID = (1, 2, 3, 4, 5, 6)
EXIT_GRID = (8, 12, 16, 20, 24)
MIN_EVENTS = 80
MIN_TRAIN_EVENTS = 50
MIN_PF = 1.20


def _pnl_series(frame: pd.DataFrame, signal: pd.Series, horizon: int) -> pd.Series:
    cfg = EventStudyConfig(horizon=horizon, side="LONG", cost_model="dynamic", random_runs=300)
    events = event_index(frame, signal, cfg.horizon)
    pnl = pnl_for_events(frame, events, cfg)
    return pd.Series(pnl, index=events[: len(pnl)])


def _split_pnl(pnl: pd.Series) -> tuple[pd.Series, pd.Series]:
    if pnl.empty:
        return pnl.iloc[0:0], pnl.iloc[0:0]
    ordered = pnl.sort_index()
    cutoff = ordered.index.min() + (ordered.index.max() - ordered.index.min()) * 0.70
    return ordered[ordered.index < cutoff], ordered[ordered.index >= cutoff]


def _score_train(stats: dict[str, Any]) -> float:
    trades = stats.get("trades") or 0
    pf = stats.get("profit_factor") or 0.0
    pnl = stats.get("total_pnl_bps") or -10**9
    dd = stats.get("max_drawdown_bps") or 0.0
    if trades < MIN_TRAIN_EVENTS or pf < MIN_PF or pnl <= 0:
        return -10**9
    return float(pnl + 750.0 * (pf - 1.0) - 0.35 * dd)


def evaluate_grid(symbol: str) -> dict[str, Any]:
    frame = build_asset_frame(symbol)
    base = _absorption_base_long(frame)
    rows = []
    for delay in DELAY_GRID:
        signal = base.shift(delay).fillna(False).astype(bool)
        for exit_bars in EXIT_GRID:
            pnl = _pnl_series(frame, signal, exit_bars)
            train, holdout = _split_pnl(pnl)
            full_stats = summarize_pnl(pnl.to_numpy(dtype=float))
            train_stats = summarize_pnl(train.to_numpy(dtype=float))
            holdout_stats = summarize_pnl(holdout.to_numpy(dtype=float))
            recent_120 = pnl[pnl.index >= frame.index.max() - pd.Timedelta(days=120)]
            recent_stats = summarize_pnl(recent_120.to_numpy(dtype=float))
            rows.append(
                {
                    "symbol": symbol,
                    "delay_bars": delay,
                    "exit_bars": exit_bars,
                    "events": int(len(pnl)),
                    "full": full_stats,
                    "train": train_stats,
                    "holdout": holdout_stats,
                    "recent_120d": recent_stats,
                    "train_score": _score_train(train_stats),
                }
            )

    ranked = sorted(rows, key=lambda row: row["train_score"], reverse=True)
    selected = next((row for row in ranked if row["train_score"] > -10**8), ranked[0])
    return {
        "symbol": symbol,
        "selected_by_train_only": selected,
        "top_10_by_train_score": ranked[:10],
        "grid": rows,
    }


def _controls_for_choice(symbol: str, selected: dict[str, Any], random_runs: int = 300) -> dict[str, Any]:
    frame = build_asset_frame(symbol)
    signal = _absorption_base_long(frame).shift(int(selected["delay_bars"])).fillna(False).astype(bool)
    cfg = EventStudyConfig(horizon=int(selected["exit_bars"]), side="LONG", cost_model="dynamic", random_runs=random_runs)
    events = event_index(frame, signal, cfg.horizon)
    real = summarize_pnl(pnl_for_events(frame, events, cfg))
    shifted = shifted_controls(frame, signal, cfg)
    randoms = random_controls(frame, signal, cfg)
    better_shifted = [
        key
        for key, value in shifted.items()
        if value.get("total_pnl_bps") is not None
        and real["total_pnl_bps"] is not None
        and value["total_pnl_bps"] >= real["total_pnl_bps"]
    ]
    random_p90 = randoms.get("total_pnl_bps", {}).get("p90")
    return {
        "real": real,
        "status": "PASS" if not better_shifted and random_p90 is not None and real["total_pnl_bps"] > random_p90 else "FAIL",
        "better_shifted": better_shifted,
        "random_p90_total_bps": random_p90,
        "shifted_controls": shifted,
        "random_controls": randoms,
    }


def _candidate_passes(choice: dict[str, Any], controls: dict[str, Any]) -> tuple[bool, list[str]]:
    failed: list[str] = []
    full = choice["full"]
    holdout = choice["holdout"]
    recent = choice["recent_120d"]
    if full["trades"] < MIN_EVENTS:
        failed.append("min_events")
    if full["profit_factor"] is None or full["profit_factor"] < MIN_PF:
        failed.append("full_pf")
    if full["total_pnl_bps"] is None or full["total_pnl_bps"] <= 0:
        failed.append("full_pnl")
    if holdout["total_pnl_bps"] is None or holdout["total_pnl_bps"] <= 0:
        failed.append("holdout_pnl")
    if recent["total_pnl_bps"] is None or recent["total_pnl_bps"] <= 0:
        failed.append("recent_120d_pnl")
    if controls["status"] != "PASS":
        failed.append("shifted_random_control_lift")
    return not failed, failed


def select_gauntlet_candidate(asset_report: dict[str, Any], top_n: int = 5) -> dict[str, Any]:
    symbol = asset_report["symbol"]
    rows = []
    for choice in asset_report["top_10_by_train_score"][:top_n]:
        controls = _controls_for_choice(symbol, choice, random_runs=200)
        passed, failed = _candidate_passes(choice, controls)
        rows.append({"choice": choice, "controls": controls, "passed": passed, "failed": failed})
    selected = next((row for row in rows if row["passed"]), None)
    if selected is None:
        selected = rows[0]
    return {
        "symbol": symbol,
        "selection_policy": "first_top_train_candidate_that_passes_holdout_recent_and_controls",
        "selected": selected["choice"],
        "controls": selected["controls"],
        "passed": selected["passed"],
        "failed": selected["failed"],
        "tested_candidates": rows,
    }


def _series_for_choice(symbol: str, delay_bars: int, exit_bars: int) -> pd.Series:
    frame = build_asset_frame(symbol)
    signal = _absorption_base_long(frame).shift(delay_bars).fillna(False).astype(bool)
    return _pnl_series(frame, signal, exit_bars)


def _portfolio_from_choices(choices: dict[str, dict[str, Any]], weights: dict[str, float]) -> pd.Series:
    rows = []
    for symbol, choice in choices.items():
        pnl = _series_for_choice(symbol, int(choice["delay_bars"]), int(choice["exit_bars"]))
        for ts, value in pnl.items():
            rows.append({"timestamp": ts, "pnl_bps": float(value) * float(weights[symbol])})
    if not rows:
        return pd.Series(dtype=float)
    return pd.DataFrame(rows).groupby("timestamp")["pnl_bps"].sum().sort_index()


def _normalize_weights(raw: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in raw.values())
    if total <= 0:
        return {symbol: 1.0 / len(raw) for symbol in raw}
    return {symbol: max(0.0, float(value)) / total for symbol, value in raw.items()}


def build_portfolio_tests(choices: dict[str, dict[str, Any]]) -> dict[str, Any]:
    equal = {symbol: 1.0 / len(choices) for symbol in choices}
    inv_dd_raw = {
        symbol: 1.0 / max(250.0, float(choice["full"].get("max_drawdown_bps") or 9999.0))
        for symbol, choice in choices.items()
    }
    sol_anchor = _normalize_weights({"SOL": 0.50, "BTC": 0.25, "ETH": 0.25})
    weight_sets = {
        "equal_weight": equal,
        "inverse_drawdown_weight": _normalize_weights(inv_dd_raw),
        "sol_anchor_50_25_25": sol_anchor,
    }
    out: dict[str, Any] = {}
    for name, weights in weight_sets.items():
        pnl = _portfolio_from_choices(choices, weights)
        train, holdout = _split_pnl(pnl)
        stress_scale = sum(weight ** 2 for weight in weights.values())
        out[name] = {
            "weights": weights,
            "real": summarize_pnl(pnl.to_numpy(dtype=float)),
            "train": summarize_pnl(train.to_numpy(dtype=float)),
            "holdout": summarize_pnl(holdout.to_numpy(dtype=float)),
            "recent_120d": summarize_pnl(pnl[pnl.index >= pnl.index.max() - pd.Timedelta(days=120)].to_numpy(dtype=float)) if not pnl.empty else summarize_pnl(np.array([])),
            "walk_forward": _walk_forward(pnl),
            "monte_carlo": _monte_carlo(pnl),
            "scenario_stress": _scenario_stress(pnl, cost_scale=stress_scale),
        }
    return out


def build_report() -> dict[str, Any]:
    assets = [evaluate_grid(symbol) for symbol in SYMBOLS]
    controls = {
        item["symbol"]: _controls_for_choice(item["symbol"], item["selected_by_train_only"])
        for item in assets
    }
    gauntlet = {item["symbol"]: select_gauntlet_candidate(item) for item in assets}
    gauntlet_choices = {symbol: row["selected"] for symbol, row in gauntlet.items()}
    train_only_choices = {item["symbol"]: item["selected_by_train_only"] for item in assets}
    portfolios = {
        "train_only": build_portfolio_tests(train_only_choices),
        "gauntlet_selected": build_portfolio_tests(gauntlet_choices),
    }
    return {
        "schema_version": "absorption_parameter_sensitivity_v1",
        "report": "CROSS_ASSET_ABSORPTION_PARAMETER_SENSITIVITY",
        "research_only": True,
        "live_promotion": False,
        "strategy_candidate_generation": False,
        "selection_rule": "asset parameters selected by train-only score; holdout/control/stress are post-selection diagnostics",
        "delay_grid": list(DELAY_GRID),
        "exit_grid": list(EXIT_GRID),
        "asset_results": assets,
        "selected_controls": controls,
        "gauntlet_selected": gauntlet,
        "portfolio_tests": portfolios,
        "summary": {
            "selected": {
                item["symbol"]: {
                    "delay_bars": item["selected_by_train_only"]["delay_bars"],
                    "exit_bars": item["selected_by_train_only"]["exit_bars"],
                    "train_pf": item["selected_by_train_only"]["train"]["profit_factor"],
                    "holdout_pf": item["selected_by_train_only"]["holdout"]["profit_factor"],
                    "full_pf": item["selected_by_train_only"]["full"]["profit_factor"],
                    "full_pnl_bps": item["selected_by_train_only"]["full"]["total_pnl_bps"],
                }
                for item in assets
            },
            "gauntlet_selected": {
                symbol: {
                    "delay_bars": row["selected"]["delay_bars"],
                    "exit_bars": row["selected"]["exit_bars"],
                    "passed": row["passed"],
                    "failed": row["failed"],
                    "full_pf": row["selected"]["full"]["profit_factor"],
                    "full_pnl_bps": row["selected"]["full"]["total_pnl_bps"],
                }
                for symbol, row in gauntlet.items()
            },
            "portfolio_pf": {
                group: {
                    name: row["real"]["profit_factor"]
                    for name, row in tests.items()
                }
                for group, tests in portfolios.items()
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", default="analysis/reports/absorption_parameter_sensitivity_report.json")
    args = parser.parse_args()
    report = build_report()
    path = Path(args.save)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{report['report']} | assets={len(report['asset_results'])}")
    for symbol, row in report["summary"]["selected"].items():
        print(
            f"{symbol}: delay={row['delay_bars']} exit={row['exit_bars']} "
            f"PF={row['full_pf']} pnl={row['full_pnl_bps']}"
        )
    for symbol, row in report["summary"]["gauntlet_selected"].items():
        print(
            f"GAUNTLET {symbol}: delay={row['delay_bars']} exit={row['exit_bars']} "
            f"passed={row['passed']} failed={','.join(row['failed'])}"
        )
    for group, tests in report["portfolio_tests"].items():
        for name, row in tests.items():
            print(
                f"{group}/{name}: PF={row['real']['profit_factor']} pnl={row['real']['total_pnl_bps']} "
                f"wf={row['walk_forward']['status']} mc={row['monte_carlo']['status']} stress={row['scenario_stress']['status']}"
            )
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
