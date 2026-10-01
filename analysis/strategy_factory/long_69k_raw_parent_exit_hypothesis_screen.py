# -*- coding: utf-8 -*-
"""Causal exit hypotheses for the frozen raw 69k LONG parent.

Rules are intentionally few and fixed from descriptive path families.  Model
selection uses the first 80% (train+tune); the final 20% is reported only as a
lockbox.  Results remain paired diagnostics until the selected rule is replayed
from the raw signal stream with the rolling scheduler.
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

from analysis.pipeline_contracts import canonical_hash  # noqa: E402


VERSION = "long_69k_raw_parent_exit_hypothesis_screen_v1"
COST_BPS = 20.0
TRADES = ROOT / "analysis/reports/long_69k_raw_parent_trade_autopsy_20260831.csv"
PATHS = ROOT / "analysis/reports/long_69k_raw_parent_hourly_paths_20260831.csv"
REPORT = ROOT / "analysis/reports/long_69k_raw_parent_exit_hypothesis_screen_20260831.json"
LEDGER = ROOT / "analysis/reports/long_69k_raw_parent_exit_hypothesis_screen_20260831.csv"


NF_RULES: dict[str, dict[str, float]] = {
    "nf12_mfe75_close50_stale6": {"age": 12, "max_mfe": 75, "max_close": -50, "stale": 6},
    "nf18_mfe100_close75_stale10": {"age": 18, "max_mfe": 100, "max_close": -75, "stale": 10},
    "nf24_mfe125_close100_stale12": {"age": 24, "max_mfe": 125, "max_close": -100, "stale": 12},
}

COLLAPSE_RULES: dict[str, dict[str, float]] = {
    "collapse24_mfe200_give75_stale12": {"age": 24, "min_mfe": 200, "giveback": 0.75, "stale": 12, "max_close": 0},
    "collapse30_mfe250_give75_stale15": {"age": 30, "min_mfe": 250, "giveback": 0.75, "stale": 15, "max_close": 0},
    "collapse36_mfe300_give80_stale18": {"age": 36, "min_mfe": 300, "giveback": 0.80, "stale": 18, "max_close": 0},
}


def _summary(values: pd.Series) -> dict[str, Any]:
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    winners = array[array > 0]
    losers = array[array < 0]
    equity = np.cumsum(array)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    return {
        "trade_count": int(len(array)),
        "net_return_bps": float(array.sum()) if len(array) else 0.0,
        "profit_factor": float(winners.sum() / abs(losers.sum())) if len(losers) else None,
        "max_drawdown_bps": float(np.max(peak[1:] - equity)) if len(array) else 0.0,
        "worst_trade_bps": float(array.min()) if len(array) else None,
    }


def _trigger_nf(group: pd.DataFrame, rule: dict[str, float]) -> pd.Series | None:
    eligible = group.loc[
        (group["inside_source_trade"])
        & (group["bar_age"] >= int(rule["age"]))
        & (group["running_mfe_bps"] <= float(rule["max_mfe"]))
        & (group["close_return_bps"] <= float(rule["max_close"]))
        & (group["bars_since_high"] >= int(rule["stale"]))
    ]
    return eligible.iloc[0] if len(eligible) else None


def _trigger_collapse(group: pd.DataFrame, rule: dict[str, float]) -> pd.Series | None:
    peak = group["running_mfe_bps"].clip(lower=1e-9)
    giveback = (peak - group["close_return_bps"]) / peak
    eligible = group.loc[
        (group["inside_source_trade"])
        & (group["bar_age"] >= int(rule["age"]))
        & (group["running_mfe_bps"] >= float(rule["min_mfe"]))
        & (giveback >= float(rule["giveback"]))
        & (group["bars_since_high"] >= int(rule["stale"]))
        & (group["close_return_bps"] <= float(rule["max_close"]))
    ]
    return eligible.iloc[0] if len(eligible) else None


def _scenario(
    trades: pd.DataFrame,
    grouped_paths: dict[str, pd.DataFrame],
    *,
    name: str,
    nf: dict[str, float] | None = None,
    collapse: dict[str, float] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for trade in trades.to_dict(orient="records"):
        group = grouped_paths[str(trade["trade_id"])]
        triggers: list[tuple[str, pd.Series]] = []
        if nf is not None:
            hit = _trigger_nf(group, nf)
            if hit is not None:
                triggers.append(("NO_FOLLOW_THROUGH", hit))
        if collapse is not None:
            hit = _trigger_collapse(group, collapse)
            if hit is not None:
                triggers.append(("PROFIT_COLLAPSE", hit))
        if triggers:
            reason, trigger = min(triggers, key=lambda item: int(item[1]["bar_age"]))
            alternative = float(trigger["close_return_bps"] - COST_BPS)
            trigger_age: int | None = int(trigger["bar_age"])
        else:
            reason = "SOURCE_EXIT"
            alternative = float(trade["source_net_bps"])
            trigger_age = None
        delta = alternative - float(trade["source_net_bps"])
        rows.append({
            "scenario": name,
            "trade_id": str(trade["trade_id"]),
            "symbol": str(trade["symbol"]),
            "signal_time": str(trade["signal_time"]),
            "baseline_outcome": str(trade["outcome"]),
            "path_family": str(trade["path_family"]),
            "baseline_net_bps": float(trade["source_net_bps"]),
            "alternative_net_bps": alternative,
            "delta_bps": delta,
            "exit_reason": reason,
            "trigger_age": trigger_age,
        })
    return pd.DataFrame(rows).sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)


def _period_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    baseline = _summary(frame["baseline_net_bps"])
    alternative = _summary(frame["alternative_net_bps"])
    triggered = frame["exit_reason"] != "SOURCE_EXIT"
    loss_rows = frame["baseline_outcome"] == "LOSS"
    win_rows = frame["baseline_outcome"] == "WIN"
    return {
        "baseline": baseline,
        "alternative": alternative,
        "delta_bps": float(frame["delta_bps"].sum()),
        "trigger_count": int(triggered.sum()),
        "loser_saved_bps": float(frame.loc[loss_rows & (frame["delta_bps"] > 0), "delta_bps"].sum()),
        "loser_harmed_bps": float(frame.loc[loss_rows & (frame["delta_bps"] < 0), "delta_bps"].sum()),
        "winner_improved_bps": float(frame.loc[win_rows & (frame["delta_bps"] > 0), "delta_bps"].sum()),
        "winner_sacrificed_bps": float(frame.loc[win_rows & (frame["delta_bps"] < 0), "delta_bps"].sum()),
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    train = frame.iloc[:150]
    tune = frame.iloc[150:200]
    lockbox = frame.iloc[200:250]
    folds = []
    for number, indexes in enumerate(np.array_split(np.arange(len(frame)), 5), start=1):
        fold = frame.iloc[indexes]
        folds.append({"fold": number, **_period_metrics(fold)})
    return {
        "full": _period_metrics(frame),
        "train": _period_metrics(train),
        "tune": _period_metrics(tune),
        "lockbox": _period_metrics(lockbox),
        "folds": folds,
        "positive_delta_folds": int(sum(item["delta_bps"] > 0.0 for item in folds)),
        "by_symbol": {symbol: _period_metrics(group) for symbol, group in frame.groupby("symbol", sort=True)},
    }


def run() -> tuple[dict[str, Any], pd.DataFrame]:
    trades = pd.read_csv(TRADES).sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    paths = pd.read_csv(PATHS)
    grouped_paths = {str(trade_id): group.sort_values("bar_age", kind="stable") for trade_id, group in paths.groupby("trade_id", sort=False)}
    scenarios: list[tuple[str, dict[str, float] | None, dict[str, float] | None]] = [("baseline", None, None)]
    scenarios.extend((name, rule, None) for name, rule in NF_RULES.items())
    scenarios.extend((name, None, rule) for name, rule in COLLAPSE_RULES.items())
    for nf_name, nf in NF_RULES.items():
        for collapse_name, collapse in COLLAPSE_RULES.items():
            scenarios.append((f"{nf_name}__{collapse_name}", nf, collapse))

    results: list[dict[str, Any]] = []
    ledgers: list[pd.DataFrame] = []
    for name, nf, collapse in scenarios:
        ledger = _scenario(trades, grouped_paths, name=name, nf=nf, collapse=collapse)
        ledgers.append(ledger)
        results.append({"name": name, "no_follow_through": nf, "profit_collapse": collapse, "metrics": _evaluate(ledger)})

    eligible = [
        item for item in results
        if item["name"] != "baseline"
        and item["metrics"]["train"]["delta_bps"] > 0.0
        and item["metrics"]["tune"]["delta_bps"] > 0.0
    ]
    eligible.sort(key=lambda item: (float(item["metrics"]["train"]["delta_bps"]), float(item["metrics"]["tune"]["delta_bps"])), reverse=True)
    selected = eligible[0] if eligible else None
    lockbox_pass = bool(selected and selected["metrics"]["lockbox"]["delta_bps"] > 0.0)
    report = {
        "schema_version": VERSION,
        "report": "LONG_69K_RAW_PARENT_EXIT_HYPOTHESIS_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "contract": {
            "population": "exact frozen 250 parent trades",
            "selection": "rank train only among rules with positive train and tune; inspect lockbox after selection",
            "fill": "closed-bar exit at that close less the canonical 20 bps round-trip cost",
            "paired_diagnostic_only": True,
        },
        "rules": {"no_follow_through": NF_RULES, "profit_collapse": COLLAPSE_RULES},
        "results": results,
        "selected_pre_lockbox": selected,
        "selected_lockbox_pass": lockbox_pass,
        "decision": {
            "status": "PROCEED_TO_RAW_STREAM_REPLAY" if lockbox_pass else "NO_ROBUST_EXIT_OVERLAY",
            "reason": "A positive paired screen is not adopted until raw signal/scheduler replay and stress/timing controls pass.",
        },
    }
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    return report, pd.concat(ledgers, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(REPORT))
    parser.add_argument("--ledger", default=str(LEDGER))
    args = parser.parse_args()
    report, ledger = run()
    report_path = Path(args.save).resolve()
    ledger_path = Path(args.ledger).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(ledger_path, index=False, encoding="utf-8-sig", float_format="%.12g")
    report["ledger"] = {"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "rows": len(ledger)}
    report["report_hash"] = canonical_hash({**report, "report_hash": None})
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    compact = []
    for item in report["results"]:
        metrics = item["metrics"]
        compact.append({
            "name": item["name"],
            "full_delta": metrics["full"]["delta_bps"],
            "train_delta": metrics["train"]["delta_bps"],
            "tune_delta": metrics["tune"]["delta_bps"],
            "lockbox_delta": metrics["lockbox"]["delta_bps"],
            "folds": metrics["positive_delta_folds"],
            "winner_sacrificed": metrics["full"]["winner_sacrificed_bps"],
            "loser_saved": metrics["full"]["loser_saved_bps"],
        })
    print(json.dumps({"decision": report["decision"], "selected": report["selected_pre_lockbox"], "compact": compact}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
