# -*- coding: utf-8 -*-
"""Causal single-context gates on two previously failed LONG exit alarms.

The base alarms are descriptive candidates from the raw parent path autopsy.
This screen asks a narrower question: can one trigger-time context dimension
avoid recovery-winner sacrifice? Thresholds are fitted on train triggers only;
tune is a required stability check and the final 50 trades stay a lockbox.

This remains a paired diagnostic. It cannot change the frozen strategy or
become a candidate without raw signal/scheduler replay and full validation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TRADES = ROOT / "analysis/reports/long_69k_raw_parent_trade_autopsy_20260831.csv"
PATHS = ROOT / "analysis/reports/long_69k_raw_parent_hourly_paths_20260831.csv"
EXIT_LEDGER = ROOT / "analysis/reports/long_69k_raw_parent_exit_hypothesis_screen_20260831.csv"
REPORT = ROOT / "analysis/reports/long_69k_raw_parent_context_gated_exit_screen_20260831.json"
CSV = ROOT / "analysis/reports/long_69k_raw_parent_context_gated_exit_screen_20260831.csv"

SCENARIOS = ("nf18_mfe100_close75_stale10", "collapse36_mfe300_give80_stale18")
FEATURES = (
    "flow_z48", "oi_pct_6", "oi_pct_24", "funding_z_48",
    "relative_strength_24", "peer_basket_return_24", "atr_rank_240",
    "compression_ratio96", "range_position48", "shock_ratio", "rvol20",
    "close_location",
)
QUANTILES = (0.33, 0.50, 0.67)
COST_BPS = 20.0


def _summary(values: pd.Series) -> dict[str, Any]:
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    win = array[array > 0]
    loss = array[array < 0]
    equity = np.cumsum(array)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    return {
        "trade_count": int(len(array)), "net_bps": float(array.sum()),
        "gross_win_bps": float(win.sum()), "gross_loss_bps": float(loss.sum()),
        "profit_factor": float(win.sum() / abs(loss.sum())) if len(loss) else None,
        "max_drawdown_bps": float(np.max(peak[1:] - equity)) if len(array) else 0.0,
    }


def _period(frame: pd.DataFrame) -> dict[str, Any]:
    win = frame["baseline_outcome"] == "WIN"
    loss = frame["baseline_outcome"] == "LOSS"
    delta = frame["alternative_net_bps"] - frame["baseline_net_bps"]
    fired = frame["gate_fired"]
    return {
        "baseline": _summary(frame["baseline_net_bps"]),
        "alternative": _summary(frame["alternative_net_bps"]),
        "delta_bps": float(delta.sum()), "trigger_count": int(fired.sum()),
        "source_winners_triggered": int((fired & win).sum()),
        "source_losers_triggered": int((fired & loss).sum()),
        "loser_saved_bps": float(delta.loc[loss & (delta > 0)].sum()),
        "loser_harmed_bps": float(delta.loc[loss & (delta < 0)].sum()),
        "winner_improved_bps": float(delta.loc[win & (delta > 0)].sum()),
        "winner_sacrificed_bps": float(delta.loc[win & (delta < 0)].sum()),
    }


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    frame = frame.sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    folds = [_period(frame.iloc[index]) for index in np.array_split(np.arange(len(frame)), 5)]
    return {
        "full": _period(frame), "train": _period(frame.iloc[:150]),
        "tune": _period(frame.iloc[150:200]), "lockbox": _period(frame.iloc[200:250]),
        "positive_folds": int(sum(item["delta_bps"] > 0 for item in folds)),
        "folds": folds,
        "by_symbol": {key: _period(group) for key, group in frame.groupby("symbol", sort=True)},
    }


def _base_frame(trades: pd.DataFrame, paths: pd.DataFrame, exits: pd.DataFrame, scenario: str) -> pd.DataFrame:
    ordered = trades.sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    result = ordered[["trade_id", "symbol", "signal_time", "outcome", "source_net_bps"]].rename(
        columns={"outcome": "baseline_outcome", "source_net_bps": "baseline_net_bps"}
    )
    scenario_rows = exits.loc[exits["scenario"] == scenario, ["trade_id", "trigger_age", "exit_reason"]].copy()
    scenario_rows["has_base_trigger"] = scenario_rows["exit_reason"] != "SOURCE_EXIT"
    result = result.merge(scenario_rows[["trade_id", "trigger_age", "has_base_trigger"]], on="trade_id", how="left")
    hit = result.loc[result["has_base_trigger"].fillna(False), ["trade_id", "trigger_age"]].copy()
    hit["trigger_age"] = hit["trigger_age"].astype(int)
    snapshots = hit.merge(paths, left_on=["trade_id", "trigger_age"], right_on=["trade_id", "bar_age"], how="left")
    keep = ["trade_id", "close_return_bps", *FEATURES]
    result = result.merge(snapshots[keep], on="trade_id", how="left")
    return result.sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)


def _apply_gate(base: pd.DataFrame, feature: str, direction: str, threshold: float) -> pd.DataFrame:
    frame = base.copy()
    values = pd.to_numeric(frame[feature], errors="coerce")
    context = values <= threshold if direction == "low" else values >= threshold
    frame["gate_fired"] = frame["has_base_trigger"].fillna(False) & context.fillna(False)
    frame["alternative_net_bps"] = frame["baseline_net_bps"]
    frame.loc[frame["gate_fired"], "alternative_net_bps"] = frame.loc[frame["gate_fired"], "close_return_bps"] - COST_BPS
    return frame


def run() -> dict[str, Any]:
    trades = pd.read_csv(TRADES)
    trades["trade_id"] = trades["trade_id"].astype(str)
    paths = pd.read_csv(PATHS)
    paths["trade_id"] = paths["trade_id"].astype(str)
    exits = pd.read_csv(EXIT_LEDGER)
    exits["trade_id"] = exits["trade_id"].astype(str)
    if len(trades) != 250 or not np.isclose(trades["source_net_bps"].sum(), 69255.74988684537, atol=1e-6):
        raise RuntimeError("Frozen raw parent mismatch")

    results: list[dict[str, Any]] = []
    ledgers: list[pd.DataFrame] = []
    for scenario in SCENARIOS:
        base = _base_frame(trades, paths, exits, scenario)
        train_hits = base.iloc[:150].loc[base.iloc[:150]["has_base_trigger"].fillna(False)]
        for feature in FEATURES:
            available = pd.to_numeric(train_hits[feature], errors="coerce").dropna()
            if len(available) < 8:
                continue
            for quantile in QUANTILES:
                threshold = float(available.quantile(quantile))
                for direction in ("low", "high"):
                    name = f"{scenario}__{feature}_{direction}_q{int(quantile * 100)}"
                    ledger = _apply_gate(base, feature, direction, threshold)
                    ledger.insert(0, "screen", name)
                    metrics = _evaluate(ledger)
                    results.append({
                        "name": name, "base_alarm": scenario, "feature": feature,
                        "direction": direction, "train_quantile": quantile,
                        "threshold": threshold, "metrics": metrics,
                    })
                    ledgers.append(ledger[[
                        "screen", "trade_id", "symbol", "signal_time", "baseline_outcome",
                        "baseline_net_bps", "alternative_net_bps", "gate_fired",
                        "has_base_trigger", "trigger_age", feature,
                    ]].rename(columns={feature: "context_value"}))

    eligible = [
        item for item in results
        if item["metrics"]["train"]["delta_bps"] > 0
        and item["metrics"]["tune"]["delta_bps"] > 0
        and item["metrics"]["train"]["trigger_count"] >= 3
        and item["metrics"]["tune"]["trigger_count"] >= 1
    ]
    eligible.sort(key=lambda item: min(item["metrics"]["train"]["delta_bps"], item["metrics"]["tune"]["delta_bps"]), reverse=True)
    selected = eligible[0] if eligible else None
    selected_lockbox_pass = bool(selected and selected["metrics"]["lockbox"]["delta_bps"] > 0)
    report = {
        "schema_version": "long_69k_raw_parent_context_gated_exit_screen_v1",
        "report": "LONG_69K_RAW_PARENT_CONTEXT_GATED_EXIT_SCREEN",
        "research_only": True,
        "contract": {
            "population": "exact frozen 250 parent trades",
            "threshold_fit": "train-trigger quantiles only",
            "tune_requirement": "positive train and tune delta",
            "lockbox": "last 50 trades inspected only after pre-lockbox selection",
            "warning": "paired diagnostic; scheduler not rebuilt",
        },
        "tested_screen_count": len(results), "results": results,
        "eligible_pre_lockbox_count": len(eligible),
        "selected_pre_lockbox": selected,
        "selected_lockbox_pass": selected_lockbox_pass,
        "decision": {
            "status": "RAW_STREAM_REPLAY_REQUIRED" if selected_lockbox_pass else "NO_ROBUST_CONTEXT_GATED_EXIT",
            "reason": "A gate needs positive train, tune and unseen lockbox before raw scheduler replay; this screen alone cannot alter the core.",
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.concat(ledgers, ignore_index=True).to_csv(CSV, index=False)
    return report


if __name__ == "__main__":
    payload = run()
    chosen = payload["selected_pre_lockbox"]
    print(json.dumps({
        "tested": payload["tested_screen_count"],
        "eligible_pre_lockbox": payload["eligible_pre_lockbox_count"],
        "selected": None if chosen is None else {
            "name": chosen["name"], "threshold": chosen["threshold"],
            "train": chosen["metrics"]["train"], "tune": chosen["metrics"]["tune"],
            "lockbox": chosen["metrics"]["lockbox"], "full": chosen["metrics"]["full"],
        },
        "selected_lockbox_pass": payload["selected_lockbox_pass"],
        "decision": payload["decision"],
        "report": str(REPORT), "csv": str(CSV),
    }, indent=2, ensure_ascii=False))
