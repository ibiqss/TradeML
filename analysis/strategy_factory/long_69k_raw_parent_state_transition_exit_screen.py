# -*- coding: utf-8 -*-
"""Small preregistered market-state transition exit screen for raw LONG core."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "analysis/reports"
TRADES = REPORTS / "long_69k_raw_parent_trade_autopsy_20260831.csv"
PATHS = REPORTS / "long_69k_raw_parent_hourly_paths_20260831.csv"
EXIT_LEDGER = REPORTS / "long_69k_raw_parent_exit_hypothesis_screen_20260831.csv"
REPORT = REPORTS / "long_69k_raw_parent_state_transition_exit_screen_20260831.json"
CSV = REPORTS / "long_69k_raw_parent_state_transition_exit_screen_20260831.csv"
COST_BPS = 20.0

NF = "nf18_mfe100_close75_stale10"
COLLAPSE = "collapse36_mfe300_give80_stale18"

RULES = {
    "nf_flow_deterioration": {"alarm": NF, "flow_delta_chg6_lt0": True},
    "nf_flow_oi_adverse": {"alarm": NF, "flow_z48_chg6_lt0": True, "oi_pct_24_chg6_gt0": True},
    "collapse_flow_oi_adverse": {"alarm": COLLAPSE, "flow_z48_chg6_lt0": True, "oi_pct_24_chg6_gt0": True},
    "collapse_flow_delta_oi_adverse": {"alarm": COLLAPSE, "flow_delta_chg6_lt0": True, "oi_pct_24_chg6_gt0": True},
}


def _summary(series: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
    w, l = x[x > 0], x[x < 0]
    eq = np.cumsum(x); peak = np.maximum.accumulate(np.r_[0.0, eq])
    return {"n": int(len(x)), "net_bps": float(x.sum()), "pf": float(w.sum() / abs(l.sum())) if len(l) else None,
            "dd_bps": float(np.max(peak[1:] - eq)) if len(x) else 0.0}


def _metrics(frame: pd.DataFrame) -> dict[str, Any]:
    delta = frame["alt_bps"] - frame["base_bps"]
    win = frame["outcome"] == "WIN"; loss = ~win; fired = frame["fired"]
    return {"base": _summary(frame["base_bps"]), "alternative": _summary(frame["alt_bps"]),
            "delta_bps": float(delta.sum()), "triggers": int(fired.sum()),
            "winner_sacrifice_bps": float(delta.loc[win & (delta < 0)].sum()),
            "winner_improved_bps": float(delta.loc[win & (delta > 0)].sum()),
            "loser_saved_bps": float(delta.loc[loss & (delta > 0)].sum()),
            "loser_harmed_bps": float(delta.loc[loss & (delta < 0)].sum())}


def _evaluate(frame: pd.DataFrame) -> dict[str, Any]:
    f = frame.sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    folds = [_metrics(f.iloc[idx]) for idx in np.array_split(np.arange(len(f)), 5)]
    return {"full": _metrics(f), "train": _metrics(f.iloc[:150]), "tune": _metrics(f.iloc[150:200]),
            "lockbox": _metrics(f.iloc[200:250]), "positive_folds": int(sum(x["delta_bps"] > 0 for x in folds)),
            "folds": folds, "by_symbol": {s: _metrics(g) for s, g in f.groupby("symbol", sort=True)}}


def run() -> dict[str, Any]:
    t = pd.read_csv(TRADES).sort_values(["signal_time", "symbol"], kind="stable").reset_index(drop=True)
    p = pd.read_csv(PATHS)
    e = pd.read_csv(EXIT_LEDGER)
    for frame in (t, p, e): frame["trade_id"] = frame["trade_id"].astype(str)
    if len(t) != 250 or not np.isclose(t["source_net_bps"].sum(), 69255.74988684537, atol=1e-6):
        raise RuntimeError("Frozen parent mismatch")

    previous = p[["trade_id", "bar_age", "flow_delta", "flow_z48", "oi_pct_24"]].copy()
    previous["bar_age"] += 6
    previous = previous.rename(columns={c: f"{c}_m6" for c in ("flow_delta", "flow_z48", "oi_pct_24")})
    state = p.merge(previous, on=["trade_id", "bar_age"], how="left")
    for c in ("flow_delta", "flow_z48", "oi_pct_24"):
        state[f"{c}_chg6"] = state[c] - state[f"{c}_m6"]

    results = []; ledgers = []
    for name, rule in RULES.items():
        alarm = e.loc[(e["scenario"] == rule["alarm"]) & (e["exit_reason"] != "SOURCE_EXIT"), ["trade_id", "trigger_age"]].copy()
        alarm["trigger_age"] = alarm["trigger_age"].astype(int)
        hit = alarm.merge(state, left_on=["trade_id", "trigger_age"], right_on=["trade_id", "bar_age"], how="left")
        condition = pd.Series(True, index=hit.index)
        if rule.get("flow_delta_chg6_lt0"): condition &= hit["flow_delta_chg6"] < 0
        if rule.get("flow_z48_chg6_lt0"): condition &= hit["flow_z48_chg6"] < 0
        if rule.get("oi_pct_24_chg6_gt0"): condition &= hit["oi_pct_24_chg6"] > 0
        selected = hit.loc[condition, ["trade_id", "close_return_bps", "trigger_age", "flow_delta_chg6", "flow_z48_chg6", "oi_pct_24_chg6"]]
        ledger = t[["trade_id", "symbol", "signal_time", "outcome", "source_net_bps"]].rename(columns={"source_net_bps": "base_bps"})
        ledger = ledger.merge(selected, on="trade_id", how="left")
        ledger["fired"] = ledger["trigger_age"].notna()
        ledger["alt_bps"] = ledger["base_bps"]
        ledger.loc[ledger["fired"], "alt_bps"] = ledger.loc[ledger["fired"], "close_return_bps"] - COST_BPS
        ledger.insert(0, "rule", name)
        metrics = _evaluate(ledger)
        results.append({"name": name, "rule": rule, "metrics": metrics})
        ledgers.append(ledger)
    eligible = [x for x in results if x["metrics"]["train"]["delta_bps"] > 0 and x["metrics"]["tune"]["delta_bps"] > 0]
    eligible.sort(key=lambda x: min(x["metrics"]["train"]["delta_bps"], x["metrics"]["tune"]["delta_bps"]), reverse=True)
    selected = eligible[0] if eligible else None
    lockbox_pass = bool(selected and selected["metrics"]["lockbox"]["delta_bps"] > 0)
    payload = {"schema_version": "long_69k_raw_parent_state_transition_exit_screen_v1", "research_only": True,
               "rules": RULES, "results": results, "selected_pre_lockbox": selected,
               "selected_lockbox_pass": lockbox_pass,
               "decision": "RAW_REPLAY_REQUIRED" if lockbox_pass else "NO_ROBUST_STATE_TRANSITION_EXIT"}
    REPORT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.concat(ledgers, ignore_index=True).to_csv(CSV, index=False)
    return payload


if __name__ == "__main__":
    result = run()
    print(json.dumps({"decision": result["decision"], "selected": result["selected_pre_lockbox"], "results": [
        {"name": x["name"], "train": x["metrics"]["train"]["delta_bps"], "tune": x["metrics"]["tune"]["delta_bps"],
         "lockbox": x["metrics"]["lockbox"]["delta_bps"], "full": x["metrics"]["full"]["delta_bps"]} for x in result["results"]]}, indent=2, ensure_ascii=False))
