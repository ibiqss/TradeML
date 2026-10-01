# -*- coding: utf-8 -*-
"""Causal exit-rule screen for the frozen LONG 50k trade path.

This is an exploratory, research-only diagnostic.  It does not create a
strategy candidate, shadow bundle, live config, or order.  Rules are allowed
to observe a *closed* 1h bar only and execute at the next bar open.  The input
signal set is held fixed so the result measures exit impact rather than a
signal/exit mix; any promising rule still requires a canonical replay where
new signals can be admitted after an early exit.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
VERSION = "long_50k_exit_rule_screen_v1"
DEFAULT_TRADES = ROOT / "analysis/reports/long_50k_lifecycle_addon_trades_730d_20260829.csv"
DEFAULT_PATHS = ROOT / "analysis/reports/long_50k_lifecycle_addon_paths_730d_20260829.csv"
DEFAULT_SAVE = ROOT / "analysis/reports/long_50k_exit_rule_screen_730d_20260829.json"


def _summary(values: list[float] | np.ndarray) -> dict[str, Any]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    pos = a[a > 0]
    neg = a[a < 0]
    equity = np.cumsum(a)
    peak = np.maximum.accumulate(np.r_[0.0, equity])
    return {
        "trade_count": int(len(a)),
        "positive_trades": int(len(pos)),
        "negative_trades": int(len(neg)),
        "net_return_bps": float(a.sum()) if len(a) else 0.0,
        "winner_bps": float(pos.sum()) if len(pos) else 0.0,
        "loser_bps": float(neg.sum()) if len(neg) else 0.0,
        "loss_bps_abs": float(-neg.sum()) if len(neg) else 0.0,
        "profit_factor": float(pos.sum() / abs(neg.sum())) if len(neg) and neg.sum() else None,
        "max_drawdown_bps": float(np.max(peak[1:] - equity)) if len(a) else 0.0,
        "worst_loss_bps": float(a.min()) if len(a) else None,
        "median_bps": float(np.median(a)) if len(a) else None,
    }


def _ret(price: float, entry: float) -> float:
    return (float(price) / float(entry) - 1.0) * 10000.0


def _rule_name(kind: str, age: int, mfe: float | None, stale: int, close_max: float, mom6_max: float | None, lookback: int | None = None) -> str:
    suffix = "none" if mom6_max is None else str(int(mom6_max))
    mfe_name = "any" if mfe is None else str(int(mfe))
    lookback_name = "" if lookback is None else f"_lb{lookback}"
    return f"{kind}_age{age}_mfe{mfe_name}_stale{stale}_close{int(close_max)}_mom6{suffix}{lookback_name}"


def _replay_one(trade: dict[str, Any], path: dict[str, np.ndarray], rule: dict[str, Any] | None) -> dict[str, Any]:
    entry = float(trade["entry_price"])
    stop = entry * 0.90  # frozen hard stop: -1000 bps
    fees = float(trade.get("fees_bps", 0.0))
    slip = float(trade.get("slippage_bps", 0.0))
    # A stop/trigger lookup is equivalent to the row-by-row execution above,
    # but avoids iterating pandas Series for every rule in the screen.
    low = path["low"]
    opens = path["open"]
    offsets = path["bar_offset"]
    n = len(offsets)
    stop_positions = np.flatnonzero(np.isfinite(low) & (low <= stop))
    stop_pos = int(stop_positions[0]) if len(stop_positions) else None
    candidate_pos: int | None = None
    if rule is not None and n > 1:
        age = offsets
        mfe = path["running_mfe_bps"]
        stale = path["bars_since_high"]
        close_ret = path["close_return_bps_from_entry"]
        mfe_max = rule.get("mfe_max")
        mask = (
            np.isfinite(age) & (age >= float(rule["min_age"]))
            & np.isfinite(mfe)
            & np.isfinite(stale) & (stale >= float(rule["stale_min"]))
            & np.isfinite(close_ret) & (close_ret <= float(rule["close_max"]))
        )
        if mfe_max is not None:
            mask &= mfe <= float(mfe_max)
        if rule.get("kind") == "structure_break":
            lookback = int(rule["lookback"])
            prior_min = path[f"prior_close_min{lookback}"]
            close_px = path["close"]
            mask &= np.isfinite(prior_min) & (close_px < prior_min)
        mom6_max = rule.get("mom6_max")
        if mom6_max is not None:
            mom6 = path["close_return_6bar_bps"]
            mask &= np.isfinite(mom6) & (mom6 <= float(mom6_max))
        positions = np.flatnonzero(mask)
        if len(positions):
            # The trigger is only executable if it precedes the first stop.
            valid = positions[positions + 1 < n]
            if stop_pos is not None:
                valid = valid[valid < stop_pos]
            if len(valid):
                candidate_pos = int(valid[0])
    if stop_pos is not None and (candidate_pos is None or stop_pos < candidate_pos):
        op = float(opens[stop_pos])
        exit_bar, exit_price, trigger_bar, reason = int(offsets[stop_pos]), (op if op <= stop else stop), None, "HARD_STOP"
    elif candidate_pos is not None:
        # Closed-bar decision at bar N, executable at bar N+1 open.
        next_pos = candidate_pos + 1
        exit_bar, exit_price, trigger_bar, reason = int(offsets[next_pos]), float(opens[next_pos]), int(offsets[candidate_pos]), "CAUSAL_RULE"
    else:
        # Use the frozen realised result when the exploratory rule never fires.
        return {"net_return_bps": float(trade["realised_net_bps"]), "exit_reason": str(trade["exit_reason"]), "exit_bar": int(trade["path_bars"]) - 1, "trigger_bar": None}
    gross = _ret(exit_price, entry)
    return {
        "net_return_bps": float(gross - fees - slip),
        "exit_reason": reason,
        "exit_bar": exit_bar,
        "trigger_bar": trigger_bar,
    }


def _apply_rule(trades: pd.DataFrame, paths: dict[str, dict[str, np.ndarray]], rule: dict[str, Any] | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in trades.to_dict("records"):
        replay = _replay_one(record, paths[str(record["trade_id"])], rule)
        rows.append({
            "trade_id": record["trade_id"],
            "signal_time": record["signal_time"],
            "label": record["label"],
            "base_net_return_bps": float(record["realised_net_bps"]),
            **replay,
        })
    return pd.DataFrame(rows).sort_values("signal_time").reset_index(drop=True)


def _result(name: str, rule: dict[str, Any] | None, frame: pd.DataFrame, latest: pd.Timestamp, earliest: pd.Timestamp) -> dict[str, Any]:
    frame = frame.copy()
    base = frame["base_net_return_bps"].to_numpy(float)
    changed = frame["net_return_bps"].to_numpy(float)
    recent = frame[pd.to_datetime(frame["signal_time"], utc=True) >= latest - pd.Timedelta(days=120)]
    holdout = frame[pd.to_datetime(frame["signal_time"], utc=True) >= earliest + (latest - earliest) * 0.70]
    dev = frame[pd.to_datetime(frame["signal_time"], utc=True) < earliest + (latest - earliest) * 0.70]
    loser_saved = frame[(frame.base_net_return_bps < 0) & (frame.net_return_bps > frame.base_net_return_bps + 1e-9)]
    winner_sacrificed = frame[(frame.base_net_return_bps > 0) & (frame.net_return_bps < frame.base_net_return_bps - 1e-9)]
    rule_exits = frame[frame.exit_reason == "CAUSAL_RULE"]
    return {
        "name": name,
        "rule": rule,
        "full": _summary(changed),
        "recent_120d": _summary(recent.net_return_bps),
        "holdout_30pct": _summary(holdout.net_return_bps),
        "development_70pct": _summary(dev.net_return_bps),
        "stress_30bps": _summary(changed - 30.0),
        "delta_vs_baseline_bps": float(changed.sum() - base.sum()),
        "development_delta_bps": float(dev.net_return_bps.sum() - dev.base_net_return_bps.sum()),
        "holdout_delta_bps": float(holdout.net_return_bps.sum() - holdout.base_net_return_bps.sum()),
        "loser_saved_count": int(len(loser_saved)),
        "loser_saved_bps": float((loser_saved.net_return_bps - loser_saved.base_net_return_bps).sum()),
        "winner_sacrificed_count": int(len(winner_sacrificed)),
        "winner_sacrificed_bps": float((winner_sacrificed.net_return_bps - winner_sacrificed.base_net_return_bps).sum()),
        "loss_save_to_winner_cost_ratio": float((loser_saved.net_return_bps - loser_saved.base_net_return_bps).sum() / abs((winner_sacrificed.net_return_bps - winner_sacrificed.base_net_return_bps).sum())) if len(winner_sacrificed) else None,
        "causal_exit_count": int(len(rule_exits)),
        "causal_exit_positive_count": int((rule_exits.net_return_bps > 0).sum()),
        "causal_exit_negative_count": int((rule_exits.net_return_bps < 0).sum()),
        "exit_reason_counts": frame.exit_reason.value_counts().to_dict(),
        "fixed_signal_set_warning": "early exits do not reopen signals; canonical replay required",
    }


def _feature_snapshot(paths: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    columns = ["close_return_bps_from_entry", "running_mfe_bps", "running_mae_bps", "bars_since_high", "close_return_3bar_bps", "close_return_6bar_bps", "oi_pct_6", "oi_pct_24", "funding_z_48", "flow_z48"]
    for offset in (6, 12, 18, 24, 36, 48):
        at = paths[paths.bar_offset == offset]
        block: dict[str, Any] = {"rows": int(len(at))}
        for label, group in at.groupby("label"):
            metrics: dict[str, Any] = {"n": int(len(group))}
            for column in columns:
                values = pd.to_numeric(group[column], errors="coerce").dropna()
                metrics[column] = {"median": float(values.median()) if len(values) else None, "q25": float(values.quantile(0.25)) if len(values) else None, "q75": float(values.quantile(0.75)) if len(values) else None}
            block[str(label)] = metrics
        # Rank AUC is a compact descriptive measure of how much this
        # checkpoint feature separates WIN from LOSS.  It is not used as an
        # optimizer objective and is omitted when one class is absent.
        if {"WIN", "LOSS"}.issubset(block):
            aucs: dict[str, Any] = {}
            for column in columns:
                sample = at[[column, "label"]].copy()
                sample[column] = pd.to_numeric(sample[column], errors="coerce")
                sample = sample.dropna()
                positive = sample[sample.label == "WIN"][column]
                negative = sample[sample.label == "LOSS"][column]
                if len(positive) and len(negative):
                    # P(X_win > X_loss), with ties receiving half credit.
                    ranks = sample[column].rank(method="average")
                    n_pos, n_neg = len(positive), len(negative)
                    raw = (ranks[sample.label == "WIN"].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
                    aucs[column] = {"auc": float(raw), "directionless_auc": float(max(raw, 1.0 - raw)), "n": int(len(sample))}
            block["rank_auc"] = aucs
        out[str(offset)] = block
    return out


def run(*, trades_path: Path = DEFAULT_TRADES, paths_path: Path = DEFAULT_PATHS, save_path: Path = DEFAULT_SAVE) -> dict[str, Any]:
    trades = pd.read_csv(trades_path)
    paths_frame = pd.read_csv(paths_path)
    paths: dict[str, dict[str, np.ndarray]] = {}
    path_columns = ["bar_offset", "open", "low", "close", "running_mfe_bps", "bars_since_high", "close_return_bps_from_entry", "close_return_6bar_bps"]
    for tid, group in paths_frame.groupby("trade_id", sort=False):
        ordered = group.sort_values("bar_offset")
        arrays = {column: pd.to_numeric(ordered[column], errors="coerce").to_numpy(float) for column in path_columns}
        close_series = pd.Series(arrays["close"])
        for lookback in (6, 12):
            arrays[f"prior_close_min{lookback}"] = close_series.shift(1).rolling(lookback, min_periods=lookback).min().to_numpy(float)
        paths[str(tid)] = arrays
    trades["signal_time"] = pd.to_datetime(trades["signal_time"], utc=True)
    latest = trades.signal_time.max()
    earliest = trades.signal_time.min()
    rules: list[tuple[str, dict[str, Any] | None]] = [("baseline", None)]
    # No-progress rules target trades that have not built enough upside by a
    # closed checkpoint.  They deliberately do not use future MFE/MAE.
    for age in (12, 18, 24, 30):
        for mfe in (100.0, 200.0, 300.0, 500.0):
            for stale in (3, 6, 9, 12):
                for close_max in (-50.0, 0.0, 50.0):
                    for mom6 in (None, 0.0):
                        rule = {"kind": "no_progress", "min_age": age, "mfe_max": mfe, "stale_min": stale, "close_max": close_max, "mom6_max": mom6}
                        rules.append((_rule_name("no_progress", age, mfe, stale, close_max, mom6), rule))
    # A genuine continuation failure should also break the prior closed-bar
    # structure, not merely be below entry.  Keep this smaller family
    # deliberately predeclared; it is a diagnostic, not a parameter optimizer.
    for age in (18, 24, 30):
        for lookback in (6, 12):
            for stale in (6, 12):
                for close_max in (0.0, 50.0):
                    for mom6 in (None, 0.0):
                        for mfe in (None, 500.0):
                            rule = {"kind": "structure_break", "min_age": age, "mfe_max": mfe, "stale_min": stale, "close_max": close_max, "mom6_max": mom6, "lookback": lookback}
                            rules.append((_rule_name("structure_break", age, mfe, stale, close_max, mom6, lookback), rule))
    results: list[dict[str, Any]] = []
    for name, rule in rules:
        replay = _apply_rule(trades, paths, rule)
        results.append(_result(name, rule, replay, latest, earliest))
    base = results[0]
    ranked = sorted(results[1:], key=lambda r: (r["development_delta_bps"], r["holdout_delta_bps"], r["loss_save_to_winner_cost_ratio"] or -999), reverse=True)
    report = {
        "schema_version": VERSION,
        "report": "LONG_50K_CAUSAL_EXIT_RULE_SCREEN",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "source": {"trades_path": str(trades_path), "paths_path": str(paths_path), "trade_count": int(len(trades)), "timeframe": "1h", "hard_stop_bps": 1000, "execution": "closed bar N -> next bar N+1 open", "base_profile_exit": "MAX_TIME fallback"},
        "baseline": base,
        "feature_snapshot": _feature_snapshot(paths_frame),
        "results": results,
        "development_ranked_top20": ranked[:20],
        "interpretation": "The screen is a causal diagnostic, not a promotion gate. A rule is not acceptable merely because it reduces drawdown: the holdout delta and loser-saved versus winner-sacrificed balance must survive, then the full signal stream must be replayed with early exits reopening eligibility.",
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trades", default=str(DEFAULT_TRADES))
    parser.add_argument("--paths", default=str(DEFAULT_PATHS))
    parser.add_argument("--save", default=str(DEFAULT_SAVE))
    args = parser.parse_args()
    report = run(trades_path=Path(args.trades), paths_path=Path(args.paths), save_path=Path(args.save))
    print(json.dumps({"baseline": report["baseline"], "top": report["development_ranked_top20"][:10]}, ensure_ascii=False, indent=2))
    print(f"Saved: {args.save}")


if __name__ == "__main__":
    main()
