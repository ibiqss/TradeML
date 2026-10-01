# -*- coding: utf-8 -*-
"""Deep, causal audit of the canonical LONG winner/loss separation problem.

The report has two jobs:

1. Measure when winner and loser paths become distinguishable using only
   information available at a declared closed candle.
2. Test a compact family of two-stage risk-state policies with a chronological
   development/validation/test split.  The final test slice is not used for
   ranking.

This module is research-only.  It does not create a strategy candidate,
shadow bundle, live configuration, or order.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_path_risk_state_research import (  # noqa: E402
    GUARD_BPS,
    HORIZON_BARS,
    RiskStatePolicy,
    _canonical_rows,
    _prepare,
    _replay,
)
from analysis.strategy_factory.research_experiment import summarize_rows  # noqa: E402


ENTRY_LATENCY = 2
ROUND_TRIP_COST_BPS = 20.0
CHECKPOINTS = (6, 12, 18, 24, 30, 36)
SHIFT_BARS = (-12, -6, -4, -2, -1, 1, 2, 4, 6, 12)
SELECTED_REFERENCE = RiskStatePolicy(
    "staged12_10_rp70_to24_12_rp60_stop300",
    12,
    12,
    10,
    0.70,
    0.0,
    24,
    12,
    0.60,
    -50.0,
    6,
    300.0,
    True,
    0.0,
)


def _key(row: dict[str, Any]) -> tuple[str, str, str]:
    return str(row["symbol"]), str(row["signal_time"]), str(row["entry_time"])


def _finite(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _gross_pools(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"])))
    values = np.asarray([float(row["net_return_bps"]) for row in ordered], dtype=float)
    winners = float(values[values > 0].sum()) if len(values) else 0.0
    losers = float(values[values < 0].sum()) if len(values) else 0.0
    equity = np.concatenate(([0.0], np.cumsum(values))) if len(values) else np.asarray([0.0])
    drawdown = equity - np.maximum.accumulate(equity)
    return {
        "trade_count": int(len(values)),
        "positive_trades": int((values > 0).sum()),
        "negative_trades": int((values <= 0).sum()),
        "gross_winner_bps": winners,
        "gross_loser_bps": losers,
        "net_return_bps": float(values.sum()),
        "profit_factor": float(winners / -losers) if losers < 0 else None,
        "max_drawdown_bps": float(-drawdown.min()),
        "loss_to_winner_pct": float(-losers / winners * 100.0) if winners > 0 else None,
        "net_capture_pct": float(values.sum() / winners * 100.0) if winners > 0 else None,
    }


def _run_policy(
    frames: dict[str, pd.DataFrame], indices: dict[str, list[int]], policy: RiskStatePolicy
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
        rows.extend(_replay(frame, indices[symbol], policy))
    return sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"])))


def _paired(base_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], pd.DataFrame]:
    base = {_key(row): row for row in base_rows}
    candidate = {_key(row): row for row in candidate_rows}
    records: list[dict[str, Any]] = []
    for key in sorted(set(base) & set(candidate)):
        before = float(base[key]["net_return_bps"])
        after = float(candidate[key]["net_return_bps"])
        delta = after - before
        records.append(
            {
                "symbol": key[0],
                "signal_time": key[1],
                "entry_time": key[2],
                "baseline_net_bps": before,
                "candidate_net_bps": after,
                "delta_bps": delta,
                "baseline_outcome": "winner" if before > 0 else "loser",
                "changed": abs(delta) > 1e-9,
                "candidate_exit_reason": candidate[key].get("exit_reason"),
                "warning_count": candidate[key].get("warning_count"),
                "confirmation_bars": candidate[key].get("confirmation_bars"),
            }
        )
    table = pd.DataFrame(records)
    changed = table[table["changed"]] if not table.empty else table
    positive_loser = changed[(changed["baseline_outcome"] == "loser") & (changed["delta_bps"] > 0)]
    negative_loser = changed[(changed["baseline_outcome"] == "loser") & (changed["delta_bps"] < 0)]
    winner_cost = changed[(changed["baseline_outcome"] == "winner") & (changed["delta_bps"] < 0)]
    winner_help = changed[(changed["baseline_outcome"] == "winner") & (changed["delta_bps"] > 0)]
    saved = float(positive_loser["delta_bps"].sum()) if len(positive_loser) else 0.0
    cost = float(winner_cost["delta_bps"].sum()) if len(winner_cost) else 0.0
    summary = {
        "paired_trade_count": int(len(table)),
        "changed_trade_count": int(len(changed)),
        "improved_loser_count": int(len(positive_loser)),
        "worsened_loser_count": int(len(negative_loser)),
        "sacrificed_winner_count": int(len(winner_cost)),
        "improved_winner_count": int(len(winner_help)),
        "loss_saved_bps": saved,
        "worsened_loser_cost_bps": float(negative_loser["delta_bps"].sum()) if len(negative_loser) else 0.0,
        "winner_cost_bps": cost,
        "winner_help_bps": float(winner_help["delta_bps"].sum()) if len(winner_help) else 0.0,
        "net_delta_bps": float(table["delta_bps"].sum()) if len(table) else 0.0,
        "loss_saved_to_winner_cost": float(saved / -cost) if cost < 0 else None,
    }
    return summary, table


def _path_snapshots(
    frames: dict[str, pd.DataFrame], base_rows: list[dict[str, Any]]
) -> pd.DataFrame:
    context = (
        "range_position48",
        "flow_delta",
        "flow_z48",
        "delta_ratio_1h",
        "agg_delta_ratio_1h",
        "large_delta_ratio_50k",
        "oi_pct_6",
        "oi_pct_24",
        "funding_z_48",
        "relative_strength_24",
        "peer_basket_return_24",
        "return24",
        "rvol20",
        "close_location",
        "shock_ratio",
        "efficiency_96",
        "atr_rank_240",
    )
    records: list[dict[str, Any]] = []
    for trade in base_rows:
        symbol = str(trade["symbol"])
        frame = frames[symbol]
        entry_index = int(trade["entry_index"])
        exit_index = int(trade["exit_index"])
        signal_index = int(trade["signal_index"])
        entry = float(trade["entry_price"])
        final_net = float(trade["net_return_bps"])
        signal = frame.iloc[signal_index]
        signal_record = {
            "symbol": symbol,
            "signal_time": trade["signal_time"],
            "checkpoint": 0,
            "baseline_net_bps": final_net,
            "is_loser": int(final_net <= 0),
            "is_tail_loss": int(final_net <= -300.0),
        }
        for name in context:
            signal_record[f"signal_{name}"] = _finite(signal.get(name))
        records.append(signal_record)

        for age in CHECKPOINTS:
            current = entry_index + age - 1
            following = current + 1
            if current >= exit_index or following >= len(frame):
                continue
            prefix = frame.iloc[entry_index : current + 1]
            highs = (pd.to_numeric(prefix["high"], errors="coerce").to_numpy(dtype=float) - entry) / entry * 10000.0
            lows = (pd.to_numeric(prefix["low"], errors="coerce").to_numpy(dtype=float) - entry) / entry * 10000.0
            closes = (pd.to_numeric(prefix["close"], errors="coerce").to_numpy(dtype=float) - entry) / entry * 10000.0
            high_age = int(np.nanargmax(highs)) + 1
            low_age = int(np.nanargmin(lows)) + 1
            row = frame.iloc[current]
            next_open = float(frame.iloc[following]["open"])
            exit_now_net = (next_open - entry) / entry * 10000.0 - ROUND_TRIP_COST_BPS
            rec: dict[str, Any] = {
                "symbol": symbol,
                "signal_time": trade["signal_time"],
                "checkpoint": age,
                "baseline_net_bps": final_net,
                "exit_next_open_net_bps": float(exit_now_net),
                "exit_delta_bps": float(exit_now_net - final_net),
                "is_loser": int(final_net <= 0),
                "is_tail_loss": int(final_net <= -300.0),
                "cp_return_bps": float(closes[-1]),
                "cp_running_mfe_bps": float(np.nanmax(highs)),
                "cp_running_mae_bps": float(np.nanmin(lows)),
                "cp_giveback_bps": float(np.nanmax(highs) - closes[-1]),
                "cp_recovery_from_low_bps": float(closes[-1] - np.nanmin(lows)),
                "cp_high_age": high_age,
                "cp_low_age": low_age,
                "cp_high_then_low": int(high_age < low_age),
                "cp_bars_since_high": int(age - high_age),
                "cp_bars_since_low": int(age - low_age),
                "cp_above_entry_ratio": float((closes > 0).mean()),
                "cp_down_close_ratio6": float((np.diff(closes[-7:]) < 0).mean()) if len(closes) >= 7 else math.nan,
                "cp_new_high_count": int(np.sum(np.r_[True, highs[1:] > np.maximum.accumulate(highs)[:-1]])),
                "cp_new_low_count": int(np.sum(np.r_[True, lows[1:] < np.minimum.accumulate(lows)[:-1]])),
            }
            for lag in (3, 6, 12):
                rec[f"cp_momentum{lag}_bps"] = float(closes[-1] - closes[-lag - 1]) if len(closes) > lag else math.nan
            for name in context:
                current_value = _finite(row.get(name))
                rec[f"cp_{name}"] = current_value
                lag_index = current - 6
                prior = _finite(frame.iloc[lag_index].get(name)) if lag_index >= entry_index else math.nan
                rec[f"cp_change6_{name}"] = current_value - prior if math.isfinite(current_value) and math.isfinite(prior) else math.nan
            records.append(rec)
    table = pd.DataFrame(records)
    table["signal_time"] = pd.to_datetime(table["signal_time"], utc=True)
    return table.sort_values(["signal_time", "symbol", "checkpoint"]).reset_index(drop=True)


def _auc(values: pd.Series, labels: pd.Series) -> float | None:
    frame = pd.DataFrame({"value": pd.to_numeric(values, errors="coerce"), "label": labels}).dropna()
    if frame.empty or frame["label"].nunique() < 2:
        return None
    ranks = frame["value"].rank(method="average").to_numpy(dtype=float)
    y = frame["label"].to_numpy(dtype=int)
    positives = int(y.sum())
    negatives = int(len(y) - positives)
    return float((ranks[y == 1].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def _univariate(snapshot: pd.DataFrame, checkpoint: int, target: str) -> list[dict[str, Any]]:
    current = snapshot[snapshot["checkpoint"] == checkpoint].copy()
    ignored = {
        "checkpoint",
        "baseline_net_bps",
        "exit_next_open_net_bps",
        "exit_delta_bps",
        "is_loser",
        "is_tail_loss",
    }
    feature_names = [name for name in current.columns if name.startswith(("cp_", "signal_")) and name not in ignored]
    chunks = [current.iloc[index] for index in np.array_split(np.arange(len(current)), 6) if len(index)]
    rows: list[dict[str, Any]] = []
    for feature in feature_names:
        auc = _auc(current[feature], current[target])
        if auc is None:
            continue
        loser_median = pd.to_numeric(current.loc[current[target] == 1, feature], errors="coerce").median()
        winner_median = pd.to_numeric(current.loc[current[target] == 0, feature], errors="coerce").median()
        direction = 1 if loser_median > winner_median else -1
        fold_directions: list[int] = []
        for chunk in chunks:
            if chunk[target].nunique() < 2:
                continue
            loss_value = pd.to_numeric(chunk.loc[chunk[target] == 1, feature], errors="coerce").median()
            win_value = pd.to_numeric(chunk.loc[chunk[target] == 0, feature], errors="coerce").median()
            if pd.notna(loss_value) and pd.notna(win_value) and loss_value != win_value:
                fold_directions.append(1 if loss_value > win_value else -1)
        symbol_directions: list[int] = []
        for _, group in current.groupby("symbol"):
            if group[target].nunique() < 2:
                continue
            loss_value = pd.to_numeric(group.loc[group[target] == 1, feature], errors="coerce").median()
            win_value = pd.to_numeric(group.loc[group[target] == 0, feature], errors="coerce").median()
            if pd.notna(loss_value) and pd.notna(win_value) and loss_value != win_value:
                symbol_directions.append(1 if loss_value > win_value else -1)
        rows.append(
            {
                "checkpoint": int(checkpoint),
                "target": target,
                "feature": feature,
                "auc": float(auc),
                "separation_auc": float(max(auc, 1.0 - auc)),
                "loser_median": float(loser_median) if pd.notna(loser_median) else None,
                "winner_median": float(winner_median) if pd.notna(winner_median) else None,
                "loser_direction": "higher" if direction > 0 else "lower",
                "fold_direction_agreement": float(sum(item == direction for item in fold_directions) / len(fold_directions)) if fold_directions else None,
                "symbol_direction_agreement": float(sum(item == direction for item in symbol_directions) / len(symbol_directions)) if symbol_directions else None,
                "non_missing": int(pd.to_numeric(current[feature], errors="coerce").notna().sum()),
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            row["fold_direction_agreement"] or 0.0,
            row["symbol_direction_agreement"] or 0.0,
            row["separation_auc"],
        ),
        reverse=True,
    )


def _split_selectors(rows: list[dict[str, Any]]) -> dict[str, set[tuple[str, str, str]]]:
    keys = [_key(row) for row in sorted(rows, key=lambda row: (str(row["signal_time"]), str(row["symbol"])))]
    first = int(len(keys) * 0.60)
    second = int(len(keys) * 0.80)
    return {"development": set(keys[:first]), "validation": set(keys[first:second]), "test": set(keys[second:])}


def _paired_slice(table: pd.DataFrame, keys: set[tuple[str, str, str]]) -> dict[str, Any]:
    if table.empty:
        return {"trade_count": 0, "net_delta_bps": 0.0}
    tuples = list(zip(table["symbol"], table["signal_time"], table["entry_time"]))
    current = table[np.asarray([item in keys for item in tuples], dtype=bool)]
    changed = current[current["changed"]]
    saved = changed[(changed["baseline_outcome"] == "loser") & (changed["delta_bps"] > 0)]["delta_bps"].sum()
    winner_cost = changed[(changed["baseline_outcome"] == "winner") & (changed["delta_bps"] < 0)]["delta_bps"].sum()
    return {
        "trade_count": int(len(current)),
        "changed_trade_count": int(len(changed)),
        "baseline_loser_share_changed": float((changed["baseline_outcome"] == "loser").mean()) if len(changed) else None,
        "loss_saved_bps": float(saved),
        "winner_cost_bps": float(winner_cost),
        "net_delta_bps": float(current["delta_bps"].sum()),
        "delta_per_trade_bps": float(current["delta_bps"].mean()) if len(current) else 0.0,
        "loss_saved_to_winner_cost": float(saved / -winner_cost) if winner_cost < 0 else None,
    }


def _policy_grid() -> list[RiskStatePolicy]:
    policies: list[RiskStatePolicy] = []
    confirmation_pairs = ((18, 8), (18, 10), (24, 12), (24, 16), (30, 16), (30, 20))
    for warning_stale, warning_range, confirmation_pair, confirmation_range, floor, momentum, stop in product(
        (8, 10, 12),
        (0.60, 0.70),
        confirmation_pairs,
        (0.50, 0.60),
        (-150.0, -50.0, 0.0),
        (3, 6, 12),
        (250.0, 300.0, 400.0),
    ):
        confirmation_age, confirmation_stale = confirmation_pair
        flow = True
        name = (
            f"w12_s{warning_stale}_rp{int(warning_range*100)}_c{confirmation_age}"
            f"_s{confirmation_stale}_rp{int(confirmation_range*100)}_f{int(abs(floor))}"
            f"_m{momentum}_sl{int(stop)}_flow{int(flow)}"
        )
        policies.append(
            RiskStatePolicy(
                name,
                12,
                12,
                warning_stale,
                warning_range,
                0.0,
                confirmation_age,
                confirmation_stale,
                confirmation_range,
                floor,
                momentum,
                stop,
                flow,
                0.0,
            )
        )
    return policies


def _policy_search(
    frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], base_rows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    selectors = _split_selectors(base_rows)
    scored: list[dict[str, Any]] = []
    for policy in _policy_grid():
        rows = _run_policy(frames, eligible, policy)
        paired, table = _paired(base_rows, rows)
        development = _paired_slice(table, selectors["development"])
        validation = _paired_slice(table, selectors["validation"])
        eligible_for_rank = (
            development["changed_trade_count"] >= 8
            and validation["changed_trade_count"] >= 3
            and development["net_delta_bps"] > 0
            and validation["net_delta_bps"] > 0
            and (development["baseline_loser_share_changed"] or 0.0) >= 0.70
            and (validation["baseline_loser_share_changed"] or 0.0) >= 0.60
        )
        robust_rate = min(development["delta_per_trade_bps"], validation["delta_per_trade_bps"])
        item = {
            "policy": asdict(policy),
            "eligible_for_rank": bool(eligible_for_rank),
            "robust_rank_score": float(robust_rate) if eligible_for_rank else None,
            "development": development,
            "validation": validation,
            "paired_full_descriptive": paired,
        }
        scored.append(item)
    ranked = sorted(
        [item for item in scored if item["eligible_for_rank"]],
        key=lambda item: (float(item["robust_rank_score"]), float(item["validation"]["net_delta_bps"])),
        reverse=True,
    )
    selected = ranked[0] if ranked else None
    if selected is None:
        selected_policy = SELECTED_REFERENCE
        selected_rows = _run_policy(frames, eligible, selected_policy)
        selection_note = "No grid member passed development/validation gates; reference policy retained for diagnosis."
    else:
        selected_policy = RiskStatePolicy(**selected["policy"])
        selected_rows = _run_policy(frames, eligible, selected_policy)
        selection_note = "Ranked on development and validation only; final test metrics were attached after selection."
    paired, table = _paired(base_rows, selected_rows)
    selected_output = {
        "selection_note": selection_note,
        "policy": asdict(selected_policy),
        "development": _paired_slice(table, selectors["development"]),
        "validation": _paired_slice(table, selectors["validation"]),
        "test_untouched_for_parameter_ranking": _paired_slice(table, selectors["test"]),
        "full_descriptive": paired,
        "candidate_summary": _gross_pools(selected_rows),
    }
    return scored, selected_output, selected_rows


def _controls(
    frames: dict[str, pd.DataFrame], eligible: dict[str, list[int]], policy: RiskStatePolicy,
    base_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    _, paired_table = _paired(base_rows, candidate_rows)
    chunks = [chunk for chunk in np.array_split(np.arange(len(paired_table)), 6) if len(chunk)]
    delta_windows = [float(paired_table.iloc[chunk]["delta_bps"].sum()) for chunk in chunks]
    symbol_delta = {
        symbol: float(group["delta_bps"].sum()) for symbol, group in paired_table.groupby("symbol")
    }
    shifted: dict[str, Any] = {}
    baseline_policy = RiskStatePolicy("baseline_guard730", 0, 0, 0, 1.0, 0.0, 0, 0, 1.0, 0.0, 0, GUARD_BPS, False)
    for shift in SHIFT_BARS:
        moved = {
            symbol: [index + shift for index in indices if 0 <= index + shift < len(frames[symbol])]
            for symbol, indices in eligible.items()
        }
        shifted_base = _run_policy(frames, moved, baseline_policy)
        shifted_candidate = _run_policy(frames, moved, policy)
        paired, _ = _paired(shifted_base, shifted_candidate)
        shifted[str(shift)] = {
            "baseline_net_bps": _gross_pools(shifted_base)["net_return_bps"],
            "candidate_net_bps": _gross_pools(shifted_candidate)["net_return_bps"],
            "module_delta_bps": paired["net_delta_bps"],
        }
    values = np.asarray([float(row["net_return_bps"]) for row in candidate_rows], dtype=float)
    rng = np.random.default_rng(20260828)
    bootstrap = rng.choice(values, size=(1000, len(values)), replace=True).sum(axis=1)
    return {
        "delta_walk_forward": {
            "window_delta_bps": delta_windows,
            "positive_windows": int(sum(value > 0 for value in delta_windows)),
            "status": "PASS" if sum(value > 0 for value in delta_windows) >= 5 else "FAIL",
        },
        "module_delta_by_symbol": symbol_delta,
        "module_delta_shifted": shifted,
        "positive_shift_count": int(sum(item["module_delta_bps"] > 0 for item in shifted.values())),
        "monte_carlo": {
            "runs": 1000,
            "p05_final_bps": float(np.quantile(bootstrap, 0.05)),
            "p50_final_bps": float(np.quantile(bootstrap, 0.50)),
            "status": "PASS" if float(np.quantile(bootstrap, 0.05)) > 0 else "FAIL",
        },
    }


def run(scope_days: int = 730) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames, eligible, _, regime, source, source_result = _prepare(side="LONG", scope_days=scope_days)
    base_rows = _canonical_rows(frames, eligible, guard_bps=GUARD_BPS)
    raw_rows = _canonical_rows(frames, eligible, guard_bps=None)
    snapshots = _path_snapshots(frames, base_rows)
    feature_rows: list[dict[str, Any]] = []
    for checkpoint in (0, *CHECKPOINTS):
        for target in ("is_loser", "is_tail_loss"):
            feature_rows.extend(_univariate(snapshots, checkpoint, target)[:25])
    feature_table = pd.DataFrame(feature_rows)

    scored, selected, selected_rows = _policy_search(frames, eligible, base_rows)
    selected_policy = RiskStatePolicy(**selected["policy"])
    controls = _controls(frames, eligible, selected_policy, base_rows, selected_rows)
    _, selected_trade_table = _paired(base_rows, selected_rows)
    scored_table = pd.DataFrame(
        [
            {
                "policy": item["policy"]["name"],
                "eligible_for_rank": item["eligible_for_rank"],
                "robust_rank_score": item["robust_rank_score"],
                "development_delta_bps": item["development"]["net_delta_bps"],
                "validation_delta_bps": item["validation"]["net_delta_bps"],
                "development_changed": item["development"]["changed_trade_count"],
                "validation_changed": item["validation"]["changed_trade_count"],
                "full_delta_bps_descriptive": item["paired_full_descriptive"]["net_delta_bps"],
            }
            for item in scored
        ]
    ).sort_values(["eligible_for_rank", "robust_rank_score"], ascending=[False, False], na_position="last")
    report = {
        "schema_version": "long_risk_state_deep_dive_v1",
        "report": "LONG_RISK_STATE_DEEP_DIVE",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {
            "days": int(scope_days),
            "regime": regime,
            "symbols": sorted(frames),
            "source": str(source.relative_to(ROOT)).replace("\\", "/"),
            "candidate_id": source_result.get("spec", {}).get("candidate_id"),
            "trade_count": len(base_rows),
        },
        "method": {
            "entry_latency_bars": ENTRY_LATENCY,
            "horizon_bars": HORIZON_BARS,
            "initial_guard_bps": GUARD_BPS,
            "cost_bps": ROUND_TRIP_COST_BPS,
            "closed_candle_only": True,
            "next_bar_execution": True,
            "chronological_split": "60% development / 20% validation / 20% untouched test for parameter ranking",
            "caveat": "The path-state family was discovered before this run; the last 20% is untouched by this parameter grid, not a pristine family-level holdout.",
        },
        "baseline_raw_fixed48": _gross_pools(raw_rows),
        "baseline_guard730": _gross_pools(base_rows),
        "feature_separation": {
            "interpretation": "AUC is diagnostic only. Features are ranked by direction consistency across chronological folds and symbols before raw separation strength.",
            "top_by_checkpoint_and_target": feature_rows,
        },
        "policy_search": {
            "tested": int(len(scored)),
            "eligible_after_development_validation_gates": int(sum(item["eligible_for_rank"] for item in scored)),
            "ranking_did_not_use_test": True,
            "selected": selected,
            "top_development_validation": [item for item in sorted(
                [row for row in scored if row["eligible_for_rank"]],
                key=lambda row: float(row["robust_rank_score"]), reverse=True,
            )[:20]],
        },
        "selected_controls": controls,
        "selected_status": "PENDING",
    }
    test_metrics = selected["test_untouched_for_parameter_ranking"]
    report["selected_status"] = "PASS" if (
        test_metrics["net_delta_bps"] > 0
        and controls["delta_walk_forward"]["status"] == "PASS"
        and controls["positive_shift_count"] >= 7
        and controls["monte_carlo"]["status"] == "PASS"
    ) else "FAIL"
    report["report_hash"] = canonical_hash({"scope": report["scope"], "selected": selected, "controls": controls})
    return report, snapshots, feature_table, scored_table, selected_trade_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--save", default="analysis/reports/long_risk_state_deep_dive_730d_20260828.json")
    parser.add_argument("--prefix", default="analysis/reports/trade_exports/long_risk_state_deep_dive_730d_20260828")
    args = parser.parse_args()
    report, snapshots, features, scored, selected_trades = run(max(60, int(args.scope_days)))
    output = Path(args.save)
    if not output.is_absolute():
        output = ROOT / output
    prefix = Path(args.prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    snapshots.to_csv(f"{prefix}__snapshots.csv", index=False)
    features.to_csv(f"{prefix}__feature_separation.csv", index=False)
    scored.to_csv(f"{prefix}__policy_grid.csv", index=False)
    selected_trades.to_csv(f"{prefix}__selected_trades.csv", index=False)
    print(json.dumps({
        "save": str(output),
        "selected": report["policy_search"]["selected"]["policy"]["name"],
        "status": report["selected_status"],
        "test_delta_bps": report["policy_search"]["selected"]["test_untouched_for_parameter_ranking"]["net_delta_bps"],
        "full_delta_bps": report["policy_search"]["selected"]["full_descriptive"]["net_delta_bps"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
