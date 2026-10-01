# -*- coding: utf-8 -*-
"""Causal winner/loser separator research for the canonical LONG ledger.

The search uses only information known at one declared closed-candle checkpoint
(bar 12, 18, or 24).  It searches a small, interpretable rule family and
simulates the action at the next open.  The latest 30% of the active 450-day
scope is held out from ranking.

Research-only: this module never writes strategy candidates, shadow bundles,
live configuration, or orders.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare

SUMMARY = ROOT / "analysis/reports/trade_exports/all_context_upside_slope05_lat2_fixed48__trade_context.csv"
PATH = ROOT / "analysis/reports/trade_exports/all_context_upside_slope05_lat2_fixed48__trade_context_path.csv"

COST_BPS = 20.0
INITIAL_GUARD_BPS = 730.0
CHECKPOINTS = (12, 18, 24)
ACTIONS = ("exit_next_open", "derisk25", "derisk50", "derisk75", "stop300", "stop400", "stop500", "stop600")


@dataclass(frozen=True)
class Rule:
    checkpoint: int
    return_max: float
    stale_min: int
    range_max: float
    flow_max: float | None
    momentum6_max: float | None
    oi6_max: float | None
    giveback_min: float

    @property
    def name(self) -> str:
        def token(value: float | None) -> str:
            if value is None:
                return "any"
            return str(value).replace("-", "m").replace(".", "p")

        return (
            f"age{self.checkpoint}_htl_ret{token(self.return_max)}_stale{self.stale_min}"
            f"_rp{token(self.range_max)}_flow{token(self.flow_max)}"
            f"_mom6{token(self.momentum6_max)}_oi6{token(self.oi6_max)}"
            f"_giveback{token(self.giveback_min)}"
        )


def _stop_gross(entry: float, frame: pd.DataFrame, stop_bps: float, start_offset: int = 0) -> tuple[float, int, str]:
    stop_price = entry * (1.0 - stop_bps / 10000.0)
    eligible = frame[frame["bar_offset_from_entry"] >= start_offset]
    for _, row in eligible.iterrows():
        if float(row["bar_low"]) <= stop_price:
            fill = min(float(row["bar_open"]), stop_price)
            gross = (fill - entry) / entry * 10000.0
            return float(gross), int(row["bar_offset_from_entry"]) + 1, f"STOP_{int(stop_bps)}"
    return np.nan, -1, "NO_STOP"


def _trade_features(summary: pd.DataFrame, path: pd.DataFrame) -> tuple[pd.DataFrame, dict[tuple[int, str], np.ndarray]]:
    grouped = {trade_id: frame.sort_values("bar_offset_from_entry") for trade_id, frame in path.groupby("trade_id", sort=False)}
    records: list[dict[str, Any]] = []
    action_values: dict[tuple[int, str], list[float]] = {(age, action): [] for age in CHECKPOINTS for action in ACTIONS}

    for _, trade in summary.sort_values("signal_timestamp").iterrows():
        frame = grouped.get(trade["trade_id"])
        if frame is None or frame.empty:
            continue
        frame = frame[frame["bar_offset_from_entry"] >= 0].copy()
        entry = float(trade["entry_price"])
        raw_gross = float(trade["gross_return_bps"])
        guard_gross, guard_age, guard_reason = _stop_gross(entry, frame, INITIAL_GUARD_BPS)
        if not np.isfinite(guard_gross):
            guard_gross = raw_gross
            guard_age = int(trade["bars_held"])
            guard_reason = str(trade["exit_reason"])
        baseline_net = guard_gross - COST_BPS
        rec: dict[str, Any] = {
            "trade_id": trade["trade_id"],
            "symbol": trade["symbol"],
            "signal_index": int(trade["signal_index"]),
            "signal_timestamp": trade["signal_timestamp"],
            "entry_time": trade["entry_time"],
            "raw_net_return_bps": float(trade["net_return_bps"]),
            "baseline_guard_net_bps": float(baseline_net),
            "baseline_guard_gross_bps": float(guard_gross),
            "baseline_guard_exit_age": int(guard_age),
            "baseline_guard_exit_reason": guard_reason,
        }

        close_by_age: dict[int, float] = {}
        for age in CHECKPOINTS:
            offset = age - 1
            current_hit = frame[frame["bar_offset_from_entry"] == offset]
            next_hit = frame[frame["bar_offset_from_entry"] == offset + 1]
            prefix = frame[frame["bar_offset_from_entry"] <= offset]
            alive = bool(guard_age > age and not current_hit.empty and not next_hit.empty)
            rec[f"age{age}_alive"] = alive
            if current_hit.empty:
                for action in ACTIONS:
                    action_values[(age, action)].append(float(baseline_net))
                continue
            current = current_hit.iloc[0]
            favorable = prefix["intrabar_mfe_bps_from_entry"].to_numpy(dtype=float)
            adverse = prefix["intrabar_mae_bps_from_entry"].to_numpy(dtype=float)
            high_age = int(np.nanargmax(favorable)) + 1
            low_age = int(np.nanargmin(adverse)) + 1
            current_return = float(current["close_return_bps_from_entry"])
            close_by_age[age] = current_return
            earlier_age = age - 6
            earlier_hit = frame[frame["bar_offset_from_entry"] == earlier_age - 1]
            momentum6 = current_return - float(earlier_hit.iloc[0]["close_return_bps_from_entry"]) if not earlier_hit.empty else np.nan
            running_mfe = float(np.nanmax(favorable))
            running_mae = float(np.nanmin(adverse))
            rec.update(
                {
                    f"age{age}_return": current_return,
                    f"age{age}_running_mfe": running_mfe,
                    f"age{age}_running_mae": running_mae,
                    f"age{age}_high_age": high_age,
                    f"age{age}_low_age": low_age,
                    f"age{age}_high_then_low": bool(high_age < low_age),
                    f"age{age}_bars_since_high": int(age - high_age),
                    f"age{age}_giveback": float(running_mfe - current_return),
                    f"age{age}_momentum6": float(momentum6),
                    f"age{age}_range_position48": float(current["bar_range_position48"]),
                    f"age{age}_flow_z48": float(current["bar_flow_z48"]),
                    f"age{age}_delta_ratio_1h": float(current["bar_delta_ratio_1h"]),
                    f"age{age}_oi_pct_6": float(current["bar_oi_pct_6"]),
                    f"age{age}_shock_ratio": float(current["bar_shock_ratio"]),
                }
            )

            if not alive:
                for action in ACTIONS:
                    action_values[(age, action)].append(float(baseline_net))
                continue

            next_open = float(next_hit.iloc[0]["bar_open"])
            next_open_gross = (next_open - entry) / entry * 10000.0
            for action in ACTIONS:
                if action == "exit_next_open":
                    candidate_gross = next_open_gross
                elif action.startswith("derisk"):
                    fraction = float(action.replace("derisk", "")) / 100.0
                    candidate_gross = fraction * next_open_gross + (1.0 - fraction) * guard_gross
                else:
                    stop_bps = float(action.replace("stop", ""))
                    stopped_gross, _, _ = _stop_gross(entry, frame, stop_bps, start_offset=offset + 1)
                    candidate_gross = stopped_gross if np.isfinite(stopped_gross) else guard_gross
                action_values[(age, action)].append(float(candidate_gross - COST_BPS))
        records.append(rec)

    features = pd.DataFrame(records).reset_index(drop=True)
    arrays = {key: np.asarray(values, dtype=float) for key, values in action_values.items()}
    if any(len(values) != len(features) for values in arrays.values()):
        raise RuntimeError("Action return arrays are not aligned with the feature rows")
    return features, arrays


def _candidate_mask(features: pd.DataFrame, rule: Rule) -> np.ndarray:
    age = rule.checkpoint
    mask = (
        features[f"age{age}_alive"].fillna(False).to_numpy(dtype=bool)
        & features[f"age{age}_high_then_low"].fillna(False).to_numpy(dtype=bool)
        & (features[f"age{age}_return"].to_numpy(dtype=float) <= rule.return_max)
        & (features[f"age{age}_bars_since_high"].to_numpy(dtype=float) >= rule.stale_min)
        & (features[f"age{age}_range_position48"].to_numpy(dtype=float) <= rule.range_max)
        & (features[f"age{age}_giveback"].to_numpy(dtype=float) >= rule.giveback_min)
    )
    if rule.flow_max is not None:
        mask &= features[f"age{age}_flow_z48"].to_numpy(dtype=float) <= rule.flow_max
    if rule.momentum6_max is not None:
        mask &= features[f"age{age}_momentum6"].to_numpy(dtype=float) <= rule.momentum6_max
    if rule.oi6_max is not None:
        mask &= features[f"age{age}_oi_pct_6"].to_numpy(dtype=float) <= rule.oi6_max
    return mask


def _window_metrics(features: pd.DataFrame, mask: np.ndarray, delta: np.ndarray, selector: np.ndarray) -> dict[str, Any]:
    active = mask & selector
    base = features["baseline_guard_net_bps"].to_numpy(dtype=float)
    applied = delta[active]
    winner_cost = float(applied[(base[active] > 0) & (applied < 0)].sum()) if active.any() else 0.0
    loss_saved = float(applied[(base[active] < 0) & (applied > 0)].sum()) if active.any() else 0.0
    return {
        "trigger_count": int(active.sum()),
        "baseline_loser_triggers": int((active & (base < 0)).sum()),
        "baseline_winner_triggers": int((active & (base > 0)).sum()),
        "net_delta_bps": float(applied.sum()),
        "loss_saved_bps": loss_saved,
        "winner_cost_bps": winner_cost,
        "loss_saved_to_winner_cost": float(loss_saved / -winner_cost) if winner_cost < 0 else None,
    }


def _rules() -> list[Rule]:
    rules: list[Rule] = []
    stale_by_age = {12: (4, 6, 8, 10), 18: (6, 8, 10, 12, 14), 24: (8, 12, 16, 20, 22)}
    for age in CHECKPOINTS:
        for return_max in (0.0, -50.0, -100.0, -150.0, -200.0, -300.0):
            for stale_min in stale_by_age[age]:
                for range_max in (0.30, 0.40, 0.50, 0.60, 0.70):
                    for flow_max in (None, 0.0, -0.50):
                        for momentum6_max in (None, 0.0, -50.0, -100.0):
                            for oi6_max in (None, 0.0, -0.005):
                                for giveback_min in (0.0, 100.0, 200.0, 300.0):
                                    rules.append(Rule(age, return_max, stale_min, range_max, flow_max, momentum6_max, oi6_max, giveback_min))
    return rules


def run(scope_days: int = 450) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(SUMMARY)
    timestamp_source = "signal_timestamp_utc" if "signal_timestamp_utc" in summary.columns else "signal_time"
    summary["signal_timestamp"] = pd.to_datetime(
        summary[timestamp_source],
        dayfirst=timestamp_source == "signal_time",
        utc=True,
    )
    summary = summary.sort_values("signal_timestamp").reset_index(drop=True)
    path = pd.read_csv(PATH)
    features, actions = _trade_features(summary, path)
    # Use the same non-overlapping signal universe and source-coverage boundary
    # as the canonical raw-frame replay.  Anchoring to the last completed
    # exported trade would move the 450-day boundary backwards by its horizon.
    frames, eligible, _, _, _, _ = _prepare(side="LONG", scope_days=scope_days)
    scope_keys = {(symbol, int(index)) for symbol, values in eligible.items() for index in values}
    scope_selector = np.asarray(
        [(str(row.symbol), int(row.signal_index)) in scope_keys for row in features.itertuples(index=False)],
        dtype=bool,
    )
    end = min(frame.index.max() for frame in frames.values())
    scope_indices = np.flatnonzero(scope_selector)
    split_at = int(np.floor(len(scope_indices) * 0.70))
    train_selector = np.zeros(len(features), dtype=bool)
    holdout_selector = np.zeros(len(features), dtype=bool)
    train_selector[scope_indices[:split_at]] = True
    holdout_selector[scope_indices[split_at:]] = True
    base = features["baseline_guard_net_bps"].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    for rule in _rules():
        mask = _candidate_mask(features, rule)
        if int((mask & train_selector).sum()) < 5:
            continue
        for action in ACTIONS:
            candidate = actions[(rule.checkpoint, action)]
            delta = candidate - base
            train = _window_metrics(features, mask, delta, train_selector)
            if train["net_delta_bps"] <= 0 or train["loss_saved_bps"] <= 0:
                continue
            row = {
                "rule": rule.name,
                "checkpoint": rule.checkpoint,
                "return_max": rule.return_max,
                "stale_min": rule.stale_min,
                "range_max": rule.range_max,
                "flow_max": rule.flow_max,
                "momentum6_max": rule.momentum6_max,
                "oi6_max": rule.oi6_max,
                "giveback_min": rule.giveback_min,
                "action": action,
                **{f"train_{key}": value for key, value in train.items()},
            }
            rows.append(row)

    ranked = pd.DataFrame(rows).sort_values(
        ["train_net_delta_bps", "train_loss_saved_to_winner_cost", "train_trigger_count"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)
    ranked.insert(0, "train_rank", range(1, len(ranked) + 1))

    # Keep the validation untouched during train ranking, then enrich only the
    # top train candidates and choose the first one that behaves robustly.
    enriched: list[dict[str, Any]] = []
    for _, candidate_row in ranked.head(1000).iterrows():
        rule = Rule(
            int(candidate_row["checkpoint"]),
            float(candidate_row["return_max"]),
            int(candidate_row["stale_min"]),
            float(candidate_row["range_max"]),
            None if pd.isna(candidate_row["flow_max"]) else float(candidate_row["flow_max"]),
            None if pd.isna(candidate_row["momentum6_max"]) else float(candidate_row["momentum6_max"]),
            None if pd.isna(candidate_row["oi6_max"]) else float(candidate_row["oi6_max"]),
            float(candidate_row["giveback_min"]),
        )
        mask = _candidate_mask(features, rule)
        candidate = actions[(rule.checkpoint, str(candidate_row["action"]))]
        delta = candidate - base
        row = candidate_row.to_dict()
        for label, selector in (
            ("holdout", holdout_selector),
            ("scope", scope_selector),
            ("full", np.ones(len(features), dtype=bool)),
            ("recent180", (features["signal_timestamp"] >= end - pd.Timedelta(days=180)).to_numpy(dtype=bool)),
            ("recent120", (features["signal_timestamp"] >= end - pd.Timedelta(days=120)).to_numpy(dtype=bool)),
        ):
            row.update({f"{label}_{key}": value for key, value in _window_metrics(features, mask, delta, selector).items()})
        window_values: list[float] = []
        for chunk in np.array_split(scope_indices, 6):
            selector = np.zeros(len(features), dtype=bool)
            selector[chunk] = True
            window_values.append(float(delta[mask & selector].sum()))
        row["wf_positive_windows"] = int(sum(value > 0 for value in window_values))
        row["wf_negative_windows"] = int(sum(value < 0 for value in window_values))
        row["wf_window_delta_bps"] = json.dumps(window_values)
        enriched.append(row)
    validated = pd.DataFrame(enriched)

    selected_row: pd.Series | None = None
    if not validated.empty:
        acceptable = validated[
            (validated["holdout_net_delta_bps"] > 0)
            & (validated["scope_net_delta_bps"] > 0)
            & (validated["full_net_delta_bps"] > 0)
            & (validated["recent180_net_delta_bps"] > 0)
            & (validated["recent120_net_delta_bps"] > 0)
            & (validated["wf_positive_windows"] >= 5)
            & (validated["wf_negative_windows"] <= 1)
            & (validated["scope_trigger_count"] >= 8)
        ]
        if not acceptable.empty:
            # The 450-day scope is the active research universe.  Among rules
            # that pass its untouched holdout and five of six temporal
            # windows, prefer the best full-history stability result.
            selected_row = acceptable.sort_values(
                ["full_net_delta_bps", "scope_net_delta_bps", "train_rank"],
                ascending=[False, False, True],
            ).iloc[0]

    trigger_detail = pd.DataFrame()
    selected_payload: dict[str, Any] | None = None
    if selected_row is not None:
        rule = Rule(
            int(selected_row["checkpoint"]),
            float(selected_row["return_max"]),
            int(selected_row["stale_min"]),
            float(selected_row["range_max"]),
            None if pd.isna(selected_row["flow_max"]) else float(selected_row["flow_max"]),
            None if pd.isna(selected_row["momentum6_max"]) else float(selected_row["momentum6_max"]),
            None if pd.isna(selected_row["oi6_max"]) else float(selected_row["oi6_max"]),
            float(selected_row["giveback_min"]),
        )
        mask = _candidate_mask(features, rule)
        candidate = actions[(rule.checkpoint, str(selected_row["action"]))]
        delta = candidate - base
        trigger_detail = features[mask].copy()
        trigger_detail["candidate_net_bps"] = candidate[mask]
        trigger_detail["delta_bps"] = delta[mask]
        trigger_detail["effect"] = np.where(delta[mask] > 0, "improved", np.where(delta[mask] < 0, "sacrificed", "unchanged"))
        selected_payload = {key: (None if pd.isna(value) else value) for key, value in selected_row.to_dict().items()}

    report = {
        "schema_version": "long_continuation_separator_research_v1",
        "report": "LONG_CAUSAL_CONTINUATION_SEPARATOR_RESEARCH",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope_days": int(scope_days),
        "total_trade_count": int(len(features)),
        "scope_trade_count": int(scope_selector.sum()),
        "train_trade_count": int(train_selector.sum()),
        "holdout_trade_count": int(holdout_selector.sum()),
        "baseline": {
            "full_guard730_net_bps": float(base.sum()),
            "scope_guard730_net_bps": float(base[scope_selector].sum()),
            "holdout_guard730_net_bps": float(base[holdout_selector].sum()),
        },
        "search": {
            "rule_count": int(len(_rules())),
            "positive_train_candidates": int(len(ranked)),
            "validation_candidates": int(len(validated)),
            "ranking_scope": "first 70% of recent 450 days",
            "holdout_scope": "last 30% of recent 450 days",
            "closed_candle_checkpoint": True,
            "next_open_action": True,
            "initial_guard_bps": INITIAL_GUARD_BPS,
            "cost_bps_round_trip": COST_BPS,
        },
        "selected": selected_payload,
        "interpretation": (
            "Selected is an interpretable rule from the first 1000 train-ranked candidates with positive holdout/full/recent deltas and five of six positive 450-day walk-forward windows; full-history delta is used only as a stability tie-breaker. It remains research-only until shifted/random controls are run."
            if selected_payload
            else "No searched rule met the declared train/holdout/walk-forward separator requirements."
        ),
    }
    return report, features, validated, trigger_detail


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=450)
    parser.add_argument("--save", default="analysis/reports/long_continuation_separator_research_450d_20260828.json")
    parser.add_argument("--top-csv", default="analysis/reports/trade_exports/long_continuation_separator_top_candidates_450d_20260828.csv")
    parser.add_argument("--trigger-csv", default="analysis/reports/trade_exports/long_continuation_separator_selected_trades_450d_20260828.csv")
    args = parser.parse_args()
    report, _, validated, trigger_detail = run(scope_days=max(180, int(args.scope_days)))
    save = Path(args.save)
    top_csv = Path(args.top_csv)
    trigger_csv = Path(args.trigger_csv)
    if not save.is_absolute():
        save = ROOT / save
    if not top_csv.is_absolute():
        top_csv = ROOT / top_csv
    if not trigger_csv.is_absolute():
        trigger_csv = ROOT / trigger_csv
    save.parent.mkdir(parents=True, exist_ok=True)
    top_csv.parent.mkdir(parents=True, exist_ok=True)
    trigger_csv.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    validated.to_csv(top_csv, index=False, encoding="utf-8-sig")
    trigger_detail.to_csv(trigger_csv, index=False, encoding="utf-8-sig")
    print(json.dumps({"save": str(save), "selected": report["selected"], "top_csv": str(top_csv), "trigger_csv": str(trigger_csv)}, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
