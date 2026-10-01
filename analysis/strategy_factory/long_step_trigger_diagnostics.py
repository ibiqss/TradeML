# -*- coding: utf-8 -*-
"""Compare rescued losers and sacrificed winners at each MFE stop trigger.

The report is a causal checkpoint diagnostic for the frozen classic LONG
ledger.  Trigger-time fields use only candles through the first closed bar
that reaches +200/+300/+400/+600 MFE.  Subsequent 6/12/24-bar returns and final
winner/loser labels are explicitly retrospective diagnostics; they are never
used as a live gate.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.loss_recovery_horizon_analysis import _prepare  # noqa: E402


LEVELS = (200.0, 300.0, 400.0, 600.0)
CHECKPOINTS = (6, 12, 24)

RULES = {
    "age_le_6": lambda d: d["trigger_age_bars"] <= 6,
    "age_le_8": lambda d: d["trigger_age_bars"] <= 8,
    "age_le_10": lambda d: d["trigger_age_bars"] <= 10,
    "age_ge_12": lambda d: d["trigger_age_bars"] >= 12,
    "prior_mae_le_minus100": lambda d: d["mae_before_trigger_bps"] <= -100,
    "prior_mae_le_minus150": lambda d: d["mae_before_trigger_bps"] <= -150,
    "recovery_recent_le_4": lambda d: d["bars_since_mae"] <= 4,
    "recovery_old_ge_8": lambda d: d["bars_since_mae"] >= 8,
    "giveback_ge_25pct": lambda d: d["giveback_from_peak_fraction"] >= 0.25,
    "giveback_ge_35pct": lambda d: d["giveback_from_peak_fraction"] >= 0.35,
    "momentum3_nonpositive": lambda d: d["return_3bar_bps"] <= 0,
    "momentum6_nonpositive": lambda d: d["return_6bar_bps"] <= 0,
    "underwater_ge_6": lambda d: d["underwater_bars"] >= 6,
    "age_le_6_and_recent_recovery": lambda d: (d["trigger_age_bars"] <= 6) & (d["bars_since_mae"] <= 4),
    "age_le_8_and_recent_recovery": lambda d: (d["trigger_age_bars"] <= 8) & (d["bars_since_mae"] <= 4),
    "age_le_8_and_pnl_le_200": lambda d: (d["trigger_age_bars"] <= 8) & (d["current_pnl_bps"] <= 200),
    "age_le_8_and_giveback_ge_25": lambda d: (d["trigger_age_bars"] <= 8) & (d["giveback_from_peak_fraction"] >= 0.25),
    "age_le_8_and_momentum3_nonpositive": lambda d: (d["trigger_age_bars"] <= 8) & (d["return_3bar_bps"] <= 0),
}


def _number(value: Any) -> float:
    try:
        if isinstance(value, str):
            value = value.replace(",", ".")
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _key(row: dict[str, Any]) -> tuple[str, int, int]:
    return (
        str(row.get("symbol", "")),
        int(_number(row.get("signal_index"))),
        int(_number(row.get("entry_index"))),
    )


def _path(frame: pd.DataFrame, entry_index: int, horizon: int = 48) -> dict[str, Any]:
    entry = float(frame.iloc[entry_index]["open"])
    window = frame.iloc[entry_index : min(len(frame), entry_index + horizon)]
    high = pd.to_numeric(window["high"], errors="coerce").to_numpy(dtype=float)
    low = pd.to_numeric(window["low"], errors="coerce").to_numpy(dtype=float)
    close = pd.to_numeric(window["close"], errors="coerce").to_numpy(dtype=float)
    fav_high = (high - entry) / entry * 10000.0
    adverse_low = (low - entry) / entry * 10000.0
    fav_close = (close - entry) / entry * 10000.0
    running_mfe = np.maximum.accumulate(fav_high)
    running_mae = np.minimum.accumulate(adverse_low)
    new_high = fav_high > np.concatenate(([0.0], running_mfe[:-1]))
    bars_since_high = np.zeros(len(window), dtype=int)
    for i in range(len(window)):
        if bool(new_high[i]):
            bars_since_high[i] = 0
        elif i:
            bars_since_high[i] = bars_since_high[i - 1] + 1
    return {
        "entry_price": entry,
        "fav_high": fav_high,
        "adverse_low": adverse_low,
        "fav_close": fav_close,
        "running_mfe": running_mfe,
        "running_mae": running_mae,
        "bars_since_high": bars_since_high,
        "new_high": new_high,
    }


def _trigger_features(path: dict[str, Any], level: float) -> dict[str, Any] | None:
    running_mfe = path["running_mfe"]
    positions = np.flatnonzero(running_mfe >= float(level))
    if len(positions) == 0:
        return None
    pos = int(positions[0])
    fav_close = path["fav_close"]
    adverse_low = path["adverse_low"]
    fav_high = path["fav_high"]
    peak = float(running_mfe[pos])
    current = float(fav_close[pos])
    prior_adverse = adverse_low[:pos]
    prior_mae = float(np.min(prior_adverse)) if len(prior_adverse) else 0.0
    prior_mae_pos = int(np.argmin(prior_adverse)) if len(prior_adverse) else pos
    out: dict[str, Any] = {
        "level_bps": float(level),
        "trigger_position": pos,
        "trigger_age_bars": pos + 1,
        "mfe_so_far_bps": peak,
        "mae_before_trigger_bps": prior_mae,
        "bars_since_mae": int(pos - prior_mae_pos),
        "current_pnl_bps": current,
        "giveback_from_peak_fraction": float((peak - current) / peak) if peak > 0 else None,
        "bars_since_high": int(path["bars_since_high"][pos]),
        "new_high_count": int(path["new_high"][: pos + 1].sum()),
        "underwater_bars": int((fav_close[: pos + 1] <= 0.0).sum()),
        "return_3bar_bps": float(fav_close[pos] - fav_close[pos - 3]) if pos >= 3 else None,
        "return_6bar_bps": float(fav_close[pos] - fav_close[pos - 6]) if pos >= 6 else None,
    }
    for checkpoint in CHECKPOINTS:
        future_pos = pos + checkpoint
        out[f"subsequent_{checkpoint}bar_return_bps"] = (
            float(fav_close[future_pos] - fav_close[pos]) if future_pos < len(fav_close) else None
        )
    return out


def _aggregate(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {"count": 0}
    frame = pd.DataFrame(items)
    numeric = [
        "trigger_age_bars",
        "mae_before_trigger_bps",
        "bars_since_mae",
        "mfe_so_far_bps",
        "current_pnl_bps",
        "giveback_from_peak_fraction",
        "bars_since_high",
        "new_high_count",
        "underwater_bars",
        "return_3bar_bps",
        "return_6bar_bps",
        "subsequent_6bar_return_bps",
        "subsequent_12bar_return_bps",
        "subsequent_24bar_return_bps",
    ]
    result: dict[str, Any] = {"count": int(len(frame))}
    for column in numeric:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if len(values):
            result[f"median_{column}"] = float(values.median())
            result[f"mean_{column}"] = float(values.mean())
    return result


def _paired_groups(base: list[dict[str, Any]], variant_path: Path) -> dict[str, Any]:
    if not variant_path.exists():
        return {"variant_path": str(variant_path), "missing": True}
    variant_rows = list(csv.DictReader(variant_path.open(encoding="utf-8-sig")))
    variant_by_key = {_key(row): row for row in variant_rows}
    groups = {"rescued_loser": [], "worsened_loser": [], "sacrificed_winner": [], "improved_winner": []}
    for row in base:
        other = variant_by_key.get(_key(row))
        if other is None:
            continue
        base_net = _number(row.get("net_return_bps"))
        variant_net = _number(other.get("net_return_bps"))
        delta = variant_net - base_net
        if base_net <= 0 and delta > 0:
            group = "rescued_loser"
        elif base_net <= 0 and delta < 0:
            group = "worsened_loser"
        elif base_net > 0 and delta < 0:
            group = "sacrificed_winner"
        elif base_net > 0 and delta > 0:
            group = "improved_winner"
        else:
            continue
        groups[group].append({"key": _key(row), "base_net": base_net, "variant_net": variant_net, "delta": delta})
    return {
        "variant_path": str(variant_path.relative_to(ROOT)).replace("\\", "/"),
        "counts": {name: len(items) for name, items in groups.items()},
        "net_delta_bps": {name: float(sum(float(item["delta"]) for item in items)) for name, items in groups.items()},
        "groups": groups,
    }


def run(
    *,
    scope_days: int = 730,
    ledger_path: Path | None = None,
    variant_path: Path | None = None,
) -> dict[str, Any]:
    frames, _, *_ = _prepare(side="LONG", scope_days=scope_days)
    if ledger_path is None:
        ledger_path = ROOT / "analysis/reports/classic_long_risk0p5pct/all_context_upside_slope05_lat2_fixed48__raw_trades.csv"
    if variant_path is None:
        variant_path = ROOT / "analysis/reports/raw_trades/long_dynamic_sl_730d_20260827/mfe_step_sl__trades.csv"
    base = list(csv.DictReader(ledger_path.open(encoding="utf-8-sig")))
    paired = _paired_groups(base, variant_path)
    paired_by_group: dict[str, dict[tuple[str, int, int], dict[str, Any]]] = {}
    for name, items in paired.get("groups", {}).items():
        paired_by_group[name] = {tuple(item["key"]): item for item in items}

    records: list[dict[str, Any]] = []
    for row in base:
        symbol = str(row["symbol"])
        path = _path(frames[symbol], int(_number(row["entry_index"])))
        base_net = _number(row.get("net_return_bps"))
        record_base = {
            "key": _key(row),
            "symbol": symbol,
            "base_net_return_bps": base_net,
            "path_label": (
                "final_winner" if base_net > 0 else "final_loser"
            ),
            "time_to_mfe_bars": int(_number(row.get("time_to_mfe_bars"))),
            "time_to_mae_bars": int(_number(row.get("time_to_mae_bars"))),
        }
        for level in LEVELS:
            features = _trigger_features(path, level)
            if features is None:
                continue
            record = {**record_base, **features}
            record["level"] = float(level)
            for group, group_items in paired_by_group.items():
                if record_base["key"] in group_items:
                    record["paired_group"] = group
                    record["paired_delta_bps"] = float(group_items[record_base["key"]]["delta"])
                    break
            records.append(record)
    data = pd.DataFrame(records)

    level_summaries: list[dict[str, Any]] = []
    for level in LEVELS:
        level_data = data[data["level"] == float(level)]
        item: dict[str, Any] = {
            "level_bps": float(level),
            "reached_count": int(len(level_data)),
            "baseline_winner_count": int((level_data["path_label"] == "final_winner").sum()) if len(level_data) else 0,
            "baseline_loser_count": int((level_data["path_label"] == "final_loser").sum()) if len(level_data) else 0,
            "baseline_winner": _aggregate(level_data[level_data["path_label"] == "final_winner"].to_dict("records")) if len(level_data) else {"count": 0},
            "baseline_loser": _aggregate(level_data[level_data["path_label"] == "final_loser"].to_dict("records")) if len(level_data) else {"count": 0},
        }
        for group in ("rescued_loser", "worsened_loser", "sacrificed_winner", "improved_winner"):
            item[group] = _aggregate(level_data[level_data.get("paired_group", pd.Series(index=level_data.index)) == group].to_dict("records")) if len(level_data) else {"count": 0}
        level_summaries.append(item)

    rule_scan: list[dict[str, Any]] = []
    for level in LEVELS:
        level_data = data[data["level"] == float(level)]
        for rule_name, predicate in RULES.items():
            try:
                mask = predicate(level_data)
            except (KeyError, TypeError):
                mask = pd.Series(False, index=level_data.index)
            selected = level_data.loc[mask.fillna(False).astype(bool)]
            item: dict[str, Any] = {"level_bps": float(level), "rule": rule_name, "selected_count": int(len(selected))}
            for group in ("rescued_loser", "worsened_loser", "sacrificed_winner", "improved_winner"):
                group_data = selected[selected.get("paired_group", pd.Series(index=selected.index)) == group]
                item[group] = {
                    "count": int(len(group_data)),
                    "delta_net_bps": float(group_data["paired_delta_bps"].sum()) if len(group_data) else 0.0,
                }
            rule_scan.append(item)

    # Include a compact table of the final path groups independent of whether
    # a trade reached a particular ladder rung.
    final_groups: list[dict[str, Any]] = []
    for label, subset in data.groupby("path_label", sort=False):
        # ``data`` has one row per level; deduplicate to one row per trade.
        unique = subset.drop_duplicates(subset=["key"])
        final_groups.append(
            {
                "path_label": str(label),
                "trade_count": int(len(unique)),
                "net_return_bps": float(unique["base_net_return_bps"].sum()),
                "median_time_to_mfe_bars": float(unique["time_to_mfe_bars"].median()),
                "median_time_to_mae_bars": float(unique["time_to_mae_bars"].median()),
            }
        )
    return {
        "schema_version": "long_step_trigger_diagnostics_v1",
        "report": "LONG_STEP_TRIGGER_DIAGNOSTICS",
        "research_only": True,
        "strategy_candidate_generation": False,
        "live_promotion": False,
        "scope": {"scope_days": int(scope_days), "timeframe": "1h", "horizon_bars": 48, "entry_latency_bars": 2},
        "ledger": {"path": str(ledger_path.relative_to(ROOT)).replace("\\", "/"), "row_count": int(len(base))},
        "variant": paired,
        "level_summaries": level_summaries,
        "rule_scan": rule_scan,
        "final_path_groups": final_groups,
        "interpretation": "Trigger features are causal through the trigger close. Subsequent returns and final winner/loser labels are retrospective diagnostics only; no feature is promoted as a gate here.",
        "report_hash": canonical_hash({"scope_days": scope_days, "variant": paired, "level_summaries": level_summaries, "final_path_groups": final_groups}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope-days", type=int, default=730)
    parser.add_argument("--ledger", default="analysis/reports/classic_long_risk0p5pct/all_context_upside_slope05_lat2_fixed48__raw_trades.csv")
    parser.add_argument("--variant", default="analysis/reports/raw_trades/long_dynamic_sl_730d_20260827/mfe_step_sl__trades.csv")
    parser.add_argument("--save", default="analysis/reports/long_step_trigger_diagnostics_730d_20260827.json")
    args = parser.parse_args()
    ledger = Path(args.ledger)
    variant = Path(args.variant)
    output = Path(args.save)
    if not ledger.is_absolute():
        ledger = ROOT / ledger
    if not variant.is_absolute():
        variant = ROOT / variant
    if not output.is_absolute():
        output = ROOT / output
    report = run(scope_days=max(60, int(args.scope_days)), ledger_path=ledger, variant_path=variant)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{report['report']} | n={report['ledger']['row_count']}")
    print("paired counts:", report["variant"].get("counts", {}))
    for item in report["level_summaries"]:
        print(
            f"level={item['level_bps']:.0f} reached={item['reached_count']} "
            f"winner={item['baseline_winner_count']} loser={item['baseline_loser_count']} "
            f"rescued={item['rescued_loser']['count']} sacrificed={item['sacrificed_winner']['count']}"
        )
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
