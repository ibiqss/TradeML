"""Exploratory filter ablation for the completed equity-event pilot ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from analysis.equity_research.evidence import artifact_metadata, write_json
from analysis.equity_research.event_study import _far_from_events


SCHEMA_VERSION = "equity_event_ablation_v1"
HORIZONS = ("d0", "d1", "d3", "d5")


def _bootstrap_interval(values: pd.Series, *, seed: int, samples: int = 4000) -> tuple[float | None, float | None]:
    clean = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(clean):
        return None, None
    rng = np.random.default_rng(seed)
    means = rng.choice(clean, size=(samples, len(clean)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _stage_summary(
    name: str,
    selected: pd.DataFrame,
    matched_controls: pd.DataFrame,
    *,
    seed: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": name,
        "events": int(len(selected)),
        "securities": int(selected["security_id"].nunique()) if len(selected) else 0,
        "earnings_seasons": int(
            selected["decision_session"].map(lambda value: str(pd.Period(value, freq="Q"))).nunique()
        ) if len(selected) else 0,
        "promotion_allowed": False,
    }
    for offset, horizon in enumerate(HORIZONS):
        column = f"{horizon}_excess_spy_net_10bps"
        values = pd.to_numeric(selected[column], errors="coerce").dropna()
        lower, upper = _bootstrap_interval(values, seed=seed + offset)
        row.update(
            {
                f"{horizon}_n": int(len(values)),
                f"{horizon}_mean": float(values.mean()) if len(values) else None,
                f"{horizon}_median": float(values.median()) if len(values) else None,
                f"{horizon}_win_rate": float((values > 0).mean()) if len(values) else None,
                f"{horizon}_bootstrap_95_lower": lower,
                f"{horizon}_bootstrap_95_upper": upper,
            }
        )

    event_ids = set(selected["event_id"].astype(str))
    relevant = matched_controls.loc[matched_controls["event_id"].astype(str).isin(event_ids)].copy()
    control_means = relevant.groupby("event_id")["d3_excess_spy_net_10bps"].mean().rename("matched_d3")
    paired = selected.set_index("event_id")[["d3_excess_spy_net_10bps"]].join(control_means).dropna()
    paired_values = paired["d3_excess_spy_net_10bps"] - paired["matched_d3"]
    paired_lower, paired_upper = _bootstrap_interval(paired_values, seed=seed + 100)
    row.update(
        {
            "matched_events": int(len(paired)),
            "matched_control_rows": int(len(relevant)),
            "matched_d3_mean": float(relevant["d3_excess_spy_net_10bps"].mean()) if len(relevant) else None,
            "paired_d3_difference_mean": float(paired_values.mean()) if len(paired_values) else None,
            "paired_d3_difference_median": float(paired_values.median()) if len(paired_values) else None,
            "paired_d3_difference_bootstrap_95_lower": paired_lower,
            "paired_d3_difference_bootstrap_95_upper": paired_upper,
            "d3_top_five_removed_mean": (
                float(selected.nlargest(5, "d3_excess_spy_net_10bps").index.size)
                and float(selected.nsmallest(len(selected) - 5, "d3_excess_spy_net_10bps")["d3_excess_spy_net_10bps"].mean())
            ) if len(selected) > 5 else None,
        }
    )
    return row


def _full_feature_matches(
    primary: pd.DataFrame,
    candidate_controls: pd.DataFrame,
    all_events: pd.DataFrame,
) -> pd.DataFrame:
    real_days = {
        symbol: set(group["decision_session"].astype(str))
        for symbol, group in all_events.groupby("symbol_as_of_event")
    }
    output: list[dict[str, Any]] = []
    for event in primary.to_dict("records"):
        pool = candidate_controls.loc[
            (candidate_controls["symbol"] == event["symbol_as_of_event"])
            & (candidate_controls["spy_open_up"] == event["spy_open_up"])
            & (candidate_controls["bar_confirmation"] == event["bar_confirmation"])
            & candidate_controls["d3_excess_spy_net_10bps"].notna()
        ].copy()
        pool = pool.loc[
            pool["control_session"].map(
                lambda day: _far_from_events(str(event["symbol_as_of_event"]), str(day), real_days)
            )
        ]
        if pool.empty:
            continue
        event_bar_return = event["first_15m_close"] / event["first_15m_open"] - 1.0
        pool_bar_return = pool["first_15m_close"] / pool["first_15m_open"] - 1.0
        pool["match_distance"] = (
            (pool["gap_pct"] - event["gap_pct"]).abs() / 3.0
            + (np.log1p(pool["first_15m_rvol"]) - np.log1p(event["first_15m_rvol"])).abs()
            + (pool_bar_return - event_bar_return).abs() * 20.0
        )
        for rank, control in enumerate(
            pool.sort_values(["match_distance", "control_session"], kind="stable").head(3).to_dict("records"),
            start=1,
        ):
            output.append(
                {
                    "schema_version": "equity_full_feature_match_v1",
                    "event_id": event["event_id"],
                    "symbol": event["symbol_as_of_event"],
                    "event_session": event["decision_session"],
                    "control_session": control["control_session"],
                    "rank": rank,
                    "match_distance": control["match_distance"],
                    "event_gap_pct": event["gap_pct"],
                    "control_gap_pct": control["gap_pct"],
                    "event_rvol": event["first_15m_rvol"],
                    "control_rvol": control["first_15m_rvol"],
                    "event_d3": event["d3_excess_spy_net_10bps"],
                    "control_d3": control["d3_excess_spy_net_10bps"],
                    "promotion_allowed": False,
                }
            )
    return pd.DataFrame(output)


def run_ablation(
    *,
    event_ledger_path: Path,
    control_ledger_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    ledger = pd.read_parquet(event_ledger_path)
    controls = pd.read_parquet(control_ledger_path)
    complete = ledger.loc[ledger["feature_status"] == "COMPLETE"].copy()
    complete["bullish_body"] = complete["first_15m_close"] > complete["first_15m_open"]
    complete["above_midpoint"] = complete["first_15m_close"] > (
        complete["first_15m_high"] + complete["first_15m_low"]
    ) / 2.0

    gap = complete["gap_pct"].between(2.0, 15.0)
    rvol = complete["first_15m_rvol"] >= 2.0
    body = complete["bullish_body"]
    midpoint = complete["above_midpoint"]
    spy = complete["spy_open_up"]

    stages: list[tuple[str, pd.Series]] = [
        ("00_all_complete_events", pd.Series(True, index=complete.index)),
        ("01_gap_2_to_15", gap),
        ("02_gap_plus_rvol_2", gap & rvol),
        ("03_plus_bullish_body", gap & rvol & body),
        ("04_plus_midpoint", gap & rvol & body & midpoint),
        ("05_full_plus_spy_up", gap & rvol & body & midpoint & spy),
    ]
    leave_one_out: list[tuple[str, pd.Series]] = [
        ("full_locked", gap & rvol & body & midpoint & spy),
        ("without_gap_filter", rvol & body & midpoint & spy),
        ("without_rvol_filter", gap & body & midpoint & spy),
        ("without_bullish_body", gap & rvol & midpoint & spy),
        ("without_midpoint", gap & rvol & body & spy),
        ("without_spy_filter", gap & rvol & body & midpoint),
    ]
    matched = controls.loc[
        (controls["control_type"] == "MATCHED_NON_EVENT")
        & controls["d3_excess_spy_net_10bps"].notna()
    ]
    funnel_rows = [
        _stage_summary(name, complete.loc[mask], matched, seed=20260723 + index * 1000)
        for index, (name, mask) in enumerate(stages)
    ]
    leave_rows = [
        _stage_summary(name, complete.loc[mask], matched, seed=20261723 + index * 1000)
        for index, (name, mask) in enumerate(leave_one_out)
    ]

    sensitivity_rows: list[dict[str, Any]] = []
    for gap_min in (1.0, 1.5, 2.0, 3.0, 5.0):
        for rvol_min in (1.2, 1.5, 1.8, 2.0, 2.5):
            selected = complete.loc[
                complete["gap_pct"].between(gap_min, 15.0)
                & (complete["first_15m_rvol"] >= rvol_min)
                & body & midpoint & spy
            ]
            summary = _stage_summary(
                f"gap_{gap_min:g}_rvol_{rvol_min:g}", selected, matched,
                seed=20262723 + len(sensitivity_rows) * 100,
            )
            summary.update(
                {"gap_min": gap_min, "rvol_min": rvol_min,
                 "locked_primary": gap_min == 2.0 and rvol_min == 2.0,
                 "selection_allowed": False}
            )
            sensitivity_rows.append(summary)

    primary = complete.loc[gap & rvol & body & midpoint & spy]
    gap_candidates = controls.loc[controls["control_type"] == "GAP_ONLY_BASELINE"].copy()
    feature_matches = _full_feature_matches(primary, gap_candidates, complete)
    feature_pair = (
        feature_matches.groupby("event_id").agg(event_d3=("event_d3", "first"), control_d3=("control_d3", "mean"))
        if not feature_matches.empty else pd.DataFrame()
    )
    feature_difference = (
        feature_pair["event_d3"] - feature_pair["control_d3"] if not feature_pair.empty else pd.Series(dtype=float)
    )
    feature_lower, feature_upper = _bootstrap_interval(feature_difference, seed=20263723)

    output_root.mkdir(parents=True, exist_ok=True)
    funnel_path = output_root / "filter_funnel.parquet"
    leave_path = output_root / "leave_one_filter_out.parquet"
    sensitivity_path = output_root / "threshold_sensitivity.parquet"
    matches_path = output_root / "full_feature_matches.parquet"
    pd.DataFrame(funnel_rows).to_parquet(funnel_path, index=False)
    pd.DataFrame(leave_rows).to_parquet(leave_path, index=False)
    pd.DataFrame(sensitivity_rows).to_parquet(sensitivity_path, index=False)
    feature_matches.to_parquet(matches_path, index=False)

    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "exploratory_only": True, "base_cost_bps": 10,
                "locked_gap_min": 2.0, "locked_gap_max": 15.0,
                "locked_rvol_min": 2.0, "best_combination_selection_allowed": False,
            },
            source_paths=[event_ledger_path, control_ledger_path],
        ),
        "complete_events": int(len(complete)),
        "locked_primary_events": int(len(primary)),
        "funnel": funnel_rows,
        "leave_one_out": leave_rows,
        "full_feature_match": {
            "events": int(feature_matches["event_id"].nunique()) if not feature_matches.empty else 0,
            "control_rows": int(len(feature_matches)),
            "paired_d3_difference_mean": float(feature_difference.mean()) if len(feature_difference) else None,
            "paired_d3_difference_bootstrap_95_lower": feature_lower,
            "paired_d3_difference_bootstrap_95_upper": feature_upper,
        },
        "limitations": [
            "Pilot sample only; no point-in-time 100-security validation.",
            "Threshold table is sensitivity analysis and cannot select a winner.",
            "Earnings surprise and guidance labels are not available in v1.",
            "Year and sector slices are descriptive because the sample is small.",
        ],
        "outputs": {
            "filter_funnel": str(funnel_path),
            "leave_one_filter_out": str(leave_path),
            "threshold_sensitivity": str(sensitivity_path),
            "full_feature_matches": str(matches_path),
        },
        "promotion_allowed": False,
    }
    report_path = output_root / "ablation_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-ledger", type=Path, required=True)
    parser.add_argument("--control-ledger", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    report = run_ablation(
        event_ledger_path=args.event_ledger,
        control_ledger_path=args.control_ledger,
        output_root=args.output_root,
    )
    print(json.dumps({"complete_events": report["complete_events"], "primary": report["locked_primary_events"], "report": report["report_path"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
