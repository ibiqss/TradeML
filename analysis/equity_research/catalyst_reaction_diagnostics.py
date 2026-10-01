"""Apply robust opportunity and continuation diagnostics to catalyst paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.equity_research.evidence import artifact_metadata, write_json


SCHEMA_VERSION = "equity_catalyst_reaction_diagnostics_v1"


def _finite(values: pd.Series) -> np.ndarray:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    return array[np.isfinite(array)]


def _mean_ci(values: pd.Series, *, seed: int, samples: int) -> tuple[float, float, float]:
    array = _finite(values)
    if not len(array):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=float)
    for start in range(0, samples, 500):
        size = min(500, samples - start)
        means[start:start + size] = array[rng.integers(0, len(array), size=(size, len(array)))].mean(axis=1)
    return float(array.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _labels(value: Any) -> list[str]:
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except json.JSONDecodeError:
        return []
    return [str(label) for label in parsed] if isinstance(parsed, list) else []


def _diagnose_group(frame: pd.DataFrame, *, group: str, seed: int, samples: int) -> dict[str, Any]:
    n = len(frame)
    opp5 = pd.to_numeric(frame["d0_absolute_opportunity"], errors="coerce").ge(0.05)
    opp10 = pd.to_numeric(frame["d0_absolute_opportunity"], errors="coerce").ge(0.10)
    directional5 = pd.to_numeric(frame["d0_directional_mfe"], errors="coerce").ge(0.05)
    f60_mean, f60_low, f60_high = _mean_ci(
        frame["fwd_60m_directional"], seed=seed + 1, samples=samples
    )
    f120_mean, f120_low, f120_high = _mean_ci(
        frame["fwd_120m_directional"], seed=seed + 2, samples=samples
    )
    paired60_mean, paired60_low, paired60_high = _mean_ci(
        frame.get("fwd_60m_paired_difference", pd.Series(dtype=float)),
        seed=seed + 3, samples=samples,
    )
    paired120_mean, paired120_low, paired120_high = _mean_ci(
        frame.get("fwd_120m_paired_difference", pd.Series(dtype=float)),
        seed=seed + 4, samples=samples,
    )
    absolute_delta = (
        pd.to_numeric(frame["d0_absolute_opportunity"], errors="coerce")
        - pd.to_numeric(frame.get("control_d0_absolute_opportunity"), errors="coerce")
    )
    abs_delta_mean, abs_delta_low, abs_delta_high = _mean_ci(
        absolute_delta, seed=seed + 5, samples=samples
    )
    f60 = _finite(frame["fwd_60m_directional"])
    top5_removed = float(np.sort(f60)[:-5].mean()) if len(f60) > 5 else np.nan
    opportunity = frame.loc[opp5]
    opportunity_ticker_share = (
        float(opportunity["ticker"].value_counts().iloc[0] / len(opportunity))
        if len(opportunity) else np.nan
    )
    return {
        "group": group,
        "events": n,
        "tickers": int(frame["ticker"].nunique()),
        "d0_absolute_5pct_opportunity_rate": float(opp5.mean()),
        "d0_absolute_10pct_opportunity_rate": float(opp10.mean()),
        "d0_directional_5pct_mfe_rate": float(directional5.mean()),
        "largest_ticker_share_of_5pct_opportunities": opportunity_ticker_share,
        "fwd_60m_directional_mean": f60_mean,
        "fwd_60m_directional_bootstrap_95": [f60_low, f60_high],
        "fwd_60m_directional_positive_rate": float(
            pd.to_numeric(frame["fwd_60m_directional"], errors="coerce").gt(0).mean()
        ),
        "fwd_60m_directional_top5_removed_mean": top5_removed,
        "fwd_120m_directional_mean": f120_mean,
        "fwd_120m_directional_bootstrap_95": [f120_low, f120_high],
        "fwd_60m_matched_difference_mean": paired60_mean,
        "fwd_60m_matched_difference_bootstrap_95": [paired60_low, paired60_high],
        "fwd_120m_matched_difference_mean": paired120_mean,
        "fwd_120m_matched_difference_bootstrap_95": [paired120_low, paired120_high],
        "d0_absolute_opportunity_vs_matched_mean": abs_delta_mean,
        "d0_absolute_opportunity_vs_matched_bootstrap_95": [abs_delta_low, abs_delta_high],
    }


def _long_setup_slice(frame: pd.DataFrame, *, label: str, seed: int, samples: int) -> dict[str, Any]:
    f60_mean, f60_low, f60_high = _mean_ci(
        frame["fwd_60m_return"], seed=seed, samples=samples
    )
    d0_mean, d0_low, d0_high = _mean_ci(
        frame["d0_close_return"], seed=seed + 1, samples=samples
    )
    paired_mean, paired_low, paired_high = _mean_ci(
        frame.get("fwd_60m_paired_difference", pd.Series(dtype=float)),
        seed=seed + 2, samples=samples,
    )
    return {
        "sample": label,
        "events": int(len(frame)),
        "tickers": int(frame["ticker"].nunique()),
        "d0_long_5pct_mfe_rate": float(pd.to_numeric(frame["d0_long_mfe"], errors="coerce").ge(0.05).mean()),
        "d0_long_10pct_mfe_rate": float(pd.to_numeric(frame["d0_long_mfe"], errors="coerce").ge(0.10).mean()),
        "fwd_60m_gross_mean": f60_mean,
        "fwd_60m_gross_bootstrap_95": [f60_low, f60_high],
        "fwd_60m_gross_positive_rate": float(pd.to_numeric(frame["fwd_60m_return"], errors="coerce").gt(0).mean()),
        "fwd_60m_vs_matched_mean": paired_mean,
        "fwd_60m_vs_matched_bootstrap_95": [paired_low, paired_high],
        "d0_close_gross_mean": d0_mean,
        "d0_close_gross_bootstrap_95": [d0_low, d0_high],
        "d0_close_gross_positive_rate": float(pd.to_numeric(frame["d0_close_return"], errors="coerce").gt(0).mean()),
    }


def run_diagnostics(
    *, event_paths_path: Path, paired_path: Path, output_path: Path,
    bootstrap_samples: int, seed: int,
) -> dict[str, Any]:
    paths = pd.read_parquet(event_paths_path)
    paired = pd.read_parquet(paired_path)
    paired_ids = set(paired["event_candidate_id"].astype(str))
    work = paths.merge(
        paired[[
            "event_candidate_id", "control_d0_absolute_opportunity",
            "fwd_60m_paired_difference", "fwd_120m_paired_difference",
        ]],
        on="event_candidate_id", how="left", validate="one_to_one",
    )
    work["catalyst_label"] = work["catalyst_labels_json"].map(_labels)
    exploded = work.explode("catalyst_label")

    groups: list[tuple[str, pd.DataFrame]] = [("all_events", work)]
    groups.extend(
        (f"reaction:{bucket}", frame)
        for bucket, frame in work.groupby("reaction_bucket", sort=True)
    )
    groups.extend(
        (f"catalyst:{label}", frame)
        for label, frame in exploded.dropna(subset=["catalyst_label"]).groupby("catalyst_label", sort=True)
    )
    diagnostics = [
        _diagnose_group(frame, group=label, seed=seed + index * 10, samples=bootstrap_samples)
        for index, (label, frame) in enumerate(groups)
    ]
    catalyst_rows = [row for row in diagnostics if row["group"].startswith("catalyst:")]
    opportunity_groups = [
        row["group"] for row in catalyst_rows
        if row["events"] >= 100
        and row["tickers"] >= 20
        and row["d0_absolute_5pct_opportunity_rate"] >= 0.30
        and row["d0_absolute_10pct_opportunity_rate"] >= 0.08
    ]
    event_specific_opportunity_groups = [
        row["group"] for row in catalyst_rows
        if row["group"] in opportunity_groups
        and row["d0_absolute_opportunity_vs_matched_bootstrap_95"][0] > 0
    ]
    continuation_groups = [
        row["group"] for row in catalyst_rows
        if row["events"] >= 100
        and row["tickers"] >= 20
        and row["fwd_60m_directional_bootstrap_95"][0] > 0
        and row["fwd_60m_matched_difference_bootstrap_95"][0] > 0
        and row["fwd_60m_directional_top5_removed_mean"] > 0
        and row["fwd_60m_directional_positive_rate"] > 0.50
    ]
    if continuation_groups:
        decision = "PROMISING_CONTINUATION_NEEDS_1M_EXECUTION_VALIDATION"
    elif event_specific_opportunity_groups:
        decision = "PROMISING_EVENT_SPECIFIC_HIGH_MOVE_MAP_NO_CONTINUATION_EDGE"
    elif opportunity_groups:
        decision = "HIGH_MOVES_PRESENT_BUT_NOT_PROVEN_EVENT_SPECIFIC"
    else:
        decision = "NO_ROBUST_HIGH_MOVE_CATALYST_GROUP"

    event_dates = np.array(sorted(pd.to_datetime(work["session_date"]).dt.normalize().unique()))
    cutoff_index = min(len(event_dates) - 1, int(len(event_dates) * 0.70))
    cutoff = pd.Timestamp(event_dates[cutoff_index])
    earnings_first15_up = work.loc[
        work["catalyst_labels_json"].map(lambda value: "earnings_or_guidance" in _labels(value))
        & pd.to_numeric(work["first_15m_return"], errors="coerce").gt(0)
    ].copy()
    exploratory_long_setup = {
        "rule": "earnings_or_guidance AND first_15m_return > 0; long reference at 09:45 ET",
        "selection_status": "POST_HOC_EXPLORATORY_NOT_CONFIRMATORY",
        "chronological_cutoff": cutoff.date().isoformat(),
        "full": _long_setup_slice(
            earnings_first15_up, label="full", seed=seed + 1001, samples=bootstrap_samples
        ),
        "train": _long_setup_slice(
            earnings_first15_up.loc[pd.to_datetime(earnings_first15_up["session_date"]) < cutoff],
            label="train", seed=seed + 1011, samples=bootstrap_samples,
        ),
        "holdout": _long_setup_slice(
            earnings_first15_up.loc[pd.to_datetime(earnings_first15_up["session_date"]) >= cutoff],
            label="holdout", seed=seed + 1021, samples=bootstrap_samples,
        ),
        "interpretation": "Stable gross long-MFE density is exploratory; fixed-time continuation is not confirmed.",
        "promotion_allowed": False,
    }

    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "bootstrap_samples": bootstrap_samples,
                "bootstrap_seed": seed,
                "continuation_requires_positive_95pct_lower_bound": True,
                "continuation_requires_positive_matched_95pct_lower_bound": True,
                "opportunity_is_gross_path_not_pnl": True,
            },
            source_paths=[event_paths_path, paired_path],
        ),
        "status": "COMPLETE",
        "decision": decision,
        "events": int(len(paths)),
        "paired_events": int(len(paired_ids)),
        "unique_tickers": int(paths["ticker"].nunique()),
        "opportunity_groups": opportunity_groups,
        "event_specific_opportunity_groups": event_specific_opportunity_groups,
        "continuation_groups": continuation_groups,
        "exploratory_long_setup": exploratory_long_setup,
        "diagnostics": diagnostics,
        "interpretation": "Gross intraday path opportunity; no fill, spread, borrow or tradable PnL claim.",
        "promotion_allowed": False,
    }
    write_json(output_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-paths", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260724)
    args = parser.parse_args()
    report = run_diagnostics(
        event_paths_path=args.event_paths,
        paired_path=args.paired,
        output_path=args.output,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    print(json.dumps({
        "status": report["status"], "decision": report["decision"],
        "opportunity_groups": report["opportunity_groups"],
        "continuation_groups": report["continuation_groups"],
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
