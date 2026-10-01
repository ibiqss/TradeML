"""Create an outcome-blind, price/liquidity-stratified catalyst pilot cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.equity_research.evidence import artifact_metadata, sha256_file, write_json


SCHEMA_VERSION = "equity_catalyst_pilot_cohort_v1"
DEFAULT_SEED = "catalyst_pilot_v1"


def _stable_rank(seed: str, ticker: str) -> str:
    return hashlib.sha256(f"{seed}|{ticker}".encode("utf-8")).hexdigest()


def build_cohort(events: pd.DataFrame, *, ticker_count: int, seed: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = events.loc[events["eligible_for_path_study"]].copy()
    if eligible.empty:
        raise ValueError("No market-eligible catalyst events are available")

    ticker_stats = (
        eligible.groupby("ticker", as_index=False)
        .agg(
            event_count=("event_candidate_id", "nunique"),
            median_prior_close=("event_prior_close", "median"),
            median_dollar_volume=("event_trailing_20d_median_dollar_volume", "median"),
            first_event_session=("decision_session", "min"),
            last_event_session=("decision_session", "max"),
        )
    )
    ticker_stats["price_band"] = pd.cut(
        ticker_stats["median_prior_close"],
        bins=[5.0, 10.0, 20.0, 35.0, 50.000001],
        labels=["5-10", "10-20", "20-35", "35-50"],
        include_lowest=True,
    ).astype(str)
    ticker_stats["liquidity_band"] = pd.qcut(
        ticker_stats["median_dollar_volume"].rank(method="first"),
        q=5,
        labels=["L1", "L2", "L3", "L4", "L5"],
    ).astype(str)
    ticker_stats["selection_hash"] = ticker_stats["ticker"].astype(str).map(
        lambda ticker: _stable_rank(seed, ticker)
    )
    ticker_stats["within_stratum_rank"] = ticker_stats.groupby(
        ["price_band", "liquidity_band"], observed=True
    )["selection_hash"].rank(method="first").astype(int)
    selected = ticker_stats.sort_values(
        ["within_stratum_rank", "selection_hash"], kind="stable"
    ).head(ticker_count).copy()
    selected["selected_for_pilot"] = True
    selected["schema_version"] = SCHEMA_VERSION
    selected["promotion_allowed"] = False

    cohort = eligible.loc[eligible["ticker"].isin(set(selected["ticker"]))].copy()
    cohort["cohort_schema_version"] = SCHEMA_VERSION
    cohort["cohort_seed"] = seed
    cohort["promotion_allowed"] = False
    cohort = cohort.sort_values(["decision_session", "ticker", "event_candidate_id"], kind="stable")
    return cohort.reset_index(drop=True), selected.reset_index(drop=True)


def run_cohort(
    *, eligible_events_path: Path, output_root: Path, ticker_count: int, seed: str,
) -> dict[str, Any]:
    events = pd.read_parquet(eligible_events_path)
    cohort, selected = build_cohort(events, ticker_count=ticker_count, seed=seed)
    output_root.mkdir(parents=True, exist_ok=True)
    events_path = output_root / "catalyst_pilot_events.parquet"
    tickers_path = output_root / "catalyst_pilot_tickers.parquet"
    cohort.to_parquet(events_path, index=False)
    selected.to_parquet(tickers_path, index=False)

    event_quarters = pd.PeriodIndex(pd.to_datetime(cohort["decision_session"]), freq="Q")
    per_ticker = cohort.groupby("ticker").size()
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "ticker_count": ticker_count,
                "seed": seed,
                "selection_inputs": ["ticker", "median_prior_close", "median_dollar_volume"],
                "outcome_blind": True,
                "price_bands": ["5-10", "10-20", "20-35", "35-50"],
                "liquidity_quantiles": 5,
            },
            source_paths=[eligible_events_path],
        ),
        "status": "COMPLETE",
        "selected_tickers": int(selected["ticker"].nunique()),
        "selected_events": int(cohort["event_candidate_id"].nunique()),
        "selected_accessions": int(cohort["accession_number"].nunique()),
        "first_event_session": str(cohort["decision_session"].min()),
        "last_event_session": str(cohort["decision_session"].max()),
        "calendar_quarters_covered": int(event_quarters.nunique()),
        "largest_ticker_event_share": float(per_ticker.max() / len(cohort)),
        "outputs": {"events": str(events_path), "tickers": str(tickers_path)},
        "output_hashes": {
            "events": sha256_file(events_path),
            "tickers": sha256_file(tickers_path),
        },
        "interpretation": "Outcome-blind discovery pilot; not a tradable universe or promotion decision.",
        "promotion_allowed": False,
    }
    report_path = output_root / "catalyst_pilot_cohort_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eligible-events", type=Path,
        default=Path("data/equity_research/catalyst_market_eligibility/catalyst_market_eligible_events.parquet"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/equity_research/catalyst_pilot_cohort")
    )
    parser.add_argument("--ticker-count", type=int, default=50)
    parser.add_argument("--seed", default=DEFAULT_SEED)
    args = parser.parse_args()
    report = run_cohort(
        eligible_events_path=args.eligible_events,
        output_root=args.output_root,
        ticker_count=args.ticker_count,
        seed=args.seed,
    )
    print(json.dumps({
        "status": report["status"],
        "tickers": report["selected_tickers"],
        "events": report["selected_events"],
        "quarters": report["calendar_quarters_covered"],
        "report": report["report_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
