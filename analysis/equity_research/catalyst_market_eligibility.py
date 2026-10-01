"""Apply event-date price, liquidity and 60-session history rules."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.equity_research.evidence import artifact_metadata, sha256_file, write_json
from analysis.equity_research.xnys import session_offset, sessions_in_range


SCHEMA_VERSION = "equity_catalyst_market_eligibility_v1"


@lru_cache(maxsize=None)
def required_prior_sessions(decision_session: str, count: int = 60) -> tuple[str, ...]:
    end = session_offset(decision_session, -1)
    start = session_offset(end, -(count - 1))
    return tuple(stamp.date().isoformat() for stamp in sessions_in_range(start, end))


def _security_key(row: pd.Series) -> str:
    share_class = row.get("share_class_figi")
    if pd.notna(share_class) and str(share_class).strip():
        return f"FIGI:{str(share_class).strip()}"
    composite = row.get("composite_figi")
    if pd.notna(composite) and str(composite).strip():
        return f"COMPOSITE:{str(composite).strip()}"
    return f"CIK:{int(row['cik'])}:TICKER:{str(row['ticker']).upper()}"


def collapse_event_security_aliases(
    events: pd.DataFrame, daily: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Resolve provisional ticker aliases to stable event-date securities."""

    work = events.copy()
    share_class = work["share_class_figi"].astype("string").str.strip()
    composite = work["composite_figi"].astype("string").str.strip()
    fallback = (
        "CIK:" + work["cik"].astype(int).astype(str)
        + ":TICKER:" + work["ticker"].astype(str).str.upper()
    )
    work["security_key"] = np.where(
        share_class.notna() & share_class.ne(""),
        "FIGI:" + share_class.fillna(""),
        np.where(
            composite.notna() & composite.ne(""),
            "COMPOSITE:" + composite.fillna(""),
            fallback,
        ),
    )
    work["ticker"] = work["ticker"].astype(str).str.upper()
    market = daily.copy()
    market["ticker"] = market["ticker"].astype(str).str.upper()
    market["session_date"] = market["session_date"].astype(str)
    market_by_ticker = {
        str(ticker): frame.copy()
        for ticker, frame in market.groupby("ticker", sort=False)
    }
    aliases_series = work.groupby("security_key", sort=False)["ticker"].agg(
        lambda values: sorted(set(values.astype(str)))
    )
    aliases_by_key = {str(key): set(values) for key, values in aliases_series.items()}

    event_day = market[["ticker", "session_date", "dollar_volume"]].rename(
        columns={"session_date": "decision_session", "dollar_volume": "_event_day_dollar_volume"}
    )
    event_day = event_day.sort_values(
        ["ticker", "decision_session", "_event_day_dollar_volume"],
        ascending=[True, True, False],
    ).drop_duplicates(["ticker", "decision_session"], keep="first")
    work = work.merge(event_day, on=["ticker", "decision_session"], how="left")
    keys = ["accession_number", "security_key"]
    active_counts = work.groupby(keys, sort=False)["_event_day_dollar_volume"].count()
    work["_active_alias_count"] = work.set_index(keys).index.map(active_counts).astype(int)
    work = work.sort_values(
        [*keys, "_event_day_dollar_volume", "ticker"],
        ascending=[True, True, False, True],
        na_position="last",
        kind="stable",
    )
    collapsed = work.drop_duplicates(keys, keep="first").copy()
    collapsed["symbol_as_of_event"] = collapsed["ticker"]
    collapsed["ticker_aliases_json"] = collapsed["security_key"].map(
        lambda key: json.dumps(sorted(aliases_by_key.get(str(key), set())))
    )
    collapsed["event_date_identity_status"] = np.select(
        [collapsed["_active_alias_count"].eq(0), collapsed["_active_alias_count"].eq(1)],
        ["EVENT_DATE_TICKER_UNRESOLVED", "RESOLVED_EVENT_DATE_TICKER"],
        default="RESOLVED_HIGHEST_DOLLAR_VOLUME_AMONG_EVENT_DATE_ALIASES",
    )
    safe_key = collapsed["security_key"].astype(str).str.replace(":", "_", regex=False).str.replace("/", "_", regex=False)
    collapsed["event_candidate_id"] = "SEC_" + collapsed["accession_number"].astype(str) + "_" + safe_key
    collapsed = collapsed.drop(columns=["_event_day_dollar_volume", "_active_alias_count"])

    security_daily: dict[str, pd.DataFrame] = {}
    for security_key, aliases in aliases_by_key.items():
        pieces = [market_by_ticker[ticker] for ticker in aliases if ticker in market_by_ticker]
        if not pieces:
            continue
        frame = pd.concat(pieces, ignore_index=True)
        frame = frame.sort_values(
            ["session_date", "dollar_volume", "ticker"], ascending=[True, False, True]
        ).drop_duplicates("session_date", keep="first")
        security_daily[security_key] = frame.set_index("session_date").sort_index()
    return collapsed.reset_index(drop=True), security_daily


def evaluate_market_eligibility(events: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    market_ready = events.loc[
        events["event_eligibility_status"] == "PENDING_EVENT_DATE_MARKET_HISTORY"
    ].copy()
    work, lookup = collapse_event_security_aliases(market_ready, daily)
    all_sessions = sorted(set(daily["session_date"].astype(str)))
    stats_parts: list[pd.DataFrame] = []
    for security_key, history in lookup.items():
        aligned = history.reindex(all_sessions)
        valid = aligned["close"].notna() & aligned["volume"].notna()
        stats_parts.append(pd.DataFrame({
            "security_key": security_key,
            "decision_session": all_sessions,
            "market_history_sessions": valid.shift(1).rolling(60, min_periods=1).sum().fillna(0).astype(int).to_numpy(),
            "event_prior_close": pd.to_numeric(aligned["close"], errors="coerce").shift(1).to_numpy(),
            "event_trailing_20d_median_dollar_volume": (
                pd.to_numeric(aligned["dollar_volume"], errors="coerce")
                .shift(1).rolling(20, min_periods=20).median().to_numpy()
            ),
        }))
    stats = pd.concat(stats_parts, ignore_index=True) if stats_parts else pd.DataFrame(
        columns=["security_key", "decision_session", "market_history_sessions", "event_prior_close",
                 "event_trailing_20d_median_dollar_volume"]
    )
    work = work.merge(stats, on=["security_key", "decision_session"], how="left")
    work["market_history_sessions"] = work["market_history_sessions"].fillna(0).astype(int)
    unresolved = work["event_date_identity_status"].eq("EVENT_DATE_TICKER_UNRESOLVED")
    incomplete = work["market_history_sessions"].lt(60)
    price_outside = ~work["event_prior_close"].between(5.0, 50.0, inclusive="both")
    illiquid = work["event_trailing_20d_median_dollar_volume"].lt(20_000_000.0) | work[
        "event_trailing_20d_median_dollar_volume"
    ].isna()
    work["market_eligibility_status"] = np.select(
        [unresolved, incomplete, price_outside, illiquid],
        [
            "EXCLUDED_EVENT_DATE_TICKER_UNRESOLVED",
            "LEFT_CENSORED_OR_INCOMPLETE_60_SESSION_HISTORY",
            "EXCLUDED_PRICE_OUTSIDE_5_TO_50",
            "EXCLUDED_MEDIAN_DOLLAR_VOLUME_BELOW_20M",
        ],
        default="ELIGIBLE",
    )
    work["eligible_for_path_study"] = work["market_eligibility_status"].eq("ELIGIBLE")
    work["schema_version"] = SCHEMA_VERSION
    work["promotion_allowed"] = False
    return work


def run_eligibility(
    *, enriched_index_path: Path, daily_history_path: Path, output_root: Path,
) -> dict[str, Any]:
    events = pd.read_parquet(enriched_index_path)
    daily = pd.read_parquet(daily_history_path)
    evaluated = evaluate_market_eligibility(events, daily)
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "catalyst_market_eligible_events.parquet"
    evaluated.to_parquet(output_path, index=False)
    eligible = evaluated.loc[evaluated["eligible_for_path_study"]]
    status_counts = evaluated["market_eligibility_status"].value_counts().to_dict()
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "minimum_price": 5.0, "maximum_price": 50.0,
                "minimum_median_dollar_volume_20d": 20_000_000.0,
                "minimum_complete_prior_sessions": 60,
            },
            source_paths=[enriched_index_path, daily_history_path],
        ),
        "status": "COMPLETE",
        "input_rows": len(evaluated),
        "status_counts": status_counts,
        "eligible_rows": len(eligible),
        "eligible_unique_accessions": int(eligible["accession_number"].nunique()),
        "eligible_unique_tickers": int(eligible["ticker"].nunique()),
        "outputs": {"evaluated_events": str(output_path)},
        "output_sha256": sha256_file(output_path),
        "interpretation": "Eligibility only; no price-path or PnL result is implied.",
        "promotion_allowed": False,
    }
    report_path = output_root / "catalyst_market_eligibility_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--enriched-index", type=Path,
        default=Path("data/equity_research/sec_catalyst_enrichment/canonical/sec_catalyst_enriched_index.parquet"),
    )
    parser.add_argument(
        "--daily-history", type=Path,
        default=Path("data/equity_research/catalyst_market_history/canonical/catalyst_candidate_daily_history.parquet"),
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/equity_research/catalyst_market_eligibility")
    )
    args = parser.parse_args()
    report = run_eligibility(
        enriched_index_path=args.enriched_index,
        daily_history_path=args.daily_history,
        output_root=args.output_root,
    )
    print(json.dumps({
        "status": report["status"], "eligible_rows": report["eligible_rows"],
        "eligible_accessions": report["eligible_unique_accessions"],
        "eligible_tickers": report["eligible_unique_tickers"],
        "report": report["report_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
