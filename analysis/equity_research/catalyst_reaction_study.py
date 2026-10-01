"""Measure post-09:45 continuation/fade and large-move opportunity density."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis.equity_research.evidence import artifact_metadata, sha256_file, write_json
from analysis.equity_research.xnys import session_offset


SCHEMA_VERSION = "equity_catalyst_reaction_study_v1"
HORIZON_BAR_ENDS = {
    "fwd_15m": "09:45",
    "fwd_30m": "10:00",
    "fwd_60m": "10:30",
    "fwd_120m": "11:30",
    "d0_close": "15:45",
}


def _prepare_bars(bars: pd.DataFrame) -> tuple[dict[tuple[str, str, str], dict[str, Any]], dict[tuple[str, str], pd.DataFrame]]:
    work = bars.loc[bars["session"].eq("regular")].copy()
    local = work["timestamp_utc"].dt.tz_convert("America/New_York")
    work["session_date"] = local.dt.date.astype(str)
    work["local_time"] = local.dt.strftime("%H:%M")
    lookup_times = {"09:30", "09:45", *HORIZON_BAR_ENDS.values()}
    lookup_rows = work.loc[work["local_time"].isin(lookup_times)]
    mapping = {
        (str(row["symbol_as_of_bar"]), str(row["session_date"]), str(row["local_time"])): row
        for row in lookup_rows.to_dict("records")
    }
    groups = {
        (str(symbol), str(day)): frame.sort_values("timestamp_utc")
        for (symbol, day), frame in work.groupby(["symbol_as_of_bar", "session_date"], sort=False)
    }
    return mapping, groups


def _prepare_minutes(minutes: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    work = minutes.copy()
    local = work["timestamp_utc"].dt.tz_convert("America/New_York")
    work["session_date"] = local.dt.date.astype(str)
    work["local_minutes"] = local.dt.hour * 60 + local.dt.minute
    work = work.loc[work["local_minutes"].between(240, 584)].copy()
    return {
        (str(symbol), str(day)): frame.sort_values("timestamp_utc")
        for (symbol, day), frame in work.groupby(["symbol_as_of_bar", "session_date"], sort=False)
    }


def _prepare_daily(daily: pd.DataFrame) -> dict[str, pd.DataFrame]:
    work = daily.copy()
    work["ticker"] = work["ticker"].astype(str).str.upper()
    work["session_date"] = work["session_date"].astype(str)
    return {
        ticker: frame.set_index("session_date").sort_index()
        for ticker, frame in work.groupby("ticker", sort=False)
    }


def _prior_close(daily_map: dict[str, pd.DataFrame], ticker: str, day: str) -> float | None:
    frame = daily_map.get(ticker)
    if frame is None:
        return None
    prior = session_offset(day, -1).date().isoformat()
    if prior not in frame.index:
        return None
    value = pd.to_numeric(frame.loc[prior, "close"], errors="coerce")
    return float(value) if np.isfinite(value) else None


def _atr20(daily_map: dict[str, pd.DataFrame], ticker: str, day: str) -> float | None:
    frame = daily_map.get(ticker)
    if frame is None:
        return None
    dates = [session_offset(day, offset).date().isoformat() for offset in range(-21, 0)]
    window = frame.reindex(dates)
    if window[["high", "low", "close"]].isna().any().any():
        return None
    previous = window["close"].shift(1)
    tr = pd.concat([
        window["high"] - window["low"],
        (window["high"] - previous).abs(),
        (window["low"] - previous).abs(),
    ], axis=1).max(axis=1)
    value = float(tr.iloc[-20:].mean())
    return value if np.isfinite(value) and value > 0 else None


def _reaction_bucket(value: float) -> str:
    absolute = abs(value)
    direction = "up" if value > 0 else "down" if value < 0 else "flat"
    if absolute < 0.01:
        strength = "lt_1pct"
    elif absolute < 0.03:
        strength = "1_to_3pct"
    elif absolute < 0.05:
        strength = "3_to_5pct"
    else:
        strength = "gte_5pct"
    return f"{direction}_{strength}"


def _day_metrics(
    ticker: str,
    day: str,
    *,
    prior_close: float,
    bar_map: dict[tuple[str, str, str], dict[str, Any]],
    bar_groups: dict[tuple[str, str], pd.DataFrame],
    minute_groups: dict[tuple[str, str], pd.DataFrame],
    daily_map: dict[str, pd.DataFrame],
    include_rvol: bool,
) -> dict[str, Any] | None:
    first = bar_map.get((ticker, day, "09:30"))
    entry = bar_map.get((ticker, day, "09:45"))
    spy_entry = bar_map.get(("SPY", day, "09:45"))
    if first is None or entry is None or spy_entry is None or prior_close <= 0:
        return None
    entry_price = float(entry["open"])
    spy_entry_price = float(spy_entry["open"])
    first_return = float(first["close"]) / float(first["open"]) - 1.0
    reaction_sign = 1 if first_return > 0 else -1 if first_return < 0 else 0
    result: dict[str, Any] = {
        "ticker": ticker,
        "session_date": day,
        "prior_close": prior_close,
        "gap_pct": float(first["open"]) / prior_close - 1.0,
        "first_15m_return": first_return,
        "opening_range_pct": (float(first["high"]) - float(first["low"])) / prior_close,
        "opening_close_location": (
            (float(first["close"]) - float(first["low"])) /
            (float(first["high"]) - float(first["low"]))
            if float(first["high"]) > float(first["low"]) else 0.5
        ),
        "reaction_sign": reaction_sign,
        "reaction_bucket": _reaction_bucket(first_return),
        "entry_0945": entry_price,
    }
    day_minutes = minute_groups.get((ticker, day))
    if day_minutes is not None:
        premarket = day_minutes.loc[day_minutes["local_minutes"].between(240, 569)]
        first_minutes = day_minutes.loc[day_minutes["local_minutes"].between(570, 584)]
        result["premarket_volume"] = float(premarket["volume"].sum())
        weights = pd.to_numeric(first_minutes["volume"], errors="coerce").fillna(0.0)
        prices = pd.to_numeric(first_minutes.get("vwap", first_minutes["close"]), errors="coerce")
        if weights.sum() > 0 and prices.notna().any():
            first_vwap = float((prices.fillna(first_minutes["close"]) * weights).sum() / weights.sum())
            result["first_15m_vwap"] = first_vwap
            result["first_15m_close_to_vwap"] = float(first["close"]) / first_vwap - 1.0
        else:
            result["first_15m_vwap"] = np.nan
            result["first_15m_close_to_vwap"] = np.nan
    else:
        result["premarket_volume"] = np.nan
        result["first_15m_vwap"] = np.nan
        result["first_15m_close_to_vwap"] = np.nan

    if include_rvol:
        prior_volumes: list[float] = []
        for offset in range(-20, 0):
            prior_day = session_offset(day, offset).date().isoformat()
            prior_bar = bar_map.get((ticker, prior_day, "09:30"))
            if prior_bar is not None:
                prior_volumes.append(float(prior_bar["volume"]))
        median_volume = float(np.median(prior_volumes)) if len(prior_volumes) == 20 else np.nan
        result["first_15m_rvol"] = float(first["volume"]) / median_volume if median_volume > 0 else np.nan
    else:
        result["first_15m_rvol"] = np.nan
    atr = _atr20(daily_map, ticker, day)
    result["atr20"] = atr
    result["first_15m_extension_atr"] = (
        (float(first["close"]) - prior_close) / atr if atr else np.nan
    )

    for horizon, end_time in HORIZON_BAR_ENDS.items():
        end_bar = bar_map.get((ticker, day, end_time))
        spy_end = bar_map.get(("SPY", day, end_time))
        if end_bar is None or spy_end is None:
            result[f"{horizon}_return"] = np.nan
            result[f"{horizon}_spy_return"] = np.nan
            result[f"{horizon}_excess"] = np.nan
            result[f"{horizon}_directional"] = np.nan
            continue
        asset_return = float(end_bar["close"]) / entry_price - 1.0
        spy_return = float(spy_end["close"]) / spy_entry_price - 1.0
        result[f"{horizon}_return"] = asset_return
        result[f"{horizon}_spy_return"] = spy_return
        result[f"{horizon}_excess"] = asset_return - spy_return
        result[f"{horizon}_directional"] = reaction_sign * asset_return if reaction_sign else 0.0

    group = bar_groups.get((ticker, day))
    if group is not None:
        after = group.loc[group["local_time"].between("09:45", "15:45")]
        long_mfe = float(after["high"].max()) / entry_price - 1.0 if len(after) else np.nan
        short_mfe = 1.0 - float(after["low"].min()) / entry_price if len(after) else np.nan
        result["d0_long_mfe"] = long_mfe
        result["d0_short_mfe"] = short_mfe
        result["d0_absolute_opportunity"] = max(long_mfe, short_mfe)
        result["d0_directional_mfe"] = long_mfe if reaction_sign > 0 else short_mfe if reaction_sign < 0 else 0.0
        result["d0_directional_mae"] = short_mfe if reaction_sign > 0 else long_mfe if reaction_sign < 0 else 0.0
    return result


def build_event_paths(
    events: pd.DataFrame,
    *,
    bar_map: dict[tuple[str, str, str], dict[str, Any]],
    bar_groups: dict[tuple[str, str], pd.DataFrame],
    minute_groups: dict[tuple[str, str], pd.DataFrame],
    daily_map: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for event in events.to_dict("records"):
        ticker, day = str(event["ticker"]).upper(), str(event["decision_session"])
        prior = float(event["event_prior_close"])
        metrics = _day_metrics(
            ticker, day, prior_close=prior, bar_map=bar_map, bar_groups=bar_groups,
            minute_groups=minute_groups, daily_map=daily_map, include_rvol=True,
        )
        if metrics is None:
            continue
        rows.append({
            "event_candidate_id": event["event_candidate_id"],
            "accession_number": event["accession_number"],
            "cik": event["cik"],
            "form": event["sec_form"],
            "catalyst_labels_json": event["catalyst_labels_json"],
            "accepted_at_utc": event["accepted_at_utc"],
            "timing_bucket": event["timing_bucket"],
            **metrics,
            "schema_version": SCHEMA_VERSION,
            "promotion_allowed": False,
        })
    return pd.DataFrame(rows)


def build_matched_controls(
    paths: pd.DataFrame,
    *,
    bar_map: dict[tuple[str, str, str], dict[str, Any]],
    bar_groups: dict[tuple[str, str], pd.DataFrame],
    minute_groups: dict[tuple[str, str], pd.DataFrame],
    daily_map: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    event_days: dict[str, set[str]] = {
        ticker: set(group["session_date"].astype(str))
        for ticker, group in paths.groupby("ticker")
    }
    controls: list[dict[str, Any]] = []
    for event in paths.to_dict("records"):
        ticker, day = str(event["ticker"]), str(event["session_date"])
        candidates: list[dict[str, Any]] = []
        for offset in range(-20, -5):
            control_day = session_offset(day, offset).date().isoformat()
            neighborhood = {
                session_offset(control_day, delta).date().isoformat() for delta in range(-5, 6)
            }
            if neighborhood.intersection(event_days.get(ticker, set())):
                continue
            prior = _prior_close(daily_map, ticker, control_day)
            if prior is None:
                continue
            metrics = _day_metrics(
                ticker, control_day, prior_close=prior, bar_map=bar_map, bar_groups=bar_groups,
                minute_groups=minute_groups, daily_map=daily_map, include_rvol=False,
            )
            if metrics is None or metrics["reaction_sign"] != event["reaction_sign"]:
                continue
            metrics["gap_distance"] = abs(metrics["gap_pct"] - event["gap_pct"])
            candidates.append(metrics)
        for rank, control in enumerate(sorted(candidates, key=lambda row: row["gap_distance"])[:3], start=1):
            controls.append({
                "event_candidate_id": event["event_candidate_id"],
                "control_rank": rank,
                **control,
                "schema_version": SCHEMA_VERSION,
                "promotion_allowed": False,
            })
    return pd.DataFrame(controls)


def _summary(frame: pd.DataFrame, label: str) -> dict[str, Any]:
    result: dict[str, Any] = {"group": label, "events": len(frame)}
    for column in (
        "fwd_15m_excess", "fwd_30m_excess", "fwd_60m_excess", "fwd_120m_excess",
        "d0_close_excess", "fwd_60m_directional", "fwd_120m_directional",
        "d0_close_directional", "d0_directional_mfe", "d0_absolute_opportunity",
    ):
        values = pd.to_numeric(frame.get(column), errors="coerce").dropna()
        result[f"{column}_mean"] = float(values.mean()) if len(values) else None
        result[f"{column}_median"] = float(values.median()) if len(values) else None
        result[f"{column}_positive_rate"] = float((values > 0).mean()) if len(values) else None
    opportunity = pd.to_numeric(frame.get("d0_absolute_opportunity"), errors="coerce").dropna()
    directional = pd.to_numeric(frame.get("d0_directional_mfe"), errors="coerce").dropna()
    result["d0_absolute_5pct_opportunity_rate"] = float((opportunity >= 0.05).mean()) if len(opportunity) else None
    result["d0_absolute_10pct_opportunity_rate"] = float((opportunity >= 0.10).mean()) if len(opportunity) else None
    result["d0_directional_5pct_mfe_rate"] = float((directional >= 0.05).mean()) if len(directional) else None
    return result


def run_study(
    *,
    eligible_events_path: Path,
    daily_history_path: Path,
    intraday_bars_path: Path,
    bars_15m_path: Path,
    coverage_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    events = pd.read_parquet(eligible_events_path)
    coverage = pd.read_parquet(coverage_path)
    complete_ids = set(coverage.loc[
        coverage["intraday_coverage_status"] == "COMPLETE", "event_candidate_id"
    ].astype(str))
    events = events.loc[
        events["eligible_for_path_study"] & events["event_candidate_id"].astype(str).isin(complete_ids)
    ].copy()
    daily = pd.read_parquet(daily_history_path)
    bars = pd.read_parquet(bars_15m_path)
    intraday_bars = (
        bars if intraday_bars_path.resolve() == bars_15m_path.resolve()
        else pd.read_parquet(intraday_bars_path)
    )
    bar_map, bar_groups = _prepare_bars(bars)
    minute_groups = _prepare_minutes(intraday_bars)
    daily_map = _prepare_daily(daily)
    paths = build_event_paths(
        events, bar_map=bar_map, bar_groups=bar_groups,
        minute_groups=minute_groups, daily_map=daily_map,
    )
    controls = build_matched_controls(
        paths, bar_map=bar_map, bar_groups=bar_groups,
        minute_groups=minute_groups, daily_map=daily_map,
    )

    summaries = [_summary(paths, "all_events")]
    if len(paths):
        for bucket, frame in paths.groupby("reaction_bucket"):
            summaries.append(_summary(frame, f"reaction:{bucket}"))
        exploded = paths.assign(
            catalyst_label=paths["catalyst_labels_json"].map(
                lambda value: json.loads(value) if isinstance(value, str) and value else []
            )
        ).explode("catalyst_label")
        for label, frame in exploded.dropna(subset=["catalyst_label"]).groupby("catalyst_label"):
            summaries.append(_summary(frame, f"catalyst:{label}"))
    summary_frame = pd.DataFrame(summaries)

    paired_rows: list[dict[str, Any]] = []
    if len(controls):
        control_means = controls.groupby("event_candidate_id").agg(
            control_fwd_60m_directional=("fwd_60m_directional", "mean"),
            control_fwd_120m_directional=("fwd_120m_directional", "mean"),
            control_d0_directional=("d0_close_directional", "mean"),
            control_d0_absolute_opportunity=("d0_absolute_opportunity", "mean"),
            matched_controls=("control_rank", "count"),
        ).reset_index()
        paired = paths.merge(control_means, on="event_candidate_id", how="inner")
        for horizon in ("fwd_60m", "fwd_120m", "d0"):
            event_column = f"{horizon}_directional" if horizon != "d0" else "d0_close_directional"
            control_column = f"control_{horizon}_directional"
            paired[f"{horizon}_paired_difference"] = paired[event_column] - paired[control_column]
        paired_rows = paired.to_dict("records")
    paired_frame = pd.DataFrame(paired_rows)

    qualifying_groups = []
    for row in summaries:
        if (
            row["group"].startswith("catalyst:")
            and row["events"] >= 100
            and (row.get("d0_absolute_5pct_opportunity_rate") or 0.0) >= 0.10
            and (row.get("fwd_60m_directional_mean") or 0.0) > 0.0
        ):
            qualifying_groups.append(row["group"])
    decision = "PROMISING_OPPORTUNITY_MAP" if qualifying_groups else "NO_CONFIRMED_HIGH_MOVE_CONTINUATION"

    output_root.mkdir(parents=True, exist_ok=True)
    paths_path = output_root / "catalyst_event_paths.parquet"
    controls_path = output_root / "catalyst_matched_controls.parquet"
    paired_path = output_root / "catalyst_paired_comparison.parquet"
    summary_path = output_root / "catalyst_reaction_summary.parquet"
    paths.to_parquet(paths_path, index=False)
    controls.to_parquet(controls_path, index=False)
    paired_frame.to_parquet(paired_path, index=False)
    summary_frame.to_parquet(summary_path, index=False)
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters={
                "decision_time_et": "09:45", "decision_bar": "closed_15m",
                "path_horizons_minutes": [15, 30, 60, 120],
                "opportunity_thresholds_pct": [5, 10],
                "matched_controls_per_event": 3,
            },
            source_paths=[eligible_events_path, daily_history_path, intraday_bars_path, bars_15m_path, coverage_path],
        ),
        "decision": decision,
        "qualifying_groups": qualifying_groups,
        "events": len(paths),
        "unique_tickers": int(paths["ticker"].nunique()) if len(paths) else 0,
        "matched_control_rows": len(controls),
        "paired_events": int(paired_frame["event_candidate_id"].nunique()) if len(paired_frame) else 0,
        "summary": summaries,
        "interpretation": "Gross underlying price-path study, not executable PnL or a tradable strategy.",
        "outputs": {
            "event_paths": str(paths_path), "matched_controls": str(controls_path),
            "paired_comparison": str(paired_path), "summary": str(summary_path),
        },
        "output_hashes": {
            "event_paths": sha256_file(paths_path), "summary": sha256_file(summary_path),
        },
        "promotion_allowed": False,
    }
    report_path = output_root / "catalyst_reaction_report.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eligible-events", type=Path, required=True)
    parser.add_argument("--daily-history", type=Path, required=True)
    parser.add_argument("--intraday-bars", type=Path, required=True)
    parser.add_argument("--bars-15m", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument(
        "--output-root", type=Path, default=Path("analysis/equity_research/reports/catalyst_reaction")
    )
    args = parser.parse_args()
    report = run_study(
        eligible_events_path=args.eligible_events,
        daily_history_path=args.daily_history,
        intraday_bars_path=args.intraday_bars,
        bars_15m_path=args.bars_15m,
        coverage_path=args.coverage,
        output_root=args.output_root,
    )
    print(json.dumps({
        "decision": report["decision"], "events": report["events"],
        "tickers": report["unique_tickers"], "qualifying_groups": report["qualifying_groups"],
        "report": report["report_path"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
