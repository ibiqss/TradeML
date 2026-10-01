"""Run the frozen, LLM-free SEC 8-K Item 2.02 event study and free-data gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from analysis.equity_research.contract_validator import validate_blueprint
from analysis.equity_research.evidence import artifact_metadata, write_json
from analysis.equity_research.event_window_backfill import SECTOR_ETF
from analysis.equity_research.xnys import calendar, local_time_utc, session_offset, session_open


SCHEMA_VERSION = "equity_event_study_v1"
BASE_COST = 0.001
STRESS_COST = 0.002
PRIMARY_GAP_MIN = 2.0
PRIMARY_RVOL_MIN = 2.0
SENSITIVITY_GAPS = (1.5, 2.0, 2.5)
SENSITIVITY_RVOLS = (1.5, 2.0, 2.5)


def _date_text(value: Any) -> str:
    return pd.Timestamp(value).date().isoformat()


def _daily_map(frame: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    return {
        (str(row["symbol_as_of_bar"]), _date_text(row["session_date"])): row
        for row in frame.to_dict("records")
    }


def _first_bar_map(frame: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    output: dict[tuple[str, str], dict[str, Any]] = {}
    for row in frame.to_dict("records"):
        stamp = pd.Timestamp(row["timestamp_utc"])
        day = stamp.tz_convert("America/New_York").date().isoformat()
        if stamp == session_open(day):
            output[(str(row["symbol_as_of_bar"]), day)] = row
    return output


def _minute_groups(frame: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    work = frame.loc[frame["session"] == "regular"].copy()
    work["session_date"] = work["timestamp_utc"].dt.tz_convert("America/New_York").dt.date.astype(str)
    return {
        (str(symbol), str(day)): group.sort_values("timestamp_utc")
        for (symbol, day), group in work.groupby(["symbol_as_of_bar", "session_date"], sort=False)
    }


def _atr20(symbol: str, day: str, daily: dict[tuple[str, str], dict[str, Any]]) -> float | None:
    label = pd.Timestamp(day)
    rows: list[dict[str, Any]] = []
    for offset in range(-21, 0):
        prior = session_offset(label, offset).date().isoformat()
        row = daily.get((symbol, prior))
        if row is None:
            return None
        rows.append(row)
    trs: list[float] = []
    for index, row in enumerate(rows[1:], start=1):
        previous_close = float(rows[index - 1]["close"])
        values = [float(row["high"]) - float(row["low"])]
        values.extend([abs(float(row["high"]) - previous_close), abs(float(row["low"]) - previous_close)])
        trs.append(max(values))
    return float(np.mean(trs)) if len(trs) == 20 else None


def _entry_and_path(
    symbol: str,
    day: str,
    minute_groups: dict[tuple[str, str], pd.DataFrame],
) -> tuple[float | None, pd.DataFrame]:
    group = minute_groups.get((symbol, day))
    if group is None:
        return None, pd.DataFrame()
    entry_stamp = local_time_utc(day, 10, 0)
    entry_row = group.loc[group["timestamp_utc"] == entry_stamp]
    if entry_row.empty:
        return None, pd.DataFrame()
    entry = float(entry_row.iloc[0]["open"])
    pieces: list[pd.DataFrame] = []
    for offset in range(0, 6):
        horizon_day = session_offset(day, offset).date().isoformat()
        part = minute_groups.get((symbol, horizon_day))
        if part is not None:
            if offset == 0:
                part = part.loc[part["timestamp_utc"] >= entry_stamp]
            pieces.append(part)
    return entry, pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()


def _entry_price(
    symbol: str,
    day: str,
    minute_groups: dict[tuple[str, str], pd.DataFrame],
) -> float | None:
    group = minute_groups.get((symbol, day))
    if group is None:
        return None
    entry_row = group.loc[group["timestamp_utc"] == local_time_utc(day, 10, 0)]
    return float(entry_row.iloc[0]["open"]) if not entry_row.empty else None


def _asset_return(
    symbol: str,
    day: str,
    offset: int,
    daily: dict[tuple[str, str], dict[str, Any]],
    minute_groups: dict[tuple[str, str], pd.DataFrame],
) -> float | None:
    entry = _entry_price(symbol, day, minute_groups)
    exit_day = session_offset(day, offset).date().isoformat()
    exit_row = daily.get((symbol, exit_day))
    if entry is None or exit_row is None or entry <= 0:
        return None
    return float(exit_row["close"]) / entry - 1.0


def compute_day_features(
    symbol: str,
    day: str,
    *,
    daily: dict[tuple[str, str], dict[str, Any]],
    first_bars: dict[tuple[str, str], dict[str, Any]],
    minute_groups: dict[tuple[str, str], pd.DataFrame],
    sector_etf: str | None,
) -> dict[str, Any]:
    current = daily.get((symbol, day))
    first = first_bars.get((symbol, day))
    prior_day = session_offset(day, -1).date().isoformat()
    prior = daily.get((symbol, prior_day))
    spy = daily.get(("SPY", day))
    spy_prior = daily.get(("SPY", prior_day))
    if any(item is None for item in (current, first, prior, spy, spy_prior)):
        return {"feature_status": "INCOMPLETE", "missing_data_reason": "CORE_FEATURE_DATA_MISSING"}

    prior_volumes: list[float] = []
    for offset in range(-20, 0):
        historical_day = session_offset(day, offset).date().isoformat()
        historical = first_bars.get((symbol, historical_day))
        if historical is None:
            return {"feature_status": "INCOMPLETE", "missing_data_reason": "RVOL20_MISSING"}
        prior_volumes.append(float(historical["volume"]))
    denominator = float(np.median(prior_volumes))
    entry, path = _entry_and_path(symbol, day, minute_groups)
    atr20 = _atr20(symbol, day, daily)
    if entry is None or atr20 is None or denominator <= 0:
        return {"feature_status": "INCOMPLETE", "missing_data_reason": "ENTRY_OR_ATR20_MISSING"}

    gap = (float(current["open"]) / float(prior["close"]) - 1.0) * 100.0
    rvol = float(first["volume"]) / denominator
    midpoint = (float(first["high"]) + float(first["low"])) / 2.0
    bar_confirm = float(first["close"]) > float(first["open"]) and float(first["close"]) > midpoint
    spy_up = float(spy["open"]) > float(spy_prior["close"])
    stop_price = float(first["low"]) - 0.10 * atr20
    result: dict[str, Any] = {
        "feature_status": "COMPLETE",
        "missing_data_reason": None,
        "gap_pct": gap,
        "first_15m_rvol": rvol,
        "first_15m_open": float(first["open"]),
        "first_15m_high": float(first["high"]),
        "first_15m_low": float(first["low"]),
        "first_15m_close": float(first["close"]),
        "bar_confirmation": bool(bar_confirm),
        "spy_open_up": bool(spy_up),
        "entry_reference_1000_open": entry,
        "atr20_daily": atr20,
        "diagnostic_stop_price": stop_price,
        "mfe_to_d5": (float(path["high"].max()) / entry - 1.0) if not path.empty else None,
        "mae_to_d5": (float(path["low"].min()) / entry - 1.0) if not path.empty else None,
        "stop_touch_to_d5": bool((path["low"] <= stop_price).any()) if not path.empty else None,
    }
    for name, offset in (("d0", 0), ("d1", 1), ("d3", 3), ("d5", 5)):
        raw = _asset_return(symbol, day, offset, daily, minute_groups)
        spy_return = _asset_return("SPY", day, offset, daily, minute_groups)
        sector_return = _asset_return(sector_etf, day, offset, daily, minute_groups) if sector_etf else None
        result[f"{name}_return_gross"] = raw
        result[f"{name}_return_net_10bps"] = raw - BASE_COST if raw is not None else None
        result[f"{name}_return_net_20bps"] = raw - STRESS_COST if raw is not None else None
        result[f"{name}_spy_return"] = spy_return
        result[f"{name}_sector_return"] = sector_return
        result[f"{name}_excess_spy_gross"] = raw - spy_return if raw is not None and spy_return is not None else None
        result[f"{name}_excess_spy_net_10bps"] = raw - spy_return - BASE_COST if raw is not None and spy_return is not None else None
        result[f"{name}_excess_spy_net_20bps"] = raw - spy_return - STRESS_COST if raw is not None and spy_return is not None else None
        result[f"{name}_excess_sector_gross"] = raw - sector_return if raw is not None and sector_return is not None else None
        result[f"{name}_excess_sector_net_10bps"] = raw - sector_return - BASE_COST if raw is not None and sector_return is not None else None
        result[f"{name}_excess_sector_net_20bps"] = raw - sector_return - STRESS_COST if raw is not None and sector_return is not None else None
    return result


def _session_distance(left: str, right: str) -> int:
    sessions = calendar().sessions
    return abs(int(sessions.get_loc(pd.Timestamp(left))) - int(sessions.get_loc(pd.Timestamp(right))))


def _far_from_events(symbol: str, day: str, real_days: dict[str, set[str]], distance: int = 5) -> bool:
    return all(_session_distance(day, real) >= distance for real in real_days.get(symbol, set()))


def build_controls(
    ledger: pd.DataFrame,
    *,
    daily_frame: pd.DataFrame,
    daily: dict[tuple[str, str], dict[str, Any]],
    first_bars: dict[tuple[str, str], dict[str, Any]],
    minute_groups: dict[tuple[str, str], pd.DataFrame],
    sector_map: dict[str, str],
) -> pd.DataFrame:
    real_days = {
        symbol: set(group["decision_session"].astype(str))
        for symbol, group in ledger.groupby("symbol_as_of_event")
    }
    candidates_by_symbol = {
        str(symbol): sorted({_date_text(value) for value in group["session_date"]})
        for symbol, group in daily_frame.loc[~daily_frame["symbol_as_of_bar"].isin(["SPY", *set(sector_map.values())])].groupby("symbol_as_of_bar")
    }
    controls: list[dict[str, Any]] = []
    feature_cache: dict[tuple[str, str], dict[str, Any]] = {}

    def features_for(symbol: str, day: str) -> dict[str, Any]:
        key = (symbol, day)
        if key not in feature_cache:
            feature_cache[key] = compute_day_features(
                symbol, day, daily=daily, first_bars=first_bars, minute_groups=minute_groups,
                sector_etf=sector_map.get(symbol),
            )
        return feature_cache[key]

    complete_events = ledger.loc[ledger["feature_status"] == "COMPLETE"]
    for event in complete_events.to_dict("records"):
        symbol, event_day = str(event["symbol_as_of_event"]), str(event["decision_session"])
        candidate_features: list[dict[str, Any]] = []
        for day in candidates_by_symbol.get(symbol, []):
            if not _far_from_events(symbol, day, real_days):
                continue
            features = features_for(symbol, day)
            if features.get("feature_status") != "COMPLETE" or features["spy_open_up"] != event["spy_open_up"]:
                continue
            if pd.isna(features.get("d3_excess_spy_net_10bps")):
                continue
            candidate_features.append({"control_session": day, **features})
        candidate_features.sort(key=lambda row: (abs(row["gap_pct"] - event["gap_pct"]), row["control_session"]))
        for rank, control in enumerate(candidate_features[:3], start=1):
            controls.append(
                {"event_id": event["event_id"], "symbol": symbol, "control_type": "MATCHED_NON_EVENT", "control_rank": rank, **control}
            )
        for shift in (-20, -10, -5, 5, 10, 20):
            shifted_day = session_offset(event_day, shift).date().isoformat()
            other_real_days = {symbol: real_days.get(symbol, set()).difference({event_day})}
            if not _far_from_events(symbol, shifted_day, other_real_days):
                continue
            features = features_for(symbol, shifted_day)
            controls.append(
                {"event_id": event["event_id"], "symbol": symbol, "control_type": "SHIFTED_EVENT", "shift_sessions": shift, "control_session": shifted_day, **features}
            )

    # Gap-only population: the event flag is never consulted in selection.
    for symbol, days in candidates_by_symbol.items():
        for day in days:
            features = features_for(symbol, day)
            if features.get("feature_status") == "COMPLETE" and PRIMARY_GAP_MIN <= features["gap_pct"] <= 15.0:
                controls.append(
                    {"event_id": None, "symbol": symbol, "control_type": "GAP_ONLY_BASELINE", "control_session": day, **features}
                )
    return pd.DataFrame(controls)


def bootstrap_lower_bound(values: Iterable[float], *, seed: int = 20260722, samples: int = 10_000) -> float | None:
    clean = np.asarray([float(value) for value in values if pd.notna(value)], dtype=float)
    if not len(clean):
        return None
    generator = np.random.default_rng(seed)
    means = generator.choice(clean, size=(samples, len(clean)), replace=True).mean(axis=1)
    return float(np.quantile(means, 0.025))


def _mean(frame: pd.DataFrame, column: str) -> float | None:
    values = pd.to_numeric(frame.get(column), errors="coerce").dropna() if column in frame else pd.Series(dtype=float)
    return float(values.mean()) if len(values) else None


def evaluate_free_gate(
    primary: pd.DataFrame,
    controls: pd.DataFrame,
    *,
    point_in_time_universe_verified: bool = False,
    data_audit_pass: bool = True,
) -> dict[str, Any]:
    d1 = _mean(primary, "d1_excess_spy_net_10bps")
    d3 = _mean(primary, "d3_excess_spy_net_10bps")
    primary_event_ids = set(primary["event_id"].dropna().astype(str)) if "event_id" in primary else set()
    if controls.empty or not {"control_type", "feature_status"}.issubset(controls.columns):
        matched = shifted = gap_only = pd.DataFrame()
    else:
        event_controls = controls
        if primary_event_ids and "event_id" in controls:
            event_controls = controls.loc[controls["event_id"].astype(str).isin(primary_event_ids)]
        matched = event_controls.loc[(event_controls["control_type"] == "MATCHED_NON_EVENT") & (event_controls["feature_status"] == "COMPLETE")]
        shifted = event_controls.loc[(event_controls["control_type"] == "SHIFTED_EVENT") & (event_controls["feature_status"] == "COMPLETE")]
        gap_only = controls.loc[(controls["control_type"] == "GAP_ONLY_BASELINE") & (controls["feature_status"] == "COMPLETE")]
    matched_d3 = _mean(matched, "d3_excess_spy_net_10bps")
    shifted_d3 = _mean(shifted, "d3_excess_spy_net_10bps")
    gap_only_d3 = _mean(gap_only, "d3_excess_spy_net_10bps")
    ordered = (
        primary.sort_values("d3_excess_spy_net_10bps", ascending=False)
        if "d3_excess_spy_net_10bps" in primary
        else pd.DataFrame()
    )
    top_five_removed = _mean(ordered.iloc[5:], "d3_excess_spy_net_10bps") if len(ordered) > 5 else None
    seasons = primary["decision_session"].map(lambda value: str(pd.Period(value, freq="Q"))).nunique() if len(primary) and "decision_session" in primary else 0

    by_security = primary.groupby("security_id")["d3_excess_spy_net_10bps"].sum() if len(primary) and {"security_id", "d3_excess_spy_net_10bps"}.issubset(primary.columns) else pd.Series(dtype=float)
    by_sector = primary.groupby("sector_etf")["d3_excess_spy_net_10bps"].sum() if len(primary) and {"sector_etf", "d3_excess_spy_net_10bps"}.issubset(primary.columns) else pd.Series(dtype=float)
    security_contribution = float(by_security.abs().max() / by_security.abs().sum()) if by_security.abs().sum() else None
    sector_contribution = float(by_sector.abs().max() / by_sector.abs().sum()) if by_sector.abs().sum() else None
    bootstrap = bootstrap_lower_bound(primary.get("d3_excess_spy_net_10bps", []))
    checks = {
        "point_in_time_universe_verified": point_in_time_universe_verified,
        "data_audit_pass": data_audit_pass,
        "eligible_events_gte_200": len(primary) >= 200,
        "securities_gte_50": primary["security_id"].nunique() >= 50 if "security_id" in primary else False,
        "earnings_seasons_gte_8": seasons >= 8,
        "d1_net_excess_mean_positive": d1 is not None and d1 > 0,
        "d3_net_excess_mean_positive": d3 is not None and d3 > 0,
        "d3_bootstrap_95_lower_positive": bootstrap is not None and bootstrap > 0,
        "matched_control_difference_positive": d3 is not None and matched_d3 is not None and d3 > matched_d3,
        "shifted_control_difference_positive": d3 is not None and shifted_d3 is not None and d3 > shifted_d3,
        "top_five_removed_positive": top_five_removed is not None and top_five_removed > 0,
        "single_security_contribution_lte_15pct": security_contribution is not None and security_contribution <= 0.15,
        "single_sector_contribution_lte_35pct": sector_contribution is not None and sector_contribution <= 0.35,
    }
    passed = all(checks.values())
    sample_ready = all(
        checks[name]
        for name in (
            "point_in_time_universe_verified", "eligible_events_gte_200",
            "securities_gte_50", "earnings_seasons_gte_8", "data_audit_pass",
        )
    )
    return {
        "decision": "PROMISING_NEEDS_MORE_DATA" if passed else ("REJECT" if sample_ready else "REDESIGN"),
        "gate_passed": passed,
        "checks": checks,
        "statistics": {
            "eligible_events": len(primary), "distinct_securities": int(primary["security_id"].nunique()) if "security_id" in primary else 0,
            "earnings_seasons": int(seasons), "d1_net_excess_mean": d1, "d3_net_excess_mean": d3,
            "d3_bootstrap_95_lower": bootstrap, "matched_d3_mean": matched_d3, "shifted_d3_mean": shifted_d3,
            "gap_only_d3_mean": gap_only_d3,
            "gap_only_difference": d3 - gap_only_d3 if d3 is not None and gap_only_d3 is not None else None,
            "matched_control_rows": int(len(matched)),
            "shifted_control_rows": int(len(shifted)),
            "top_five_removed_d3_mean": top_five_removed,
            "max_single_security_contribution": security_contribution,
            "max_single_sector_contribution": sector_contribution,
        },
        "promotion_allowed": False,
    }


def run_event_study(
    *,
    blueprint_path: Path,
    canonical_events_path: Path,
    minutes_path: Path,
    bars_15m_path: Path,
    bars_1d_path: Path,
    coverage_path: Path,
    output_root: Path,
    quarterly_universe_path: Path | None = None,
    market_window_report_path: Path | None = None,
    sector_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    blueprint = json.loads(blueprint_path.read_text(encoding="utf-8"))
    validation = validate_blueprint(blueprint)
    if not validation.valid:
        raise ValueError(f"Blueprint is incomplete: {validation.errors}")
    events = pd.read_parquet(canonical_events_path)
    minutes = pd.read_parquet(minutes_path)
    bars_15m = pd.read_parquet(bars_15m_path)
    bars_1d = pd.read_parquet(bars_1d_path)
    coverage = pd.read_parquet(coverage_path)
    market_window_report = (
        json.loads(market_window_report_path.read_text(encoding="utf-8"))
        if market_window_report_path else None
    )
    data_audit_pass = bool(
        market_window_report is not None
        and market_window_report.get("overall_status") == "PASS"
        and market_window_report.get("market_window_acceptance_pass") is True
    )
    universe = pd.read_parquet(quarterly_universe_path) if quarterly_universe_path else pd.DataFrame()
    universe_membership: set[tuple[str, str]] = set()
    if not universe.empty:
        universe_membership = {
            (str(row["security_id"]), str(row["universe_session"])) for row in universe.to_dict("records")
        }
    complete_ids = set(coverage.loc[coverage["status"] == "COMPLETE", "event_id"].astype(str))
    sector_map = sector_map or SECTOR_ETF
    daily, first_bars, minute_groups = _daily_map(bars_1d), _first_bar_map(bars_15m), _minute_groups(minutes)

    rows: list[dict[str, Any]] = []
    for event in events.sort_values(["decision_session", "accession_number"], kind="stable").to_dict("records"):
        event_id = str(event["event_id"])
        base = {
            "schema_version": SCHEMA_VERSION, "event_id": event_id, "accession_number": event["accession_number"],
            "security_id": event["security_id"], "symbol_as_of_event": event["symbol_as_of_event"],
            "decision_session": event["decision_session"], "accepted_at_utc": event["accepted_at_utc"],
            "sector_etf": sector_map.get(str(event["symbol_as_of_event"])), "promotion_allowed": False,
        }
        if universe_membership:
            event_day = pd.Timestamp(event["decision_session"])
            quarter_anchor = calendar().date_to_session(
                pd.Timestamp(year=event_day.year, month=((event_day.month - 1) // 3) * 3 + 1, day=1),
                direction="next",
            ).date().isoformat()
            base["point_in_time_universe_eligible"] = (str(event["security_id"]), quarter_anchor) in universe_membership
        else:
            base["point_in_time_universe_eligible"] = None
        if event.get("eligibility_status") != "ELIGIBLE":
            rows.append({**base, "feature_status": "EXCLUDED", "missing_data_reason": event.get("missing_data_reason")})
            continue
        if event_id not in complete_ids:
            rows.append({**base, "feature_status": "EXCLUDED", "missing_data_reason": "INCOMPLETE_D0_D5_PATH"})
            continue
        features = compute_day_features(
            str(event["symbol_as_of_event"]), str(event["decision_session"]), daily=daily,
            first_bars=first_bars, minute_groups=minute_groups, sector_etf=sector_map.get(str(event["symbol_as_of_event"])),
        )
        primary = (
            features.get("feature_status") == "COMPLETE"
            and PRIMARY_GAP_MIN <= features["gap_pct"] <= 15.0
            and features["first_15m_rvol"] >= PRIMARY_RVOL_MIN
            and features["bar_confirmation"] and features["spy_open_up"]
        )
        rows.append({**base, **features, "primary_setup_pass": bool(primary)})
    ledger = pd.DataFrame(rows)
    pit_verified = bool(universe_membership)
    study_ledger = ledger
    if pit_verified:
        study_ledger = ledger.loc[ledger["point_in_time_universe_eligible"] == True].copy()  # noqa: E712
    controls = build_controls(
        study_ledger, daily_frame=bars_1d, daily=daily, first_bars=first_bars,
        minute_groups=minute_groups, sector_map=sector_map,
    )
    primary = study_ledger.loc[study_ledger.get("primary_setup_pass", False) == True].copy()  # noqa: E712
    if not controls.empty:
        controls["schema_version"] = "equity_event_controls_v1"
        controls["promotion_allowed"] = False

    sensitivity: list[dict[str, Any]] = []
    complete = study_ledger.loc[study_ledger["feature_status"] == "COMPLETE"]
    for gap_min in SENSITIVITY_GAPS:
        for rvol_min in SENSITIVITY_RVOLS:
            selected = complete.loc[
                complete["gap_pct"].between(gap_min, 15.0)
                & (complete["first_15m_rvol"] >= rvol_min)
                & complete["bar_confirmation"] & complete["spy_open_up"]
            ]
            sensitivity.append(
                {"gap_min": gap_min, "rvol_min": rvol_min, "locked_primary": gap_min == 2.0 and rvol_min == 2.0,
                 "events": len(selected),
                 "d1_excess_gross_mean": _mean(selected, "d1_excess_spy_gross"),
                 "d1_excess_net_10bps_mean": _mean(selected, "d1_excess_spy_net_10bps"),
                 "d3_excess_gross_mean": _mean(selected, "d3_excess_spy_gross"),
                 "d3_excess_net_10bps_mean": _mean(selected, "d3_excess_spy_net_10bps"),
                 "d3_excess_net_20bps_mean": _mean(selected, "d3_excess_spy_net_20bps")}
            )
    gate = evaluate_free_gate(
        primary, controls, point_in_time_universe_verified=pit_verified,
        data_audit_pass=data_audit_pass,
    )
    concentration = {
        "schema_version": "equity_event_concentration_v1",
        "promotion_allowed": False,
        "by_security": primary.groupby("security_id")["d3_excess_spy_net_10bps"].agg(["count", "sum", "mean"]).reset_index().to_dict("records") if len(primary) else [],
        "by_sector": primary.groupby("sector_etf")["d3_excess_spy_net_10bps"].agg(["count", "sum", "mean"]).reset_index().to_dict("records") if len(primary) else [],
    }
    concentration_rows: list[dict[str, Any]] = []
    for dimension, column in (("security", "security_id"), ("sector", "sector_etf")):
        if not len(primary):
            continue
        grouped = primary.groupby(column)["d3_excess_spy_net_10bps"].agg(["count", "sum", "mean"])
        denominator = float(grouped["sum"].abs().sum())
        for key, row in grouped.iterrows():
            concentration_rows.append(
                {"schema_version": "equity_event_concentration_v1", "dimension": dimension,
                 "key": key, "count": int(row["count"]), "sum": float(row["sum"]),
                 "mean": float(row["mean"]),
                 "absolute_contribution": abs(float(row["sum"])) / denominator if denominator else None,
                 "promotion_allowed": False}
            )

    output_root.mkdir(parents=True, exist_ok=True)
    ledger_path = output_root / "event_ledger.parquet"
    controls_path = output_root / "control_ledger.parquet"
    sensitivity_path = output_root / "primary_sensitivity.parquet"
    concentration_path = output_root / "concentration.json"
    concentration_table_path = output_root / "concentration.parquet"
    ledger.to_parquet(ledger_path, index=False)
    controls.to_parquet(controls_path, index=False)
    sensitivity_frame = pd.DataFrame(sensitivity)
    sensitivity_frame["schema_version"] = "equity_event_sensitivity_v1"
    sensitivity_frame["promotion_allowed"] = False
    sensitivity_frame.to_parquet(sensitivity_path, index=False)
    write_json(concentration_path, concentration)
    pd.DataFrame(
        concentration_rows,
        columns=["schema_version", "dimension", "key", "count", "sum", "mean", "absolute_contribution", "promotion_allowed"],
    ).to_parquet(concentration_table_path, index=False)
    inputs = [blueprint_path, canonical_events_path, minutes_path, bars_15m_path, bars_1d_path, coverage_path]
    if quarterly_universe_path:
        inputs.append(quarterly_universe_path)
    if market_window_report_path:
        inputs.append(market_window_report_path)
    study_parameters = {
        "primary_gap_min": 2.0, "gap_max": 15.0, "primary_rvol_min": 2.0,
        "base_round_trip_cost_bps": 10, "stress_round_trip_cost_bps": 20,
        "decision_time_et": "09:45", "entry_reference_et": "10:00",
        "primary_horizon": "D+3 close", "llm_used": False,
    }
    artifact_manifest_path = output_root / "artifact_manifest.json"
    artifact_manifest = {
        **artifact_metadata(schema_version="equity_event_study_artifact_manifest_v1",
                            parameters=study_parameters, source_paths=inputs),
        "artifacts": {
            "event_ledger": {"path": str(ledger_path), "schema_version": SCHEMA_VERSION},
            "controls": {"path": str(controls_path), "schema_version": "equity_event_controls_v1"},
            "sensitivity": {"path": str(sensitivity_path), "schema_version": "equity_event_sensitivity_v1"},
            "concentration": {"path": str(concentration_table_path), "schema_version": "equity_event_concentration_v1"},
        },
        "missing_data_reasons": ledger.loc[
            ledger["feature_status"] != "COMPLETE", ["event_id", "missing_data_reason"]
        ].to_dict("records"),
    }
    write_json(artifact_manifest_path, artifact_manifest)
    report = {
        **artifact_metadata(
            schema_version=SCHEMA_VERSION,
            parameters=study_parameters,
            source_paths=inputs,
        ),
        "research_scope": "MECHANISM_STUDY" if pit_verified else "PILOT_PIPELINE",
        "data_audit_pass": data_audit_pass,
        "free_phase_result": gate["decision"],
        "gate": gate,
        "input_events": int(len(events)), "complete_feature_events": int((ledger["feature_status"] == "COMPLETE").sum()),
        "primary_setup_events": int(len(primary)),
        "missing_data_reasons": ledger.loc[ledger["feature_status"] != "COMPLETE", ["event_id", "missing_data_reason"]].to_dict("records"),
        "sensitivity_policy": "REPORT_ALL_NO_BEST_COMBINATION_SELECTION",
        "full_portfolio_backtest_allowed": bool(gate["gate_passed"]),
        "full_portfolio_gate_contract": {
            "minimum_events": 500, "minimum_trades": 200, "minimum_securities": 50,
            "minimum_seasons": 12, "minimum_profit_factor": 1.20,
            "holdout_positive": True, "two_x_cost_positive": True, "maximum_drawdown_pct": 20.0,
        },
        "outputs": {"event_ledger": str(ledger_path), "controls": str(controls_path),
                    "sensitivity": str(sensitivity_path), "concentration": str(concentration_path),
                    "concentration_table": str(concentration_table_path),
                    "artifact_manifest": str(artifact_manifest_path)},
    }
    report_path = output_root / "event_study_decision.json"
    write_json(report_path, report)
    report["report_path"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--canonical-events", type=Path, required=True)
    parser.add_argument("--minutes-1m", type=Path, required=True)
    parser.add_argument("--bars-15m", type=Path, required=True)
    parser.add_argument("--bars-1d", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--quarterly-universe", type=Path)
    parser.add_argument("--market-window-report", type=Path, required=True)
    parser.add_argument("--sector-map", type=Path, help="Optional JSON symbol-to-sector-ETF mapping")
    parser.add_argument("--output-root", type=Path, default=Path("analysis/equity_research/reports/event_study"))
    args = parser.parse_args()
    sector_map = None
    if args.sector_map:
        loaded = json.loads(args.sector_map.read_text(encoding="utf-8"))
        sector_map = loaded.get("symbols", loaded) if isinstance(loaded, dict) else None
    report = run_event_study(
        blueprint_path=args.blueprint, canonical_events_path=args.canonical_events,
        minutes_path=args.minutes_1m, bars_15m_path=args.bars_15m, bars_1d_path=args.bars_1d,
        coverage_path=args.coverage, output_root=args.output_root,
        quarterly_universe_path=args.quarterly_universe,
        market_window_report_path=args.market_window_report,
        sector_map=sector_map,
    )
    print(json.dumps({"result": report["free_phase_result"], "primary_setup_events": report["primary_setup_events"], "report": report["report_path"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
