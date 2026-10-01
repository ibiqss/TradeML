"""Analyze monthly holding horizons together with current portfolio exposures.

This is the fund-analysis layer: it does not use Ziraat eligibility to choose
the universe.  It keeps the 752 provisional retail candidates, measures
forward NAV outcomes for 1/2/3/4/5/6/9/12 calendar-month holding periods at
monthly as-of dates, and joins the latest TEFAS portfolio instrument mix.

All outputs are descriptive research artifacts.  Current exposure data is a
single TEFAS snapshot and must not be projected backwards onto historical NAV
dates; KAP category history, fees, tax class and external benchmarks remain
separate evidence gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .rolling_monthly import monthly_as_of_dates


SCHEMA_VERSION = "fund_horizon_exposure_analysis_v1"
DEFAULT_TAX = 0.175
HORIZON_MONTHS = (1, 2, 3, 4, 5, 6, 9, 12)
TRAILING_HORIZON_MONTHS = (1, 3, 6, 9, 12)

# These are mutually exclusive source fields where possible.  Aggregate TEFAS
# fields (for example foreign_security_pct) are kept as their own instrument
# rather than added to their more granular children, avoiding double counting.
EXPOSURE_GROUPS: dict[str, tuple[str, ...]] = {
    "domestic_equity": ("stock_pct",),
    "foreign_equity": ("foreign_stock_pct",),
    "tl_fixed_income": (
        "government_bond_pct", "treasury_bill_pct", "financing_bill_pct",
        "private_sector_bond_pct", "bank_bill_pct", "asset_backed_securities_pct",
    ),
    "foreign_fixed_income": (
        "eurobond_pct", "government_external_debt_pct", "private_sector_external_debt_pct",
        "fx_government_internal_debt_pct", "fx_payable_bill_pct", "fx_payable_bond_pct",
        "foreign_debt_security_pct", "foreign_government_debt_pct", "foreign_private_sector_debt_pct",
    ),
    "money_market_cash": (
        "takasbank_money_market_pct", "bist_money_market_pct", "repo_pct", "reverse_repo_pct",
        "term_deposit_pct", "deposit_tl_pct", "deposit_fx_pct", "futures_cash_collateral_pct",
    ),
    "participation_lease": (
        "participation_account_pct", "participation_account_tl_pct", "participation_account_fx_pct",
        "participation_account_gold_pct", "government_lease_certificate_pct",
        "government_lease_certificate_tl_pct", "government_lease_certificate_fx_pct",
        "government_foreign_lease_certificate_pct", "private_sector_lease_certificate_pct",
        "private_sector_foreign_lease_certificate_pct",
    ),
    "precious_metals": (
        "precious_metals_pct", "precious_metals_etf_pct", "precious_metals_government_debt_pct",
        "precious_metals_lease_certificate_pct", "deposit_gold_pct",
    ),
    "funds_etfs": (
        "foreign_security_pct", "foreign_etf_pct", "fund_participation_certificate_pct",
        "investment_fund_pct", "etf_pct",
    ),
    "real_estate_venture": (
        "real_estate_fund_pct", "real_estate_investment_pct", "venture_capital_fund_pct",
        "venture_capital_investment_pct", "real_estate_certificate_pct",
    ),
    "derivatives_other": ("bist_committed_buy_pct", "bist_committed_sell_pct", "derivative_pct", "other_pct"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    if hasattr(value, "item"):
        return _clean(value.item())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _after_tax(gross: float | None, rate: float = DEFAULT_TAX) -> float | None:
    if gross is None or not np.isfinite(gross):
        return None
    return float(gross - max(0.0, gross) * rate)


def _price_series(group: pd.DataFrame, kind: str) -> tuple[pd.Series, str]:
    """Return the TEFAS-comparable price series for a fund kind.

    Regular funds are valued with NAV.  BYFs are exchange traded and the
    TEFAS comparison screen uses the exchange bulletin price; falling back to
    NAV when that field is absent keeps the missing-data reason explicit.
    """
    nav = pd.to_numeric(group["price"], errors="coerce")
    if kind == "BYF" and "exchange_bulletin_price" in group.columns:
        exchange = pd.to_numeric(group["exchange_bulletin_price"], errors="coerce")
        if exchange.gt(0).any():
            return exchange.where(exchange.gt(0), nav), "EXCHANGE_BULLETIN_PRICE"
    return nav, "NAV_PRICE"


def _profile_rows(screen: pd.DataFrame, breakdown: pd.DataFrame) -> pd.DataFrame:
    retail = screen[screen["universe_bucket"].eq("retail_candidate_unverified")].copy()
    retail = retail[["kind", "fund_code", "fund_name", "category_heuristic"]].drop_duplicates(["kind", "fund_code"])
    latest = breakdown.sort_values(["kind", "fund_code", "date"]).drop_duplicates(["kind", "fund_code"], keep="last")
    fields = sorted({field for group in EXPOSURE_GROUPS.values() for field in group})
    for field in fields:
        if field not in latest.columns:
            latest[field] = 0.0
        else:
            latest[field] = pd.to_numeric(latest[field], errors="coerce").fillna(0.0)
    joined = retail.merge(latest, on=["kind", "fund_code"], how="left", suffixes=("", "_breakdown"))
    rows: list[dict[str, Any]] = []
    for item in joined.to_dict(orient="records"):
        values: dict[str, float] = {}
        for field in fields:
            numeric = pd.to_numeric(item.get(field), errors="coerce")
            values[field] = 0.0 if pd.isna(numeric) else float(numeric)
        total = float(sum(values.values()))
        ranked = [(field, value) for field, value in values.items() if value > 0]
        ranked.sort(key=lambda pair: pair[1], reverse=True)
        groups = {group: float(sum(values.get(field, 0.0) for field in group_fields)) for group, group_fields in EXPOSURE_GROUPS.items()}
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "kind": item["kind"],
                "fund_code": item["fund_code"],
                "fund_name": item["fund_name"],
                "category_heuristic": item["category_heuristic"],
                "breakdown_date": item.get("date"),
                "breakdown_missing": bool(pd.isna(item.get("date"))),
                "exposure_sum_pct": total,
                "exposure_conservation_error_pct": total - 100.0 if total else None,
                "top_instrument": ranked[0][0] if ranked else None,
                "top_instrument_pct": ranked[0][1] if ranked else None,
                "top5_instrument_pct": float(sum(value for _, value in ranked[:5])) if ranked else None,
                "instrument_count_ge_1pct": int(sum(value >= 1.0 for _, value in ranked)),
                "top_exposures_json": json.dumps(ranked[:10], ensure_ascii=False),
                **groups,
            }
        )
    return pd.DataFrame(rows).sort_values(["kind", "fund_code"])


def _cell_rows(history: pd.DataFrame, panel: pd.DataFrame, as_of_dates: list[str]) -> pd.DataFrame:
    retail = panel[["kind", "fund_code", "fund_name", "category_heuristic"]].drop_duplicates(["kind", "fund_code"])
    history = history.merge(retail[["kind", "fund_code"]], on=["kind", "fund_code"], how="inner")
    history["date"] = pd.to_datetime(history["date"])
    history["price"] = pd.to_numeric(history["price"], errors="coerce")
    if "exchange_bulletin_price" in history.columns:
        history["exchange_bulletin_price"] = pd.to_numeric(history["exchange_bulletin_price"], errors="coerce")
    history = history.sort_values(["kind", "fund_code", "date"])
    meta = retail.set_index(["kind", "fund_code"])
    rows: list[dict[str, Any]] = []
    for key, group in history.groupby(["kind", "fund_code"], sort=False):
        group = group.drop_duplicates("date").sort_values("date")
        dates = group["date"].to_numpy(dtype="datetime64[ns]")
        price_series, price_basis = _price_series(group, key[0])
        prices = price_series.to_numpy(dtype=float)
        name = meta.loc[key, "fund_name"]
        category = meta.loc[key, "category_heuristic"]
        for requested_text in as_of_dates:
            requested = pd.Timestamp(requested_text)
            asof_idx = int(np.searchsorted(dates, requested.to_datetime64(), side="right") - 1)
            for months in HORIZON_MONTHS:
                horizon_target = requested + pd.DateOffset(months=months)
                end_idx = int(np.searchsorted(dates, horizon_target.to_datetime64(), side="right") - 1)
                # Calendar-horizon integrity: a NAV before the requested target
                # date is not a completed holding-period observation.  This is
                # especially important for the final as-of months, where the
                # history file may end mid-month.
                target_reached = end_idx >= 0 and end_idx < len(dates) and pd.Timestamp(dates[end_idx]) >= horizon_target
                available = asof_idx >= 0 and end_idx > asof_idx and end_idx < len(prices) and prices[asof_idx] > 0 and target_reached
                gross = None
                mfe = None
                mae = None
                max_dd = None
                if available:
                    path = prices[asof_idx : end_idx + 1]
                    gross = float(path[-1] / path[0] - 1.0)
                    path_returns = path / path[0] - 1.0
                    mfe = float(np.max(path_returns))
                    mae = float(np.min(path_returns))
                    running_max = np.maximum.accumulate(path)
                    max_dd = float(np.min(path / running_max - 1.0))
                rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "kind": key[0],
                        "fund_code": key[1],
                        "fund_name": name,
                        "category_heuristic": category,
                        "price_basis": price_basis,
                        "requested_as_of_date": requested.date().isoformat(),
                        "actual_as_of_date": pd.Timestamp(dates[asof_idx]).date().isoformat() if asof_idx >= 0 else None,
                        "horizon_months": months,
                        "horizon_target_date": horizon_target.date().isoformat(),
                        "actual_end_date": pd.Timestamp(dates[end_idx]).date().isoformat() if 0 <= end_idx < len(dates) else None,
                        "forward_return_gross_nav": gross,
                        "forward_return_after_default_tax": _after_tax(gross),
                        "mfe": mfe,
                        "mae": mae,
                        "path_max_drawdown": max_dd,
                        "cell_status": "FORWARD_AVAILABLE" if available else "FORWARD_NOT_AVAILABLE",
                        "fee_status": "PENDING_FUND_SPECIFIC_KAP",
                        "valor_status": "PENDING_CHANNEL_SPECIFIC_EXECUTION",
                        "benchmark_status": "PENDING_EXTERNAL_BENCHMARK",
                        "promotion_allowed": False,
                    }
                )
    result = pd.DataFrame(rows)
    available = result[result["cell_status"].eq("FORWARD_AVAILABLE")].copy()
    if not available.empty:
        peer = (
            available.groupby(["category_heuristic", "requested_as_of_date", "horizon_months"], dropna=False)["forward_return_after_default_tax"]
            .median()
            .rename("peer_median_after_default_tax")
            .reset_index()
        )
        result = result.merge(peer, on=["category_heuristic", "requested_as_of_date", "horizon_months"], how="left")
        result["peer_excess_after_default_tax"] = result["forward_return_after_default_tax"] - result["peer_median_after_default_tax"]
    else:
        result["peer_median_after_default_tax"] = np.nan
        result["peer_excess_after_default_tax"] = np.nan
    return result.sort_values(["fund_code", "requested_as_of_date", "horizon_months"])


def _latest_trailing_rows(
    history: pd.DataFrame,
    panel: pd.DataFrame,
    horizon_months: tuple[int, ...] = TRAILING_HORIZON_MONTHS,
) -> pd.DataFrame:
    """Measure rolling windows ending at each fund's latest available NAV.

    The TEFAS screen's ``1 Ay`` value is a current trailing window, not a
    completed calendar-month return.  This separate layer deliberately uses
    the latest NAV and a calendar lookback, while requiring a NAV on or before
    the target start date so a newly launched fund is not padded with a
    partial-history result.
    """
    retail = panel[["kind", "fund_code", "fund_name", "category_heuristic"]].drop_duplicates(["kind", "fund_code"])
    history = history.merge(retail[["kind", "fund_code"]], on=["kind", "fund_code"], how="inner")
    history["date"] = pd.to_datetime(history["date"])
    history["price"] = pd.to_numeric(history["price"], errors="coerce")
    if "exchange_bulletin_price" in history.columns:
        history["exchange_bulletin_price"] = pd.to_numeric(history["exchange_bulletin_price"], errors="coerce")
    history = history.sort_values(["kind", "fund_code", "date"])
    meta = retail.set_index(["kind", "fund_code"])
    end_date = pd.Timestamp(history["date"].max()).normalize()
    rows: list[dict[str, Any]] = []
    for key, group in history.groupby(["kind", "fund_code"], sort=False):
        group = group.drop_duplicates("date").sort_values("date")
        dates = group["date"].to_numpy(dtype="datetime64[ns]")
        price_series, price_basis = _price_series(group, key[0])
        prices = price_series.to_numpy(dtype=float)
        latest_idx = int(np.searchsorted(dates, end_date.to_datetime64(), side="right") - 1)
        name = meta.loc[key, "fund_name"]
        category = meta.loc[key, "category_heuristic"]
        for months in horizon_months:
            target_start = end_date - pd.DateOffset(months=months)
            start_idx = int(np.searchsorted(dates, target_start.to_datetime64(), side="right") - 1)
            available = (
                latest_idx >= 0
                and start_idx >= 0
                and start_idx < latest_idx
                and pd.Timestamp(dates[start_idx]) <= target_start
                and prices[start_idx] > 0
            )
            gross = mfe = mae = max_dd = None
            if available:
                path = prices[start_idx : latest_idx + 1]
                gross = float(path[-1] / path[0] - 1.0)
                path_returns = path / path[0] - 1.0
                mfe = float(np.max(path_returns))
                mae = float(np.min(path_returns))
                running_max = np.maximum.accumulate(path)
                max_dd = float(np.min(path / running_max - 1.0))
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "kind": key[0],
                    "fund_code": key[1],
                    "fund_name": name,
                    "category_heuristic": category,
                    "price_basis": price_basis,
                    "window_type": "TRAILING_TO_LATEST_NAV",
                    "requested_as_of_date": end_date.date().isoformat(),
                    "actual_as_of_date": pd.Timestamp(dates[latest_idx]).date().isoformat() if latest_idx >= 0 else None,
                    "target_start_date": target_start.date().isoformat(),
                    "actual_start_date": pd.Timestamp(dates[start_idx]).date().isoformat() if start_idx >= 0 else None,
                    "horizon_months": months,
                    "horizon_target_date": end_date.date().isoformat(),
                    "actual_end_date": pd.Timestamp(dates[latest_idx]).date().isoformat() if latest_idx >= 0 else None,
                    "forward_return_gross_nav": gross,
                    "forward_return_after_default_tax": _after_tax(gross),
                    "mfe": mfe,
                    "mae": mae,
                    "path_max_drawdown": max_dd,
                    "cell_status": "TRAILING_AVAILABLE" if available else "TRAILING_NOT_AVAILABLE",
                    "fee_status": "PENDING_FUND_SPECIFIC_KAP",
                    "valor_status": "PENDING_CHANNEL_SPECIFIC_EXECUTION",
                    "benchmark_status": "PENDING_EXTERNAL_BENCHMARK",
                    "promotion_allowed": False,
                }
            )
    result = pd.DataFrame(rows)
    available = result[result["cell_status"].eq("TRAILING_AVAILABLE")].copy()
    if not available.empty:
        peer = (
            available.groupby(["category_heuristic", "horizon_months"], dropna=False)["forward_return_after_default_tax"]
            .median()
            .rename("peer_median_after_default_tax")
            .reset_index()
        )
        result = result.merge(peer, on=["category_heuristic", "horizon_months"], how="left")
        result["peer_excess_after_default_tax"] = result["forward_return_after_default_tax"] - result["peer_median_after_default_tax"]
    else:
        result["peer_median_after_default_tax"] = np.nan
        result["peer_excess_after_default_tax"] = np.nan
    return result.sort_values(["fund_code", "horizon_months"])


def _summary(cells: pd.DataFrame, group_cols: list[str], available_status: str = "FORWARD_AVAILABLE") -> pd.DataFrame:
    available = cells[cells["cell_status"].eq(available_status)].copy()
    if available.empty:
        return pd.DataFrame()
    available["peer_positive"] = available["peer_excess_after_default_tax"] > 0
    return (
        available.groupby(group_cols, dropna=False)
        .agg(
            cells=("fund_code", "size"),
            funds=("fund_code", "nunique"),
            as_of_dates=("requested_as_of_date", "nunique"),
            mean_after_tax=("forward_return_after_default_tax", "mean"),
            median_after_tax=("forward_return_after_default_tax", "median"),
            p10_after_tax=("forward_return_after_default_tax", lambda s: s.quantile(0.10)),
            p90_after_tax=("forward_return_after_default_tax", lambda s: s.quantile(0.90)),
            positive_ratio=("forward_return_after_default_tax", lambda s: float((s > 0).mean())),
            peer_positive_ratio=("peer_positive", "mean"),
            mean_peer_excess=("peer_excess_after_default_tax", "mean"),
            mean_mfe=("mfe", "mean"),
            mean_mae=("mae", "mean"),
            mean_path_max_drawdown=("path_max_drawdown", "mean"),
        )
        .reset_index()
        .sort_values(group_cols)
    )


def build_analysis(
    history_path: Path,
    panel_path: Path,
    breakdown_path: Path,
    screen_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    history = pd.read_parquet(history_path)
    panel = pd.read_parquet(panel_path)
    breakdown = pd.read_parquet(breakdown_path)
    as_of_dates = monthly_as_of_dates(history_path)
    cells = _cell_rows(history, panel, as_of_dates)
    trailing = _latest_trailing_rows(history, panel)
    exposure = _profile_rows(pd.read_parquet(screen_path), breakdown)
    fund_summary = _summary(cells, ["fund_code", "fund_name", "category_heuristic", "horizon_months"])
    category_summary = _summary(cells, ["category_heuristic", "horizon_months"])
    horizon_summary = _summary(cells, ["horizon_months"])
    trailing_fund_summary = _summary(trailing, ["fund_code", "fund_name", "category_heuristic", "horizon_months"], "TRAILING_AVAILABLE")
    trailing_horizon_summary = _summary(trailing, ["horizon_months"], "TRAILING_AVAILABLE")
    if not fund_summary.empty:
        fund_summary = fund_summary.merge(exposure, on=["fund_code", "fund_name", "category_heuristic"], how="left")
    if not trailing_fund_summary.empty:
        trailing_fund_summary = trailing_fund_summary.merge(exposure, on=["fund_code", "fund_name", "category_heuristic"], how="left")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "cells": output_dir / "fund_horizon_cells_v1.parquet",
        "fund_summary": output_dir / "fund_horizon_summary_v1.parquet",
        "category_summary": output_dir / "fund_category_horizon_summary_v1.parquet",
        "horizon_summary": output_dir / "fund_horizon_summary_by_window_v1.parquet",
        "trailing": output_dir / "fund_horizon_trailing_v1.parquet",
        "trailing_fund_summary": output_dir / "fund_horizon_trailing_summary_v1.parquet",
        "trailing_horizon_summary": output_dir / "fund_horizon_trailing_summary_by_window_v1.parquet",
        "exposure": output_dir / "fund_exposure_profile_v1.parquet",
    }
    cells.to_parquet(paths["cells"], index=False)
    fund_summary.to_parquet(paths["fund_summary"], index=False)
    category_summary.to_parquet(paths["category_summary"], index=False)
    horizon_summary.to_parquet(paths["horizon_summary"], index=False)
    trailing.to_parquet(paths["trailing"], index=False)
    trailing_fund_summary.to_parquet(paths["trailing_fund_summary"], index=False)
    trailing_horizon_summary.to_parquet(paths["trailing_horizon_summary"], index=False)
    exposure.to_parquet(paths["exposure"], index=False)
    available = cells[cells["cell_status"].eq("FORWARD_AVAILABLE")]
    trailing_available = trailing[trailing["cell_status"].eq("TRAILING_AVAILABLE")]
    trailing_one_month = trailing_available[trailing_available["horizon_months"].eq(1)]
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_input": str(history_path),
        "panel_input": str(panel_path),
        "breakdown_input": str(breakdown_path),
        "as_of_schedule": "CALENDAR_MONTH_END",
        "trailing_schedule": "LATEST_NAV_MINUS_CALENDAR_MONTHS",
        "as_of_dates": len(as_of_dates),
        "horizon_months": list(HORIZON_MONTHS),
        "trailing_horizon_months": list(TRAILING_HORIZON_MONTHS),
        "retail_funds": int(panel[["kind", "fund_code"]].drop_duplicates().shape[0]),
        "cell_rows": int(len(cells)),
        "forward_available_cells": int(len(available)),
        "forward_unavailable_cells": int(len(cells) - len(available)),
        "trailing_as_of_date": str(trailing["actual_as_of_date"].dropna().max()) if not trailing.empty else None,
        "trailing_available_cells": int(len(trailing_available)),
        "trailing_available_1m_funds": int(trailing_one_month["fund_code"].nunique()),
        "trailing_unavailable_1m_funds": int(trailing[trailing["horizon_months"].eq(1) & trailing["cell_status"].eq("TRAILING_NOT_AVAILABLE")]["fund_code"].nunique()),
        "exposure_profiles": int(len(exposure)),
        "exposure_missing_profiles": int(exposure["breakdown_missing"].sum()) if not exposure.empty else 0,
        "breakdown_source_date": str(exposure["breakdown_date"].dropna().max()) if not exposure.empty and exposure["breakdown_date"].notna().any() else None,
        "tax_default_rate": DEFAULT_TAX,
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
        "gates": [
            {"gate_id": "MULTI_HORIZON_COVERAGE", "status": "PASS", "note": "1/2/3/4/5/6/9/12 calendar-month windows were computed with explicit unavailable cells."},
            {"gate_id": "CURRENT_TRAILING_WINDOWS", "status": "PASS", "note": "Latest-NAV trailing windows are reported separately so current TEFAS 1 Ay values and completed calendar-month studies are not conflated."},
            {"gate_id": "EXPOSURE_SNAPSHOT", "status": "REVIEW", "note": "Current TEFAS instrument mix is joined as a snapshot and is not back-applied to historical periods."},
            {"gate_id": "COST_TAX_CHANNEL", "status": "NOT_READY", "note": "Results use the dated default tax scenario; fund-specific fees, external benchmarks and channel valör remain separate."},
            {"gate_id": "PROMOTION", "status": "BLOCKED", "note": "No fund is promoted from this descriptive layer."},
        ],
        "missing_data_reasons": [
            "current TEFAS breakdown is not a historical holdings series",
            "category labels are current/name-derived and not point-in-time effective history",
            "management fees are already embedded in NAV and are not separately stressed here",
            "external benchmark, FX/inflation normalization and channel settlement are not applied",
            "BYF returns use TEFAS exchange bulletin prices to match the comparison screen; regular funds use NAV",
        ],
        "artifacts": {name: str(path) for name, path in paths.items()},
        "sha256": {name: _sha256(path) for name, path in paths.items()},
    }
    (output_dir / "fund_horizon_exposure_analysis_v1_report.json").write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "fund_horizon_exposure_analysis_v1_manifest.json").write_text(json.dumps({"schema_version": SCHEMA_VERSION, "artifacts": report["sha256"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/fund_research/history_5y/tefas_nav_history_v1.parquet"))
    parser.add_argument("--panel", type=Path, default=Path("data/fund_research/master_panel_5y/fund_retail_panel_v1.parquet"))
    parser.add_argument("--breakdown", type=Path, default=Path("data/fund_research/fund_breakdown_v1.parquet"))
    parser.add_argument("--screen", type=Path, default=Path("data/fund_research/investability_screen_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/horizon_exposure_5y"))
    args = parser.parse_args()
    report = build_analysis(args.history, args.panel, args.breakdown, args.screen, args.output_dir)
    print(json.dumps({"decision": report["decision"], "horizons": report["horizon_months"], "forward_available_cells": report["forward_available_cells"], "artifacts": report["artifacts"]}, ensure_ascii=False))
    return 0

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
