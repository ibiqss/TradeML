"""Describe long-lived fund trends without ranking a single lucky month.

This layer is intentionally diagnostic.  It measures monthly persistence,
rolling-window positivity, slope/R-squared, drawdown and current trailing
returns.  It does not promote or recommend a fund and keeps BYF prices on the
same exchange-price basis used by the TEFAS comparison screen.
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

from .horizon_exposure_analysis import _after_tax, _price_series


SCHEMA_VERSION = "fund_trend_persistence_v1"
DEFAULT_TAX = 0.175
ROLLING_MONTHS = (3, 6, 12)
TRAILING_MONTHS = (1, 3, 6, 12)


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


def _max_consecutive_positive(values: pd.Series) -> int:
    best = current = 0
    for value in values.fillna(False).astype(bool):
        current = current + 1 if value else 0
        best = max(best, current)
    return int(best)


def _current_positive_streak(values: pd.Series) -> int:
    streak = 0
    for value in values.fillna(False).astype(bool)[::-1]:
        if not value:
            break
        streak += 1
    return int(streak)


def _series_row(group: pd.DataFrame, kind: str, name: str, category: str) -> dict[str, Any]:
    group = group.sort_values("date").drop_duplicates("date")
    prices, price_basis = _price_series(group, kind)
    frame = pd.DataFrame({"date": pd.to_datetime(group["date"]), "value": prices})
    frame = frame[frame["value"].gt(0)].dropna().sort_values("date")
    values = frame.set_index("date")["value"]
    daily_returns = values.pct_change().dropna()
    monthly_values = values.resample("ME").last().dropna()
    monthly_returns = monthly_values.pct_change().dropna()
    log_values = np.log(monthly_values.to_numpy(dtype=float))
    x = np.arange(len(log_values), dtype=float)
    if len(log_values) >= 3:
        slope, intercept = np.polyfit(x, log_values, 1)
        fitted = intercept + slope * x
        ss_total = float(np.sum((log_values - log_values.mean()) ** 2))
        r_squared = float(1.0 - np.sum((log_values - fitted) ** 2) / ss_total) if ss_total else 0.0
    else:
        slope = r_squared = None
    span_days = max(1, int((values.index[-1] - values.index[0]).days))
    annualized_return = float((values.iloc[-1] / values.iloc[0]) ** (365.25 / span_days) - 1.0) if len(values) >= 2 else None
    annualized_vol = float(daily_returns.std(ddof=1) * np.sqrt(252)) if len(daily_returns) >= 2 else None
    downside = daily_returns[daily_returns < 0]
    downside_deviation = float(downside.std(ddof=1) * np.sqrt(252)) if len(downside) >= 2 else None
    sortino = float(annualized_return / downside_deviation) if annualized_return is not None and downside_deviation and downside_deviation > 0 else None
    running_max = values.cummax()
    drawdowns = values / running_max - 1.0
    monthly_positive = monthly_returns > 0
    rolling_positive: dict[str, float | None] = {}
    rolling_counts: dict[str, int] = {}
    for months in ROLLING_MONTHS:
        window = monthly_values.pct_change(months).dropna()
        rolling_positive[str(months)] = float((window > 0).mean()) if not window.empty else None
        rolling_counts[str(months)] = int(len(window))
    persistence_components = [monthly_positive.mean() if not monthly_positive.empty else np.nan]
    persistence_components.extend(value for value in rolling_positive.values() if value is not None)
    persistence_score = float(np.mean(persistence_components)) if persistence_components and not np.isnan(persistence_components).all() else None
    months_observed = int(len(monthly_values))
    if months_observed >= 36 and persistence_score is not None and persistence_score >= 0.65:
        bucket = "PERSISTENT_MATURE"
    elif months_observed >= 18 and persistence_score is not None and persistence_score >= 0.65:
        bucket = "PERSISTENT_SHORT_HISTORY"
    elif monthly_positive.iloc[-1] if not monthly_positive.empty else False:
        bucket = "RECENT_UPTREND_UNPROVEN"
    else:
        bucket = "INCONSISTENT_OR_UNPROVEN"
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "fund_code": group["fund_code"].iloc[0],
        "fund_name": name,
        "category_heuristic": category,
        "price_basis": price_basis,
        "first_date": values.index[0].date().isoformat() if not values.empty else None,
        "last_date": values.index[-1].date().isoformat() if not values.empty else None,
        "history_days": span_days if not values.empty else 0,
        "history_years": float(span_days / 365.25) if not values.empty else 0.0,
        "daily_observations": int(len(values)),
        "monthly_observations": months_observed,
        "annualized_return_gross": annualized_return,
        "annualized_volatility": annualized_vol,
        "downside_deviation": downside_deviation,
        "sortino_preliminary": sortino,
        "max_drawdown": float(drawdowns.min()) if not drawdowns.empty else None,
        "current_drawdown": float(drawdowns.iloc[-1]) if not drawdowns.empty else None,
        "monthly_positive_ratio": float(monthly_positive.mean()) if not monthly_positive.empty else None,
        "monthly_max_positive_streak": _max_consecutive_positive(monthly_positive),
        "monthly_current_positive_streak": _current_positive_streak(monthly_positive),
        "rolling_positive_ratio_3m": rolling_positive["3"],
        "rolling_positive_ratio_6m": rolling_positive["6"],
        "rolling_positive_ratio_12m": rolling_positive["12"],
        "rolling_window_count_3m": rolling_counts["3"],
        "rolling_window_count_6m": rolling_counts["6"],
        "rolling_window_count_12m": rolling_counts["12"],
        "log_monthly_slope": slope,
        "log_monthly_r_squared": r_squared,
        "trend_persistence_score": persistence_score,
        "trend_bucket": bucket,
        "promotion_allowed": False,
    }


def _trailing_features(trailing: pd.DataFrame) -> pd.DataFrame:
    available = trailing[trailing["cell_status"].eq("TRAILING_AVAILABLE")].copy()
    available = available[available["horizon_months"].isin(TRAILING_MONTHS)]
    if available.empty:
        return pd.DataFrame(columns=["kind", "fund_code"])
    rows = []
    for record in available.to_dict(orient="records"):
        suffix = f"{int(record['horizon_months'])}m"
        rows.append(
            {
                "kind": record["kind"],
                "fund_code": record["fund_code"],
                f"trailing_gross_{suffix}": record["forward_return_gross_nav"],
                f"trailing_after_tax_{suffix}": record["forward_return_after_default_tax"],
                f"trailing_peer_excess_{suffix}": record["peer_excess_after_default_tax"],
                f"trailing_drawdown_{suffix}": record["path_max_drawdown"],
            }
        )
    return pd.DataFrame(rows).groupby(["kind", "fund_code"], as_index=False).first()


def build_analysis(history_path: Path, panel_path: Path, trailing_path: Path, exposure_path: Path, output_dir: Path) -> dict[str, Any]:
    history = pd.read_parquet(history_path)
    panel = pd.read_parquet(panel_path)
    trailing = pd.read_parquet(trailing_path)
    exposure = pd.read_parquet(exposure_path)
    retail = panel[["kind", "fund_code", "fund_name", "category_heuristic"]].drop_duplicates(["kind", "fund_code"])
    history = history.merge(retail[["kind", "fund_code"]], on=["kind", "fund_code"], how="inner")
    rows = []
    for key, group in history.groupby(["kind", "fund_code"], sort=False):
        meta = retail[(retail["kind"] == key[0]) & (retail["fund_code"] == key[1])].iloc[0]
        rows.append(_series_row(group, key[0], meta["fund_name"], meta["category_heuristic"]))
    frame = pd.DataFrame(rows)
    frame = frame.merge(_trailing_features(trailing), on=["kind", "fund_code"], how="left")
    frame = frame.merge(exposure, on=["kind", "fund_code"], how="left", suffixes=("", "_exposure"))
    frame["category_rank_by_persistence"] = frame.groupby("category_heuristic")["trend_persistence_score"].rank(method="min", ascending=False)
    frame["risk_adjusted_trend_score"] = frame["trend_persistence_score"] * (1.0 + frame["max_drawdown"].clip(upper=0.0))
    summary = (
        frame.groupby(["category_heuristic", "trend_bucket"], dropna=False)
        .agg(funds=("fund_code", "nunique"), median_persistence=("trend_persistence_score", "median"), median_max_drawdown=("max_drawdown", "median"))
        .reset_index()
        .sort_values(["category_heuristic", "trend_bucket"])
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "funds": output_dir / "fund_trend_persistence_v1.parquet",
        "summary": output_dir / "fund_trend_persistence_summary_v1.parquet",
    }
    frame.to_parquet(paths["funds"], index=False)
    summary.to_parquet(paths["summary"], index=False)
    mature = frame[frame["trend_bucket"].eq("PERSISTENT_MATURE")]
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_input": str(history_path),
        "panel_input": str(panel_path),
        "trailing_input": str(trailing_path),
        "exposure_input": str(exposure_path),
        "retail_funds": int(len(frame)),
        "mature_persistent_funds": int(len(mature)),
        "trend_buckets": {str(k): int(v) for k, v in frame["trend_bucket"].value_counts(dropna=False).items()},
        "latest_trailing_as_of_date": str(trailing["actual_as_of_date"].dropna().max()) if not trailing.empty else None,
        "promotion_allowed": False,
        "decision": "RESEARCH_ONLY",
        "missing_data_reasons": [
            "trend persistence is descriptive and not a forecast",
            "current holdings are a latest snapshot, not a historical portfolio series",
            "benchmark, tax class, valör and investor-specific execution costs remain separate gates",
            "new funds are retained but explicitly marked short-history or unproven",
        ],
        "artifacts": {name: str(path) for name, path in paths.items()},
        "sha256": {name: _sha256(path) for name, path in paths.items()},
    }
    report_path = output_dir / "fund_trend_persistence_v1_report.json"
    manifest_path = output_dir / "fund_trend_persistence_v1_manifest.json"
    report_path.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "artifacts": report["sha256"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report"] = str(report_path)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/fund_research/history_5y/tefas_nav_history_v1.parquet"))
    parser.add_argument("--panel", type=Path, default=Path("data/fund_research/master_panel_5y/fund_retail_panel_v1.parquet"))
    parser.add_argument("--trailing", type=Path, default=Path("data/fund_research/horizon_exposure_5y/fund_horizon_trailing_v1.parquet"))
    parser.add_argument("--exposure", type=Path, default=Path("data/fund_research/horizon_exposure_5y/fund_exposure_profile_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/trend_persistence_5y"))
    args = parser.parse_args()
    report = build_analysis(args.history, args.panel, args.trailing, args.exposure, args.output_dir)
    print(json.dumps({"decision": report["decision"], "retail_funds": report["retail_funds"], "mature_persistent_funds": report["mature_persistent_funds"], "trend_buckets": report["trend_buckets"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
