"""Walk-forward test of a fixed long-trend persistence rule.

At each completed month-end, the rule uses only history available through that
date, ranks funds within their current heuristic category, selects the top
three persistence scores, and evaluates the next 1/3/6 calendar months.  The
output is a research diagnostic; no fund is promoted.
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


SCHEMA_VERSION = "fund_walk_forward_trend_v1"
DEFAULT_TAX = 0.175
HORIZONS = (1, 3, 6)
MIN_HISTORY_MONTHS = 24
TOP_K_PER_CATEGORY = 3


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


def _monthly_series(group: pd.DataFrame, kind: str) -> pd.Series:
    group = group.sort_values("date").drop_duplicates("date")
    prices, _ = _price_series(group, kind)
    frame = pd.DataFrame({"date": pd.to_datetime(group["date"]), "value": prices})
    frame = frame[frame["value"].gt(0)].dropna()
    if frame.empty:
        return pd.Series(dtype=float)
    frame["month"] = frame["date"].dt.to_period("M")
    return frame.groupby("month")["value"].last().sort_index()


def _persistence_score(history: pd.Series) -> float | None:
    if len(history) < MIN_HISTORY_MONTHS:
        return None
    returns = history.pct_change().dropna()
    components: list[float] = [float((returns > 0).mean())] if not returns.empty else []
    for months in (3, 6, 12):
        window = history.pct_change(months).dropna()
        if window.empty:
            return None
        components.append(float((window > 0).mean()))
    return float(np.mean(components)) if components else None


def _build_monthly_panel(history: pd.DataFrame, panel: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    retail = panel[["kind", "fund_code"]].drop_duplicates(["kind", "fund_code"])
    history = history.merge(retail, on=["kind", "fund_code"], how="inner")
    history["date"] = pd.to_datetime(history["date"])
    history["price"] = pd.to_numeric(history["price"], errors="coerce")
    if "exchange_bulletin_price" in history.columns:
        history["exchange_bulletin_price"] = pd.to_numeric(history["exchange_bulletin_price"], errors="coerce")
    series: dict[tuple[str, str], pd.Series] = {}
    for key, group in history.groupby(["kind", "fund_code"], sort=False):
        values = _monthly_series(group, key[0])
        if not values.empty:
            series[key] = values
    return series


def _evaluate(series: dict[tuple[str, str], pd.Series], panel: pd.DataFrame) -> pd.DataFrame:
    meta = panel[["kind", "fund_code", "fund_name", "category_heuristic"]].drop_duplicates(["kind", "fund_code"])
    dates = sorted(set().union(*(set(value.index) for value in series.values())))
    rows: list[dict[str, Any]] = []
    for as_of in dates:
        candidates: list[dict[str, Any]] = []
        for key, values in series.items():
            if as_of not in values.index:
                continue
            history = values.loc[:as_of]
            score = _persistence_score(history)
            if score is None:
                continue
            item = meta[(meta["kind"] == key[0]) & (meta["fund_code"] == key[1])].iloc[0]
            drawdown = float((history / history.cummax() - 1.0).min())
            candidates.append(
                {
                    "key": key,
                    "score": score,
                    "category": item["category_heuristic"],
                    "name": item["fund_name"],
                    "history_months": int(len(history)),
                    "max_drawdown": drawdown,
                }
            )
        if not candidates:
            continue
        candidates_frame = pd.DataFrame(candidates)
        candidates_frame = candidates_frame.sort_values(
            ["category", "score", "max_drawdown", "history_months", "key"],
            ascending=[True, False, False, False, True],
        )
        selected_keys = set()
        for _, category_group in candidates_frame.groupby("category", dropna=False):
            selected_keys.update(tuple(key) for key in category_group.head(TOP_K_PER_CATEGORY)["key"])
        for horizon in HORIZONS:
            target = as_of + horizon
            realized: list[dict[str, Any]] = []
            for candidate in candidates:
                values = series[candidate["key"]]
                if target not in values.index:
                    continue
                gross = float(values.loc[target] / values.loc[as_of] - 1.0)
                realized.append({**candidate, "horizon_months": horizon, "gross": gross, "after_tax": _after_tax(gross), "selected": candidate["key"] in selected_keys})
            if not realized:
                continue
            realized_frame = pd.DataFrame(realized)
            for category, group in realized_frame.groupby("category", dropna=False):
                baseline = float(group["after_tax"].median())
                selected = group[group["selected"]]
                for record in group.to_dict(orient="records"):
                    rows.append(
                        {
                            "schema_version": SCHEMA_VERSION,
                            "as_of_month": str(as_of),
                            "target_month": str(target),
                            "horizon_months": horizon,
                            "kind": record["key"][0],
                            "fund_code": record["key"][1],
                            "fund_name": record["name"],
                            "category_heuristic": category,
                            "persistence_score": record["score"],
                            "selected_top_k": bool(record["selected"]),
                            "candidate_count_category": int(len(group)),
                            "selected_count_category": int(len(selected)),
                            "future_return_gross": record["gross"],
                            "future_return_after_default_tax": record["after_tax"],
                            "category_median_after_default_tax": baseline,
                            "future_peer_excess_after_default_tax": float(record["after_tax"] - baseline),
                            "promotion_allowed": False,
                        }
                    )
    return pd.DataFrame(rows)


def _summary(cells: pd.DataFrame) -> pd.DataFrame:
    selected = cells[cells["selected_top_k"]].copy()
    if selected.empty:
        return pd.DataFrame()
    return (
        selected.groupby("horizon_months")
        .agg(
            origins=("as_of_month", "nunique"),
            selected_rows=("fund_code", "size"),
            selected_funds=("fund_code", "nunique"),
            mean_after_tax=("future_return_after_default_tax", "mean"),
            median_after_tax=("future_return_after_default_tax", "median"),
            positive_ratio=("future_return_after_default_tax", lambda s: float((s > 0).mean())),
            mean_peer_excess=("future_peer_excess_after_default_tax", "mean"),
            peer_positive_ratio=("future_peer_excess_after_default_tax", lambda s: float((s > 0).mean())),
        )
        .reset_index()
        .sort_values("horizon_months")
    )


def build_analysis(history_path: Path, panel_path: Path, output_dir: Path) -> dict[str, Any]:
    history = pd.read_parquet(history_path)
    panel = pd.read_parquet(panel_path)
    series = _build_monthly_panel(history, panel)
    cells = _evaluate(series, panel)
    summary = _summary(cells)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "cells": output_dir / "fund_walk_forward_trend_cells_v1.parquet",
        "summary": output_dir / "fund_walk_forward_trend_summary_v1.parquet",
    }
    cells.to_parquet(paths["cells"], index=False)
    summary.to_parquet(paths["summary"], index=False)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_input": str(history_path),
        "panel_input": str(panel_path),
        "parameters": {"horizons": list(HORIZONS), "min_history_months": MIN_HISTORY_MONTHS, "top_k_per_category": TOP_K_PER_CATEGORY, "tie_break": ["max_drawdown", "history_months", "fund_code"], "tax_default_rate": DEFAULT_TAX},
        "monthly_series": int(len(series)),
        "cell_rows": int(len(cells)),
        "summary": summary.to_dict(orient="records"),
        "promotion_allowed": False,
        "decision": "RESEARCH_ONLY",
        "missing_data_reasons": [
            "only completed month-end origins are evaluated",
            "funds without a full 24-month pre-origin history are not eligible at that origin",
            "benchmark, valör, fees and investor-specific tax class are not yet applied",
            "category labels are current heuristic labels and require point-in-time category validation",
        ],
        "artifacts": {name: str(path) for name, path in paths.items()},
        "sha256": {name: _sha256(path) for name, path in paths.items()},
    }
    report_path = output_dir / "fund_walk_forward_trend_v1_report.json"
    manifest_path = output_dir / "fund_walk_forward_trend_v1_manifest.json"
    report_path.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "artifacts": report["sha256"]}, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/fund_research/history_5y/tefas_nav_history_v1.parquet"))
    parser.add_argument("--panel", type=Path, default=Path("data/fund_research/master_panel_5y/fund_retail_panel_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/walk_forward_trend_5y"))
    args = parser.parse_args()
    report = build_analysis(args.history, args.panel, args.output_dir)
    print(json.dumps({"decision": report["decision"], "cell_rows": report["cell_rows"], "summary": report["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
