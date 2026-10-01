"""Compute preliminary, gross-NAV fund metrics from a TEFAS history file.

The output is a research queue only. It does not claim a net investor return:
fees, tax, Ziraat eligibility, order cutoff/valör, fund lifecycle and
benchmark-relative performance are intentionally marked as pending.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _max_drawdown(returns: pd.Series) -> float | None:
    if returns.empty:
        return None
    curve = (1.0 + returns.fillna(0.0)).cumprod()
    drawdown = curve / curve.cummax() - 1.0
    return float(drawdown.min())


def _horizon_return(prices: pd.Series, observations: int) -> float | None:
    if len(prices) <= observations:
        return None
    first = float(prices.iloc[-observations - 1])
    last = float(prices.iloc[-1])
    if first <= 0 or last <= 0:
        return None
    return last / first - 1.0


def _metrics(group: pd.DataFrame, expected_dates: int) -> dict[str, Any]:
    ordered = group.sort_values("date").drop_duplicates("date")
    raw_prices = pd.to_numeric(ordered["price"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    invalid_price_count = int((raw_prices.isna() | (raw_prices <= 0)).sum())
    prices = raw_prices[raw_prices > 0].dropna()
    returns = prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    observations = int(len(prices))
    daily_std = float(returns.std(ddof=1)) if len(returns) > 1 else None
    annualized_vol = daily_std * math.sqrt(252) if daily_std is not None else None
    downside = returns[returns < 0]
    downside_dev = float(downside.std(ddof=1) * math.sqrt(252)) if len(downside) > 1 else None
    annualized_return = (float(prices.iloc[-1] / prices.iloc[0]) ** (252 / max(1, len(returns))) - 1.0) if len(prices) > 1 else None
    sortino = (annualized_return / downside_dev) if annualized_return is not None and downside_dev and downside_dev > 0 else None
    return {
        "observations": observations,
        "invalid_price_rows": invalid_price_count,
        "first_date": str(ordered["date"].iloc[0]),
        "last_date": str(ordered["date"].iloc[-1]),
        "coverage_ratio": observations / max(1, expected_dates),
        "total_return_gross_nav": float(prices.iloc[-1] / prices.iloc[0] - 1.0) if len(prices) > 1 else None,
        "annualized_return_gross_nav": annualized_return,
        "return_21d_gross_nav": _horizon_return(prices, 21),
        "return_63d_gross_nav": _horizon_return(prices, 63),
        "return_126d_gross_nav": _horizon_return(prices, 126),
        "return_252d_gross_nav": _horizon_return(prices, 252),
        "annualized_volatility": annualized_vol,
        "downside_deviation": downside_dev,
        "sortino_preliminary": sortino,
        "max_drawdown": _max_drawdown(returns),
        "negative_day_ratio": float((returns < 0).mean()) if len(returns) else None,
    }


def compute_metrics(history_path: Path, screen_path: Path, output_dir: Path) -> dict[str, Any]:
    history = pd.read_parquet(history_path)
    screen = pd.read_parquet(screen_path)
    expected_dates = int(history["date"].nunique())
    meta_cols = [
        "kind",
        "fund_code",
        "fund_name",
        "category_heuristic",
        "universe_bucket",
        "restricted_name_marker",
        "channel_eligibility",
    ]
    meta = screen[[column for column in meta_cols if column in screen.columns]].drop_duplicates(
        subset=["kind", "fund_code"]
    )
    rows: list[dict[str, Any]] = []
    for (kind, fund_code), group in history.groupby(["kind", "fund_code"], dropna=False):
        result: dict[str, Any] = {"kind": kind, "fund_code": fund_code, "metrics_schema_version": "fund_metrics_v1"}
        result.update(_metrics(group, expected_dates))
        rows.append(result)
    metrics = pd.DataFrame(rows).merge(meta, on=["kind", "fund_code"], how="left")
    metrics["net_return_status"] = "GROSS_NAV_PRELIMINARY"
    metrics["benchmark_status"] = "PENDING_BENCHMARK_ENRICHMENT"
    metrics["fee_tax_status"] = "PENDING_KAP_ZIRAAT_TAX_ENRICHMENT"
    metrics["promotion_allowed"] = False
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_metrics_v1.parquet"
    metrics.to_parquet(artifact, index=False)

    # Queue candidates without pretending they are recommendations. We use
    # within-category percentiles and require nearly complete history; a fund
    # can still be retained in the full metrics table if it fails this queue.
    candidate = metrics[
        (metrics["universe_bucket"] == "retail_candidate_unverified")
        & (metrics["coverage_ratio"] >= 0.90)
        & (metrics["observations"] >= 200)
    ].copy()
    candidate["preliminary_queue_score"] = candidate["sortino_preliminary"].fillna(-np.inf)
    candidate.loc[candidate["preliminary_queue_score"] == -np.inf, "preliminary_queue_score"] = candidate["annualized_return_gross_nav"].fillna(-np.inf)
    queue = candidate.sort_values(
        ["category_heuristic", "preliminary_queue_score", "max_drawdown"],
        ascending=[True, False, False],
    ).groupby("category_heuristic", dropna=False).head(5)
    queue_path = output_dir / "fund_research_queue_v1.parquet"
    queue.to_parquet(queue_path, index=False)

    report = {
        "schema_version": "fund_metrics_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "history_input": str(history_path),
        "screen_input": str(screen_path),
        "expected_date_count": expected_dates,
        "metrics_rows": int(len(metrics)),
        "queue_rows": int(len(queue)),
        "queue_categories": {
            str(category): int(count) for category, count in queue.groupby("category_heuristic").size().items()
        },
        "queue_artifact": str(queue_path),
        "metrics_artifact": str(artifact),
        "missing_data_reasons": [
            "returns are gross NAV changes and not after-fee/after-tax investor returns",
            "execution valör and next-NAV fill are not modeled",
            "benchmark, FX and inflation normalization are pending",
            "KAP lifecycle/merger/closure and official category enrichment are pending",
        ],
        "promotion_allowed": False,
        "decision": "RESEARCH_QUEUE_ONLY",
    }
    report_path = output_dir / "fund_metrics_v1_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=Path("data/fund_research/history_1y/tefas_nav_history_v1.parquet"))
    parser.add_argument("--screen", type=Path, default=Path("data/fund_research/investability_screen_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/metrics_1y"))
    args = parser.parse_args()
    report = compute_metrics(args.history, args.screen, args.output_dir)
    print(json.dumps({"decision": report["decision"], "metrics_rows": report["metrics_rows"], "queue_rows": report["queue_rows"], "report": report["metrics_artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
