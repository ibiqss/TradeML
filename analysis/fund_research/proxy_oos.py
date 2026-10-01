"""Run a pre-registered, category-peer proxy OOS selection diagnostic.

At each historical as-of date, the top five funds by trailing NAV return are
selected within a heuristic category and evaluated on the subsequent net-tax
cell.  The selection signal is strictly trailing; forward outcomes are never
used for selection.  This is a research diagnostic, not an external benchmark
or a promotion test.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TOP_K = 5
RANDOM_REPETITIONS = 1000
SEED = 20260809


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


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): _clean(v) for k, v in row.items()} for row in frame.to_dict(orient="records")]


def build_proxy_oos(net_path: Path, rolling_path: Path, output_dir: Path) -> dict[str, Any]:
    net = pd.read_parquet(net_path)
    rolling = pd.read_parquet(rolling_path)
    signal_cols = ["kind", "fund_code", "requested_as_of_date", "horizon", "trailing_return_gross_nav"]
    signal = rolling[signal_cols].drop_duplicates(["kind", "fund_code", "requested_as_of_date", "horizon"])
    data = net.merge(signal, on=["kind", "fund_code", "requested_as_of_date", "horizon"], how="left")
    data = data[data["cell_status"].eq("FORWARD_AVAILABLE")].copy()
    data["trailing_return_gross_nav"] = pd.to_numeric(data["trailing_return_gross_nav"], errors="coerce")
    data = data.dropna(subset=["trailing_return_gross_nav", "forward_after_default_tax"])
    rng = np.random.default_rng(SEED)
    rows: list[dict[str, Any]] = []
    for (category, asof, horizon), group in data.groupby(["category_heuristic", "requested_as_of_date", "horizon"], dropna=False, sort=True):
        group = group.sort_values(["trailing_return_gross_nav", "fund_code"], ascending=[False, True]).copy()
        if len(group) < TOP_K:
            rows.append({"category_heuristic": category, "requested_as_of_date": asof, "horizon": horizon, "cell_status": "SMALL_SAMPLE", "available_funds": int(len(group)), "top_k": TOP_K, "promotion_allowed": False})
            continue
        selected = group.head(TOP_K)
        all_mean = float(group["forward_after_default_tax"].mean())
        selected_mean = float(selected["forward_after_default_tax"].mean())
        outcomes = group["forward_after_default_tax"].to_numpy(dtype=float)
        random_order = rng.random((RANDOM_REPETITIONS, len(outcomes)))
        random_indices = np.argpartition(random_order, TOP_K - 1, axis=1)[:, :TOP_K]
        random_means = outcomes[random_indices].mean(axis=1)
        rows.append(
            {
                "schema_version": "fund_proxy_oos_v1",
                "category_heuristic": category,
                "requested_as_of_date": asof,
                "horizon": horizon,
                "cell_status": "EVALUATED",
                "available_funds": int(len(group)),
                "top_k": TOP_K,
                "selected_codes": list(selected["fund_code"].astype(str)),
                "selection_signal": "trailing_return_gross_nav_at_asof",
                "selected_mean_after_default_tax": selected_mean,
                "all_mean_after_default_tax": all_mean,
                "selected_excess_vs_all_mean": selected_mean - all_mean,
                "selected_excess_vs_all_median": selected_mean - float(group["forward_after_default_tax"].median()),
                "selected_positive_ratio": float((selected["forward_after_default_tax"] > 0).mean()),
                "random_top_k_mean": float(random_means.mean()),
                "random_top_k_ci_low": float(np.quantile(random_means, 0.025)),
                "random_top_k_ci_high": float(np.quantile(random_means, 0.975)),
                "selected_beats_random_95": bool(selected_mean > np.quantile(random_means, 0.975)),
                "promotion_allowed": False,
            }
        )
    result = pd.DataFrame(rows)
    evaluated = result[result["cell_status"].eq("EVALUATED")].copy()
    aggregate = (
        evaluated.groupby("horizon", dropna=False)
        .agg(
            cells=("category_heuristic", "size"),
            categories=("category_heuristic", "nunique"),
            mean_selected_excess=("selected_excess_vs_all_mean", "mean"),
            median_selected_excess=("selected_excess_vs_all_mean", "median"),
            positive_excess_ratio=("selected_excess_vs_all_mean", lambda s: float((s > 0).mean())),
            random_95_beaten_ratio=("selected_beats_random_95", "mean"),
        )
        .reset_index()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_proxy_oos_v1.parquet"
    aggregate_artifact = output_dir / "fund_proxy_oos_aggregate_v1.parquet"
    result.to_parquet(artifact, index=False)
    aggregate.to_parquet(aggregate_artifact, index=False)
    report = {
        "schema_version": "fund_proxy_oos_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "net_input": str(net_path),
        "rolling_input": str(rolling_path),
        "top_k": TOP_K,
        "random_repetitions": RANDOM_REPETITIONS,
        "seed": SEED,
        "rows": int(len(result)),
        "evaluated_rows": int(len(evaluated)),
        "small_sample_rows": int(result["cell_status"].eq("SMALL_SAMPLE").sum()),
        "aggregate": _records(aggregate),
        "evaluated_rows_detail": _records(evaluated),
        "gates": [
            {"gate_id": "NO_LOOKAHEAD_SELECTION", "status": "PASS", "note": "Only trailing return at the as-of date selects funds; forward returns are evaluation-only."},
            {"gate_id": "PROXY_OOS_STABILITY", "status": "REVIEW", "note": "Proxy cells are category-peer diagnostics and have few as-of dates; no external benchmark is used."},
            {"gate_id": "PROMOTION", "status": "BLOCKED", "note": "The proxy is not a live or paper-trading promotion gate."},
        ],
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
        "missing_data_reasons": [
            "category labels are name heuristics, not historical official classifications",
            "tax/commission/valör coverage remains incomplete for some selected cells",
            "peer mean is not an official benchmark return series",
            "three rolling OOS seasons are not available for every horizon",
        ],
        "artifacts": {"detail": str(artifact), "aggregate": str(aggregate_artifact)},
    }
    report_path = output_dir / "fund_proxy_oos_v1_report.json"
    report_path.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    md_lines = [
        "# Proxy OOS — Fon Araştırma",
        "",
        "Bu çıktı, trailing NAV getirisiyle kategori içinde seçilen ilk 5 fonun sonraki dönemdeki performansını ölçer. Dış benchmark veya yatırım önerisi değildir.",
        "",
        "| Ufuk | Hücre | Ortalama selected excess | Pozitif oran | Random top-5 %95 üstü |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["aggregate"]:
        md_lines.append(f"| {row['horizon']} | {row['cells']} | {float(row['mean_selected_excess']) * 100:.2f}% | {float(row['positive_excess_ratio']) * 100:.1f}% | {float(row['random_95_beaten_ratio']) * 100:.1f}% |")
    (output_dir / "fund_proxy_oos_v1.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=Path, default=Path("data/fund_research/net_baseline_5y/fund_net_baseline_v1.parquet"))
    parser.add_argument("--rolling", type=Path, default=Path("data/fund_research/rolling_baseline_5y/fund_rolling_baseline_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/proxy_oos_5y"))
    args = parser.parse_args()
    report = build_proxy_oos(args.net, args.rolling, args.output_dir)
    print(json.dumps({"decision": report["decision"], "evaluated_rows": report["evaluated_rows"], "artifacts": report["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
