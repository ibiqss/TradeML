"""Produce descriptive deep diagnostics from the net retail baseline.

This is a stability/dispersion layer, not a fund picker.  It intentionally
keeps small-sample names visible but labels them as surveillance-only and
does not emit a promotion decision.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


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


def _bootstrap_summary(available: pd.DataFrame, *, repetitions: int = 1000, seed: int = 20260809) -> pd.DataFrame:
    """Deterministic cell bootstrap; uncertainty is descriptive, not a gate pass."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for (category, horizon), group in available.groupby(["category_heuristic", "horizon"], dropna=False):
        after_tax = group["forward_after_default_tax"].dropna().to_numpy(dtype=float)
        peer = group["peer_excess_after_default_tax"].dropna().to_numpy(dtype=float)
        if len(after_tax) == 0:
            continue
        after_means = np.empty(repetitions, dtype=float)
        peer_means = np.full(repetitions, np.nan, dtype=float)
        for index in range(repetitions):
            after_means[index] = rng.choice(after_tax, size=len(after_tax), replace=True).mean()
            if len(peer):
                peer_means[index] = rng.choice(peer, size=len(peer), replace=True).mean()
        rows.append(
            {
                "category_heuristic": category,
                "horizon": horizon,
                "cells": int(len(after_tax)),
                "bootstrap_repetitions": repetitions,
                "mean_after_tax": float(after_tax.mean()),
                "mean_after_tax_ci_low": float(np.quantile(after_means, 0.025)),
                "mean_after_tax_ci_high": float(np.quantile(after_means, 0.975)),
                "mean_peer_excess": float(peer.mean()) if len(peer) else None,
                "mean_peer_excess_ci_low": float(np.nanquantile(peer_means, 0.025)) if len(peer) else None,
                "mean_peer_excess_ci_high": float(np.nanquantile(peer_means, 0.975)) if len(peer) else None,
                "ci_covers_zero_peer": bool(np.nanquantile(peer_means, 0.025) <= 0 <= np.nanquantile(peer_means, 0.975)) if len(peer) else None,
            }
        )
    return pd.DataFrame(rows).sort_values(["horizon", "category_heuristic"])


def build_deep_analysis(net_path: Path, output_dir: Path) -> dict[str, Any]:
    net = pd.read_parquet(net_path)
    available = net[net["cell_status"].eq("FORWARD_AVAILABLE")].copy()
    available["stress_1d_delta"] = available["forward_valor_stress_1d_default_tax"] - available["forward_after_default_tax"]
    available["stress_3d_delta"] = available["forward_valor_stress_3d_default_tax"] - available["forward_after_default_tax"]
    available["peer_positive"] = available["peer_excess_after_default_tax"] > 0

    category = (
        available.groupby(["category_heuristic", "horizon"], dropna=False)
        .agg(
            cells=("fund_code", "size"),
            funds=("fund_code", "nunique"),
            asof_dates=("requested_as_of_date", "nunique"),
            mean_after_tax=("forward_after_default_tax", "mean"),
            median_after_tax=("forward_after_default_tax", "median"),
            p10_after_tax=("forward_after_default_tax", lambda s: s.quantile(0.10)),
            p90_after_tax=("forward_after_default_tax", lambda s: s.quantile(0.90)),
            positive_ratio=("forward_after_default_tax", lambda s: float((s > 0).mean())),
            peer_positive_ratio=("peer_positive", "mean"),
            mean_peer_excess=("peer_excess_after_default_tax", "mean"),
            mean_stress_1d_delta=("stress_1d_delta", "mean"),
            mean_stress_3d_delta=("stress_3d_delta", "mean"),
            valor_scenario_cells=("net_return_ziraat_valor_default_tax", lambda s: int(s.notna().sum())),
        )
        .reset_index()
        .sort_values(["horizon", "mean_after_tax"], ascending=[True, False])
    )

    regimes = (
        available.groupby(["requested_as_of_date", "horizon"], dropna=False)
        .agg(
            cells=("fund_code", "size"),
            funds=("fund_code", "nunique"),
            mean_after_tax=("forward_after_default_tax", "mean"),
            median_after_tax=("forward_after_default_tax", "median"),
            positive_ratio=("forward_after_default_tax", lambda s: float((s > 0).mean())),
            mean_peer_excess=("peer_excess_after_default_tax", "mean"),
            mean_stress_1d_delta=("stress_1d_delta", "mean"),
            mean_stress_3d_delta=("stress_3d_delta", "mean"),
        )
        .reset_index()
        .sort_values(["horizon", "requested_as_of_date"])
    )

    fund = (
        available.groupby(["fund_code", "fund_name", "category_heuristic", "horizon"], dropna=False)
        .agg(
            cells=("forward_after_default_tax", "size"),
            mean_after_tax=("forward_after_default_tax", "mean"),
            median_after_tax=("forward_after_default_tax", "median"),
            min_after_tax=("forward_after_default_tax", "min"),
            max_after_tax=("forward_after_default_tax", "max"),
            positive_ratio=("forward_after_default_tax", lambda s: float((s > 0).mean())),
            peer_positive_ratio=("peer_positive", "mean"),
            mean_peer_excess=("peer_excess_after_default_tax", "mean"),
            valor_scenario_cells=("net_return_ziraat_valor_default_tax", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )
    # The surveillance list requires at least two independent as-of cells.
    # A single exceptional cell is deliberately excluded from this diagnostic.
    stable = fund[fund["cells"].ge(2)].copy()
    surveillance = (
        stable.sort_values(["horizon", "mean_peer_excess", "positive_ratio"], ascending=[True, False, False])
        .groupby("horizon", group_keys=False)
        .head(10)
    )
    bootstrap = _bootstrap_summary(available)
    observed_asof_dates = int(available["requested_as_of_date"].nunique()) if not available.empty else 0
    regime_status = "REVIEW" if observed_asof_dates >= 24 else "NOT_READY"
    regime_note = (
        f"{observed_asof_dates} distinct as-of dates are available; monthly/quarterly regime dispersion is descriptive, "
        "but benchmark-relative and pre-registered rolling OOS gates are still not run."
        if regime_status == "REVIEW"
        else "Only a small number of pre-registered as-of dates exist; three rolling OOS periods are not available."
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    category_path = output_dir / "fund_deep_category_v1.parquet"
    regime_path = output_dir / "fund_deep_regime_v1.parquet"
    fund_path = output_dir / "fund_deep_fund_consistency_v1.parquet"
    bootstrap_path = output_dir / "fund_deep_bootstrap_v1.parquet"
    category.to_parquet(category_path, index=False)
    regimes.to_parquet(regime_path, index=False)
    fund.to_parquet(fund_path, index=False)
    bootstrap.to_parquet(bootstrap_path, index=False)
    report = {
        "schema_version": "fund_deep_analysis_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "net_input": str(net_path),
        "available_cells": int(len(available)),
        "funds_with_forward_cells": int(available["fund_code"].nunique()),
        "observed_as_of_dates": observed_asof_dates,
        "category_rows": int(len(category)),
        "regime_rows": int(len(regimes)),
        "fund_horizon_rows": int(len(fund)),
        "stable_fund_horizon_rows_ge_2_cells": int(len(stable)),
        "bootstrap_rows": int(len(bootstrap)),
        "bootstrap_repetitions": 1000,
        "bootstrap_peer_ci_covers_zero_rows": int(bootstrap["ci_covers_zero_peer"].fillna(True).sum()) if not bootstrap.empty else 0,
        "bootstrap_peer_ci_positive_exclusive_rows": int((bootstrap["mean_peer_excess_ci_low"] > 0).sum()) if not bootstrap.empty else 0,
        "bootstrap_peer_ci_negative_exclusive_rows": int((bootstrap["mean_peer_excess_ci_high"] < 0).sum()) if not bootstrap.empty else 0,
        "surveillance_candidates_are_not_recommendations": True,
        "surveillance_rows": _records(surveillance),
        "category_summary": _records(category),
        "regime_summary": _records(regimes),
        "bootstrap_summary": _records(bootstrap),
        "gates": [
            {"gate_id": "CATEGORY_PEER_DIAGNOSTIC", "status": "PASS", "note": "Peer-relative after-tax descriptive cells were produced."},
            {"gate_id": "FUND_CONSISTENCY", "status": "REVIEW", "note": "Only funds with at least two available as-of cells enter the stability diagnostic."},
            {"gate_id": "REGIME_STABILITY", "status": regime_status, "note": regime_note},
            {"gate_id": "BOOTSTRAP_UNCERTAINTY", "status": "REVIEW", "note": "Deterministic cell bootstrap intervals are descriptive and do not correct for multiple testing or category look-ahead."},
            {"gate_id": "BENCHMARK_RELATIVE", "status": "NOT_RUN", "note": "Category peer median is a comparator, not an official external benchmark."},
            {"gate_id": "PROMOTION", "status": "BLOCKED", "note": "No candidate or category is promoted from descriptive diagnostics."},
        ],
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
        "interpretation": [
            "Three-month and one-year outcomes can describe different regimes; they are not interchangeable signals.",
            "A positive peer excess with one or two cells is selection noise until more as-of dates exist.",
            "Valör stress deltas are scenario diagnostics; only the small branch-listed subset has parsed Ziraat terms.",
            "The surveillance table is for the next evidence pass, never a buy list.",
        ],
        "artifacts": {
            "category": str(category_path),
            "regime": str(regime_path),
            "fund_consistency": str(fund_path),
            "bootstrap": str(bootstrap_path),
        },
    }
    report_path = output_dir / "fund_deep_analysis_v1_report.json"
    report_path.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Fon Derin Analiz — Descriptive Diagnostics",
        "",
        f"- Schema: `{report['schema_version']}`",
        f"- Forward cells: **{report['available_cells']:,}**",
        f"- Funds with forward cells: **{report['funds_with_forward_cells']:,}**",
        f"- Decision: **{report['decision']}**",
        f"- Promotion: **{str(report['promotion_allowed']).lower()}**",
        "",
        "Bu rapor fon seçmez. Net baseline üzerindeki kategori, dönem ve fon-tutarlılık teşhislerini üretir; surveillance satırları alım listesi değildir.",
        "",
        "## Kapılar",
        "",
        "| Gate | Status |",
        "|---|---|",
    ]
    lines.extend(f"| `{g['gate_id']}` | **{g['status']}** — {g['note']} |" for g in report["gates"])
    lines += ["", "## Yorum", ""]
    lines.extend(f"- {item}" for item in report["interpretation"])
    lines += ["", "## Surveillance-only örnekleri", "", "| Horizon | Fon | Kategori | Hücre | Ortalama peer excess | Pozitif oran | En kötü hücre |", "|---|---|---|---:|---:|---:|---:|"]
    for row in report["surveillance_rows"]:
        lines.append(f"| {row['horizon']} | `{row['fund_code']}` | {row['category_heuristic']} | {row['cells']} | {float(row['mean_peer_excess']) * 100:.2f}% | {float(row['positive_ratio']) * 100:.1f}% | {float(row['min_after_tax']) * 100:.2f}% |")
    lines += ["", "Tam kategori, dönem ve bootstrap tabloları JSON içindeki `category_summary`, `regime_summary` ve `bootstrap_summary` alanlarındadır.", ""]
    return "\n".join(lines)


def write_report(net_path: Path, output_dir: Path) -> dict[str, Any]:
    report = build_deep_analysis(net_path, output_dir)
    (output_dir / "fund_deep_analysis_v1.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=Path, default=Path("data/fund_research/net_baseline_5y/fund_net_baseline_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/deep_analysis_5y"))
    args = parser.parse_args()
    report = write_report(args.net, args.output_dir)
    print(json.dumps({"decision": report["decision"], "available_cells": report["available_cells"], "artifacts": report["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
