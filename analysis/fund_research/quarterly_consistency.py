"""Measure fund-level persistence across the quarterly as-of panel.

The output is a stability diagnostic, not a picker.  A fund is marked
``surveillance_eligible`` only when it has at least six independent quarterly
cells and positive net/peer outcomes in at least 60% of those cells.  These
thresholds are fixed diagnostic parameters and do not open a promotion gate.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCHEMA_VERSION = "fund_quarterly_consistency_v1"
DEFAULT_MIN_CELLS = 6
DEFAULT_MIN_POSITIVE_RATIO = 0.60
DEFAULT_MIN_PEER_POSITIVE_RATIO = 0.60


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


def build_consistency(
    net_path: Path,
    execution_panel_path: Path,
    output_dir: Path,
    *,
    min_cells: int = DEFAULT_MIN_CELLS,
    min_positive_ratio: float = DEFAULT_MIN_POSITIVE_RATIO,
    min_peer_positive_ratio: float = DEFAULT_MIN_PEER_POSITIVE_RATIO,
) -> dict[str, Any]:
    net = pd.read_parquet(net_path)
    panel = pd.read_parquet(execution_panel_path)
    available = net[net["cell_status"].eq("FORWARD_AVAILABLE")].copy()
    available["valor_stress_1d_delta"] = available["forward_valor_stress_1d_default_tax"] - available["forward_after_default_tax"]
    available["valor_stress_3d_delta"] = available["forward_valor_stress_3d_default_tax"] - available["forward_after_default_tax"]
    panel_cols = ["kind", "fund_code", "access_evidence_bucket"]
    panel_cols = [column for column in panel_cols if column in panel.columns]
    available = available.merge(panel[panel_cols].drop_duplicates(["kind", "fund_code"]), on=["kind", "fund_code"], how="left", validate="many_to_one")
    available["access_evidence_bucket"] = available["access_evidence_bucket"].fillna("UNVERIFIED")

    if available.empty:
        consistency = pd.DataFrame()
    else:
        consistency = (
            available.groupby(["kind", "fund_code", "fund_name", "category_heuristic", "horizon", "access_evidence_bucket"], dropna=False)
            .agg(
                cells=("forward_after_default_tax", "size"),
                asof_dates=("requested_as_of_date", "nunique"),
                first_asof=("requested_as_of_date", "min"),
                last_asof=("requested_as_of_date", "max"),
                mean_after_default_tax=("forward_after_default_tax", "mean"),
                median_after_default_tax=("forward_after_default_tax", "median"),
                p10_after_default_tax=("forward_after_default_tax", lambda s: s.quantile(0.10)),
                worst_after_default_tax=("forward_after_default_tax", "min"),
                best_after_default_tax=("forward_after_default_tax", "max"),
                positive_ratio=("forward_after_default_tax", lambda s: float((s > 0).mean())),
                peer_positive_ratio=("peer_excess_after_default_tax", lambda s: float((s > 0).mean())),
                mean_peer_excess=("peer_excess_after_default_tax", "mean"),
                median_peer_excess=("peer_excess_after_default_tax", "median"),
                valor_scenario_cells=("net_return_ziraat_valor_default_tax", lambda s: int(s.notna().sum())),
                mean_valor_stress_1d_delta=("valor_stress_1d_delta", "mean"),
                mean_valor_stress_3d_delta=("valor_stress_3d_delta", "mean"),
            )
            .reset_index()
        )
    consistency["schema_version"] = SCHEMA_VERSION
    consistency["min_cells_parameter"] = int(min_cells)
    consistency["min_positive_ratio_parameter"] = float(min_positive_ratio)
    consistency["min_peer_positive_ratio_parameter"] = float(min_peer_positive_ratio)
    consistency["surveillance_eligible"] = (
        consistency["cells"].ge(min_cells)
        & consistency["positive_ratio"].ge(min_positive_ratio)
        & consistency["peer_positive_ratio"].ge(min_peer_positive_ratio)
    ) if not consistency.empty else pd.Series(dtype=bool)
    consistency["analysis_status"] = "SURVEILLANCE_ONLY"
    consistency["promotion_allowed"] = False

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_quarterly_consistency_v1.parquet"
    consistency.to_parquet(artifact, index=False)
    eligible = consistency[consistency["surveillance_eligible"]].copy() if not consistency.empty else consistency
    horizon_summary = (
        consistency.groupby("horizon", dropna=False)
        .agg(
            fund_horizon_rows=("fund_code", "size"),
            surveillance_eligible_rows=("surveillance_eligible", "sum"),
            median_cells=("cells", "median"),
            median_peer_excess=("mean_peer_excess", "median"),
        )
        .reset_index()
        if not consistency.empty else pd.DataFrame()
    )
    horizon_summary["schema_version"] = SCHEMA_VERSION
    horizon_summary["promotion_allowed"] = False
    summary_artifact = output_dir / "fund_quarterly_consistency_summary_v1.parquet"
    horizon_summary.to_parquet(summary_artifact, index=False)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "net_input": str(net_path),
        "execution_panel_input": str(execution_panel_path),
        "available_forward_cells": int(len(available)),
        "fund_horizon_rows": int(len(consistency)),
        "surveillance_eligible_rows": int(len(eligible)),
        "surveillance_eligible_funds": int(eligible["fund_code"].nunique()) if not eligible.empty else 0,
        "parameters": {
            "min_cells": int(min_cells),
            "min_positive_ratio": float(min_positive_ratio),
            "min_peer_positive_ratio": float(min_peer_positive_ratio),
        },
        "horizon_summary": [{str(k): _clean(v) for k, v in row.items()} for row in horizon_summary.to_dict(orient="records")],
        "top_surveillance_rows": [
            {str(k): _clean(v) for k, v in row.items()}
            for row in eligible.sort_values(["horizon", "mean_peer_excess"], ascending=[True, False]).groupby("horizon", group_keys=False).head(15).to_dict(orient="records")
        ] if not eligible.empty else [],
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
        "gates": [
            {"gate_id": "QUARTERLY_CELL_COVERAGE", "status": "REVIEW", "note": "Coverage differs by fund age and requested horizon; missing forward cells remain visible."},
            {"gate_id": "FUND_PERSISTENCE", "status": "DIAGNOSTIC_ONLY", "note": "Fixed six-cell/60% thresholds create surveillance flags, not a buy list."},
            {"gate_id": "EXTERNAL_BENCHMARK", "status": "NOT_RUN", "note": "Peer excess is not an official benchmark-relative return."},
            {"gate_id": "PROMOTION", "status": "BLOCKED", "note": "No fund is promoted from quarterly persistence diagnostics."},
        ],
        "missing_data_reasons": [
            "category labels remain current heuristic/official-current, not point-in-time lifecycle labels",
            "benchmark history and current free reuse terms are unresolved",
            "Ziraat authenticated channel execution is not observed",
            "surveillance flags are vulnerable to regime and multiple-testing effects",
        ],
        "artifacts": {"consistency": str(artifact), "summary": str(summary_artifact)},
    }
    report_path = output_dir / "fund_quarterly_consistency_v1_report.json"
    report_path.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    md = [
        "# Quarterly Fund Consistency — Research Only",
        "",
        f"- Forward cells: **{len(available):,}**",
        f"- Fund-horizon rows: **{len(consistency):,}**",
        f"- Surveillance-eligible rows: **{len(eligible):,}**",
        "- Promotion: **false**",
        "",
        "Eligibility is a fixed diagnostic flag (at least six quarterly cells, at least 60% positive net cells and 60% positive peer-excess cells). It is not a recommendation.",
        "",
        "| Horizon | Fund-horizon rows | Surveillance rows | Median cells | Median peer excess |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in horizon_summary.to_dict(orient="records"):
        md.append(f"| {row['horizon']} | {int(row['fund_horizon_rows'])} | {int(row['surveillance_eligible_rows'])} | {float(row['median_cells']):.1f} | {float(row['median_peer_excess']) * 100:.2f}% |")
    (output_dir / "fund_quarterly_consistency_v1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=Path, default=Path("data/fund_research/net_baseline_quarterly_5y/fund_net_baseline_v1.parquet"))
    parser.add_argument("--execution-panel", type=Path, default=Path("data/fund_research/execution_subset_5y/fund_execution_evidence_panel_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/quarterly_consistency_5y"))
    args = parser.parse_args()
    report = build_consistency(args.net, args.execution_panel, args.output_dir)
    print(json.dumps({"decision": report["decision"], "fund_horizon_rows": report["fund_horizon_rows"], "surveillance_eligible_rows": report["surveillance_eligible_rows"], "artifacts": report["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
