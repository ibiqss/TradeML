"""Build the full point-in-time fund master panel.

This is the analysis layer's spine.  It intentionally keeps every fund with a
history record and separately marks the provisional retail subset; it does not
turn a missing KAP/Ziraat record into an exclusion or recommendation.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _channel_summary(path: Path | None) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame(columns=["fund_code", "branch_table_listed", "branch_table_qualified_only", "branch_table_as_of_date"])
    frame = pd.read_parquet(path).rename(columns={"tefas_fund_code": "fund_code"})
    rows = []
    for code, group in frame.groupby("fund_code", sort=False):
        rows.append(
            {
                "fund_code": code,
                "branch_table_listed": True,
                "branch_table_qualified_only": bool(group["qualified_only_marker"].any()),
                "branch_table_as_of_date": group["as_of_date"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def build_master_panel(
    metrics_path: Path,
    screen_path: Path,
    output_dir: Path,
    *,
    kap_funnel_path: Path | None = None,
    ziraat_path: Path | None = None,
    kap_raw_dir: Path | None = None,
) -> dict[str, Any]:
    metrics = pd.read_parquet(metrics_path)
    screen = pd.read_parquet(screen_path)
    keys = ["kind", "fund_code"]
    screen_cols = [
        "kind", "fund_code", "fund_name", "category_as_of_date", "metadata_effective_from",
        "metadata_effective_to", "category_heuristic", "category_method", "restricted_name_marker",
        "universe_bucket", "channel_eligibility", "history_status", "official_category_status",
    ]
    screen_meta = screen[[c for c in screen_cols if c in screen.columns]].drop_duplicates(keys)
    panel = metrics.merge(screen_meta, on=keys, how="left", suffixes=("", "_screen"))
    panel["security_id"] = panel["kind"].astype(str) + ":" + panel["fund_code"].astype(str)
    panel["security_id_method"] = "TEFAS_KIND_CODE_PENDING_LINEAGE"
    panel["panel_as_of_date"] = panel["last_date"]
    panel["panel_scope"] = np.where(panel["universe_bucket"].eq("retail_candidate_unverified"), "RETAIL_CANDIDATE_UNVERIFIED", "FULL_HISTORY")
    panel["history_quality_status"] = np.select(
        [panel["coverage_ratio"].ge(0.95) & panel["invalid_price_rows"].eq(0), panel["coverage_ratio"].ge(0.90)],
        ["HISTORY_OK_PRELIMINARY", "HISTORY_PARTIAL"],
        default="HISTORY_INSUFFICIENT",
    )
    panel["horizon_1y_status"] = np.where(panel["observations"].ge(252), "AVAILABLE", "INSUFFICIENT_HISTORY")
    panel["horizon_3y_status"] = np.where(panel["observations"].ge(756), "AVAILABLE", "INSUFFICIENT_HISTORY")
    panel["horizon_5y_status"] = np.where(panel["observations"].ge(1200), "AVAILABLE", "INSUFFICIENT_HISTORY")
    panel["score_cell_status"] = np.where(
        panel["panel_scope"].eq("RETAIL_CANDIDATE_UNVERIFIED") & panel["horizon_1y_status"].eq("AVAILABLE") & panel["invalid_price_rows"].eq(0),
        "READY_FOR_METADATA_GATE",
        "RETAINED_NOT_SCORE_READY",
    )
    panel["promotion_allowed"] = False

    if kap_funnel_path is not None and kap_funnel_path.exists():
        kap = pd.read_parquet(kap_funnel_path)
        kap_cols = [c for c in ["fund_code", "kap_metadata_status", "risk_min", "risk_max", "fee_annual_numeric", "buy_sell_hours", "tax_status"] if c in kap.columns]
        panel = panel.merge(kap[kap_cols].drop_duplicates("fund_code"), on="fund_code", how="left")
    panel["kap_panel_status"] = panel.get("kap_metadata_status", pd.Series(index=panel.index, dtype=object)).fillna("KAP_NOT_BACKFILLED")
    if kap_raw_dir is not None and kap_raw_dir.exists():
        cached_codes = {path.stem for path in kap_raw_dir.glob("*.html")}
        pending_mask = panel["kap_panel_status"].eq("KAP_NOT_BACKFILLED") & panel["fund_code"].astype(str).isin(cached_codes)
        panel.loc[pending_mask, "kap_panel_status"] = "KAP_RAW_CACHED_PARSE_PENDING"
    panel["tax_panel_status"] = panel.get("tax_status", pd.Series(index=panel.index, dtype=object)).fillna("TAX_SCENARIO_PENDING_FUND_CLASS")

    channel = _channel_summary(ziraat_path)
    panel = panel.merge(channel, on="fund_code", how="left")
    panel["branch_table_listed"] = panel["branch_table_listed"].fillna(False).astype(bool)
    panel["branch_table_qualified_only"] = panel["branch_table_qualified_only"].fillna(False).astype(bool)
    panel["channel_panel_status"] = np.select(
        [panel["branch_table_qualified_only"], panel["branch_table_listed"]],
        ["BRANCH_TABLE_QUALIFIED_ONLY", "BRANCH_TABLE_LISTED"],
        default="BRANCH_TABLE_NOT_LISTED_OR_UNVERIFIED",
    )
    panel["channel_scope_note"] = "Official Ziraat branch table only; absence is not proof of mobile/internet unavailability"

    output_dir.mkdir(parents=True, exist_ok=True)
    full_artifact = output_dir / "fund_master_panel_v1.parquet"
    retail_artifact = output_dir / "fund_retail_panel_v1.parquet"
    panel.sort_values(["panel_scope", "category_heuristic", "fund_code"]).to_parquet(full_artifact, index=False)
    panel[panel["panel_scope"].eq("RETAIL_CANDIDATE_UNVERIFIED")].to_parquet(retail_artifact, index=False)
    report = {
        "schema_version": "fund_master_panel_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics_input": str(metrics_path),
        "screen_input": str(screen_path),
        "kap_funnel_input": str(kap_funnel_path) if kap_funnel_path else None,
        "ziraat_input": str(ziraat_path) if ziraat_path else None,
        "kap_raw_dir": str(kap_raw_dir) if kap_raw_dir else None,
        "rows": int(len(panel)),
        "retail_rows": int(panel["panel_scope"].eq("RETAIL_CANDIDATE_UNVERIFIED").sum()),
        "scope_counts": {str(k): int(v) for k, v in panel["panel_scope"].value_counts().items()},
        "history_quality_counts": {str(k): int(v) for k, v in panel["history_quality_status"].value_counts().items()},
        "horizon_counts": {
            "1y_available": int(panel["horizon_1y_status"].eq("AVAILABLE").sum()),
            "3y_available": int(panel["horizon_3y_status"].eq("AVAILABLE").sum()),
            "5y_available": int(panel["horizon_5y_status"].eq("AVAILABLE").sum()),
        },
        "score_cell_status_counts": {str(k): int(v) for k, v in panel["score_cell_status"].value_counts().items()},
        "kap_status_counts": {str(k): int(v) for k, v in panel["kap_panel_status"].value_counts().items()},
        "channel_status_counts": {str(k): int(v) for k, v in panel["channel_panel_status"].value_counts().items()},
        "full_artifact": str(full_artifact),
        "retail_artifact": str(retail_artifact),
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
        "missing_data_reasons": [
            "TEFAS code is a temporary identity key pending predecessor/successor lineage",
            "KAP metadata is only backfilled for the smoke queue; missing rows remain explicit",
            "Ziraat coverage is branch-table scope, not a definitive mobile/internet eligibility result",
            "net returns, benchmarks, tax class, valör and lifecycle are not yet score-ready",
        ],
    }
    (output_dir / "fund_master_panel_v1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("data/fund_research/metrics_5y/fund_metrics_v1.parquet"))
    parser.add_argument("--screen", type=Path, default=Path("data/fund_research/investability_screen_v1.parquet"))
    parser.add_argument("--kap-funnel", type=Path, default=Path("data/fund_research/funnel_retail_5y/fund_candidate_cards_v1.parquet"))
    parser.add_argument("--ziraat", type=Path, default=Path("data/fund_research/ziraat_channel/ziraat_channel_snapshot_v1.parquet"))
    parser.add_argument("--kap-raw-dir", type=Path, default=Path("data/fund_research/kap_retail_5y/raw_pages"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/master_panel_5y"))
    args = parser.parse_args()
    report = build_master_panel(
        args.metrics,
        args.screen,
        args.output_dir,
        kap_funnel_path=args.kap_funnel if args.kap_funnel.exists() else None,
        ziraat_path=args.ziraat if args.ziraat.exists() else None,
        kap_raw_dir=args.kap_raw_dir if args.kap_raw_dir.exists() else None,
    )
    print(json.dumps({"decision": report["decision"], "rows": report["rows"], "retail_rows": report["retail_rows"], "artifact": report["full_artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
