"""Join preliminary metrics with KAP metadata without making recommendations."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _number(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip().replace(".", "").replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def _risk_bounds(value: Any) -> tuple[float | None, float | None]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None, None
    values = [float(item) for item in re.findall(r"(?<!\d)([1-7])(?!\d)", str(value))]
    if not values:
        return None, None
    return min(values), max(values)


def _ziraat_summary(path: Path) -> pd.DataFrame:
    """Collapse buy/sell rows to one point-in-time branch-channel record/fund."""
    ziraat = pd.read_parquet(path)
    if ziraat.empty:
        return pd.DataFrame(columns=["fund_code", "ziraat_branch_listed"])
    ziraat = ziraat.rename(columns={"tefas_fund_code": "fund_code"})
    rows: list[dict[str, Any]] = []
    for fund_code, group in ziraat.groupby("fund_code", sort=False):
        record: dict[str, Any] = {
            "fund_code": fund_code,
            "ziraat_branch_listed": True,
            "ziraat_qualified_only_marker": bool(group["qualified_only_marker"].any()),
            "ziraat_channel_as_of_date": group["as_of_date"].iloc[0],
            "ziraat_channel_scope": group["channel_scope"].iloc[0],
        }
        for direction in ("buy", "sell"):
            subset = group[group["direction"].eq(direction)]
            terms = []
            for _, item in subset.iterrows():
                terms.append(" | ".join(str(item.get(col) or "") for col in ("cutoff", "realization_day", "realization_price")))
            record[f"ziraat_{direction}_terms"] = "; ".join(dict.fromkeys(terms)) or None
        rows.append(record)
    return pd.DataFrame(rows)


def build_funnel(
    metrics_path: Path,
    kap_path: Path,
    output_dir: Path,
    ziraat_path: Path | None = None,
    tax_rules_path: Path | None = None,
) -> dict[str, Any]:
    metrics = pd.read_parquet(metrics_path)
    kap = pd.read_parquet(kap_path)
    merged = metrics.merge(kap, on="fund_code", how="left", suffixes=("", "_kap"))
    # The master panel may already carry smoke-queue KAP fields.  Prefer the
    # full KAP input for every overlapping field, then fall back to the older
    # value only when the new page is missing it.
    for column in [
        "parse_status",
        "risk_value",
        "buy_sell_hours",
        "buy_sell_places",
        "management_fee_annual_pct",
        "entry_commission_pct",
        "exit_commission_pct",
        "performance_fee_pct",
        "benchmark_rows",
    ]:
        suffix = f"{column}_kap"
        if suffix in merged.columns:
            if column in merged.columns:
                merged[column] = merged[suffix].combine_first(merged[column])
            else:
                merged[column] = merged[suffix]
    merged["risk_min"] = merged["risk_value"].apply(lambda value: _risk_bounds(value)[0])
    merged["risk_max"] = merged["risk_value"].apply(lambda value: _risk_bounds(value)[1])
    merged["fee_annual_numeric"] = merged["management_fee_annual_pct"].apply(_number)
    merged["kap_metadata_status"] = np.where(
        merged["parse_status"].eq("OK"),
        np.where(
            merged[["risk_value", "buy_sell_hours", "management_fee_annual_pct"]].notna().sum(axis=1) >= 2,
            "KAP_READY_PENDING_ZIRAAT",
            "KAP_PARTIAL",
        ),
        "KAP_PAGE_OR_PARSE_MISSING",
    )
    if ziraat_path is not None:
        ziraat = _ziraat_summary(ziraat_path)
        merged = merged.merge(ziraat, on="fund_code", how="left")
        merged["ziraat_branch_listed"] = merged["ziraat_branch_listed"].fillna(False).astype(bool)
        merged["ziraat_qualified_only_marker"] = merged["ziraat_qualified_only_marker"].fillna(False).astype(bool)
        merged["ziraat_channel_status"] = np.select(
            [
                merged["ziraat_qualified_only_marker"],
                merged["ziraat_branch_listed"],
            ],
            ["BRANCH_TABLE_QUALIFIED_ONLY", "BRANCH_TABLE_LISTED_RETAIL_SCOPE"],
            default="BRANCH_TABLE_NOT_LISTED",
        )
    else:
        merged["ziraat_channel_status"] = "PENDING_ZIRAAT_VERIFICATION"
    merged["tax_status"] = "PENDING_TAX_RULE_AS_OF_DATE"
    if tax_rules_path is not None and tax_rules_path.exists():
        tax_rules = json.loads(tax_rules_path.read_text(encoding="utf-8"))
        merged["tax_rule_snapshot_as_of"] = tax_rules.get("as_of_date")
        merged["tax_new_purchase_default_rate"] = tax_rules.get("default_new_purchase_rate")
        merged["tax_equity_intensive_scenario_rate"] = tax_rules.get("equity_intensive_scenario_rate")
        merged["tax_status"] = tax_rules.get("status", "SCENARIO_ONLY")
    else:
        merged["tax_rule_snapshot_as_of"] = None
        merged["tax_new_purchase_default_rate"] = None
        merged["tax_equity_intensive_scenario_rate"] = None
    merged["decision_status"] = "RESEARCH_ONLY"
    merged["promotion_allowed"] = False
    if "preliminary_queue_score" not in merged.columns:
        merged["preliminary_queue_score"] = np.nan
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_candidate_cards_v1.parquet"
    merged.sort_values(["category_heuristic", "preliminary_queue_score"], ascending=[True, False]).to_parquet(artifact, index=False)
    report = {
        "schema_version": "fund_candidate_cards_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics_input": str(metrics_path),
        "kap_input": str(kap_path),
        "ziraat_input": str(ziraat_path) if ziraat_path else None,
        "tax_rules_input": str(tax_rules_path) if tax_rules_path else None,
        "rows": int(len(merged)),
        "kap_status_counts": {str(k): int(v) for k, v in merged["kap_metadata_status"].value_counts().items()},
        "risk_available_rows": int(merged["risk_min"].notna().sum()),
        "execution_hours_available_rows": int(merged["buy_sell_hours"].notna().sum()),
        "fee_available_rows": int(merged["fee_annual_numeric"].notna().sum()),
        "investment_objective_available_rows": int(merged.get("investment_objective", pd.Series(index=merged.index)).notna().sum()),
        "offering_date_available_rows": int(merged.get("offering_date", pd.Series(index=merged.index)).notna().sum()),
        "buy_sell_places_available_rows": int(merged.get("buy_sell_places", pd.Series(index=merged.index)).notna().sum()),
        "ziraat_status_counts": {str(k): int(v) for k, v in merged["ziraat_channel_status"].value_counts().items()},
        "artifact": str(artifact),
        "missing_data_reasons": [
            "Ziraat snapshot covers the official branch table only; mobile/internet eligibility remains unverified",
            "KAP values are current-page metadata, not point-in-time history",
            "tax regime is not hard-coded until purchase date and fund class are known",
            "preliminary NAV ranking has no benchmark, inflation or FX normalization",
        ],
        "promotion_allowed": False,
        "decision": "RESEARCH_ONLY",
    }
    path = output_dir / "fund_candidate_cards_v1_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("data/fund_research/metrics_1y/fund_research_queue_v1.parquet"))
    parser.add_argument("--kap", type=Path, default=Path("data/fund_research/kap_queue/kap_fund_metadata_v1.parquet"))
    parser.add_argument("--ziraat", type=Path, default=Path("data/fund_research/ziraat_channel/ziraat_channel_snapshot_v1.parquet"))
    parser.add_argument("--tax-rules", type=Path, default=Path("data/fund_research/tax_rules_v1.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/funnel_1y"))
    args = parser.parse_args()
    report = build_funnel(
        args.metrics,
        args.kap,
        args.output_dir,
        args.ziraat if args.ziraat.exists() else None,
        args.tax_rules if args.tax_rules.exists() else None,
    )
    print(json.dumps({"decision": report["decision"], "rows": report["rows"], "artifact": report["artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
