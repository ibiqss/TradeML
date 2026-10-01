"""Audit net outcomes by strength of public Ziraat execution evidence.

This is a diagnostic layer only.  It keeps all 752 retail candidates in an
identity panel and creates mutually exclusive evidence buckets for the 28
funds that intersect the public Ziraat price surface.  A public listing or KAP
distribution-place statement is not an authenticated order-fill guarantee.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCHEMA_VERSION = "fund_execution_subset_v1"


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


def evidence_bucket(row: dict[str, Any] | pd.Series) -> str:
    """Return a mutually exclusive access-evidence bucket.

    Priority is deliberately strongest-evidence-first; it does not claim that
    any bucket is fully executable.
    """
    evidence = str(row.get("ziraat_channel_evidence") or "")
    price = bool(row.get("public_price_page_listed", False))
    branch = bool(row.get("branch_table_listed", False))
    if evidence == "PUBLIC_PRICE_AND_KAP_EXPLICIT_ZIRAAT":
        return "PUBLIC_PRICE_AND_KAP_EXPLICIT_ZIRAAT"
    if evidence == "PUBLIC_PRICE_AND_BRANCH_TABLE" or (price and branch):
        return "PUBLIC_PRICE_AND_BRANCH_TABLE"
    if price:
        return "PUBLIC_PRICE_PAGE_LISTED"
    if branch:
        return "BRANCH_TABLE_LISTED"
    if evidence == "TEFAS_ROUTE_UNVERIFIED":
        return "TEFAS_ROUTE_UNVERIFIED"
    if evidence == "KAP_PLACES_MISSING":
        return "KAP_PLACES_MISSING"
    return "UNVERIFIED"


def _safe_ratio(frame: pd.DataFrame, column: str) -> float | None:
    if frame.empty or column not in frame:
        return None
    return float(frame[column].notna().mean())


def build_execution_subset(
    net_path: Path,
    ziraat_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    net = pd.read_parquet(net_path)
    ziraat = pd.read_parquet(ziraat_path)
    identity_columns = [
        "kind", "fund_code", "fund_name", "category_heuristic",
        "ziraat_channel_evidence", "public_price_page_listed",
        "branch_table_listed", "buy_sell_hours_kap", "buy_sell_hours",
        "ziraat_buy_terms", "ziraat_sell_terms", "kap_places_clean",
        "source_html_sha256", "ziraat_prices_source_sha256",
    ]
    identity_columns = [column for column in identity_columns if column in ziraat.columns]
    panel = ziraat[identity_columns].copy()
    panel["access_evidence_bucket"] = panel.apply(evidence_bucket, axis=1)
    panel["schema_version"] = SCHEMA_VERSION
    panel["promotion_allowed"] = False
    panel["analysis_status"] = "DIAGNOSTIC_ONLY"

    joined = net.merge(
        panel[["kind", "fund_code", "access_evidence_bucket"]],
        on=["kind", "fund_code"],
        how="left",
        validate="many_to_one",
    )
    joined["access_evidence_bucket"] = joined["access_evidence_bucket"].fillna("UNVERIFIED")
    available = joined[joined["cell_status"].eq("FORWARD_AVAILABLE")].copy()
    available["valor_stress_1d_delta"] = (
        available["forward_valor_stress_1d_default_tax"]
        - available["forward_after_default_tax"]
    )
    available["valor_stress_3d_delta"] = (
        available["forward_valor_stress_3d_default_tax"]
        - available["forward_after_default_tax"]
    )

    if available.empty:
        summary = pd.DataFrame()
    else:
        summary = (
            available.groupby(["access_evidence_bucket", "horizon"], dropna=False)
            .agg(
                cells=("fund_code", "size"),
                funds=("fund_code", "nunique"),
                asof_dates=("requested_as_of_date", "nunique"),
                mean_forward_gross=("forward_return_nav", "mean"),
                median_forward_gross=("forward_return_nav", "median"),
                p10_forward_gross=("forward_return_nav", lambda s: s.quantile(0.10)),
                mean_after_default_tax=("forward_after_default_tax", "mean"),
                median_after_default_tax=("forward_after_default_tax", "median"),
                p10_after_default_tax=("forward_after_default_tax", lambda s: s.quantile(0.10)),
                positive_ratio=("forward_after_default_tax", lambda s: float((s > 0).mean())),
                mean_peer_excess=("peer_excess_after_default_tax", "mean"),
                valor_scenario_cells=("net_return_ziraat_valor_default_tax", lambda s: int(s.notna().sum())),
                mean_valor_stress_1d_delta=("valor_stress_1d_delta", "mean"),
                mean_valor_stress_3d_delta=("valor_stress_3d_delta", "mean"),
            )
            .reset_index()
        )
    summary["schema_version"] = SCHEMA_VERSION
    summary["promotion_allowed"] = False
    summary["analysis_status"] = "DIAGNOSTIC_ONLY"

    output_dir.mkdir(parents=True, exist_ok=True)
    panel_path = output_dir / "fund_execution_evidence_panel_v1.parquet"
    summary_path = output_dir / "fund_execution_evidence_summary_v1.parquet"
    panel.to_parquet(panel_path, index=False)
    summary.to_parquet(summary_path, index=False)

    evidence_counts = {
        str(key): int(value)
        for key, value in panel["access_evidence_bucket"].value_counts(dropna=False).items()
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "net_input": str(net_path),
        "ziraat_input": str(ziraat_path),
        "panel_rows": int(len(panel)),
        "available_forward_cells": int(len(available)),
        "evidence_bucket_counts": evidence_counts,
        "public_price_evidence_funds": int(panel["public_price_page_listed"].fillna(False).sum()) if "public_price_page_listed" in panel else 0,
        "branch_table_evidence_funds": int(panel["branch_table_listed"].fillna(False).sum()) if "branch_table_listed" in panel else 0,
        "strong_public_evidence_funds": int(panel["access_evidence_bucket"].isin([
            "PUBLIC_PRICE_AND_KAP_EXPLICIT_ZIRAAT",
            "PUBLIC_PRICE_AND_BRANCH_TABLE",
        ]).sum()),
        "summary_rows": int(len(summary)),
        "valor_cell_coverage": _safe_ratio(available, "net_return_ziraat_valor_default_tax"),
        "official_channel_caveat": "Public Ziraat price/branch/KAP distribution evidence is not authenticated order-entry or fill evidence.",
        "decision": "DIAGNOSTIC_ONLY",
        "promotion_allowed": False,
        "missing_data_reasons": [
            "internet/mobile authenticated channel snapshot is not available",
            "public price listing does not establish minimum-order, cutoff or fill behavior for the account",
            "subset results inherit benchmark/category/lifecycle uncertainties from the full panel",
            "small evidence buckets are not stable enough for selection",
        ],
        "artifacts": {"panel": str(panel_path), "summary": str(summary_path)},
    }
    report_path = output_dir / "fund_execution_subset_v1_report.json"
    report_path.write_text(json.dumps(_clean(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    markdown = [
        "# Ziraat Execution-Evidence Subset — Diagnostic Only",
        "",
        f"- Panel: **{len(panel):,}** fon",
        f"- İleri NAV hücresi: **{len(available):,}**",
        f"- Güçlü public kanıtlı fon: **{report['strong_public_evidence_funds']}**",
        "- Karar: **DIAGNOSTIC_ONLY**",
        "- Terfi: **false**",
        "",
        "Bu çıktı 752 fonu elemez; public Ziraat fiyat/şube/KAP kanıtını yalnız ayrı bir karşılaştırma ekseni olarak gösterir. Emir girişi veya gerçekleşme garantisi değildir.",
        "",
        "| Evidence bucket | Fon |",
        "|---|---:|",
    ]
    markdown.extend(f"| {bucket} | {count} |" for bucket, count in evidence_counts.items())
    markdown.extend(["", "## Ufuk özeti", "", "| Bucket | Ufuk | Hücre | Fon | Ortalama net | Peer excess | Valör hücresi |", "|---|---|---:|---:|---:|---:|---:|"])
    for row in summary.to_dict(orient="records"):
        markdown.append(
            f"| {row['access_evidence_bucket']} | {row['horizon']} | {int(row['cells'])} | {int(row['funds'])} | {float(row['mean_after_default_tax']) * 100:.2f}% | {float(row['mean_peer_excess']) * 100:.2f}% | {int(row['valor_scenario_cells'])} |"
        )
    (output_dir / "fund_execution_subset_v1.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--net", type=Path, default=Path("data/fund_research/net_baseline_5y/fund_net_baseline_v1.parquet"))
    parser.add_argument("--ziraat", type=Path, default=Path("data/fund_research/ziraat_kap_channel_audit_5y/fund_ziraat_kap_channel_audit_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/execution_subset_5y"))
    args = parser.parse_args()
    report = build_execution_subset(args.net, args.ziraat, args.output_dir)
    print(json.dumps({"decision": report["decision"], "panel_rows": report["panel_rows"], "available_forward_cells": report["available_forward_cells"], "artifacts": report["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
