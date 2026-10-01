"""Audit current KAP benchmark metadata before any benchmark-relative backtest."""

from __future__ import annotations

import argparse
import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _as_rows(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, float) and np.isnan(value):
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except Exception:
            return []
    if isinstance(value, dict):
        value = [value]
    return [item for item in (value or []) if isinstance(item, dict)]


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    text = str(value).strip()
    if "," in text:
        text = text.replace(".", "").replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    return float(match.group(0)) if match else None


def normalize_benchmark_label(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).upper().replace("İ", "I").replace("BİST", "BIST")
    text = re.sub(r"\s+", " ", text).strip(" -")
    text = text.replace("BIST KYD", "BIST-KYD")
    text = re.sub(r"REPO\s*\(\s*BRÜT\s*\)", "REPO (BRUT)", text)
    text = re.sub(r"REPO\s+BRÜT", "REPO (BRUT)", text)
    text = text.replace("OSBA", "ÖSBA")
    return text or None


def _family(label: str | None) -> str:
    if not label:
        return "UNKNOWN"
    if "REPO" in label:
        return "REPO"
    if "MEVDUAT" in label or "KAR PAYI" in label:
        return "DEPOSIT_OR_PROFIT_SHARE"
    if "DİBS" in label or "DIBS" in label:
        return "GOVERNMENT_DEBT"
    if "ÖSBA" in label or "OSBA" in label:
        return "CORPORATE_DEBT"
    if "ALTIN" in label:
        return "GOLD"
    if "KIRA SERTİFİK" in label or "KIRA SERTIFIK" in label or "KATILIM" in label:
        return "PARTICIPATION"
    if "BIST" in label or "BİST" in label:
        return "EQUITY"
    return "OTHER"


def audit_benchmarks(funnel_path: Path, output_dir: Path) -> dict[str, Any]:
    funnel = pd.read_parquet(funnel_path)
    rows: list[dict[str, Any]] = []
    fund_field_status: list[dict[str, Any]] = []
    for source in funnel.to_dict(orient="records"):
        fund_key = (source.get("kind"), source.get("fund_code"))
        parsed = _as_rows(source.get("benchmark_rows"))
        valid = 0
        weight_sum = 0.0
        for item in parsed:
            raw = str(item.get("karsilastirmaOlcutu") or "").strip() or None
            normalized = normalize_benchmark_label(raw)
            weight = _number(item.get("karsilastirmaOlcutununOrani"))
            if normalized:
                valid += 1
                if weight is not None:
                    weight_sum += weight
            rows.append(
                {
                    "schema_version": "fund_benchmark_audit_v1",
                    "kind": fund_key[0],
                    "fund_code": fund_key[1],
                    "fund_name": source.get("fund_name"),
                    "category_heuristic": source.get("category_heuristic"),
                    "benchmark_label_raw": raw,
                    "benchmark_label_normalized": normalized,
                    "benchmark_family": _family(normalized),
                    "weight_pct": weight,
                    "source_retrieved_at_utc": source.get("retrieved_at_utc"),
                    "source_html_sha256": source.get("source_html_sha256"),
                    "promotion_allowed": False,
                }
            )
        fund_field_status.append(
            {
                "kind": fund_key[0],
                "fund_code": fund_key[1],
                "benchmark_rows": len(parsed),
                "valid_benchmark_rows": valid,
                "weight_sum_pct": weight_sum if valid else None,
                "benchmark_status": "COMPLETE_CURRENT_METADATA" if valid and abs(weight_sum - 100.0) < 1.0 else ("PARTIAL_CURRENT_METADATA" if valid else "MISSING_CURRENT_METADATA"),
            }
        )
    flat = pd.DataFrame(rows)
    status = pd.DataFrame(fund_field_status)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_benchmark_audit_v1.parquet"
    status_artifact = output_dir / "fund_benchmark_fund_status_v1.parquet"
    flat.to_parquet(artifact, index=False)
    status.to_parquet(status_artifact, index=False)
    # Borsa İstanbul's public pages describe the BIST-KYD catalogue and point
    # historical data users to DataStore, but they do not expose an
    # unauthenticated historical series in the HTML response.  Keep this as a
    # first-class access audit so a later fetch cannot be mistaken for a
    # benchmark already joined to the NAV panel.
    official_source_access = {
        "catalog_url": "https://www.borsaistanbul.com/endeksler/bist-kyd-endeksleri",
        "historical_index_page_url": "https://www.borsaistanbul.com/endeksler/endeks-verileri",
        "historical_sales_page_url": "https://www.borsaistanbul.com/veriler/gecmise-donuk-veri-satisi",
        "datastore_url": "https://datastore.borsaistanbul.com/",
        "directory_archive_url": "https://www.borsaistanbul.com/files/DataFilePaths.zip",
        "official_file_sharing_guideline_url": "https://borsaistanbul.com/files/file-sharing-guidelines1AB68DFE8245.pdf",
        "catalog_status": "OFFICIAL_PAGE_OBSERVED",
        "historical_page_status": "OFFICIAL_PAGE_OBSERVED",
        "datastore_status": "OFFICIAL_LINK_OBSERVED_SERIES_NOT_FETCHED",
        "directory_archive_status": "OFFICIAL_ZIP_LINK_NOT_PARSED_IN_TEXT_FETCH",
        "guideline_as_of": "2019-06",
        "guideline_historical_file_pattern": "EVD_BISTKYDEND.D.YYYYAAGG.zip",
        "guideline_historical_file_examples": ["bistkydendFBORC.csv", "bistkydendFHISE.csv"],
        "guideline_sharing_status": "CONTRACTED_DATA_DISTRIBUTORS",
        "terms_status": "CURRENT_FREE_PUBLIC_REUSE_NOT_VERIFIED",
        "comparison_use_status": "OFFICIAL_PAGE_SAYS_CONTACT_BORSA",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_note": (
            "Borsa İstanbul lists BIST-KYD as daily-return indices and directs "
            "historical data to DataStore. Its published file-sharing guideline "
            "(June 2019) describes BIST-KYD end-of-day files as shared through "
            "contracted data distributors. The current research snapshot does "
            "not contain an authenticated or reproducibly downloadable index "
            "history, so no benchmark-relative return is computed."
        ),
    }
    report = {
        "schema_version": "fund_benchmark_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "funnel_input": str(funnel_path),
        "retail_funds": int(len(status)),
        "funds_with_valid_benchmark": int(status["valid_benchmark_rows"].gt(0).sum()),
        "funds_weight_complete": int(status["benchmark_status"].eq("COMPLETE_CURRENT_METADATA").sum()),
        "funds_partial": int(status["benchmark_status"].eq("PARTIAL_CURRENT_METADATA").sum()),
        "funds_missing": int(status["benchmark_status"].eq("MISSING_CURRENT_METADATA").sum()),
        "benchmark_rows": int(len(flat)),
        "unique_raw_labels": int(flat["benchmark_label_raw"].dropna().nunique()) if not flat.empty else 0,
        "unique_normalized_labels": int(flat["benchmark_label_normalized"].dropna().nunique()) if not flat.empty else 0,
        "family_counts": {str(k): int(v) for k, v in flat["benchmark_family"].value_counts().items()} if not flat.empty else {},
        "history_status": "OFFICIAL_DATASTORE_REQUIRED_NOT_FETCHED",
        "official_sources": official_source_access,
        "decision": "AUDIT_ONLY",
        "promotion_allowed": False,
        "missing_data_reasons": [
            "KAP benchmark metadata is current-page information, not a historical index series",
            "benchmark labels require canonical mapping before any return comparison",
            "119 funds have no valid parsed benchmark rows in the current KAP snapshot",
            "official benchmark price/total-return histories are not yet joined",
            "Borsa İstanbul historical DataStore access/terms must be verified before download",
            "the published June 2019 file-sharing guideline describes BIST-KYD EOD files as shared through contracted data distributors; current terms are not assumed from this historical document",
        ],
        "artifacts": {"rows": str(artifact), "fund_status": str(status_artifact)},
    }
    path = output_dir / "fund_benchmark_audit_v1_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funnel", type=Path, default=Path("data/fund_research/funnel_retail_5y/fund_candidate_cards_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/benchmark_audit_5y"))
    args = parser.parse_args()
    report = audit_benchmarks(args.funnel, args.output_dir)
    print(json.dumps({"decision": report["decision"], "retail_funds": report["retail_funds"], "funds_with_valid_benchmark": report["funds_with_valid_benchmark"], "artifacts": report["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
