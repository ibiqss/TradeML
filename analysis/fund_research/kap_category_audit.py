"""Audit official KAP umbrella-fund types against the name heuristic.

The historical pipeline previously used ``category_heuristic_v1`` because the
TEFAS snapshot does not expose a stable point-in-time category field.  KAP's
current fund page carries an umbrella-fund type in an ASCII-keyed field.  This
module normalizes that field for audit and comparison only; it does not
retroactively relabel the historical NAV panel or promote a fund.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _clean_text(value: Any) -> str:
    text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text).strip().upper()
    return text


def normalize_umbrella_type(value: Any) -> str:
    text = _clean_text(value)
    if not text:
        return "missing_kap_umbrella"
    # Order matters: specific types must be checked before broad keywords.
    if "SERBEST" in text:
        return "free"
    if "PARA PIYASASI" in text or "PARAPIYASASI" in text:
        return "money_market"
    if "BORCLANMA ARACLARI" in text or "BORCLANMA ARAC" in text:
        return "debt"
    if "KIYMETLI MADEN" in text:
        return "precious_metals"
    if "FON SEPETI" in text:
        return "fund_of_funds"
    if "HISSE SENEDI" in text or "HISSE SENED" in text or text.startswith("HISSE "):
        return "equity"
    if "KATILIM" in text:
        return "participation"
    if "KARMA" in text or "DEGISKEN" in text:
        return "mixed_variable"
    return "official_unclassified"


def build_audit(funnel_path: Path, output_dir: Path) -> dict[str, Any]:
    funnel = pd.read_parquet(funnel_path)
    required = {"fund_code", "category_heuristic", "fund_umbrella_type"}
    missing = sorted(required.difference(funnel.columns))
    if missing:
        raise ValueError(f"funnel is missing KAP category fields: {missing}")
    out = funnel[["kind", "fund_code", "fund_name", "category_heuristic", "fund_umbrella_type", "fund_umbrella_title", "parse_status", "channel_eligibility"]].copy()
    out["kap_category_heuristic"] = out["fund_umbrella_type"].map(normalize_umbrella_type)
    out["kap_category_status"] = np.where(out["kap_category_heuristic"].eq("missing_kap_umbrella"), "MISSING_KAP_UMBRELLA", "KAP_UMBRELLA_NORMALIZED")
    out["name_vs_kap_category_match"] = out["category_heuristic"].eq(out["kap_category_heuristic"])
    out["decision_status"] = "RESEARCH_ONLY"
    out["promotion_allowed"] = False

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "fund_kap_category_audit_v1.parquet"
    out.to_parquet(artifact, index=False)
    status = out.groupby(["category_heuristic", "kap_category_heuristic"], dropna=False).size().reset_index(name="funds")
    status_path = output_dir / "fund_kap_category_crosswalk_v1.parquet"
    status.to_parquet(status_path, index=False)
    report = {
        "schema_version": "fund_kap_category_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "funnel_input": str(funnel_path),
        "rows": int(len(out)),
        "kap_umbrella_available": int(out["kap_category_status"].eq("KAP_UMBRELLA_NORMALIZED").sum()),
        "kap_umbrella_missing": int(out["kap_category_status"].eq("MISSING_KAP_UMBRELLA").sum()),
        "name_heuristic_agreement": int(out["name_vs_kap_category_match"].sum()),
        "agreement_ratio_of_all": float(out["name_vs_kap_category_match"].mean()) if len(out) else None,
        "category_counts": {str(k): int(v) for k, v in out["kap_category_heuristic"].value_counts(dropna=False).items()},
        "crosswalk": [{str(k): (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()} for row in status.to_dict(orient="records")],
        "gates": [
            {"gate_id": "KAP_UMBRELLA_PARSE", "status": "PASS" if len(out) and out["kap_category_status"].eq("KAP_UMBRELLA_NORMALIZED").mean() >= 0.90 else "REVIEW", "note": "Current KAP umbrella type is parsed by stable itemKey and normalized without rewriting historical categories."},
            {"gate_id": "CATEGORY_RELABELLING", "status": "BLOCKED", "note": "KAP current type is not applied retroactively to historical NAV cells; effective dates and lifecycle lineage remain required."},
            {"gate_id": "PROMOTION", "status": "BLOCKED", "note": "This is a category audit, not an investment ranking or allocation rule."},
        ],
        "missing_data_reasons": [
            "KAP umbrella type is current-page metadata and may change over time",
            "30 KAP pages are still not found in the cached retail queue",
            "historical category effective dates, mergers and predecessor/successor lineage are unresolved",
            "name-based and KAP-type labels can disagree; no label is silently treated as truth for past NAVs",
        ],
        "artifacts": {"audit": str(artifact), "crosswalk": str(status_path)},
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
    }
    report_path = output_dir / "fund_kap_category_audit_v1_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = [
        "# KAP Kategori Audit",
        "",
        f"- Aday satırı: **{report['rows']}**",
        f"- KAP umbrella tipi mevcut: **{report['kap_umbrella_available']}**",
        f"- İsim sezgisiyle aynı sınıf: **{report['name_heuristic_agreement']}** ({(report['agreement_ratio_of_all'] or 0) * 100:.1f}%)",
        "- Karar: **RESEARCH_ONLY**",
        "",
        "KAP tipi, geçmiş NAV dönemlerini geriye dönük yeniden etiketlemek için kullanılmaz; bu çıktı yalnızca resmi metadata kapsamını ve isim-sezgisi farklarını denetler.",
        "",
        "| KAP kategori | Fon |",
        "|---|---:|",
    ]
    lines.extend(f"| {key} | {value} |" for key, value in report["category_counts"].items())
    (output_dir / "fund_kap_category_audit_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funnel", type=Path, default=Path("data/fund_research/funnel_retail_5y/fund_candidate_cards_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/kap_category_audit_5y"))
    args = parser.parse_args()
    report = build_audit(args.funnel, args.output_dir)
    print(json.dumps({"decision": report["decision"], "rows": report["rows"], "kap_umbrella_available": report["kap_umbrella_available"], "artifacts": report["artifacts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
