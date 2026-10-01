"""Versioned tax scenarios for Turkish-resident individual fund research.

This is a dated research rule-set, not tax advice.  The decisive inputs are
the investor type, acquisition date and legally verified fund classification;
the pipeline therefore carries scenarios and never silently applies a rate
to historical NAVs.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path


GIB_GUIDE_URL = "https://cdn.gib.gov.tr/api/gibportal-file/file/getFile?objectKey=DUYURU%2FUNIVERSAL%2F2026%2F2026_Gecici67.pdf"
GIB_CBK11107_URL = "https://cdn.gib.gov.tr/api/gibportal-file/file/getFile?objectKey=DUYURU%2FUNIVERSAL%2F2026%2FCBK11107_abn.pdf"
GIB_RATE_TABLE_URL = "https://cdn.gib.gov.tr/api/gibportal-file/file/getFileResources?objectKey=arsiv%2Fyardim-kaynaklar%2Fyararli-bilgiler%2FGVK_Gecici_67_Madde_Kapsaminda_Kesinti_Oranlari.pdf"


def build_snapshot(output_path: Path, *, as_of: date | None = None) -> dict:
    as_of = as_of or date.today()
    report = {
        "schema_version": "fund_tax_rules_v1",
        "as_of_date": as_of.isoformat(),
        "investor_scope": "turkish_resident_individual_research_scenario",
        "rules": [
            {
                "rule_id": "other_funds_acquired_on_or_after_2025_07_09",
                "fund_class": "other_investment_fund",
                "rate": 0.175,
                "rate_pct": 17.5,
                "acquisition_from": "2025-07-09",
                "source": GIB_GUIDE_URL,
            },
            {
                "rule_id": "tefas_equity_intensive_fund",
                "fund_class": "tefas_hisse_senedi_yogun",
                "rate": 0.0,
                "rate_pct": 0.0,
                "condition": "legally verified equity-intensive classification and TEFAS-traded status; do not infer from name alone",
                "source": GIB_GUIDE_URL,
            },
            {
                "rule_id": "non_tefas_equity_intensive_serbest_from_2026_03_27",
                "fund_class": "tefas_disinda_hisse_senedi_yogun_serbest",
                "rate": 0.175,
                "rate_pct": 17.5,
                "acquisition_from": "2026-03-27",
                "condition": "TEFAS'ta işlem görmeyen hisse senedi yoğun serbest fon; current legal classification must be verified",
                "source": GIB_CBK11107_URL,
            },
            {
                "rule_id": "pre_2025_07_09_history",
                "fund_class": "other_fund_date_dependent",
                "rates_by_acquisition_window_pct": {
                    "2025-02-01_to_2025-07-08": 15.0,
                    "2024-11-01_to_2025-01-31": 10.0,
                    "2024-05-01_to_2024-10-31": 7.5,
                    "2020-12-23_to_2024-04-30": 0.0,
                },
                "source": GIB_GUIDE_URL,
            },
        ],
        "default_new_purchase_rate": 0.175,
        "equity_intensive_scenario_rate": 0.0,
        "status": "SCENARIO_ONLY_NEEDS_INVESTOR_AND_FUND_CLASS_VERIFICATION",
        "missing_data_reasons": [
            "acquisition date is not part of NAV history",
            "fund tax classification must be verified from current legal documents",
            "investor residency/type and commercial channel can change treatment",
        ],
        "source_urls": [GIB_GUIDE_URL, GIB_CBK11107_URL, GIB_RATE_TABLE_URL],
        "promotion_allowed": False,
        "decision": "AUDIT_ONLY",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/fund_research/tax_rules_v1.json"))
    args = parser.parse_args()
    report = build_snapshot(args.output)
    print(json.dumps({"decision": report["decision"], "as_of_date": report["as_of_date"], "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
