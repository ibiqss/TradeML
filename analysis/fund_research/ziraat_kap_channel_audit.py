"""Audit Ziraat/TEFAS purchase-route evidence from current KAP pages.

The KAP ``buy_sell_places`` field is a fund-level distribution statement.  It
is stronger than a generic TEFAS membership flag but is still not an
authenticated Ziraat mobile/internet availability check.  The audit therefore
keeps explicit Ziraat wording, generic TEFAS wording and the official Ziraat
branch-table evidence as separate states.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


SCHEMA_VERSION = "ziraat_kap_channel_audit_v1"
ZIRAAT_SOURCE_URL = "https://www.ziraatbank.com.tr/tr/bireysel/yatirim/yatirim-fonlari/alim-satim-esaslari"
ZIRAAT_FUND_PAGE_URL = "https://www.ziraatbank.com.tr/tr/kurumsal/yatirim/yatirim-fonlari/yatirim-fonlari-hakkinda"
TEFAS_MEMBER_SOURCE_URL = "https://www.tefas.gov.tr/default.aspx/Duyuru.aspx?DuyuruId=190"


def _clean(value: Any) -> str:
    text = html.unescape(str(value or ""))
    text = text.replace("?", "'")
    return re.sub(r"\s+", " ", text).strip()


def classify_places(value: Any) -> str:
    text = _clean(value)
    if not text:
        return "PLACES_MISSING"
    lower = text.lower()
    explicit_ziraat = "ziraat" in lower
    tefas = any(token in lower for token in ("tefas", "tef as", "tefdp", "elektronik fon dağıtım platformu", "elektronik fon alım satım platformu"))
    if explicit_ziraat and tefas:
        return "KAP_EXPLICIT_ZIRAAT_AND_TEFAS"
    if explicit_ziraat:
        return "KAP_EXPLICIT_ZIRAAT_ONLY"
    if tefas:
        return "KAP_TEFAS_ROUTE_PLAUSIBLE_UNVERIFIED"
    return "KAP_NAMED_DISTRIBUTOR_OR_FOUNDER_ONLY"


def build_audit(funnel_path: Path, prices_path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_parquet(funnel_path).copy()
    if prices_path is not None and prices_path.exists():
        prices = pd.read_parquet(prices_path)[["tefas_fund_code", "public_price_page_listed", "as_of_date", "source_html_sha256"]].drop_duplicates("tefas_fund_code")
        prices = prices.rename(columns={"tefas_fund_code": "fund_code", "as_of_date": "ziraat_prices_as_of_date", "source_html_sha256": "ziraat_prices_source_sha256"})
        frame = frame.merge(prices, on="fund_code", how="left")
        frame["public_price_page_listed"] = frame["public_price_page_listed"].fillna(False).astype(bool)
    else:
        frame["public_price_page_listed"] = False
        frame["ziraat_prices_as_of_date"] = None
        frame["ziraat_prices_source_sha256"] = None
    frame["kap_channel_evidence"] = frame.get("buy_sell_places", pd.Series(index=frame.index)).apply(classify_places)
    frame["kap_places_clean"] = frame.get("buy_sell_places", pd.Series(index=frame.index)).apply(_clean)
    branch = frame.get("ziraat_branch_listed", pd.Series(False, index=frame.index)).fillna(False).astype(bool)
    frame["ziraat_channel_evidence"] = "UNVERIFIED"
    frame.loc[frame["kap_channel_evidence"].isin(["KAP_EXPLICIT_ZIRAAT_AND_TEFAS", "KAP_EXPLICIT_ZIRAAT_ONLY"]) & branch, "ziraat_channel_evidence"] = "EXPLICIT_KAP_AND_BRANCH_TABLE"
    frame.loc[frame["kap_channel_evidence"].isin(["KAP_EXPLICIT_ZIRAAT_AND_TEFAS", "KAP_EXPLICIT_ZIRAAT_ONLY"]) & ~branch, "ziraat_channel_evidence"] = "EXPLICIT_KAP_NOT_BRANCH_TABLE"
    frame.loc[frame["kap_channel_evidence"].eq("KAP_TEFAS_ROUTE_PLAUSIBLE_UNVERIFIED") & branch, "ziraat_channel_evidence"] = "TEFAS_ROUTE_AND_BRANCH_TABLE"
    frame.loc[frame["kap_channel_evidence"].eq("KAP_TEFAS_ROUTE_PLAUSIBLE_UNVERIFIED") & ~branch, "ziraat_channel_evidence"] = "TEFAS_ROUTE_UNVERIFIED"
    frame.loc[frame["kap_channel_evidence"].eq("PLACES_MISSING"), "ziraat_channel_evidence"] = "KAP_PLACES_MISSING"
    frame.loc[frame["public_price_page_listed"], "ziraat_channel_evidence"] = "PUBLIC_PRICE_PAGE_LISTED"
    frame.loc[frame["public_price_page_listed"] & branch, "ziraat_channel_evidence"] = "PUBLIC_PRICE_AND_BRANCH_TABLE"
    frame.loc[frame["public_price_page_listed"] & frame["kap_channel_evidence"].isin(["KAP_EXPLICIT_ZIRAAT_AND_TEFAS", "KAP_EXPLICIT_ZIRAAT_ONLY"]), "ziraat_channel_evidence"] = "PUBLIC_PRICE_AND_KAP_EXPLICIT_ZIRAAT"
    frame["promotion_allowed"] = False
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "funnel_rows": int(len(frame)),
        "kap_channel_evidence_counts": {str(k): int(v) for k, v in frame["kap_channel_evidence"].value_counts(dropna=False).to_dict().items()},
        "ziraat_channel_evidence_counts": {str(k): int(v) for k, v in frame["ziraat_channel_evidence"].value_counts(dropna=False).to_dict().items()},
        "kap_places_available": int(frame["kap_places_clean"].ne("").sum()),
        "explicit_ziraat_rows": int(frame["kap_channel_evidence"].isin(["KAP_EXPLICIT_ZIRAAT_AND_TEFAS", "KAP_EXPLICIT_ZIRAAT_ONLY"]).sum()),
        "tefas_route_rows": int(frame["kap_channel_evidence"].eq("KAP_TEFAS_ROUTE_PLAUSIBLE_UNVERIFIED").sum()),
        "branch_table_rows": int(branch.sum()),
        "public_price_page_rows": int(frame["public_price_page_listed"].sum()),
        "public_price_and_branch_rows": int((frame["public_price_page_listed"] & branch).sum()),
        "prices_input": str(prices_path) if prices_path else None,
        "source_urls": {"ziraat_dealing_table": ZIRAAT_SOURCE_URL, "ziraat_fund_page": ZIRAAT_FUND_PAGE_URL, "tefas_member_surface": TEFAS_MEMBER_SOURCE_URL},
        "interpretation": "KAP explicit Ziraat wording is route evidence; generic TEFAS wording is plausible only because Ziraat is a TEFAS member, not an authenticated per-fund mobile/internet approval. Branch-table rows remain the strongest current channel evidence.",
        "decision": "RESEARCH_ONLY",
        "promotion_allowed": False,
    }
    return frame, report


def write_outputs(funnel_path: Path, output_dir: Path, prices_path: Path | None = None) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, report = build_audit(funnel_path, prices_path)
    artifact = output_dir / "fund_ziraat_kap_channel_audit_v1.parquet"
    report_path = output_dir / "fund_ziraat_kap_channel_audit_v1_report.json"
    frame.to_parquet(artifact, index=False)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"artifact": str(artifact), "report": str(report_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--funnel", type=Path, required=True)
    parser.add_argument("--prices", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_outputs(args.funnel, args.output_dir, args.prices), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
