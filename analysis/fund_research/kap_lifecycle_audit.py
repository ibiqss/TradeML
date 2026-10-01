"""Audit whether cached KAP fund pages contain point-in-time history.

KAP fund pages show a current ``fundDetail`` object and render buttons labelled
"previous records".  The buttons are not themselves historical observations;
the history is normally loaded by a follow-up UI request.  This audit keeps
that distinction explicit.  It scans the immutable raw pages, counts the
current item records and reports whether more than one record for a lifecycle
item is embedded in the cached response.

No historical category is inferred from the current KAP page.  The output is
research-only and is intended to keep the full report from silently treating a
current umbrella type as a five-year point-in-time label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


SCHEMA_VERSION = "kap_lifecycle_audit_v1"
KAP_REST_API_DOC_URL = "https://kap.org.tr/tr/api/about/content-file/8a019492945fbe080194b26d8bed4873"
# KAP's public, server-rendered liquidation directory is the only official
# point-in-time universe evidence currently available without an authenticated
# history request.  These values are a read-only snapshot of the page taken on
# 2026-08-09; the list is deliberately recorded as scope evidence, not joined
# to NAV history by code yet.
LIQUIDATED_YF_PAGE_URL = "https://www.kap.org.tr/tr/YatirimFonlari/TEYF?tasfiyeFonTipi=YF"
LIQUIDATED_YF_PDF_URL = "https://www.kap.org.tr/tr/api/fund/generic/pdf/YF/T/fonlar-YF"
LIQUIDATED_YF_REPORTED_COUNT = 755
LIQUIDATED_YF_VISIBLE_ROWS = 755
LIQUIDATED_YF_CAPTURED_AT = "2026-08-09T19:53:11.662Z"
LIQUIDATED_YF_HTML_FNV1A32 = "f1b18eb4"
LIFECYCLE_KEYS = {
    "kpy81_acc1_fon_sem_unvan",
    "kpy81_acc1_fon_sem_tur",
    "kpy81_acc1_fon_tasfiye_tarih",
    "kpy81_acc1_fon_sure",
    "kpy81_acc1_fonun_satis_baslangic_tarihi",
    "kpy81_acc1_fonun_ihrac_edilme_tarihi",
}

# The server-rendered Next payload contains escaped JSON objects.  This is
# deliberately narrow: plain JavaScript conditions containing ``itemKey`` are
# not counted as fund observations.
ITEM_RE = re.compile(
    r'itemKey\\":\\"(?P<key>[^\\"]+)\\".*?'
    r'creationDate\\":(?P<date>null|\\".*?\\")',
    flags=re.S,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records(raw_html: str) -> list[dict[str, str | None]]:
    rows: list[dict[str, str | None]] = []
    for match in ITEM_RE.finditer(raw_html):
        date = match.group("date")
        if date != "null":
            date = date[2:-2] if date.startswith('\\"') and date.endswith('\\"') else date
        rows.append({"item_key": match.group("key"), "creation_date": date})
    return rows


def _safe(value: Any) -> Any:
    if value is None:
        return None
    try:
        if value != value:
            return None
    except Exception:
        pass
    if hasattr(value, "item"):
        try:
            return _safe(value.item())
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def run_audit(raw_dir: Path, funnel_path: Path | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    funnel = None
    if funnel_path and funnel_path.exists():
        funnel = pd.read_parquet(funnel_path)
    rows: list[dict[str, Any]] = []
    lifecycle_counts: Counter[str] = Counter()
    pages = sorted(raw_dir.glob("*.html"))
    for path in pages:
        code = path.stem
        raw = path.read_text(encoding="utf-8", errors="replace")
        records = _records(raw)
        by_key = Counter(record["item_key"] for record in records)
        lifecycle = {k: int(by_key.get(k, 0)) for k in sorted(LIFECYCLE_KEYS)}
        embedded_history = {k: n for k, n in lifecycle.items() if n > 1}
        for key, count in embedded_history.items():
            lifecycle_counts[key] += count
        rows.append(
            {
                "fund_code": code,
                "raw_html_sha256": _sha256(path),
                "item_record_count": len(records),
                "lifecycle_item_count": sum(lifecycle.values()),
                "lifecycle_duplicate_item_count": sum(max(0, n - 1) for n in lifecycle.values()),
                "history_label_present": "historyButtonMessage" in raw or "Geçmiş kayıtları gör" in raw,
                "embedded_history_record_present": bool(embedded_history),
                "lifecycle_records_json": json.dumps(lifecycle, ensure_ascii=False, sort_keys=True),
                "status": "CURRENT_PAGE_ONLY_HISTORY_NOT_EMBEDDED" if not embedded_history else "EMBEDDED_MULTIPLE_RECORDS_REVIEW",
            }
        )
    frame = pd.DataFrame(rows)
    page_count = len(frame)
    label_count = int(frame["history_label_present"].sum()) if page_count else 0
    embedded_count = int(frame["embedded_history_record_present"].sum()) if page_count else 0
    duplicate_count = int(frame["lifecycle_duplicate_item_count"].sum()) if page_count else 0
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "raw_pages": page_count,
        "history_label_pages": label_count,
        "embedded_history_pages": embedded_count,
        "embedded_lifecycle_duplicate_records": duplicate_count,
        "embedded_history_available": bool(embedded_count),
        "status": "REVIEW_REQUIRED" if page_count and not embedded_count else "EMBEDDED_HISTORY_REVIEW",
        "public_page_history_status": "CURRENT_PAGE_ONLY",
        "historical_api_status": "NOT_CONFIGURED",
        "historical_api_documentation_url": KAP_REST_API_DOC_URL,
        "lifecycle_keys": sorted(LIFECYCLE_KEYS),
        "duplicate_item_counts": dict(lifecycle_counts),
        "funnel_rows": int(len(funnel)) if funnel is not None else None,
        "official_liquidated_fund_scope": {
            "fund_type": "YF",
            "page_url": LIQUIDATED_YF_PAGE_URL,
            "pdf_url": LIQUIDATED_YF_PDF_URL,
            "reported_count": LIQUIDATED_YF_REPORTED_COUNT,
            "visible_table_rows": LIQUIDATED_YF_VISIBLE_ROWS,
            "captured_at_utc": LIQUIDATED_YF_CAPTURED_AT,
            "page_html_fnv1a32": LIQUIDATED_YF_HTML_FNV1A32,
            "status": "OFFICIAL_SCOPE_OBSERVED_NOT_JOINED",
            "join_status": "NOT_JOINED_TO_NAV_OR_FUND_IDENTITY",
            "interpretation": (
                "KAP's public Tasfiye Olmuş Fonlar directory reported 755 YF rows at the "
                "snapshot. This is a survivorship warning and audit target; it is not evidence "
                "that all rows were once TEFAS-retail purchasable, nor does it provide liquidation "
                "dates or a lossless identity crosswalk."
            ),
        },
        "survivorship_gate": "REVIEW_REQUIRED_UNTIL_LIQUIDATED_JOIN",
        "promotion_allowed": False,
        "interpretation": (
            "The cached KAP responses contain current fundDetail records and history UI labels, "
            "but no second lifecycle record. Current umbrella/category values must not be applied "
            "to earlier NAV dates. Historical category/lifecycle evidence requires the KAP history "
            "request, the official liquidation directory, or archived disclosures. KAP's official REST documentation describes fund and "
            "disclosure services, but this workspace has no authorized API key; no authenticated "
            "request is attempted."
        ),
    }
    return frame, report


def write_outputs(raw_dir: Path, output_dir: Path, funnel_path: Path | None = None) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, report = run_audit(raw_dir, funnel_path)
    parquet = output_dir / "fund_kap_lifecycle_audit_v1.parquet"
    json_path = output_dir / "fund_kap_lifecycle_audit_v1_report.json"
    manifest = output_dir / "fund_kap_lifecycle_audit_v1_manifest.json"
    frame.to_parquet(parquet, index=False)
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest.write_text(
        json.dumps(
            {"schema_version": SCHEMA_VERSION, "artifacts": {"audit": {"path": str(parquet), "sha256": _sha256(parquet)}, "report": {"path": str(json_path), "sha256": _sha256(json_path)}}},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"audit": str(parquet), "report": str(json_path), "manifest": str(manifest)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--funnel", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    outputs = write_outputs(args.raw_dir, args.output_dir, args.funnel)
    print(json.dumps(outputs, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
