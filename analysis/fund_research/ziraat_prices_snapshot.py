"""Snapshot Ziraat's public fund-price table.

The public prices page exposes a wider list than the dealing/valör table.  A
listed quote is useful channel evidence, but it is not treated as proof that a
particular investor can submit an order in mobile/internet banking.
"""

from __future__ import annotations

import argparse
import io
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from .tefas_snapshot import sha256_bytes


SCHEMA_VERSION = "ziraat_prices_snapshot_v1"
ZIRAAT_PRICES_URL = "https://www.ziraatbank.com.tr/tr/fiyatlar-ve-oranlar"
HEADERS = {"User-Agent": "TradeBOTU/fund-research-v1", "Accept": "text/html"}


def _clean(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = " ".join(str(value).split()).strip()
    return text or None


def _find_fund_table(raw: bytes) -> pd.DataFrame:
    tables = pd.read_html(io.StringIO(raw.decode("utf-8", "ignore")))
    for table in tables:
        columns = [str(column) for column in table.columns]
        if "Takasbank Kodu" in columns and "Fon Adı" in columns:
            return table.copy()
    raise ValueError(f"fund-price table not found among {len(tables)} public tables")


def normalize_table(table: pd.DataFrame, *, as_of_date: str, source_url: str, source_sha256: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, item in table.iterrows():
        code = _clean(item.get("Takasbank Kodu"))
        name = _clean(item.get("Fon Adı"))
        if not code or not name:
            continue
        rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "as_of_date": as_of_date,
                "channel_scope": "ziraat_public_prices_page",
                "tefas_fund_code": code,
                "bank_fund_code": _clean(item.get("Banka Fon Kodu")),
                "fund_name": name,
                "currency": _clean(item.get("Döviz Kodu")),
                "price_raw": _clean(item.get("Fiyat")),
                "price_raw_secondary": _clean(item.get("Fiyat.1")),
                "change_raw": _clean(item.get("Değişim Oranı")),
                "source_url": source_url,
                "source_html_sha256": source_sha256,
                "public_price_page_listed": True,
                "promotion_allowed": False,
            }
        )
    output = pd.DataFrame(rows)
    if not output.empty:
        output = output.drop_duplicates(["tefas_fund_code"], keep="last")
    return output


def fetch_snapshot(output_dir: Path, *, url: str = ZIRAAT_PRICES_URL, force: bool = False, as_of: str | None = None) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    as_of = as_of or date.today().isoformat()
    raw_path = raw_dir / f"ziraat_prices_{as_of}.html"
    if raw_path.exists() and not force:
        raw = raw_path.read_bytes()
        cache_hit = True
    else:
        request = Request(url, headers=HEADERS)
        with urlopen(request, timeout=45) as response:
            raw = response.read()
        raw_path.write_bytes(raw)
        cache_hit = False
    source_sha = sha256_bytes(raw)
    table = _find_fund_table(raw)
    snapshot = normalize_table(table, as_of_date=as_of, source_url=url, source_sha256=source_sha)
    artifact = output_dir / "ziraat_prices_snapshot_v1.parquet"
    snapshot.to_parquet(artifact, index=False)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_date": as_of,
        "source_url": url,
        "source_html": str(raw_path),
        "source_html_sha256": source_sha,
        "raw_bytes": len(raw),
        "cache_hit": cache_hit,
        "rows": int(len(snapshot)),
        "unique_funds": int(snapshot["tefas_fund_code"].nunique()) if not snapshot.empty else 0,
        "missing_data_reasons": [
            "Public price-page listing is not an authenticated order or redemption check",
            "Price values are retained as source strings; no trade-fill inference is made",
            "The page may represent Ziraat's own distribution surface rather than every TEFAS fund",
        ],
        "promotion_allowed": False,
        "decision": "AUDIT_ONLY",
        "artifact": str(artifact),
    }
    report_path = output_dir / "ziraat_prices_snapshot_v1_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": "ziraat_prices_manifest_v1",
        "generated_at_utc": report["generated_at_utc"],
        "files": {str(raw_path): source_sha, str(artifact): sha256_bytes(artifact.read_bytes()), str(report_path): sha256_bytes(report_path.read_bytes())},
        "promotion_allowed": False,
    }
    (output_dir / "ziraat_prices_snapshot_v1_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/ziraat_prices"))
    parser.add_argument("--url", default=ZIRAAT_PRICES_URL)
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    report = fetch_snapshot(args.output_dir, url=args.url, force=args.force, as_of=args.as_of)
    print(json.dumps({k: report[k] for k in ("decision", "rows", "unique_funds", "artifact")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
