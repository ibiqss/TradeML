"""Snapshot Ziraat's official fund dealing/settlement table.

The table on the Ziraat public web site is a branch-channel execution
reference.  It is deliberately not treated as proof that an unlisted TEFAS
fund cannot be bought through mobile/internet channels.  Both directions are
kept because buy and redemption valörs can differ materially.
"""

from __future__ import annotations

import argparse
import io
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from .tefas_snapshot import sha256_bytes


ZIRAAT_URL = "https://www.ziraatbank.com.tr/tr/bireysel/yatirim/yatirim-fonlari/alim-satim-esaslari"
ZIRAAT_ABOUT_URL = "https://www.ziraatbank.com.tr/tr/kurumsal/yatirim/yatirim-fonlari/yatirim-fonlari-hakkinda"
ZIRAAT_PRICES_URL = "https://www.ziraatbank.com.tr/tr/fiyatlar-ve-oranlar"
HEADERS = {"User-Agent": "TradeBOTU/fund-research-v1", "Accept": "text/html"}
RAW_COLUMNS = [
    "Banka Fon Kodu",
    "Takasbank Borsa Kodu",
    "Fon",
    "Talep Saati  (T Günü)",
    "Talebin Gerçekleşme Günü",
    "Talebin Gerçekleşme Fiyatı",
]


def _clean(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value or None


def _qualified(name: str | None) -> bool:
    return bool(name and ("*" in name or "serbest" in name.lower() or "nitelikli" in name.lower()))


def normalize_table(table: pd.DataFrame, *, direction: str, as_of_date: str, source_sha256: str) -> pd.DataFrame:
    """Normalize one of the two six-column tables from the page."""

    table = table.copy()
    # A future page revision may alter whitespace/casing in headers.  Resolve
    # by position only after checking that the six expected fields exist.
    if len(table.columns) < 6:
        raise ValueError(f"unexpected Ziraat table width: {len(table.columns)}")
    table = table.iloc[:, :6]
    table.columns = RAW_COLUMNS
    rows: list[dict[str, Any]] = []
    for _, row in table.iterrows():
        code = _clean(row["Takasbank Borsa Kodu"])
        name = _clean(row["Fon"])
        if not code or not name:
            continue
        bank_code = _clean(row["Banka Fon Kodu"])
        rows.append(
            {
                "schema_version": "ziraat_channel_snapshot_v1",
                "as_of_date": as_of_date,
                "channel_scope": "ziraat_branch_official_table",
                "direction": direction,
                "bank_fund_code": bank_code,
                "tefas_fund_code": code,
                "fund_name": name.rstrip("* "),
                "cutoff": _clean(row["Talep Saati  (T Günü)"]),
                "realization_day": _clean(row["Talebin Gerçekleşme Günü"]),
                "realization_price": _clean(row["Talebin Gerçekleşme Fiyatı"]),
                "qualified_only_marker": _qualified(name),
                "source_url": ZIRAAT_URL,
                "source_html_sha256": source_sha256,
                "promotion_allowed": False,
            }
        )
    return pd.DataFrame(rows)


def fetch_snapshot(output_dir: Path, *, url: str = ZIRAAT_URL, force: bool = False, as_of: str | None = None) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    as_of = as_of or date.today().isoformat()
    raw_path = raw_dir / f"ziraat_fund_dealing_{as_of}.html"
    if raw_path.exists() and not force:
        raw = raw_path.read_bytes()
    else:
        request = Request(url, headers=HEADERS)
        with urlopen(request, timeout=45) as response:
            raw = response.read()
        raw_path.write_bytes(raw)
    source_sha = sha256_bytes(raw)
    tables = pd.read_html(io.StringIO(raw.decode("utf-8", "ignore")))
    if len(tables) < 2:
        raise ValueError(f"expected two Ziraat dealing tables, found {len(tables)}")
    buy = normalize_table(tables[0], direction="buy", as_of_date=as_of, source_sha256=source_sha)
    sell = normalize_table(tables[1], direction="sell", as_of_date=as_of, source_sha256=source_sha)
    snapshot = pd.concat([buy, sell], ignore_index=True)
    snapshot = snapshot.drop_duplicates(["direction", "tefas_fund_code", "cutoff", "realization_day", "realization_price"])
    artifact = output_dir / "ziraat_channel_snapshot_v1.parquet"
    snapshot.sort_values(["tefas_fund_code", "direction", "cutoff"], na_position="last").to_parquet(artifact, index=False)
    report = {
        "schema_version": "ziraat_channel_snapshot_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_date": as_of,
        "source_url": url,
        "source_html": str(raw_path),
        "source_html_sha256": source_sha,
        "raw_bytes": len(raw),
        "tables_found": len(tables),
        "rows": int(len(snapshot)),
        "buy_rows": int(len(buy)),
        "sell_rows": int(len(sell)),
        "unique_funds": int(snapshot["tefas_fund_code"].nunique()),
        "qualified_marker_rows": int(snapshot["qualified_only_marker"].sum()),
        "missing_data_reasons": [
            "This is the official branch-table scope; mobile/internet eligibility requires a separate channel check",
            "Listed fund codes and valörs are point-in-time and may change",
            "No tax rule or investor-specific suitability inference is made",
        ],
        "public_channel_surface": {
            "channels_named_by_ziraat": [
                "ziraat_branch",
                "ziraat_internet",
                "ziraat_mobile",
                "atm",
                "phone_banking",
                "ziraat_yatirim",
                "other_banks_tefas",
            ],
            "eligibility_status": "AUTHENTICATED_CHANNEL_CHECK_REQUIRED",
            "note": "Public pages describe available channels but do not expose a point-in-time per-fund mobile/internet eligibility matrix.",
            "about_source_url": ZIRAAT_ABOUT_URL,
            "prices_source_url": ZIRAAT_PRICES_URL,
        },
        "promotion_allowed": False,
        "decision": "AUDIT_ONLY",
        "artifact": str(artifact),
    }
    report_path = output_dir / "ziraat_channel_snapshot_v1_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "schema_version": "ziraat_channel_manifest_v1",
        "generated_at_utc": report["generated_at_utc"],
        "files": {str(raw_path): source_sha, str(artifact): sha256_bytes(artifact.read_bytes())},
        "promotion_allowed": False,
    }
    (output_dir / "ziraat_channel_snapshot_v1_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/ziraat_channel"))
    parser.add_argument("--url", default=ZIRAAT_URL)
    parser.add_argument("--as-of", default=None, help="Snapshot date used for cache naming; useful for deterministic reprocessing of a cached raw page")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    report = fetch_snapshot(args.output_dir, url=args.url, force=args.force, as_of=args.as_of)
    print(json.dumps({k: report[k] for k in ("decision", "rows", "unique_funds", "artifact")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
