"""Backfill official KAP fund-page metadata for a research queue.

KAP currently renders fund information in a server response that contains a
``fundDetail`` JSON fragment. This adapter caches each page verbatim, records
its SHA-256, and only extracts fields that are explicitly present. Missing or
ambiguous fields remain null; they are never inferred from recent returns.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from .tefas_snapshot import sha256_bytes


KAP_BASE = "https://www.kap.org.tr/tr/fon-bilgileri/genel/"
KAP_DIRECTORY_URL = "https://www.kap.org.tr/tr/YatirimFonlari/ALL"
HEADERS = {"User-Agent": "TradeBOTU/fund-research-v1", "Accept": "text/html"}


def slugify(value: str) -> str:
    """Create the slug used by KAP's fund pages for ordinary fund names."""

    value = value.translate(str.maketrans({"ı": "i", "İ": "I"}))
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^A-Za-z0-9]+", "-", value.lower()).strip("-")
    return value


def fund_url(fund_code: str, fund_name: str) -> str:
    return KAP_BASE + slugify(f"{fund_code}-{fund_name}")


def parse_directory(raw_html: str) -> dict[str, str]:
    """Map fund codes to exact KAP general-page URLs from the official index."""

    mapping: dict[str, str] = {}
    pattern = re.compile(
        r'<a href="(?P<href>/tr/fon-bilgileri/ozet/[^"]+)"><span[^>]*>\s*(?P<code>[A-Z0-9]{3,5})\s*</span></a>',
        flags=re.S,
    )
    for match in pattern.finditer(raw_html):
        mapping[match.group("code")] = "https://www.kap.org.tr" + match.group("href").replace("/ozet/", "/genel/")
    return mapping


def parse_directory_entries(raw_html: str) -> list[dict[str, str]]:
    """Return the rendered KAP fund directory as code/name/URL rows.

    TEFAS and KAP codes are not guaranteed to be identical for BYF records
    (for example a TEFAS code can retain a legacy ticker while KAP uses a
    longer exchange code).  The rendered directory still carries the exact
    fund name and is therefore a safer crosswalk key than ticker text alone.
    """

    entries: list[dict[str, str]] = []
    pattern = re.compile(
        r'<a href="(?P<href>/tr/fon-bilgileri/ozet/[^"]+)"><span[^>]*>\s*(?P<code>[A-Z0-9]{3,8})\s*</span></a>'
        r'.*?<a href="(?P<href2>/tr/fon-bilgileri/ozet/[^"]+)">(?P<name>.*?)</a>',
        flags=re.S,
    )
    for match in pattern.finditer(raw_html):
        href = match.group("href")
        entries.append(
            {
                "kap_code": match.group("code").strip(),
                "fund_name": re.sub(r"<[^>]+>", "", match.group("name")).strip(),
                "summary_url": "https://www.kap.org.tr" + href,
                "general_url": "https://www.kap.org.tr" + href.replace("/ozet/", "/genel/"),
            }
        )
    # Keep the first rendered entry for a code.  Duplicates can occur in the
    # page's server payload and must not create nondeterministic URL choices.
    deduped: dict[str, dict[str, str]] = {}
    for entry in entries:
        deduped.setdefault(entry["kap_code"], entry)
    return list(deduped.values())


def _json_array(segment: str, item_name: str) -> list[dict[str, Any]] | None:
    """Extract a KAP ``fundDetail`` item from escaped or plain JSON text."""

    for quote in ('\\"', '"'):
        marker = f"{quote}itemName{quote}:{quote}{item_name}{quote}"
        value_marker = f"{quote}value{quote}:"
        end_marker = f",{quote}disclosureIndex{quote}"
        pattern = re.escape(marker) + r".*?" + re.escape(value_marker) + r"(\[.*?\])" + re.escape(end_marker)
        match = re.search(pattern, segment, flags=re.S)
        if not match:
            continue
        raw = match.group(1)
        if quote == '\\"':
            raw = raw.replace('\\"', '"')
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return None


def _json_array_by_key(segment: str, item_key: str) -> list[dict[str, Any]] | None:
    """Extract a fundDetail array by its stable ASCII itemKey.

    KAP's embedded JSON has appeared with several different legacy encodings
    for Turkish ``itemName`` strings.  ``itemKey`` is ASCII and stable across
    those variants, so it is the primary lookup path; the item-name parser
    remains as a backwards-compatible fallback for older cached pages.
    """

    for quote in ('\\"', '"'):
        marker = f"{quote}itemKey{quote}:{quote}{item_key}{quote}"
        value_marker = f",{quote}value{quote}:"
        end_marker = f",{quote}disclosureIndex{quote}"
        pattern = re.escape(marker) + r".*?" + re.escape(value_marker) + r"(\[.*?\])" + re.escape(end_marker)
        match = re.search(pattern, segment, flags=re.S)
        if not match:
            continue
        raw = match.group(1)
        if quote == '\\"':
            raw = raw.replace('\\"', '"')
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return None


def _json_scalar_by_key(segment: str, item_key: str) -> str | None:
    """Extract a scalar ``value`` from a fundDetail item by ASCII key."""

    for quote in ('\\"', '"'):
        marker = f"{quote}itemKey{quote}:{quote}{item_key}{quote}"
        value_marker = f",{quote}value{quote}:{quote}"
        end_marker = f",{quote}disclosureIndex{quote}"
        pattern = re.escape(marker) + r".*?" + re.escape(value_marker) + r"(.*?)" + re.escape(end_marker)
        match = re.search(pattern, segment, flags=re.S)
        if not match:
            continue
        value = match.group(1)
        if value.endswith(quote):
            value = value[: -len(quote)]
        if quote == '\\"':
            value = value.replace('\\"', '"')
        return html.unescape(value).strip() or None
    return None


def _scalar(segment: str, key: str) -> str | None:
    for quote in ('\\"', '"'):
        pattern = re.escape(f"{quote}{key}{quote}:") + re.escape(quote) + r"(.*?)" + re.escape(quote)
        match = re.search(pattern, segment, flags=re.S)
        if match:
            return html.unescape(match.group(1))
    return None


def extract_kap_metadata(raw_html: str, *, code: str, name: str, url: str, retrieved_at: str, raw_sha256: str) -> dict[str, Any]:
    """Extract stable KAP fields from one fund page."""

    start = raw_html.find('\\"fundDetail\\":[')
    if start < 0:
        start = raw_html.find('"fundDetail":[')
    segment = raw_html[start:] if start >= 0 else raw_html
    trading = (_json_array_by_key(segment, "kpy81_acc1_temel_alim_satim_info") or _json_array(segment, "Temel Alım Satım Bilgileri") or [{}])[0]
    fees = (_json_array_by_key(segment, "kpy81_acc2_fon_ucret_kom_info") or _json_array(segment, "Fon Yönetim Ücreti Oranı ve Giriş-Çıkış Komisyonları") or [{}])[0]
    offering = (_json_array_by_key(segment, "kpy81_acc1_halka_arz2") or _json_array(segment, "Fonun Halka Arz Tarihi") or [{}])[0]
    benchmark_rows = _json_array_by_key(segment, "kpy81_acc1_fon_karsilastirma") or _json_array(segment, "Fon Karşılaştırma Ölçütü") or []
    strategy = (_json_array_by_key(segment, "kpy81_acc1_amac_strateji") or _json_array(segment, "Fonun Yatırım Stratejisi ve Risk Değeri") or [{}])[0]
    if not strategy:
        strategy = (_json_array_by_key(segment, "kpy81_acc1_amac_strateji") or _json_array(segment, "Fonun Yatırım Amacı ve Stratejisi") or [{}])[0]

    return {
        "kap_schema_version": "kap_fund_metadata_v1",
        "fund_code": code,
        "tefas_fund_name": name,
        "kap_url": url,
        "kap_page_found": start >= 0,
        "risk_value": strategy.get("riskDegeri") or _scalar(segment, "riskDegeri"),
        "investment_objective": strategy.get("fonunYatirimAmaci"),
        "fund_umbrella_type": _json_scalar_by_key(segment, "kpy81_acc1_fon_sem_tur"),
        "fund_umbrella_title": _json_scalar_by_key(segment, "kpy81_acc1_fon_sem_unvan"),
        "buy_sell_hours": trading.get("alimSatimSaatleri"),
        "buy_sell_places": trading.get("alimSatimYerleri"),
        "minimum_shares": trading.get("alinabilecekAsgariPayAdedi"),
        "yielding_rules": trading.get("nemalandirmaEsaslari"),
        "offering_date": offering.get("halkaArzTarihleri"),
        "management_fee_daily_pct": fees.get("uygulananYonetimUcretiOraniGunlukYuzde"),
        "management_fee_annual_pct": fees.get("uygulananYonetimUcretiOranYillikYuzde"),
        "statute_fee_annual_pct": fees.get("ictuzukteYerAlanYonetimUcretiOraniYillikYuzde"),
        "entry_commission_pct": fees.get("girisKomisyonu"),
        "exit_commission_pct": fees.get("cikisKomisyonu"),
        "performance_fee_pct": fees.get("performansUcretiOrani"),
        "benchmark_rows": benchmark_rows,
        "source_html_sha256": raw_sha256,
        "retrieved_at_utc": retrieved_at,
        "parse_status": "OK" if start >= 0 else "KAP_FUND_DETAIL_NOT_FOUND",
        "promotion_allowed": False,
    }


def _fetch_page(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    last_error: Exception | None = None
    request = Request(url, headers=HEADERS)
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            if attempt < retries:
                if isinstance(exc, HTTPError) and exc.code == 429:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        delay = max(30, int(retry_after)) if retry_after else 60
                    except (TypeError, ValueError):
                        delay = 60
                    time.sleep(min(delay, 300))
                else:
                    time.sleep(2**attempt)
    raise RuntimeError(f"KAP page request failed: {last_error}")


def backfill_queue(
    queue_path: Path,
    output_dir: Path,
    limit: int | None = None,
    sleep_seconds: float = 0.3,
    offset: int = 0,
    missing_only: bool = False,
) -> dict[str, Any]:
    queue = pd.read_parquet(queue_path)
    required = {"fund_code", "fund_name"}
    missing = sorted(required.difference(queue.columns))
    if missing:
        raise ValueError(f"queue is missing columns: {missing}")
    if offset < 0:
        raise ValueError("offset cannot be negative")
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw_pages"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if missing_only:
        cached_codes = {path.stem for path in raw_dir.glob("*.html")}
        queue = queue[~queue["fund_code"].astype(str).isin(cached_codes)]
    queue = queue.iloc[offset:]
    if limit is not None:
        queue = queue.head(limit)
    directory_path = output_dir / "kap_fund_directory.html"
    if directory_path.exists():
        directory_raw = directory_path.read_bytes()
        directory_cache_hit = True
    else:
        directory_raw = _fetch_page(KAP_DIRECTORY_URL)
        directory_path.write_bytes(directory_raw)
        directory_cache_hit = False
    directory_map = parse_directory(directory_raw.decode("utf-8", errors="replace"))
    directory_sha256 = sha256_bytes(directory_raw)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    cache_hits = 0
    for _, record in queue.iterrows():
        code = str(record["fund_code"])
        name = str(record["fund_name"])
        url = directory_map.get(code) or fund_url(code, name)
        raw_path = raw_dir / f"{code}.html"
        try:
            if raw_path.exists():
                raw = raw_path.read_bytes()
                cache_hits += 1
            else:
                raw = _fetch_page(url)
                raw_path.write_bytes(raw)
                if sleep_seconds:
                    time.sleep(sleep_seconds)
            rows.append(
                extract_kap_metadata(
                    raw.decode("utf-8", errors="replace"),
                    code=code,
                    name=name,
                    url=url,
                    retrieved_at=retrieved_at,
                    raw_sha256=sha256_bytes(raw),
                )
            )
        except Exception as exc:
            errors.append({"fund_code": code, "url": url, "error": str(exc)})

    output = pd.DataFrame(rows)
    artifact = output_dir / "kap_fund_metadata_v1.parquet"
    if not output.empty:
        output.to_parquet(artifact, index=False)
    report = {
        "schema_version": "kap_fund_metadata_v1",
        "generated_at_utc": retrieved_at,
        "input_queue": str(queue_path),
        "offset": offset,
        "missing_only": missing_only,
        "requested": int(len(queue)),
        "parsed": int(len(output)),
        "cache_hits": cache_hits,
        "directory_cache_hit": directory_cache_hit,
        "directory_sha256": directory_sha256,
        "directory_rows": len(directory_map),
        "errors": errors,
        "parse_status_counts": {
            str(k): int(v) for k, v in output["parse_status"].value_counts().items()
        }
        if not output.empty
        else {},
        "artifact": str(artifact) if artifact.exists() else None,
        "missing_data_reasons": [
            "KAP metadata does not establish Ziraat channel eligibility",
            "tax/stopaj remains investor-date dependent and is not inferred here",
            "a page's current values are not a historical metadata series",
        ],
        "promotion_allowed": False,
        "decision": "AUDIT_ONLY",
    }
    report_path = output_dir / "kap_fund_metadata_v1_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def rebuild_cached_queue(queue_path: Path, output_dir: Path) -> dict[str, Any]:
    """Rebuild one canonical all-queue artifact from immutable cached pages."""
    queue = pd.read_parquet(queue_path)
    directory_path = output_dir / "kap_fund_directory.html"
    directory_raw = directory_path.read_bytes() if directory_path.exists() else b""
    directory_map = parse_directory(directory_raw.decode("utf-8", errors="replace"))
    raw_dir = output_dir / "raw_pages"
    retrieved_at = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    missing: list[dict[str, str]] = []
    for _, record in queue.iterrows():
        code = str(record["fund_code"])
        name = str(record["fund_name"])
        url = directory_map.get(code) or fund_url(code, name)
        raw_path = raw_dir / f"{code}.html"
        if not raw_path.exists():
            missing.append({"fund_code": code, "url": url, "error": "KAP_PAGE_NOT_CACHED"})
            continue
        raw = raw_path.read_bytes()
        rows.append(
            extract_kap_metadata(
                raw.decode("utf-8", errors="replace"),
                code=code,
                name=name,
                url=url,
                retrieved_at=retrieved_at,
                raw_sha256=sha256_bytes(raw),
            )
        )
    output = pd.DataFrame(rows)
    artifact = output_dir / "kap_fund_metadata_v1.parquet"
    if not output.empty:
        output.sort_values("fund_code").to_parquet(artifact, index=False)
    report = {
        "schema_version": "kap_fund_metadata_v1",
        "generated_at_utc": retrieved_at,
        "input_queue": str(queue_path),
        "requested": int(len(queue)),
        "parsed": int(len(output)),
        "cached_missing": len(missing),
        "cache_only_rebuild": True,
        "errors": missing,
        "parse_status_counts": {str(k): int(v) for k, v in output["parse_status"].value_counts().items()} if not output.empty else {},
        "artifact": str(artifact) if artifact.exists() else None,
        "missing_data_reasons": [
            "uncached pages remain explicit and are not silently excluded",
            "KAP metadata does not establish Ziraat channel eligibility",
            "current KAP values are not a historical metadata series",
        ],
        "promotion_allowed": False,
        "decision": "AUDIT_ONLY",
    }
    (output_dir / "kap_fund_metadata_v1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=Path("data/fund_research/metrics_1y/fund_research_queue_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/kap_queue"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--rebuild-only", action="store_true")
    parser.add_argument("--missing-only", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.3)
    args = parser.parse_args()
    if args.rebuild_only:
        report = rebuild_cached_queue(args.queue, args.output_dir)
    else:
        report = backfill_queue(
            args.queue,
            args.output_dir,
            limit=args.limit,
            sleep_seconds=args.sleep_seconds,
            offset=args.offset,
            missing_only=args.missing_only,
        )
    print(json.dumps({"decision": report["decision"], "requested": report["requested"], "parsed": report["parsed"], "report": report["artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
