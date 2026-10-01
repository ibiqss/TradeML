"""Conservative, cache-first access to KAP's public web pages.

This is intentionally a small-pilot adapter, not a replacement for KAP's
contracted data-distribution API.  It has no concurrency, persists every
response, and enforces both a delay and a hard network-request budget.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BASE_URL = "https://www.kap.org.tr"
COMPANY_INDEX_URL = f"{BASE_URL}/tr/bist-sirketler"
DISCLOSURE_SEARCH_URL = f"{BASE_URL}/tr/bildirim-sorgu-sonuc"
DISCLOSURE_URL = f"{BASE_URL}/tr/Bildirim"

_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,12}$")
_MEMBER_RE = re.compile(
    r'\\"mkkMemberOid\\":\\"([^\\"]+)\\",'
    r'\\"kapMemberTitle\\":\\"([^\\"]+)\\",'
    r'\\"relatedMemberTitle\\":\\"[^\\"]*\\",'
    r'\\"stockCode\\":\\"([^\\"]+)\\"'
)
_NEXT_CHUNK_RE = re.compile(
    r'self\.__next_f\.push\(\[1,("(?:\\.|[^"\\])*")\]\)</script>'
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stable_json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")


def normalize_symbol(symbol: str) -> str:
    value = symbol.strip().upper()
    if value.endswith(".IS"):
        value = value[:-3]
    if value.endswith(".E"):
        value = value[:-2]
    if not _SYMBOL_RE.fullmatch(value):
        raise ValueError(f"invalid BIST symbol: {symbol!r}")
    return value


@dataclass(frozen=True)
class FetchResult:
    url: str
    path: Path
    content: bytes
    sha256: str
    fetched_at_utc: str
    cache_hit: bool


@dataclass(frozen=True)
class KapDisclosureSummary:
    publish_date_local: str
    disclosure_index: int
    stock_code: str | None
    related_stocks: str | None
    company_title: str
    title: str
    disclosure_class: str
    summary: str | None
    is_changed: bool | None
    is_late: bool
    attachment_count: int

    @property
    def source_url(self) -> str:
        return f"{DISCLOSURE_URL}/{self.disclosure_index}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KapPublicClient:
    """Low-volume KAP public-page client with persistent cache and request cap."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        min_interval_seconds: float = 10.0,
        max_network_requests: int = 25,
        timeout_seconds: float = 45.0,
        user_agent: str | None = None,
    ) -> None:
        if min_interval_seconds < 5.0:
            raise ValueError("KAP public pilot requires at least 5 seconds between requests")
        if not 1 <= max_network_requests <= 100:
            raise ValueError("max_network_requests must be between 1 and 100")
        self.cache_dir = Path(cache_dir)
        self.min_interval_seconds = float(min_interval_seconds)
        self.max_network_requests = int(max_network_requests)
        self.timeout_seconds = float(timeout_seconds)
        self.user_agent = user_agent or os.getenv(
            "KAP_PUBLIC_USER_AGENT",
            "TradeBOTU-Research/0.1 (personal, cache-first KAP research)",
        )
        self._last_request_monotonic: float | None = None
        self.network_requests = 0

    def _fetch(self, url: str, relative_path: Path) -> FetchResult:
        path = self.cache_dir / relative_path
        metadata_path = path.with_suffix(path.suffix + ".meta.json")
        if path.exists() and metadata_path.exists():
            content = path.read_bytes()
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            digest = _sha256(content)
            if metadata.get("sha256") != digest:
                raise ValueError(f"cached KAP hash mismatch: {path}")
            return FetchResult(
                url=url,
                path=path,
                content=content,
                sha256=digest,
                fetched_at_utc=str(metadata["fetched_at_utc"]),
                cache_hit=True,
            )

        if self.network_requests >= self.max_network_requests:
            raise RuntimeError("KAP public network-request budget exhausted")
        if self._last_request_monotonic is not None:
            elapsed = time.monotonic() - self._last_request_monotonic
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)

        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept-Language": "tr-TR,tr;q=0.9",
                "Accept": "text/html,application/xhtml+xml",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                content = response.read()
                status = int(response.status)
                content_type = response.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"KAP request failed with HTTP {exc.code}: {url}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"KAP request failed: {url}: {exc.reason}") from exc
        finally:
            self._last_request_monotonic = time.monotonic()
            self.network_requests += 1

        if status != 200 or "text/html" not in content_type.lower():
            raise RuntimeError(f"unexpected KAP response ({status}, {content_type}): {url}")

        fetched_at = datetime.now(timezone.utc).isoformat()
        digest = _sha256(content)
        metadata = {
            "schema_version": "kap_public_cache_v1",
            "url": url,
            "fetched_at_utc": fetched_at,
            "sha256": digest,
            "byte_count": len(content),
            "content_type": content_type,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".part")
        temp_metadata_path = metadata_path.with_suffix(metadata_path.suffix + ".part")
        temp_path.write_bytes(content)
        temp_metadata_path.write_bytes(_stable_json_bytes(metadata))
        temp_path.replace(path)
        temp_metadata_path.replace(metadata_path)
        return FetchResult(url, path, content, digest, fetched_at, False)

    def fetch_company_index(self) -> FetchResult:
        return self._fetch(COMPANY_INDEX_URL, Path("company_index.html"))

    def member_map(self) -> dict[str, dict[str, str]]:
        result = self.fetch_company_index()
        text = result.content.decode("utf-8", errors="replace")
        members: dict[str, dict[str, str]] = {}
        for oid, company_title, stock_codes in _MEMBER_RE.findall(text):
            for raw_symbol in stock_codes.split(","):
                try:
                    symbol = normalize_symbol(raw_symbol)
                except ValueError:
                    continue
                members[symbol] = {"member_oid": oid, "company_title": company_title}
        if not members:
            raise ValueError("KAP company index contained no parseable BIST members")
        return members

    def fetch_disclosure_search(self, symbol: str) -> tuple[FetchResult, list[KapDisclosureSummary]]:
        normalized = normalize_symbol(symbol)
        member = self.member_map().get(normalized)
        if member is None:
            raise KeyError(f"symbol not found in KAP company index: {normalized}")
        query = urllib.parse.urlencode({"member": member["member_oid"]})
        url = f"{DISCLOSURE_SEARCH_URL}?{query}"
        result = self._fetch(url, Path("search") / f"{normalized}.html")
        disclosures = parse_disclosure_search(result.content.decode("utf-8", errors="replace"))
        return result, disclosures

    def fetch_disclosure_document(self, disclosure_index: int) -> FetchResult:
        if int(disclosure_index) <= 0:
            raise ValueError("disclosure_index must be positive")
        url = f"{DISCLOSURE_URL}/{int(disclosure_index)}"
        return self._fetch(url, Path("documents") / f"{int(disclosure_index)}.html")


def _next_data_chunks(html: str) -> list[str]:
    chunks: list[str] = []
    for match in _NEXT_CHUNK_RE.finditer(html):
        try:
            chunks.append(json.loads(match.group(1)))
        except json.JSONDecodeError:
            continue
    return chunks


def parse_disclosure_search(html: str) -> list[KapDisclosureSummary]:
    """Parse disclosure summaries from the public Next.js result page."""

    for chunk in _next_data_chunks(html):
        marker_position = chunk.find('"data":[')
        if marker_position < 0:
            continue
        try:
            raw_items, _ = json.JSONDecoder().raw_decode(chunk[marker_position + 7 :])
        except json.JSONDecodeError:
            continue
        if not isinstance(raw_items, list):
            continue
        parsed: list[KapDisclosureSummary] = []
        for item in raw_items:
            basic = item.get("disclosureBasic") if isinstance(item, dict) else None
            if not isinstance(basic, dict) or not basic.get("disclosureIndex"):
                continue
            parsed.append(
                KapDisclosureSummary(
                    publish_date_local=str(basic.get("publishDate", "")),
                    disclosure_index=int(basic["disclosureIndex"]),
                    stock_code=basic.get("stockCode"),
                    related_stocks=basic.get("relatedStocks"),
                    company_title=str(basic.get("companyTitle", "")),
                    title=str(basic.get("title", "")),
                    disclosure_class=str(basic.get("disclosureClass", "")),
                    summary=basic.get("summary"),
                    is_changed=basic.get("isChanged"),
                    is_late=bool(basic.get("isLate", False)),
                    attachment_count=int(basic.get("attachmentCount") or 0),
                )
            )
        if parsed:
            return parsed
    return []


_EVENT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("trading_status", ("devre kesici", "işlem sırası", "islem sirasi", "işleme ara")),
    ("financial_results", ("finansal rapor", "finansal tablo", "faaliyet raporu")),
    ("guidance", ("geleceğe dönük", "gelecege donuk", "beklenti", "öngörü", "ongoru")),
    ("contract_tender", ("yeni iş ilişkisi", "yeni is iliskisi", "ihale", "sözleşme", "sozlesme")),
    ("buyback", ("geri alım", "geri alim", "geri alınan pay", "geri alinan pay")),
    ("dividend", ("kar payı", "kâr payı", "temettü", "temettu")),
    ("capital_action", ("sermaye artır", "sermaye artir", "sermaye azalt", "bedelli", "bedelsiz", "rüçhan")),
    ("investment_capacity", ("yatırım", "yatirim", "kapasite art", "tesis")),
    ("insider_share_transaction", ("pay alım satım", "pay alim satim", "ortak pay")),
    ("financing_rating", ("kredi derecelend", "kredi sözleş", "borçlanma", "finansman")),
    ("regulatory_legal", ("dava", "ceza", "spk tedbir", "regülasyon", "regulasyon")),
    ("spk_bulletin", ("spk bülteni", "spk bulteni")),
)


def classify_event_type(title: str, summary: str | None, disclosure_class: str = "") -> str:
    text = f"{title} {summary or ''}".casefold()
    if disclosure_class.upper() == "FR":
        return "financial_results"
    for event_type, keywords in _EVENT_KEYWORDS:
        if any(keyword in text for keyword in keywords):
            return event_type
    return "other_material_event"

