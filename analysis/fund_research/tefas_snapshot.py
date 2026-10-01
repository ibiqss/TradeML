"""Create a point-in-time TEFAS fund-universe snapshot.

The TEFAS web API is public but not formally documented.  This module keeps
the request body, raw response, hashes and canonical output together so a
future endpoint or schema change cannot silently rewrite research history.
It does not infer that a fund is purchasable through Ziraat; channel-specific
eligibility is a later enrichment step.

Example::

    python -m analysis.fund_research.tefas_snapshot \
        --as-of 2026-08-07 --output-dir data/fund_research

Use ``--dry-run`` to inspect the request plan without making network calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:  # pandas/pyarrow are project dependencies, but keep dry-run lightweight.
    import pandas as pd
except ImportError:  # pragma: no cover - exercised only in a minimal runtime.
    pd = None  # type: ignore[assignment]


INFO_URL = "https://www.tefas.gov.tr/api/funds/fonGnlBlgSiraliGetir"
BREAKDOWN_URL = "https://www.tefas.gov.tr/api/funds/dagilimSiraliGetirT"
FUND_KINDS = ("YAT", "EMK", "BYF", "GYF", "GSYF")
MAX_DAYS_PER_REQUEST = 28
DEFAULT_USER_AGENT = "TradeBOTU/fund-research-v1"

INFO_FIELDS = {
    "fonKodu": "fund_code",
    "fonUnvan": "fund_name",
    "tarih": "date",
    "fiyat": "price",
    "tedPaySayisi": "shares_outstanding",
    "kisiSayisi": "investor_count",
    "portfoyBuyukluk": "portfolio_size",
    "borsaBultenFiyat": "exchange_bulletin_price",
}

# The API returns short portfolio keys.  Keep the translation here so a
# breakdown snapshot can be joined to the same canonical fund key later.
BREAKDOWN_FIELDS = {
    "fonKodu": "fund_code",
    "fonUnvan": "fund_name",
    "tarih": "date",
    "hs": "stock_pct",
    "dt": "government_bond_pct",
    "hb": "treasury_bill_pct",
    "fb": "financing_bill_pct",
    "ost": "private_sector_bond_pct",
    "bb": "bank_bill_pct",
    "vdm": "asset_backed_securities_pct",
    "eut": "eurobond_pct",
    "kibd": "government_external_debt_pct",
    "osdb": "private_sector_external_debt_pct",
    "kba": "fx_government_internal_debt_pct",
    "dot": "fx_payable_bill_pct",
    "db": "fx_payable_bond_pct",
    "tpp": "takasbank_money_market_pct",
    "bpp": "bist_money_market_pct",
    "btaa": "bist_committed_buy_pct",
    "btas": "bist_committed_sell_pct",
    "r": "repo_pct",
    "tr": "reverse_repo_pct",
    "vm": "term_deposit_pct",
    "vmtl": "deposit_tl_pct",
    "vmd": "deposit_fx_pct",
    "vmau": "deposit_gold_pct",
    "kh": "participation_account_pct",
    "khtl": "participation_account_tl_pct",
    "khd": "participation_account_fx_pct",
    "khau": "participation_account_gold_pct",
    "kks": "government_lease_certificate_pct",
    "kkstl": "government_lease_certificate_tl_pct",
    "kksd": "government_lease_certificate_fx_pct",
    "kksyd": "government_foreign_lease_certificate_pct",
    "osks": "private_sector_lease_certificate_pct",
    "oksyd": "private_sector_foreign_lease_certificate_pct",
    "km": "precious_metals_pct",
    "kmbyf": "precious_metals_etf_pct",
    "kmkba": "precious_metals_government_debt_pct",
    "kmkks": "precious_metals_lease_certificate_pct",
    "ymk": "foreign_security_pct",
    "yba": "foreign_debt_security_pct",
    "ybkb": "foreign_government_debt_pct",
    "ybosb": "foreign_private_sector_debt_pct",
    "yhs": "foreign_stock_pct",
    "ybyf": "foreign_etf_pct",
    "fkb": "fund_participation_certificate_pct",
    "yyf": "investment_fund_pct",
    "byf": "etf_pct",
    "gykb": "real_estate_fund_pct",
    "gyy": "real_estate_investment_pct",
    "gsykb": "venture_capital_fund_pct",
    "gsyy": "venture_capital_investment_pct",
    "t": "derivative_pct",
    "vint": "futures_cash_collateral_pct",
    "gas": "real_estate_certificate_pct",
    "d": "other_pct",
}

REQUIRED_INFO_FIELDS = ("date", "fund_code", "fund_name", "price")

HEADER = {
    "Accept": "*/*",
    "Content-Type": "application/json",
    "Origin": "https://www.tefas.gov.tr",
    "Referer": "https://www.tefas.gov.tr/tr/fon-verileri",
    "User-Agent": DEFAULT_USER_AGENT,
}


@dataclass(frozen=True)
class RequestPlan:
    kind: str
    start: str
    end: str
    columns: str
    url: str


def sha256_bytes(payload: bytes) -> str:
    """Return a stable SHA-256 hex digest for an artifact or response."""

    return hashlib.sha256(payload).hexdigest()


def build_payload(start: date, end: date, kind: str) -> dict[str, Any]:
    """Build the exact case-sensitive body expected by the current API."""

    if kind not in FUND_KINDS:
        raise ValueError(f"unsupported TEFAS kind: {kind!r}")
    # Do not collapse keys by case: the endpoint currently distinguishes
    # ``sfonTurKod`` and ``sFonTurKod``.
    return {
        "fonTipi": kind,
        "fonKodu": None,
        "aramaMetni": None,
        "fonTurKod": None,
        "fonGrubu": None,
        "sfonTurKod": None,
        "fonTurAciklama": None,
        "kurucuKod": None,
        "basTarih": start.strftime("%Y%m%d"),
        "bitTarih": end.strftime("%Y%m%d"),
        "basSira": 1,
        "bitSira": 100000,
        "dil": "TR",
        "sFonTurKod": "",
        "fonKod": "",
        "fonGrup": "",
        "fonUnvanTip": "",
    }


def split_date_range(start: date, end: date, max_days: int = MAX_DAYS_PER_REQUEST) -> list[tuple[date, date]]:
    """Split an inclusive interval into endpoint-safe chunks."""

    if start > end:
        raise ValueError("start date cannot be after end date")
    chunks: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(end, date.fromordinal(cursor.toordinal() + max_days - 1))
        chunks.append((cursor, chunk_end))
        cursor = date.fromordinal(chunk_end.toordinal() + 1)
    return chunks


def request_plan(as_of: date, kinds: Iterable[str], include_breakdown: bool) -> list[RequestPlan]:
    """Return a deterministic list of requests for dry-run/audit output."""

    plans: list[RequestPlan] = []
    for kind in kinds:
        plans.append(RequestPlan(kind, as_of.isoformat(), as_of.isoformat(), "info", INFO_URL))
        if include_breakdown:
            plans.append(RequestPlan(kind, as_of.isoformat(), as_of.isoformat(), "breakdown", BREAKDOWN_URL))
    return plans


def _fetch_json(url: str, payload: dict[str, Any], timeout: int, retries: int = 3) -> tuple[bytes, dict[str, Any]]:
    """POST JSON with bounded retries and return raw bytes plus decoded data."""

    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            request = Request(url, data=encoded, headers=HEADER, method="POST")
            with urlopen(request, timeout=timeout) as response:
                raw = response.read()
            decoded = json.loads(raw.decode("utf-8"))
            if not isinstance(decoded, dict):
                raise ValueError("TEFAS response is not a JSON object")
            return raw, decoded
        except (HTTPError, URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            if attempt >= retries:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"TEFAS request failed after {retries + 1} attempts: {last_error}")


def _canonical_rows(
    result_list: list[dict[str, Any]],
    *,
    kind: str,
    source_url: str,
    retrieved_at: str,
    raw_sha256: str,
    fields: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in result_list:
        row: dict[str, Any] = {
            "schema_version": "fund_snapshot_v1",
            "kind": kind,
            "source": "TEFAS",
            "source_url": source_url,
            "retrieved_at_utc": retrieved_at,
            "source_response_sha256": raw_sha256,
            "category_as_of_date": None,
            "metadata_effective_from": None,
            "metadata_effective_to": None,
            "access_scope": {
                "YAT": "public_tefas_candidate",
                "BYF": "exchange_traded_candidate",
                "EMK": "bes_separate_universe",
                "GYF": "alternative_eligibility_unknown",
                "GSYF": "alternative_eligibility_unknown",
            }.get(kind, "unknown"),
        }
        for short_key, canonical_key in fields.items():
            value = raw.get(short_key)
            if canonical_key.endswith("_pct") and value is None:
                value = 0.0
            row[canonical_key] = value
        missing = [field for field in REQUIRED_INFO_FIELDS if row.get(field) in (None, "")]
        row["required_fields_missing"] = missing
        rows.append(row)
    return rows


def classify_name(name: str | None) -> tuple[str, str]:
    """Apply a deliberately conservative first-pass name taxonomy.

    This is not a substitute for KAP's official fund type.  The output is
    labeled as a heuristic so it cannot silently become a research label.
    """

    normalized = (name or "").upper()
    rules = (
        ("money_market", ("PARA PİYASASI", "PARA PIYASASI", "PPF")),
        ("precious_metals", ("ALTIN", "GÜMÜŞ", "GOLD", "KIYMETLİ MADEN", "KIYMETLI MADEN")),
        ("eurobond_foreign_debt", ("EUROBOND", "EURO BOND", "YABANCI BORÇ", "YABANCI BORC")),
        ("short_term_debt", ("KISA VADELİ BORÇ", "KISA VADELI BORC", "KISA VADELİ", "KISA VADELI")),
        ("debt", ("BORÇLANMA", "BORCLANMA", "TAHVİL", "TAHVIL", "BONO")),
        ("foreign_equity", ("YABANCI", "GLOBAL", "AMERİKAN", "AMERIKAN", "ABD", "NASDAQ", "DÜNYA", "DUNYA")),
        ("participation", ("KATILIM", "KATILMA")),
        ("equity", ("HİSSE", "HISSE", "BIST", "ENDEKS")),
        ("mixed_variable", ("DEĞİŞKEN", "DEGISKEN", "KARMA", "DENGELİ", "DENGELI", "FON SEPETİ", "FON SEPETI")),
        ("real_estate", ("GAYRİMENKUL", "GAYRIMENKUL")),
        ("venture_capital", ("GİRİŞİM", "GIRISIM")),
    )
    for category, keywords in rules:
        if any(keyword in normalized for keyword in keywords):
            return category, "name_heuristic_v1"
    return "unclassified", "name_heuristic_v1"


def _git_metadata(root: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        metadata["commit"] = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(root), "status", "--short"], text=True, stderr=subprocess.DEVNULL
        )
        metadata["dirty"] = bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return metadata


def write_snapshot(
    *,
    as_of: date,
    output_dir: Path,
    kinds: tuple[str, ...],
    include_breakdown: bool = False,
    timeout: int = 30,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fetch/cache a snapshot and return its deterministic audit summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "raw" / as_of.isoformat()
    cache_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    plans = request_plan(as_of, kinds, include_breakdown)
    report: dict[str, Any] = {
        "schema_version": "fund_snapshot_v1",
        "generated_at_utc": retrieved_at,
        "as_of_date": as_of.isoformat(),
        "parameters": {"kinds": list(kinds), "include_breakdown": include_breakdown},
        "source_hierarchy": {
            "tefas": "NAV, daily fund universe and portfolio breakdown",
            "kap": "fund information form, prospectus, risk, fees and valör enrichment (next step)",
            "ziraat": "channel eligibility, cutoff and execution valör enrichment (next step)",
        },
        "git": _git_metadata(Path(__file__).resolve().parents[2]),
        "dry_run": dry_run,
        "requests": [plan.__dict__ for plan in plans],
        "errors": [],
        "coverage": {},
    }
    if dry_run:
        report_path = output_dir / "fund_snapshot_v1_dry_run.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    canonical_rows: list[dict[str, Any]] = []
    breakdown_rows: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    for plan in plans:
        cache_name = f"{plan.kind}_{plan.columns}_{plan.start}_{plan.end}.json"
        cache_path = cache_dir / cache_name
        try:
            if cache_path.exists():
                raw = cache_path.read_bytes()
                decoded = json.loads(raw.decode("utf-8"))
                cache_hit = True
            else:
                payload = build_payload(as_of, as_of, plan.kind)
                raw, decoded = _fetch_json(plan.url, payload, timeout)
                cache_path.write_bytes(raw)
                cache_hit = False
            raw_hash = sha256_bytes(raw)
            if decoded.get("errorCode") or decoded.get("errorMessage"):
                message = decoded.get("errorMessage") or decoded.get("errorCode")
                if "veri bulunamadı" not in str(message).lower() and "out of bounds" not in str(message).lower():
                    raise RuntimeError(str(message))
            rows = decoded.get("resultList") or []
            fields = INFO_FIELDS if plan.columns == "info" else BREAKDOWN_FIELDS
            normalized = _canonical_rows(
                rows,
                kind=plan.kind,
                source_url=plan.url,
                retrieved_at=retrieved_at,
                raw_sha256=raw_hash,
                fields=fields,
            )
            if plan.columns == "info":
                for row in normalized:
                    category, method = classify_name(row.get("fund_name"))
                    row["category_heuristic"] = category
                    row["category_method"] = method
                canonical_rows.extend(normalized)
            else:
                breakdown_rows.extend(normalized)
            coverage[f"{plan.kind}:{plan.columns}"] = {
                "cache_hit": cache_hit,
                "raw_sha256": raw_hash,
                "rows": len(rows),
                "required_complete_rows": sum(not r.get("required_fields_missing") for r in normalized),
                "required_fields_scope": list(REQUIRED_INFO_FIELDS) if plan.columns == "info" else [
                    "date",
                    "fund_code",
                    "fund_name",
                ],
                "verification_scope": "fund_identity_and_price" if plan.columns == "info" else "fund_identity_only",
            }
        except Exception as exc:  # report each source failure without losing other kinds.
            report["errors"].append({"kind": plan.kind, "columns": plan.columns, "error": str(exc)})
            coverage[f"{plan.kind}:{plan.columns}"] = {"rows": 0, "error": str(exc)}

    if pd is not None and canonical_rows:
        frame = pd.DataFrame(canonical_rows).drop_duplicates(subset=["kind", "date", "fund_code"], keep="last")
        frame = frame.sort_values(["kind", "date", "fund_code"], na_position="last")
        parquet_path = output_dir / "fund_snapshot_v1.parquet"
        frame.to_parquet(parquet_path, index=False)
        report["canonical_artifact"] = str(parquet_path)
        report["canonical_rows"] = int(len(frame))
        report["universe_counts"] = {
            "by_kind": {str(k): int(v) for k, v in frame.groupby("kind").size().items()},
            "by_heuristic_category": {
                f"{kind}:{category}": int(count)
                for (kind, category), count in frame.groupby(["kind", "category_heuristic"]).size().items()
            },
            "unclassified_rows": int((frame["category_heuristic"] == "unclassified").sum()),
        }
    else:
        report["canonical_artifact"] = None
        report["canonical_rows"] = 0

    if pd is not None and breakdown_rows:
        breakdown_frame = pd.DataFrame(breakdown_rows).drop_duplicates(
            subset=["kind", "date", "fund_code"], keep="last"
        )
        breakdown_frame = breakdown_frame.sort_values(["kind", "date", "fund_code"], na_position="last")
        breakdown_path = output_dir / "fund_breakdown_v1.parquet"
        breakdown_frame.to_parquet(breakdown_path, index=False)
        report["breakdown_artifact"] = str(breakdown_path)
        report["breakdown_rows"] = int(len(breakdown_frame))
    else:
        report["breakdown_artifact"] = None
        report["breakdown_rows"] = 0

    report["coverage"] = coverage
    # The price/identity verification gate is defined on info responses only.
    # Breakdown rows do not contain a price by design and must not dilute the
    # coverage statistic or create a false data-quality failure.
    info_items = [item for key, item in coverage.items() if key.endswith(":info")]
    report["verification_rate"] = (
        sum(item.get("required_complete_rows", 0) for item in info_items)
        / max(1, sum(item.get("rows", 0) for item in info_items))
    )
    report["promotion_allowed"] = False
    report["decision"] = "AUDIT_ONLY"
    report["missing_data_reasons"] = [
        "KAP risk/fee/valör metadata not enriched",
        "Ziraat channel eligibility and cutoff/settlement not enriched",
        "TEFAS API membership is not proof of purchasability",
    ]
    manifest = {
        "schema_version": "fund_snapshot_v1_manifest",
        "generated_at_utc": retrieved_at,
        "files": {},
    }
    for artifact in (output_dir / "fund_snapshot_v1.parquet", output_dir / "fund_breakdown_v1.parquet"):
        if artifact.exists():
            manifest["files"][artifact.name] = {
                "sha256": sha256_bytes(artifact.read_bytes()),
                "bytes": artifact.stat().st_size,
            }
    for cache_path in sorted(cache_dir.glob("*.json")):
        manifest["files"][str(cache_path.relative_to(output_dir))] = {
            "sha256": sha256_bytes(cache_path.read_bytes()),
            "bytes": cache_path.stat().st_size,
        }
    manifest_path = output_dir / "fund_snapshot_v1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    report["manifest"] = str(manifest_path)
    report_path = output_dir / "fund_snapshot_v1_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", default=date.today().isoformat(), help="Snapshot date YYYY-MM-DD")
    parser.add_argument(
        "--kinds",
        nargs="+",
        default=list(FUND_KINDS),
        choices=FUND_KINDS,
        help="TEFAS fund kinds to fetch (default: all public endpoint kinds)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research"))
    parser.add_argument("--include-breakdown", action="store_true")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        as_of = date.fromisoformat(args.as_of)
    except ValueError:
        print(f"Invalid --as-of date: {args.as_of}", file=sys.stderr)
        return 2
    report = write_snapshot(
        as_of=as_of,
        output_dir=args.output_dir,
        kinds=tuple(args.kinds),
        include_breakdown=args.include_breakdown,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )
    print(json.dumps({"decision": report.get("decision", "DRY_RUN"), "report": report.get("manifest") or str(args.output_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
