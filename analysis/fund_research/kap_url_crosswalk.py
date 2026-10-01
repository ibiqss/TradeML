"""Resolve TEFAS-to-KAP URLs from the cached official KAP directory.

The TEFAS ticker and KAP fund code can differ for exchange-traded funds.  This
small audit uses the exact rendered fund name first, then a conservative name
similarity score, and never overwrites a raw page.  It is useful when a valid
KAP page is present under a legacy/long BYF code rather than the TEFAS ticker.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from difflib import SequenceMatcher
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .kap_metadata import parse_directory_entries


SCHEMA_VERSION = "kap_url_crosswalk_v1"


def normalize_name(value: Any) -> str:
    text = html.unescape(str(value or "")).upper()
    text = text.replace("İ", "I").replace("Ş", "S").replace("Ğ", "G").replace("Ü", "U").replace("Ö", "O").replace("Ç", "C")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\bFONU\b", "FON", text)
    text = text.replace("ALLBATROSS", "ALLBATROS")
    return re.sub(r"[^A-Z0-9]+", " ", text).strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_crosswalk(queue_path: Path, directory_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    queue = pd.read_parquet(queue_path)
    raw = directory_path.read_text(encoding="utf-8", errors="replace")
    entries = parse_directory_entries(raw)
    exact: dict[str, list[dict[str, str]]] = {}
    for entry in entries:
        exact.setdefault(normalize_name(entry["fund_name"]), []).append(entry)
    rows: list[dict[str, Any]] = []
    for record in queue.to_dict(orient="records"):
        code = str(record["fund_code"])
        name = str(record["fund_name"])
        key = normalize_name(name)
        candidates = exact.get(key, [])
        if candidates:
            selected = sorted(candidates, key=lambda item: item["kap_code"])[0]
            status = "EXACT_NAME"
            score = 1.0
        else:
            selected = None
            score = 0.0
            # Bounded comparison avoids an accidental fuzzy match to a
            # similarly named fund.  A score below 0.96 remains unresolved.
            for entry in entries:
                candidate_score = SequenceMatcher(None, key, normalize_name(entry["fund_name"])).ratio()
                if candidate_score > score:
                    selected, score = entry, candidate_score
            # Fuzzy candidates are evidence for a human review only.  Do not
            # populate a KAP identity unless the score is very high and the
            # first issuer token agrees; generic names otherwise create false
            # crosswalks (e.g. a Fiba fund matching an Ak fund).
            tefas_tokens = key.split()
            kap_tokens = normalize_name(selected["fund_name"]).split() if selected else []
            issuer_agrees = bool(tefas_tokens and kap_tokens and tefas_tokens[:2] == kap_tokens[:2])
            status = "FUZZY_NAME_REVIEW" if selected and score >= 0.96 and issuer_agrees else "UNRESOLVED"
        rows.append(
            {
                "tefas_fund_code": code,
                "tefas_fund_name": name,
                "kap_fund_code": selected["kap_code"] if selected and status != "UNRESOLVED" else None,
                "kap_fund_name": selected["fund_name"] if selected and status != "UNRESOLVED" else None,
                "kap_general_url": selected["general_url"] if selected and status != "UNRESOLVED" else None,
                "name_match_score": round(float(score), 8) if selected else None,
                "match_status": status,
                "source_directory_sha256": _sha256(directory_path),
                "promotion_allowed": False,
            }
        )
    frame = pd.DataFrame(rows)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "queue_rows": int(len(queue)),
        "directory_entries": int(len(entries)),
        "match_status_counts": {str(k): int(v) for k, v in frame["match_status"].value_counts(dropna=False).to_dict().items()},
        "legacy_code_differences": int((frame["tefas_fund_code"] != frame["kap_fund_code"]).fillna(False).sum()),
        "promotion_allowed": False,
        "interpretation": "A name crosswalk resolves identity/URL only; it does not prove the fund is purchasable through Ziraat or reconstruct historical KAP category values.",
    }
    return frame, report


def write_outputs(queue_path: Path, directory_path: Path, output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame, report = build_crosswalk(queue_path, directory_path)
    parquet = output_dir / "fund_kap_url_crosswalk_v1.parquet"
    report_path = output_dir / "fund_kap_url_crosswalk_v1_report.json"
    manifest_path = output_dir / "fund_kap_url_crosswalk_v1_manifest.json"
    frame.to_parquet(parquet, index=False)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps({"schema_version": SCHEMA_VERSION, "artifacts": {"crosswalk": {"path": str(parquet), "sha256": _sha256(parquet)}, "report": {"path": str(report_path), "sha256": _sha256(report_path)}}}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"crosswalk": str(parquet), "report": str(report_path), "manifest": str(manifest_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(write_outputs(args.queue, args.directory, args.output_dir), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
