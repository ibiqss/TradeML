"""Fetch valid KAP pages for TEFAS/KAP legacy-code crosswalk rows.

Only rows whose existing page lacks ``fundDetail`` are fetched.  A response is
accepted only when it contains the server-rendered fund payload; invalid old
cache files are preserved under ``invalid_pages`` before replacement.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .kap_metadata import _fetch_page
from .tefas_snapshot import sha256_bytes


SCHEMA_VERSION = "kap_url_repair_v1"


def repair(
    queue_path: Path,
    crosswalk_path: Path,
    output_dir: Path,
    *,
    sleep_seconds: float = 0.5,
    max_pages: int | None = None,
) -> dict[str, Any]:
    queue = pd.read_parquet(queue_path)
    crosswalk = pd.read_parquet(crosswalk_path)
    joined = queue.merge(crosswalk, left_on="fund_code", right_on="tefas_fund_code", how="left")
    raw_dir = output_dir / "raw_pages"
    raw_dir.mkdir(parents=True, exist_ok=True)
    invalid_dir = raw_dir / "invalid_pages"
    invalid_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    for record in joined.to_dict(orient="records"):
        code = str(record["fund_code"])
        path = raw_dir / f"{code}.html"
        raw = path.read_bytes() if path.exists() else b""
        if b"fundDetail" in raw:
            continue
        if record.get("match_status") not in {"EXACT_NAME", "FUZZY_NAME_REVIEW"} or not record.get("kap_general_url"):
            candidates.append({"fund_code": code, "status": "UNRESOLVED_CROSSWALK", "url": record.get("kap_general_url")})
            continue
        candidates.append({"fund_code": code, "fund_name": record.get("fund_name"), "url": record["kap_general_url"], "old_sha256": sha256_bytes(raw) if raw else None, "status": "PENDING"})
    # Preserve a deterministic audit row on reruns after successful repair.
    # The backup proves that the main cache file was replaced by this tool;
    # no network call is needed merely to regenerate the report.
    known_codes = {str(row["fund_code"]) for row in candidates}
    for backup in sorted(invalid_dir.glob("*.html")):
        code = backup.stem
        main_path = raw_dir / f"{code}.html"
        if code not in known_codes and main_path.exists() and b"fundDetail" in main_path.read_bytes():
            candidates.append({
                "fund_code": code,
                "status": "REPAIRED_ALREADY",
                "old_sha256": sha256_bytes(backup.read_bytes()),
                "response_sha256": sha256_bytes(main_path.read_bytes()),
                "response_bytes": main_path.stat().st_size,
            })
    pending = [row for row in candidates if row["status"] == "PENDING"]
    if max_pages is not None:
        pending = pending[: max(0, int(max_pages))]
    for row in pending:
        code = str(row["fund_code"])
        path = raw_dir / f"{code}.html"
        try:
            raw = _fetch_page(str(row["url"]), timeout=30, retries=2)
            if b"fundDetail" not in raw:
                row.update({"status": "INVALID_RESPONSE_NO_FUND_DETAIL", "response_sha256": sha256_bytes(raw), "response_bytes": len(raw)})
            else:
                if path.exists():
                    backup = invalid_dir / f"{code}.html"
                    if not backup.exists():
                        shutil.copyfile(path, backup)
                path.write_bytes(raw)
                row.update({"status": "REPAIRED", "response_sha256": sha256_bytes(raw), "response_bytes": len(raw)})
        except Exception as exc:  # keep one failed page from hiding the rest
            row.update({"status": "FETCH_ERROR", "error": f"{type(exc).__name__}: {exc}"})
        if sleep_seconds:
            time.sleep(max(0.0, sleep_seconds))
    result_frame = pd.DataFrame(candidates).sort_values("fund_code") if candidates else pd.DataFrame(columns=["fund_code", "status"])
    result_path = output_dir / "kap_url_repair_v1.parquet"
    report_path = output_dir / "kap_url_repair_v1_report.json"
    result_frame.to_parquet(result_path, index=False)
    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "queue_rows": int(len(queue)),
        "candidate_rows": int(len(candidates)),
        "attempted_rows": int(len(pending)),
        "status_counts": {str(k): int(v) for k, v in result_frame["status"].value_counts(dropna=False).to_dict().items()} if not result_frame.empty else {},
        "repaired_codes": sorted(result_frame.loc[result_frame["status"].isin(["REPAIRED", "REPAIRED_ALREADY"]), "fund_code"].astype(str).tolist()) if not result_frame.empty else [],
        "promotion_allowed": False,
        "raw_invalid_backup_dir": str(invalid_dir),
        "artifact": str(result_path),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--crosswalk", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--max-pages", type=int, default=None)
    args = parser.parse_args()
    report = repair(args.queue, args.crosswalk, args.output_dir, sleep_seconds=args.sleep, max_pages=args.max_pages)
    print(json.dumps({"attempted": report["attempted_rows"], "status_counts": report["status_counts"], "repaired": len(report["repaired_codes"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
