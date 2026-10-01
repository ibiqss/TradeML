"""Audit KAP raw-page cache coverage without making network requests."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def audit_cache(queue_path: Path, raw_dir: Path, output_path: Path) -> dict:
    queue = pd.read_parquet(queue_path)
    codes = set(queue["fund_code"].astype(str))
    cached = {path.stem for path in raw_dir.glob("*.html")} if raw_dir.exists() else set()
    covered = codes & cached
    report = {
        "schema_version": "kap_cache_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "queue": str(queue_path),
        "raw_dir": str(raw_dir),
        "requested_funds": len(codes),
        "cached_funds": len(covered),
        "missing_funds": len(codes - cached),
        "coverage_ratio": len(covered) / max(1, len(codes)),
        "missing_codes": sorted(codes - cached),
        "decision": "AUDIT_ONLY",
        "promotion_allowed": False,
        "note": "Presence of a raw page is cache coverage only; page parse quality and point-in-time terms still require validation.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=Path("data/fund_research/master_panel_5y/fund_retail_panel_v1.parquet"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/fund_research/kap_retail_5y/raw_pages"))
    parser.add_argument("--output", type=Path, default=Path("data/fund_research/kap_retail_5y/kap_cache_audit_v1.json"))
    args = parser.parse_args()
    report = audit_cache(args.queue, args.raw_dir, args.output)
    print(json.dumps({k: report[k] for k in ("decision", "requested_funds", "cached_funds", "missing_funds", "coverage_ratio")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
