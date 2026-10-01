"""Parallel, cache-only KAP metadata rebuild for the complete queue."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .kap_metadata import extract_kap_metadata, fund_url, parse_directory
from .tefas_snapshot import sha256_bytes


def _parse_one(item: tuple[str, str, str, str]) -> dict:
    code, name, url, raw_path = item
    raw = Path(raw_path).read_bytes()
    return extract_kap_metadata(
        raw.decode("utf-8", errors="replace"),
        code=code,
        name=name,
        url=url,
        retrieved_at="cache_rebuild",
        raw_sha256=sha256_bytes(raw),
    )


def rebuild(queue_path: Path, output_dir: Path, *, workers: int = 8) -> dict:
    queue = pd.read_parquet(queue_path)
    directory_path = output_dir / "kap_fund_directory.html"
    directory_raw = directory_path.read_bytes()
    directory_map = parse_directory(directory_raw.decode("utf-8", errors="replace"))
    raw_dir = output_dir / "raw_pages"
    items = []
    missing = []
    for _, record in queue.iterrows():
        code = str(record["fund_code"])
        name = str(record["fund_name"])
        url = directory_map.get(code) or fund_url(code, name)
        path = raw_dir / f"{code}.html"
        if path.exists():
            items.append((code, name, url, str(path)))
        else:
            missing.append(code)
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(_parse_one, items))
    output = pd.DataFrame(rows).sort_values("fund_code") if rows else pd.DataFrame()
    artifact = output_dir / "kap_fund_metadata_v1.parquet"
    if not output.empty:
        output.to_parquet(artifact, index=False)
    report = {
        "schema_version": "kap_fund_metadata_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_queue": str(queue_path),
        "cache_only_parallel_rebuild": True,
        "workers": workers,
        "requested": int(len(queue)),
        "parsed": int(len(output)),
        "missing_cache": len(missing),
        "missing_codes": sorted(missing),
        "parse_status_counts": {str(k): int(v) for k, v in output["parse_status"].value_counts().items()} if not output.empty else {},
        "artifact": str(artifact) if artifact.exists() else None,
        "decision": "AUDIT_ONLY",
        "promotion_allowed": False,
        "missing_data_reasons": [
            "current-page KAP values are not historical metadata series",
            "KAP does not establish Ziraat mobile/internet eligibility",
            "tax treatment remains investor/date/class dependent",
        ],
    }
    (output_dir / "kap_fund_metadata_v1_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, default=Path("data/fund_research/master_panel_5y/fund_retail_panel_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research/kap_retail_5y"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    report = rebuild(args.queue, args.output_dir, workers=args.workers)
    print(json.dumps({"decision": report["decision"], "requested": report["requested"], "parsed": report["parsed"], "missing_cache": report["missing_cache"], "artifact": report["artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
