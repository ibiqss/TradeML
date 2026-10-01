"""Apply the first investability/comparability gate to a TEFAS snapshot.

The screen deliberately produces *candidate* labels, not a claim that a fund
is purchasable from Ziraat.  Channel eligibility, investor status, minimum
orders and valör still require KAP/Ziraat enrichment.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


RESTRICTED_NAME_MARKERS = (
    "SERBEST",
    "ÖZEL FON",
    "NITELIKLI",
    "NİTELİKLİ",
)
RETAIL_KINDS = ("YAT", "BYF")


def screen_snapshot(snapshot_path: Path, output_dir: Path) -> dict[str, Any]:
    """Write the screen table and return its audit report."""

    frame = pd.read_parquet(snapshot_path)
    required = {"kind", "fund_code", "fund_name", "price", "category_heuristic"}
    missing_columns = sorted(required.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"snapshot is missing columns: {missing_columns}")

    out = frame.copy()
    name = out["fund_name"].fillna("").astype(str).str.upper()
    out["restricted_name_marker"] = name.apply(
        lambda value: next((marker for marker in RESTRICTED_NAME_MARKERS if marker in value), None)
    )
    out["universe_bucket"] = "separate_universe"
    out.loc[out["kind"].isin(RETAIL_KINDS), "universe_bucket"] = "retail_candidate_unverified"
    restricted = out["kind"].isin(RETAIL_KINDS) & out["restricted_name_marker"].notna()
    out.loc[restricted, "universe_bucket"] = "qualified_or_restricted_candidate"
    out["channel_eligibility"] = "UNVERIFIED_ZIRAAT"
    out["history_status"] = "PENDING_NAV_HISTORY"
    out["official_category_status"] = "PENDING_KAP_ENRICHMENT"
    out["promotion_allowed"] = False
    out["screen_schema_version"] = "investability_screen_v1"

    output_dir.mkdir(parents=True, exist_ok=True)
    artifact = output_dir / "investability_screen_v1.parquet"
    out = out.sort_values(["universe_bucket", "kind", "fund_code"], na_position="last")
    out.to_parquet(artifact, index=False)

    report = {
        "schema_version": "investability_screen_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_snapshot": str(snapshot_path),
        "rows": int(len(out)),
        "by_kind": {str(k): int(v) for k, v in out.groupby("kind").size().items()},
        "by_universe_bucket": {
            str(k): int(v) for k, v in out.groupby("universe_bucket").size().items()
        },
        "retail_candidate_categories": {
            f"{kind}:{category}": int(count)
            for (kind, category), count in out[
                out["universe_bucket"] == "retail_candidate_unverified"
            ].groupby(["kind", "category_heuristic"]).size().items()
        },
        "restricted_marker_counts": {
            str(k): int(v)
            for k, v in out["restricted_name_marker"].fillna("NONE").value_counts().items()
        },
        "missing_data_reasons": [
            "TEFAS visibility is not proof of Ziraat channel eligibility",
            "qualified-investor status is inferred only as a name flag pending KAP verification",
            "fund history is not yet backfilled; no performance ranking is allowed",
            "official category, fees, tax and valör are not yet enriched",
        ],
        "promotion_allowed": False,
        "decision": "AUDIT_ONLY",
        "artifact": str(artifact),
    }
    report_path = output_dir / "investability_screen_v1_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=Path("data/fund_research/fund_snapshot_v1.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/fund_research"))
    args = parser.parse_args()
    report = screen_snapshot(args.snapshot, args.output_dir)
    print(json.dumps({"decision": report["decision"], "rows": report["rows"], "report": report["artifact"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
