"""Final non-promoting validator for the LONG parent completion-v2 run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.pipeline_contracts import canonical_hash  # noqa: E402
from analysis.strategy_factory.long_69k_parent_strategy_completion_v2 import (  # noqa: E402
    DEFAULT_JSON,
    _load,
    _sha256,
)


DEFAULT_REPORT = ROOT / "analysis/reports/long_69k_parent_final_validation_20260831.json"


def run(*, save: Path = DEFAULT_REPORT) -> dict[str, Any]:
    completion = _load(DEFAULT_JSON)
    manifest = completion.get("evidence", [])
    missing = [str(item.get("path")) for item in manifest if not item.get("exists")]
    hash_mismatch: list[str] = []
    for item in manifest:
        if not item.get("exists"):
            continue
        path = str(item.get("path"))
        current = _sha256(ROOT / path)
        if current != item.get("sha256"):
            hash_mismatch.append(path)
    recon = _load(ROOT / "analysis/reports/long_69k_parent_reconstruction_20260831.json")
    parity = _load(ROOT / "analysis/reports/long_69k_parent_independent_engine_parity_20260831.json")
    actual = recon.get("actual", {})
    expected = recon.get("expected", {})
    checks = {
        "completion_report_present": bool(completion),
        "source_manifest_complete": not missing and not hash_mismatch,
        "parent_trade_parity": int(actual.get("generated_trades", -1)) == int(expected.get("trades", -2)) and abs(float(actual.get("generated_net_return_bps", 0.0)) - float(expected.get("net_return_bps", 1.0))) < 1e-6,
        "parent_reconstruction_status": recon.get("status") == "PARENT_PARITY_PASS",
        "independent_engine_parity": str(parity.get("status", "")).upper() == "PASS",
        "research_only": completion.get("research_only") is True,
        "no_shadow_bundle": completion.get("shadow_bundle_generation") is False,
        "no_live_promotion": completion.get("live_promotion") is False,
        "all_nine_research_decisions_present": len(completion.get("steps", [])) == 9,
        "walk_forward_caveat_visible": any("walk-forward" in str(item).lower() for item in completion.get("unresolved_caveats", [])),
        "completion_status": completion.get("status") == "RESEARCH_COMPLETE_KEEP_FROZEN_CORE",
    }
    output = {
        "schema_version": "long_69k_parent_final_validation_v2",
        "report": "LONG_69K_PARENT_FINAL_VALIDATION",
        "research_only": True,
        "strategy_candidate_generation": False,
        "shadow_bundle_generation": False,
        "live_promotion": False,
        "source": {"completion": str(DEFAULT_JSON.relative_to(ROOT)).replace("\\", "/"), "completion_hash": completion.get("report_hash")},
        "checks": checks,
        "missing_sources": missing,
        "hash_mismatch_sources": hash_mismatch,
        "decision": {
            "status": "RESEARCH_COMPLETE_WITH_WF_CAVEAT" if all(checks.values()) else "NON_COMPARABLE",
            "shadow_allowed": False,
            "live_eligible": False,
            "reason": "All nine research decisions and their evidence are internally consistent. The strict 4/6 parent walk-forward caveat prevents this research completion from being treated as shadow/live authorization.",
        },
    }
    output["report_hash"] = canonical_hash({**output, "report_hash": None})
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", default=str(DEFAULT_REPORT))
    args = parser.parse_args()
    output = run(save=Path(args.save))
    print(json.dumps({"status": output["decision"]["status"], "checks": output["checks"], "missing": output["missing_sources"], "hash_mismatch": output["hash_mismatch_sources"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
