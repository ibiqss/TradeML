"""Rebuild the read-only four-sleeve readiness snapshots from the registry."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from live_trading.core.shadow_bundle import validate_shadow_registry  # noqa: E402
from analysis.pipeline_contracts import write_json_atomic  # noqa: E402


REGISTRY = ROOT / "analysis" / "reports" / "shadow_paper_candidate_registry.json"
AUDIT = ROOT / "analysis" / "reports" / "shadow_paper_four_sleeve_readiness.json"
RUNTIME = ROOT / "analysis" / "reports" / "shadow_paper_runtime_readiness.json"
CONTEXT_AUDIT = ROOT / "analysis" / "reports" / "live_research_context_audit_2026_report.json"


def refresh() -> tuple[dict[str, Any], dict[str, Any]]:
    entries = validate_shadow_registry(REGISTRY)
    now = datetime.now(timezone.utc).isoformat()
    audits: dict[str, Any] = {}
    for entry in entries:
        candidate = entry["registry"]
        bundle = entry["bundle"]
        profile = bundle["execution_profile"]
        audits[str(candidate["sleeve"])] = {
            "sleeve": candidate["sleeve"],
            "candidate_id": candidate["candidate_id"],
            "candidate_version": candidate["candidate_version"],
            "component": bundle["component"],
            "bundle": entry["bundle_path"],
            "bundle_id": bundle["bundle_id"],
            "run_id": bundle["run_id"],
            "timeframe": bundle["timeframe"],
            "execution_profile_id": profile["profile_id"],
            "horizon_bars": profile["horizon_bars"],
            "validation_status": bundle["validation_status"],
            "live_eligibility": bundle["live_eligibility"],
            "contract_pass": True,
            "paper_lifecycle": {
                "closed_candle_next_open": True,
                "entry_latency_bars": profile.get("entry_latency_bars", 0),
                "exit_index_rule": profile["exit_index_rule"],
                "shadow_only": bundle.get("live_execution_enabled") is False,
            },
        }
    audit = {
        "schema_version": "shadow_paper_four_sleeve_readiness_v3",
        "generated_at": now,
        "research_only": True,
        "live_promotion": False,
        "execution_allowed": False,
        "shadow_observation_allowed": True,
        "active_candidate_count": len(entries),
        "missing_sleeves": [],
        "audits": audits,
        "decision": "SHADOW_READY_ALL_FOUR",
        "notes": [
            "Readiness means bundle/profile/lifecycle contract, not profitability or live eligibility.",
            "Pipeline freeze and context freshness remain independent runtime gates.",
            "Validation caveats remain in the registry and are not promoted by this report.",
        ],
    }
    registry_payload = json.loads(REGISTRY.read_text(encoding="utf-8"))
    context_payload: dict[str, Any] = {}
    if CONTEXT_AUDIT.exists():
        try:
            value = json.loads(CONTEXT_AUDIT.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                context_payload = value
        except Exception:
            context_payload = {}
    context_summary = context_payload.get("summary") or {}
    if context_summary.get("shadow_all_context_contracts_available") is True:
        if context_summary.get("shadow_runtime_bootstrap_required"):
            context_gate = "RUNTIME_STREAM_BOOTSTRAP_REQUIRED"
        else:
            context_gate = "PASS"
    else:
        context_gate = "BLOCKED_UNTIL_FRESH_CONTEXT_AUDIT"
    runtime = {
        "schema_version": "shadow_paper_runtime_readiness_v3",
        "generated_at": now,
        "decision": "BLOCKED_BY_PIPELINE_DEBUG_FREEZE",
        "bot_started": False,
        "live_orders_enabled": False,
        "primary_strategy": "no_trade",
        "adapter": "regime_shadow_candidates",
        "registry": _relative(REGISTRY),
        "four_sleeve_audit": _relative(AUDIT),
        "four_sleeve_audit_decision": audit["decision"],
        "context_gate": context_gate,
        "context_audit": _relative(CONTEXT_AUDIT),
        "timeframe_processes": {
            "1h": ["sideways_long", "sideways_short"],
            "5m": ["high_vol_long", "high_vol_short"],
        },
        "runtime_guards": [
            "shadow_only metadata required",
            "execution_allowed=false",
            "registry/bundle/profile horizon consistency required",
            "pipeline freeze blocks new signals during debug",
            "stale/missing OI and flow block; daily-archive tail requires websocket bootstrap",
            "no retuning or live promotion",
        ],
        "registry_status": registry_payload.get("registry_status"),
    }
    return audit, runtime


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


if __name__ == "__main__":
    audit, runtime = refresh()
    write_json_atomic(AUDIT, audit)
    write_json_atomic(RUNTIME, runtime)
    print(f"four_sleeve={audit['decision']} candidates={audit['active_candidate_count']}")
    print(f"runtime={runtime['decision']} context={runtime['context_gate']}")
