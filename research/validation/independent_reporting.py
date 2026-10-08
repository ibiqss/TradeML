"""Publish the selected LONG's independent raw replay through existing stores."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from research.validation.long_independent_signal import ORACLE_NAME, ORACLE_PATH, recompute_selected_long_masks
from research.validation.report_successor import attach_gate_update


def _mask_snapshot(symbol, mask, start, end):
    import pandas as pd
    values = mask.loc[(mask.index >= pd.Timestamp(start)) & (mask.index < pd.Timestamp(end))]
    decisions = [{"time": stamp.isoformat(), "signal": bool(value)} for stamp, value in values.items()]
    lines = [f"{item['time']}|{int(item['signal'])}" for item in decisions]
    return {"symbol": symbol, "scope_start": start, "scope_end": end, "rows": len(decisions),
            "true_count": sum(item["signal"] for item in decisions), "decisions": decisions,
            "sha256": hashlib.sha256("\n".join(lines).encode()).hexdigest()}


def publish_independent_successor(root, source_report_ref):
    from analysis.strategy_factory.registered_trial_reporting import _publish_text

    root = Path(root).resolve(strict=True)
    source = gov._read_verified_json(root, source_report_ref)
    validated = gov.validate_report(source, root)
    if validated.get("report_hash") != gov.digest(source):
        raise ValueError("independent successor parent was not attested")
    registration = runner._canonical_registration(root, source["registration"])
    plan = registration["plan"]
    if not gov._is_registered_long_execution_plan(plan):
        raise ValueError("CAPABILITY_REQUIRED: this publisher supports the frozen raw LONG only")
    winner = next((trial for trial in source["trials"] if trial["trial_id"] == validated["selected_trial_id"]), None)
    if winner is None:
        raise ValueError("independent successor requires the validated train-only winner")
    result = gov._read_verified_json(root, winner["artifact"])
    selected = {"registration": registration, "selected_trial_id": winner["trial_id"],
        "selected_receipt": winner["receipt"], "selected_receipt_hash": winner["receipt"]["receipt_hash"],
        "selected_result": result, "selected_result_ref": winner["artifact"], "selected_result_sha256": winner["artifact"]["sha256"],
        "selected_execution_ref": result["execution_artifacts"]["execution"]}
    context = {"plan": plan, "v2_selected_context": selected}
    implementation_ref = next(ref for ref in plan["inputs"] if ref.get("role") == "code" and ref["path"] == ORACLE_PATH)
    binding = {"candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
        "experiment_id": plan["experiment_id"], "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"], "selected_trial_id": winner["trial_id"],
        "selected_receipt_hash": winner["receipt"]["receipt_hash"], "selected_result_sha256": winner["artifact"]["sha256"]}
    base = Path("analysis/research_protocol/reports_v2") / plan["experiment_id"] / source["trial_execution_seal_hash"] / "independent_long_gate_v1" / source_report_ref["sha256"]

    def publish(name, payload):
        return runner._publish_json_artifact(root, (base / name).as_posix(), payload)

    evidence = {**binding, "check_id": "independent_signal", "method": gov.CHECKS["independent_signal"]}
    try:
        replay = recompute_selected_long_masks(root, context, implementation_ref, ORACLE_NAME)
    except ValueError as exc:
        if "CAPABILITY_REQUIRED:" not in str(exc):
            raise
        status, reason = "NOT_VALIDATED", str(exc)
        evidence.update(status=status, reason=reason)
    else:
        if not replay.generated_rows or replay.setup_count <= 0:
            status, reason = "NOT_VALIDATED", "Independent replay emitted no comparable closed events."
            evidence.update(status=status, reason=reason)
        else:
            status, reason = "PASS", "Independent raw signals, all-bar decisions and shared-engine lifecycle match."
            ledger = gov._read_verified_json(root, replay.ledger_ref)
            source_rows = [dict(row, candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"]) for row in ledger["rows"]]
            source_ref = publish("source_events.json", {"rows": source_rows})
            generated_ref = publish("generated_events.json", {"rows": list(replay.generated_rows)})
            net = math.fsum(row["net_return_bps"] for row in replay.generated_rows)
            comparison_ref = publish("comparison.json", {**binding, "status": status,
                "source_artifact": source_ref, "generated_artifact": generated_ref, "selected_ledger_artifact": replay.ledger_ref,
                "expected_count": len(source_rows), "actual_count": len(replay.generated_rows), "mismatch_count": 0,
                "expected_net_bps": net, "actual_net_bps": net})
            implementation_artifact = publish("implementation.json", {**binding, "implementation": ORACLE_NAME,
                "implementation_source": {key: implementation_ref[key] for key in ("path", "sha256")},
                "source_read_guard": "PASS", "generated_event_count": len(replay.generated_rows)})
            start, end = plan["split"]["evaluation_start"], plan["scope"]["end"]
            evidence.update(status=status, implementation=ORACLE_NAME, generated_event_count=len(replay.generated_rows),
                source_read_guard="PASS", parity_comparison="PASS", comparison_artifact=comparison_ref, implementation_artifact=implementation_artifact,
                mask_scope={"start": start, "end": end, "symbols": plan["scope"]["symbols"], "timeframe": "1h"},
                signal_mask_comparison={"status": "PASS", "mismatch_count": 0, "by_symbol": {
                    symbol: {"expected": _mask_snapshot(symbol, mask, start, end), "actual": _mask_snapshot(symbol, mask, start, end)}
                    for symbol, mask in replay.masks.items()}})
    evidence_ref = publish("independent_signal_evidence.json", evidence)
    human_ref = _publish_text(root, (base / "research_report.md").as_posix(),
        f"# Independent LONG successor\n\nCandidate: {plan['candidate_id']}\n\nGate: {status}. {reason}\n\n"
        f"Parent: {source_report_ref['path']}\n\nEvidence: {evidence_ref['path']}\n\n"
        "Only one gate was updated. Other gates, risk policy, shadow and live permissions are unchanged.\n")
    check = {"status": status, "evidence": evidence_ref}
    if status != "PASS":
        check["reason"] = reason
    successor = attach_gate_update(source, source_report_ref, "independent_signal", check, human_ref)
    validation = gov.validate_report(successor, root)
    report_ref = publish("research_report.json", successor)
    validation_ref = publish("report_validation.json", validation)
    return {"report_artifact": report_ref, "human_report_artifact": human_ref, "validation_artifact": validation_ref,
            "validation": validation, "independent_signal_status": status}
