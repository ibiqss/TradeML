"""Run native economic prerequisites and publish immutable unresolved evidence.

This is a reporting adapter behind research_governance, not a sizing engine
or an acceptance shortcut. A proposed risk JSON cannot resize a sealed ledger
or supply an unexecuted MTM path. Comparable economic evidence must use the
existing portfolio and Monte Carlo producers and their content validators.
"""
from __future__ import annotations

from pathlib import Path

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_portfolio_execution import (
    build_registered_portfolio_execution_evidence,
)
from research.validation.report_successor import attach_gate_update


def economic_blockers(plan, diagnostic, *, gate, requested_profile=None):
    """Keep missing execution evidence distinct from requested test settings."""
    if gate not in {"portfolio_risk", "monte_carlo"}:
        raise ValueError("unsupported economic gate")
    replay = diagnostic.get("replay", {})
    contract = diagnostic.get("sizing_stop_cost_maintenance_funding_contract", {})
    blockers = set(diagnostic.get("coverage_defects", []))
    blockers.update(contract.get("missing_fields", []))
    blockers.update(replay.get("reasons", []))
    if diagnostic.get("status") != "PASS":
        blockers.add("selected_native_portfolio_evidence_not_comparable")
    if replay.get("replay_status") != "PASS":
        blockers.add("selected_native_shared_wallet_replay_not_completed")
    if requested_profile is not None:
        if requested_profile.get("candidate_id") != plan.get("candidate_id") or (
            requested_profile.get("parent_candidate_version") != plan.get("candidate_version")
        ):
            raise ValueError("requested risk profile is not bound to this parent candidate")
        # This file is a proposal, never an instruction to overwrite the
        # source report, registration, fills, or source capital.
        blockers.add("requested_risk_profile_not_executed_in_selected_trial")
    execution = plan.get("execution", {})
    if gate == "monte_carlo":
        for key in (
            "portfolio_initial_equity_usd", "monte_carlo_runs",
            "monte_carlo_block_length_bars", "monte_carlo_path_length_bars",
            "monte_carlo_max_drawdown_p95_bps",
        ):
            value = execution.get(key)
            if not gov._finite_number(value) or float(value) <= 0:
                blockers.add("registered_plan.execution." + key + ":missing_or_invalid")
        blockers.add("selected_trial_funding_aware_mtm_source_not_published")
    return sorted(blockers)


def publish_native_economic_attempt(root, source_report_ref, *, gate, requested_profile_ref=None):
    """Actually re-run native portfolio prerequisites, without fake simulations.

    Unresolved status does not relax provenance checks. Both declared input
    hashes and the selected result's original portfolio calculation must match.
    The producer only publishes NOT_VALIDATED when evidence is incomplete;
    it cannot issue PASS/FAIL for a fully comparable profile through this lane.
    """
    from analysis.strategy_factory.registered_trial_reporting import _publish_text

    if gate not in {"portfolio_risk", "monte_carlo"}:
        raise ValueError("unsupported economic gate")
    root = Path(root).resolve(strict=True)
    source = gov._read_verified_json(root, source_report_ref)
    validation = gov.validate_report(source, root)
    if validation.get("report_hash") != gov.digest(source):
        raise ValueError("economic successor parent was not attested")
    registration = runner._canonical_registration(root, source["registration"])
    plan = registration["plan"]
    if not (gov._is_registered_long_execution_plan(plan) or gov._is_registered_short_execution_plan(plan)):
        raise ValueError("CAPABILITY_REQUIRED: native economic reporting requires a registered raw trial")
    winner = next((row for row in source["trials"] if row["trial_id"] == validation["selected_trial_id"]), None)
    if winner is None:
        raise ValueError("economic successor requires a validated train-only winner")
    result = gov._read_verified_json(root, winner["artifact"])
    gov.validate_registered_trial_result(root, result, winner["receipt"], plan)
    artifacts = result["execution_artifacts"]
    if source["artifacts"]["ledger"] != artifacts["ledger"]:
        raise ValueError("economic successor report ledger differs from selected execution")
    execution = gov._read_verified_json(root, artifacts["execution"])
    ledger = gov._read_verified_json(root, artifacts["ledger"])
    snapshots = gov._registered_portfolio_snapshot_inputs(root, plan, execution)
    diagnostic = build_registered_portfolio_execution_evidence(
        plan, winner["receipt"], execution, ledger,
        execution_artifact_ref=artifacts["execution"], ledger_artifact_ref=artifacts["ledger"],
        **snapshots,
    )
    if diagnostic != gov._read_verified_json(root, artifacts["portfolio_diagnostic"]):
        raise ValueError("economic prerequisite replay differs from selected trial evidence")
    requested = None
    if requested_profile_ref is not None:
        requested = gov._read_verified_json(root, requested_profile_ref)
        if not isinstance(requested, dict) or requested.get("scope") != "local_historical_validation_only":
            raise ValueError("requested risk profile must be an explicit local test request")
    blockers = economic_blockers(plan, diagnostic, gate=gate, requested_profile=requested)
    if not blockers:
        raise ValueError("CAPABILITY_REQUIRED: comparable portfolio evidence must use its content-validating producer")
    # Never downgrade an existing measured PASS/FAIL with a diagnostic attempt.
    if source["checks"][gate]["status"] in {"PASS", "FAIL"}:
        raise ValueError("economic diagnostic cannot replace an already measured gate")
    binding = {
        "candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
        "experiment_id": plan["experiment_id"], "registration_hash": registration["registration_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "selected_trial_id": winner["trial_id"], "selected_receipt_hash": winner["receipt"]["receipt_hash"],
        "selected_result_sha256": winner["artifact"]["sha256"],
    }
    profile_token = requested_profile_ref["sha256"] if requested_profile_ref else "registered-profile-only"
    base = (Path("analysis/research_protocol/reports_v2") / plan["experiment_id"]
            / source["trial_execution_seal_hash"] / "economic_prerequisite_gate_v1" / gate
            / source_report_ref["sha256"] / profile_token)
    reason = "CAPABILITY_REQUIRED: " + "; ".join(blockers)
    evidence = {
        **binding, "check_id": gate, "method": gov.CHECKS[gate], "status": "NOT_VALIDATED",
        "reason": reason, "blockers": blockers,
        "portfolio_prerequisite_calculation_executed": True,
        "selected_portfolio_diagnostic_artifact": artifacts["portfolio_diagnostic"],
        "source_ledger_artifact": artifacts["ledger"], "source_execution_artifact": artifacts["execution"],
        "recomputed_portfolio_status": diagnostic["status"],
        "recomputed_portfolio_replay_status": diagnostic["replay_status"],
        "economic_metrics": None, "requested_profile_applied": False,
    }
    if requested_profile_ref is not None:
        evidence["requested_profile_artifact"] = dict(requested_profile_ref)
    if gate == "monte_carlo":
        evidence.update(
            simulation_runs_completed=0,
            registered_simulation_runs=plan.get("execution", {}).get("monte_carlo_runs"),
            requested_simulation_runs=requested.get("validation", {}).get("monte_carlo_runs") if requested else None,
            simulation_status="NOT_STARTED_MISSING_REGISTERED_MTM_SOURCE",
        )
    evidence_ref = runner._publish_json_artifact(root, (base / "evidence.json").as_posix(), evidence)
    human_ref = _publish_text(root, (base / "research_report.md").as_posix(),
        f"# {gate}: native economic prerequisite attempt\n\nStatus: NOT_VALIDATED.\n\n"
        f"Parent: {source_report_ref['path']}\n\nEvidence: {evidence_ref['path']}\n\n"
        "The portfolio prerequisite calculation was rerun from the selected execution. "
        "No new sized/stopped/funded strategy execution or Monte Carlo paths were manufactured. "
        "A proposed risk request was not substituted for immutable execution evidence.\n\n"
        "## Actual blockers\n\n" + "\n".join(f"- {item}" for item in blockers) + "\n")
    successor = attach_gate_update(source, source_report_ref, gate,
        {"status": "NOT_VALIDATED", "reason": reason, "evidence": evidence_ref}, human_ref)
    checked = gov.validate_report(successor, root)
    report_ref = runner._publish_json_artifact(root, (base / "research_report.json").as_posix(), successor)
    validation_ref = runner._publish_json_artifact(root, (base / "report_validation.json").as_posix(), checked)
    return {"report_artifact": report_ref, "human_report_artifact": human_ref,
            "validation_artifact": validation_ref, "validation": checked,
            "economic_gate": gate, "status": "NOT_VALIDATED", "blockers": blockers,
            "simulation_runs_completed": 0 if gate == "monte_carlo" else None}
