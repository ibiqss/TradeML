"""Publish terminal v2 trial reports through the existing governance validator.

This is reporting, not another acceptance system or execution engine. Native
raw ledgers stay immutable, excluded funding is never invented, and gates
without an executed, comparable proof remain explicitly unresolved.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import sys
from datetime import timedelta
from typing import Any

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.ledger_reconciliation import summarize
from analysis.strategy_factory.trial_receipts import (
    get_trial_execution_state,
    publish_root_relative_artifact,
    recover_root_relative_artifact_publication,
    seal_trial_receipts,
)


# A reporting correction must not rewrite an older immutable publication.
REPORTING_REVISION = "evaluation_close_clock_v2"


def _publish_text(root: Path, relative: str, value: str) -> dict[str, str]:
    raw = value.encode("utf-8")
    ref = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}
    recover_root_relative_artifact_publication(root, relative)
    if (root / relative).exists():
        gov.reference(root, ref)
        return ref
    return publish_root_relative_artifact(root, relative, raw)


def _window_metrics(rows: list[dict], plan: dict, ledger: dict) -> dict[str, dict]:
    end = gov.instant(plan["scope"]["end"])
    starts = {
        "evaluation": gov.instant(plan["split"]["evaluation_start"]),
        "holdout": gov.instant(plan["split"]["holdout_start"]),
        "recent_120d": max(gov.instant(plan["split"]["evaluation_start"]), end - timedelta(days=120)),
    }
    # Metrics use closed-candle signal availability, not a candle's open label.
    return {
        name: summarize([
            row for row in rows
            if start <= gov._registered_performance_time(row, plan, ledger, "report metric") < end
        ]) for name, start in starts.items()
    }


def _basic_checks(root: Path, base: Path, rows: list[dict], plan: dict,
                  common: dict, ledger_ref: dict, ledger: dict) -> dict[str, dict]:
    checks = {}
    context = {"plan": plan, "registered_ledger_ref": ledger_ref}
    for name in ("minimum_closed_trades", "full_pf", "recent_positive", "holdout_positive"):
        start, end, window_id = gov._registered_window(context, name)
        selected = [row for row in rows
                    if start <= gov._registered_performance_time(row, plan, ledger, name) < end]
        count, net, pf, _ = gov._performance_summary(selected, name)
        window = {"start": start.isoformat(), "end": end.isoformat(), "window_id": window_id}
        measurement = {
            **common, "artifact_kind": "registered_performance_measurement",
            "source_artifact": ledger_ref, "window": window, "rows": selected,
        }
        measurement_ref = runner._publish_json_artifact(
            root, (base / "measurements" / f"{name}.json").as_posix(), measurement
        )
        body = {"window": window, "trade_count": count, "net_bps": net}
        if name == "minimum_closed_trades":
            body["required"] = 80
            passed = count >= 80
        elif name == "full_pf":
            body.update(profit_factor=pf if math.isfinite(pf) else None, threshold=1.20)
            passed = math.isfinite(pf) and pf >= 1.20
        else:
            passed = net > 0.0
        status = "PASS" if passed else "FAIL"
        reason = "Measured canonical threshold failed on the current raw ledger."
        if name == "full_pf" and not math.isfinite(pf):
            status = "NOT_VALIDATED"
            reason = "The finite-PF evidence contract cannot compare a no-loss sample."
        evidence = {
            **common, **body, "check_id": name, "method": gov.CHECKS[name],
            "status": status, "measurement_artifact": measurement_ref,
            "source_artifact": ledger_ref,
        }
        if status == "PASS":
            gov._validate_pass_evidence(name, evidence, root, context=context)
        evidence_ref = runner._publish_json_artifact(root, (base / "checks" / f"{name}.json").as_posix(), evidence)
        checks[name] = {"status": status, "evidence": evidence_ref}
        if status != "PASS":
            checks[name]["reason"] = reason
    return checks


def publish_terminal_report(project_root: str | Path, registration_ref: dict[str, str]) -> dict[str, Any]:
    root = Path(project_root).resolve(strict=True)
    registration = runner._canonical_registration(root, registration_ref)
    plan = registration["plan"]
    state = get_trial_execution_state(root, registration)
    claims = state["claims"]
    outcomes = {item["trial_id"]: item for item in state["outcomes"]}
    if not claims or {item["trial_id"] for item in claims} != set(outcomes):
        raise ValueError("terminal report requires every claim to have a terminal outcome")
    roster = gov._trial_specs_by_id(plan)
    if roster is not None and set(roster) != set(outcomes):
        raise ValueError("terminal report cannot seal an incomplete preregistered roster")
    sealed = seal_trial_receipts(root, registration)
    base = (Path("analysis/research_protocol/reports_v2") / plan["experiment_id"]
            / sealed["seal_hash"] / REPORTING_REVISION)
    trials = []
    results = {}
    for receipt in claims:
        outcome = outcomes[receipt["trial_id"]]
        result = gov._read_verified_json(root, outcome["result_artifact"])
        results[receipt["trial_id"]] = result
        trial = {key: result.get(key) for key in
                 ("trial_id", "status", "started_at", "finished_at", "train_score", "reason")}
        trial.update(receipt=receipt, artifact=outcome["result_artifact"])
        if "train_observations_artifact" in result:
            trial["train_observations_artifact"] = result["train_observations_artifact"]
        trials.append(trial)
    scored = [trial for trial in trials if trial["finished_at"] is not None
              and trial["status"] in {"PASS", "FAIL", "RESEARCH_MORE"}
              and gov._finite_number(trial["train_score"])]
    sign = -1 if plan["selection"]["direction"] == "max" else 1
    winner = min(scored, key=lambda trial: (sign * trial["train_score"], trial["trial_id"])) if scored else None
    selected_id = winner["trial_id"] if winner else None
    result = results[selected_id] if winner else None
    execution_refs = result.get("execution_artifacts", {}) if result else {}
    ledger_ref = execution_refs.get("ledger") or (result.get("ledger_artifact") if result else None)
    if ledger_ref is None:
        ledger_ref = runner._publish_json_artifact(root, (base / "empty_diagnostic_ledger.json").as_posix(),
                                                 {"trades": [], "status": "NOT_EXECUTED"})
    ledger = gov._read_verified_json(root, ledger_ref)
    rows = ledger.get("rows", ledger.get("trades", []))
    if not isinstance(rows, list):
        raise ValueError("selected native ledger must contain explicit trade rows")
    reasons = {
        "causality": "No exhaustive prefix/outcome-availability proof; historical receipt times are not established.",
        "data_coverage": "Source-level continuity/value evidence for all registered market and recipe inputs is not yet finalized; blocking bad bars is not a coverage PASS.",
        "ledger_arithmetic": "Native execution arithmetic is checked by the trial validator, but this diagnostic ledger excludes cash-timed funding and is not the full report reconciliation contract.",
        "walk_forward": "Selected-trial fresh-fit fold replay and economic gate have not yet been finalized.",
        "monte_carlo": "No preregistered portfolio capital/p95 risk limit or funding-aware shared-wallet MTM source; trade bootstrap is not an alternative.",
        "timing_controls": "Preregistered raw lifecycle latency/random replays have not yet been completed.",
        "cost_stress": "No current-source S1-S4 funding, latency and partial-fill replay; legacy stress reports are not reused.",
        "independent_signal": "Separate raw-generator evidence is not finalized for this selected trial; historical observed source availability is missing.",
        "portfolio_risk": "Frozen candidate has no stop/sized-fill/common-wallet risk policy. Unit-notional execution is diagnostic, not portfolio acceptance.",
        "random_p90_beaten": "The preregistered 1000 lifecycle null runs have not yet been completed.",
        "stress_positive": "Additional-cost arithmetic alone omits funding and cannot satisfy the full persisted cost-component contract.",
        "max_drawdown": "Realized bps drawdown is reported diagnostically; no accepted shared-wallet bar-level MTM risk threshold is established.",
    }
    checks = {name: {"status": "NOT_VALIDATED", "reason": reasons.get(name, "No selected executed ledger.")} for name in gov.CHECKS}
    if winner:
        common = {
            "candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
            "registration_hash": registration["registration_hash"],
            "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
            "selected_trial_id": selected_id, "selected_receipt_hash": winner["receipt"]["receipt_hash"],
            "selected_result_sha256": winner["artifact"]["sha256"],
        }
        checks.update(_basic_checks(root, base, rows, plan, common, ledger_ref, ledger))
    baseline_ref = runner._publish_json_artifact(root, (base / "baseline_comparison.json").as_posix(), {
        "status": "NON_COMPARABLE", "legacy_baseline_artifact": plan["baseline"],
        "current_ledger_artifact": ledger_ref,
        "reason": "Legacy tables are preserved diagnostics; no silent historical candidate/model/scope mapping is made.",
    })
    dependencies = {}
    for name in ("pandas", "numpy", "scikit-learn", "backtrader"):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = "unavailable"
    environment_ref = runner._publish_json_artifact(root, (base / "environment.json").as_posix(), {
        "python": sys.version, "platform": platform.platform(), "dependencies": dependencies,
        "registered_inputs": plan["inputs"],
    })
    metrics = _window_metrics(rows, plan, ledger)
    human = [f"# {plan['candidate_id']} — fresh raw trial", "",
             f"Experiment: `{plan['experiment_id']}`; version: `{plan['candidate_version']}`.", "",
             "Status: RESEARCH_MORE / SHADOW_PAUSED. This is not completed scientific acceptance.", "",
             "Funding is NOT_MODELED; all returns are unlevered fixed-notional bps, not wallet ROI.", "",
             "Basic economic gates exclude training. Native signal-open labels use nominal candle-close time, not observed source receipt time.", "",
             "## Current windows", "", "| Window | Closed trades | Net bps | Realized DD bps |",
             "|---|---:|---:|---:|"]
    human += [f"| {name} | {value['trade_count']} | {value['net_bps']:.2f} | {value['max_dd_bps']:.2f} |" for name, value in metrics.items()]
    human += ["", "## Gates", "", "| Gate | Status | Reason |", "|---|---|---|"]
    human += [f"| {name} | {check['status']} | {check.get('reason', 'Current persisted measurement validated.')} |" for name, check in checks.items()]
    human += ["", "## Every claimed trial", ""]
    human += [f"- `{trial['trial_id']}`: {trial['status']}; [{trial['artifact']['path']}]({(root / trial['artifact']['path']).as_posix()}). {trial.get('reason') or ''}" for trial in trials]
    human += ["", f"Ledger: [{ledger_ref['path']}]({(root / ledger_ref['path']).as_posix()}).", "",
              "Next: finalize selected-trial validation evidence; define/register a separate risk profile before portfolio/MC acceptance. No server or live activation.", ""]
    human_ref = _publish_text(root, (base / "research_report.md").as_posix(), "\n".join(human))
    report = {
        "schema_version": "research_report_v2", **{key: plan[key] for key in ("experiment_id", "candidate_id", "candidate_version", "candidate_family", "evaluated_periods")},
        "registration": registration_ref, "trial_execution_seal_hash": sealed["seal_hash"],
        "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "started_at": registration["registered_at"],
        "finished_at": max(outcome["recorded_at"] for outcome in outcomes.values()),
        "training_pnl_included_in_headline": False, "trials": trials, "selected_trial_id": selected_id,
        "reporting_revision": REPORTING_REVISION,
        "artifacts": {"ledger": ledger_ref, "baseline_comparison": baseline_ref, "environment": environment_ref, "human_report": human_ref},
        "metrics": metrics, "checks": checks,
        "conclusion": "Fresh raw execution snapshot only. Unresolved historical/portfolio gates block shadow and live; legacy profit and gate tables are not reused.",
    }
    validation = gov.validate_report(report, root)
    report_ref = runner._publish_json_artifact(root, (base / "research_report.json").as_posix(), report)
    validation_ref = runner._publish_json_artifact(root, (base / "report_validation.json").as_posix(), validation)
    return {"report_artifact": report_ref, "human_report_artifact": human_ref,
            "validation_artifact": validation_ref, "validation": validation}


def publish_forward_successor(project_root: str | Path, source_report_ref: dict[str, str]) -> dict[str, Any]:
    """Compute the selected winner's registered forward gate without editing its parent.

    Only explicit continuous lifecycle plans are eligible. An incomplete tail
    remains NON_COMPARABLE; no missing risk/PIT/funding gate is promoted.
    """
    root = Path(project_root).resolve(strict=True)
    source = gov._read_verified_json(root, source_report_ref)
    validated = gov.validate_report(source, root)
    registration = runner._canonical_registration(root, source["registration"])
    plan = registration["plan"]
    if plan.get("execution", {}).get("walk_forward_lifecycle") != "continuous_shared_engine_v1":
        raise ValueError("forward successor requires a newly registered continuous lifecycle plan")
    if "forward_evidence_parent_report" in source:
        raise ValueError("forward successor requires a base report, not another forward successor")
    if validated.get("report_hash") != gov.digest(source):
        raise ValueError("forward successor source report was not attested")
    winner = next((trial for trial in source["trials"] if trial["trial_id"] == validated["selected_trial_id"]), None)
    if winner is None:
        raise ValueError("forward successor requires a validated train-only winner")
    replay_result = runner.run_selected_trial_walk_forward_replay(root, source["registration"], source)
    replay_ref = replay_result["artifact"]
    manifest = gov._read_verified_json(root, replay_ref)
    replay = gov._read_verified_json(root, manifest["source_replay_artifact"])
    parent = replay.get("continuous_execution", {})
    base = (Path("analysis/research_protocol/reports_v2") / plan["experiment_id"]
            / source["trial_execution_seal_hash"] / "continuous_forward_gate_v1"
            / source_report_ref["sha256"] / replay_ref["sha256"])
    schedule = plan["walk_forward_schedule"]
    folds = []
    for index, fold in enumerate(replay.get("folds", [])):
        rows = fold["artifacts"]["trade_ledger"]["rows"]
        folds.append({key: fold[key] for key in ("fold_id", "symbol", "train_start", "train_end_exclusive",
                                                "test_start", "test_end_exclusive")} | {
            "fold_index": index, "trades": len(rows), "net_bps": math.fsum(row["net_return_bps"] for row in rows)})
    total = math.fsum(fold["net_bps"] for fold in folds)
    comparable = replay.get("status") == "EXECUTED" and parent.get("lifecycle_status") == "COMPLETE"
    status = ("PASS" if total > plan["execution"]["walk_forward_min_net_bps"] else "FAIL") if comparable else "NON_COMPARABLE"
    fixed = schedule["method"] == "fixed_rule_forward_raw_execution_v1"
    evidence = {
        "check_id": "walk_forward", "method": gov._forward_evidence_method(plan), "status": status,
        "candidate_id": plan["candidate_id"], "candidate_version": plan["candidate_version"],
        "registration_hash": registration["registration_hash"], "strategy_identity_hash": plan["strategy_identity"]["identity_hash"],
        "selected_trial_id": winner["trial_id"], "selected_receipt_hash": winner["receipt"]["receipt_hash"],
        "selected_result_sha256": winner["artifact"]["sha256"], "fold_schedule_sha256": schedule["schedule_sha256"],
        "selected_trial_walk_forward_replay_artifact": replay_ref,
        "folds": folds, "windows": len(folds), "refit_folds": 0 if fixed else len(folds),
        "aggregate_oos_net_bps": total,
        **{key: schedule[key] for key in ("purge_bars", "embargo_bars", "label_horizon_bars", "timeframe")},
    }
    evidence_ref = runner._publish_json_artifact(root, (base / "walk_forward_evidence.json").as_posix(), evidence)
    successor = json.loads(json.dumps(source, allow_nan=False))
    successor["forward_evidence_parent_report"] = dict(source_report_ref)
    successor["checks"]["walk_forward"] = {"status": status, "evidence": evidence_ref}
    if status != "PASS":
        successor["checks"]["walk_forward"]["reason"] = (
            "Computed OOS net does not exceed the preregistered threshold." if comparable
            else "Insufficient runoff or unfinished execution lifecycle; no forced close or invented PnL.")
    human = "\n".join([
        "# Continuous forward successor", "", f"Candidate: {plan['candidate_id']}",
        f"Method: {evidence['method']}; gate: {status}; closed trades: {sum(f['trades'] for f in folds)}; net bps: {total:.6f}",
        "", "This is one gate, not shadow/live approval. Funding remains NOT_MODELED; other gate statuses are preserved.",
        "", f"Parent report: {source_report_ref['path']}", f"Replay: {replay_ref['path']}", "",
    ])
    human_ref = _publish_text(root, (base / "research_report.md").as_posix(), human)
    successor["artifacts"]["human_report"] = human_ref
    validation = gov.validate_report(successor, root)
    report_ref = runner._publish_json_artifact(root, (base / "research_report.json").as_posix(), successor)
    validation_ref = runner._publish_json_artifact(root, (base / "report_validation.json").as_posix(), validation)
    return {"report_artifact": report_ref, "human_report_artifact": human_ref,
            "validation_artifact": validation_ref, "validation": validation, "walk_forward_status": status}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="Existing execute-request JSON; does not execute another trial.")
    parser.add_argument("--forward", action="store_true", help="Request must contain a hash-pinned source_report; publish its continuous forward successor.")
    args = parser.parse_args()
    request = gov.read(Path(args.request))
    result = (publish_forward_successor(gov.ROOT, request["source_report"]) if args.forward
              else publish_terminal_report(gov.ROOT, request["registration"]))
    print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
