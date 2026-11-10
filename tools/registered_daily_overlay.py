"""Receipt-bound reporting bridge for the one registered CROWD daily overlay.

This module does not load market data or implement an evaluation. The caller
supplies the maintained evaluator, which is called only after the durable claim.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.trial_receipts import (
    claim_trial, record_trial_outcome, seal_trial_receipts, trial_dispatch_lock,
)

TRIAL = "price_rejection"
ADAPTER = "registered_daily_entry_overlay_v1"
BASIS = "unlevered_fixed_notional_bps"
BASIS_NOTE = ("Additive bps of a constant reference portfolio notional; daily held "
              "target is a fixed fraction of that reference. net_bps is not "
              "reinvested ROI; compounded results are separate.")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _within(root, value):
    path = Path(value)
    path = (root / path if not path.is_absolute() else path).resolve()
    path.relative_to(root)
    return path


def _ref(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": gov.file_hash(path)}


def _json(path, value):
    encoded = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)


def _date(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _verify_plan(root, registration_path, plan_path):
    reg_path = _within(root, registration_path)
    reg = gov.registration(root, reg_path)
    plan = reg["plan"]
    path = _within(root, plan_path)
    relative = path.relative_to(root).as_posix()
    current = path.read_bytes()
    committed = subprocess.run(["git", "show", f"HEAD:{relative}"], cwd=root,
                               check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout
    if current != committed or json.loads(current) != plan:
        raise ValueError("plan must match both HEAD bytes and the canonical registered plan")
    if (reg.get("schema_version") != "research_registration_v2"
            or plan.get("candidate_id") != "CROWD_F1_PRICE_REJECTION"
            or plan.get("candidate_version") != "v1"
            or plan.get("candidate_family") != "CROWD_F1"
            or plan.get("execution", {}).get("adapter") != ADAPTER
            or plan["execution"].get("profile_id") != "REAL_USDT_BNB"
            or plan["execution"].get("return_basis") != BASIS
            or plan.get("selection", {}).get("max_trials") != 1):
        raise ValueError("unsupported daily overlay registration")
    specs = plan.get("trial_specs")
    if not isinstance(specs, list) or len(specs) != 1 or specs[0].get("trial_id") != TRIAL:
        raise ValueError("daily overlay requires its single registered trial")
    params = specs[0].get("parameters", {})
    if (params.get("baseline") != "CROWD_F1" or
            params.get("filter") != "prior_utc_daily_range_rejection_at_episode_start"):
        raise ValueError("unsupported overlay baseline or filter")
    if not any(item.get("role") == "code" and item.get("path") == "tools/research_eval.py"
               and item.get("sha256") == gov.file_hash(root / "tools/research_eval.py")
               for item in plan["inputs"]):
        raise ValueError("maintained evaluator must be pinned in the registration")
    expected = ((plan["scope"]["start"], "2022-01-01"),
                (plan["split"]["train_end"], "2022-01-30"),
                (plan["split"]["evaluation_start"], "2022-03-01"),
                (plan["split"]["holdout_start"], "2025-11-01"),
                (plan["scope"]["end"], "2026-10-11"))
    for actual, date in expected:
        if _date(actual) != _date(date + "T00:00:00+00:00"):
            raise ValueError("unsupported overlay period")
    if plan["split"].get("holdout_previously_seen") is not True:
        raise ValueError("previously inspected holdout must be disclosed")
    return reg, reg_path


def _append_ledger(path, row):
    payload = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o666)
    try:
        if os.write(fd, payload) != len(payload):
            raise OSError("short trial ledger write")
        os.fsync(fd)
    finally:
        os.close(fd)


def _zero_metrics():
    return dict(return_basis=BASIS, trade_count=0, net_bps=0.0,
                gross_winner_bps=0.0, gross_loser_bps=0.0, max_dd_bps=0.0)


def _check_metrics(metrics):
    if set(metrics) != {"train_diagnostic", "evaluation", "holdout", "recent_120d"}:
        raise ValueError("callback must provide the four registered metric windows")
    if metrics["train_diagnostic"] != _zero_metrics():
        raise ValueError("warm-up must have no eligible train PnL")
    for name, window in metrics.items():
        if not isinstance(window, dict) or window.get("return_basis") != BASIS:
            raise ValueError(f"invalid metric basis: {name}")
        if type(window.get("trade_count")) is not int or window["trade_count"] < 0:
            raise ValueError(f"invalid metric count: {name}")
        for key in ("net_bps", "gross_winner_bps", "gross_loser_bps", "max_dd_bps"):
            if type(window.get(key)) not in (int, float) or not math.isfinite(window[key]):
                raise ValueError(f"invalid metric: {name}.{key}")
        if window["gross_winner_bps"] < 0 or window["gross_loser_bps"] > 0 or window["max_dd_bps"] < 0:
            raise ValueError(f"invalid metric signs: {name}")


def run_registered_overlay(root, registration_path, out, ledger_path, evaluate, *, plan_path):
    """Claim exactly once, run the registered callback, and publish an audit.

    ``evaluate(plan)`` returns comparison, ledger, summary, four metrics,
    train_observations, trial_ledger_row, status (PASS/FAIL), and reason.
    PASS/FAIL are only the preregistered paired variant decision, never admission.
    On callback failure an ERROR outcome and report are written and returned.
    """
    root = Path(root).resolve(strict=True)
    reg, reg_path = _verify_plan(root, registration_path, plan_path)
    plan = reg["plan"]
    out, ledger_path = _within(root, out), _within(root, ledger_path)
    with trial_dispatch_lock(root, reg, TRIAL):
        # Re-verify inside the lock, before creating a claim or invoking a callback.
        reg, reg_path = _verify_plan(root, registration_path, plan_path)
        plan = reg["plan"]
        out.mkdir(parents=True, exist_ok=False)
        receipt = claim_trial(root, reg, TRIAL,
                              strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
                              parameter_hash=plan["trial_specs"][0]["trial_config_hash"],
                              candidate_family=plan["candidate_family"],
                              evaluated_periods=plan["evaluated_periods"])
        started = _now()
        try:
            value = evaluate(plan)
            if not isinstance(value, dict) or value.get("status") not in {"PASS", "FAIL"}:
                raise ValueError("callback must return a PASS/FAIL variant decision")
            if not isinstance(value.get("reason"), str) or not value["reason"].strip():
                raise ValueError("callback must explain its variant decision")
            if not isinstance(value.get("summary"), str) or not value["summary"].strip():
                raise ValueError("callback summary is required")
            if not all(isinstance(value.get(k), dict) for k in ("comparison", "ledger", "trial_ledger_row", "metrics")):
                raise ValueError("callback comparison, ledger, trial ledger row and metrics must be objects")
            if value.get("train_observations") != []:
                raise ValueError("warm-up must have no eligible train observations")
            _check_metrics(value["metrics"])
            # Test JSON encoding before publishing any callback-derived artifact.
            json.dumps(value, ensure_ascii=False, allow_nan=False)
            error = None
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            value = dict(status="ERROR", reason=error, summary="Evaluation failed: " + error,
                         comparison={"status": "NOT_EXECUTED", "reason": error},
                         ledger={"status": "NOT_EXECUTED", "rows": []},
                         metrics={k: _zero_metrics() for k in ("train_diagnostic", "evaluation", "holdout", "recent_120d")},
                         train_observations=[], trial_ledger_row={})

        _json(out / "comparison.json", {"return_basis": BASIS, "basis_note": BASIS_NOTE, "comparison": value["comparison"]})
        _json(out / "daily_ledger.json", {"return_basis": BASIS, "basis_note": BASIS_NOTE, "daily_cashflows": value["ledger"]})
        _json(out / "environment.json", {"python": sys.version, "platform": platform.platform(), "registered_inputs": plan["inputs"]})
        ledger_ref = _ref(root, out / "daily_ledger.json")
        status, finished = value["status"], _now() if error is None else None
        observation_ref = None
        if error is None:
            _json(out / "train_observations.json", dict(artifact_kind="train_observations", trial_id=TRIAL,
                  receipt_hash=receipt["receipt_hash"], strategy_identity_hash=receipt["strategy_identity_hash"],
                  score_formula="sum_net_bps", window_start=plan["scope"]["start"],
                  window_end=plan["split"]["train_end"], rows=value["train_observations"]))
            observation_ref = _ref(root, out / "train_observations.json")
        result = dict(artifact_kind="trial_result", trial_id=TRIAL, receipt_hash=receipt["receipt_hash"],
                      parameter_hash=receipt["parameter_hash"], status=status, started_at=started,
                      finished_at=finished, train_score=0.0 if error is None else None,
                      score_window="train_only", reason=value["reason"])
        if observation_ref:
            result.update(train_observations_artifact=observation_ref, ledger_artifact=ledger_ref)
        _json(out / "trial_result.json", result)
        result_ref = _ref(root, out / "trial_result.json")
        record_trial_outcome(root, reg, receipt, result_ref)
        row = dict(value["trial_ledger_row"])
        row.update(at=_now(), name=plan["candidate_id"], family=plan["candidate_family"],
                   plan=Path(plan_path).as_posix(), code_sha=gov.file_hash(root / "tools/research_eval.py"),
                   experiment_id=plan["experiment_id"], receipt_hash=receipt["receipt_hash"],
                   status=status, reason=value["reason"])
        _append_ledger(ledger_path, row)
        sealed = seal_trial_receipts(root, reg)
        human = (f"# Registered daily overlay\n\nExperiment: `{plan['experiment_id']}`. "
                 f"Variant decision: {status}. This decision is not research acceptance or shadow permission.\n\n"
                 f"{BASIS_NOTE}\n\n{value['summary']}\n\n"
                 "Training is a warm-up only; no rule fitting or selection occurred. "
                 "The holdout was previously inspected. All governance checks remain NOT_VALIDATED.\n\n"
                 "Evidence: [comparison](comparison.json), [daily cashflows](daily_ledger.json), "
                 "[trial result](trial_result.json), [environment](environment.json), "
                 "[research report](research_report.json), [contract audit](gate_audit.json).\n")
        with (out / "report.md").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(human)
        trial = dict(trial_id=TRIAL, receipt=receipt, status=status, started_at=started,
                     finished_at=finished, train_score=result["train_score"], reason=value["reason"], artifact=result_ref)
        if observation_ref:
            trial["train_observations_artifact"] = observation_ref
        report = dict(schema_version="research_report_v2", experiment_id=plan["experiment_id"],
                      candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
                      registration=_ref(root, reg_path), trial_execution_seal_hash=sealed["seal_hash"],
                      strategy_identity_hash=receipt["strategy_identity_hash"], candidate_family=plan["candidate_family"],
                      evaluated_periods=plan["evaluated_periods"], started_at=started, finished_at=_now(),
                      training_pnl_included_in_headline=False,
                      ledger_dimensions=dict(scenario_id="daily_overlay", engine=ADAPTER),
                      selected_trial_id=TRIAL if error is None else None, trials=[trial],
                      artifacts={"ledger": ledger_ref, "baseline_comparison": _ref(root, out / "comparison.json"),
                                 "environment": _ref(root, out / "environment.json"), "human_report": _ref(root, out / "report.md")},
                      metrics={k: value["metrics"][k] for k in ("evaluation", "holdout", "recent_120d")},
                      checks={key: {"status": "NOT_VALIDATED", "reason": "This bridge does not establish this governance check."} for key in gov.CHECKS},
                      conclusion="Paired overlay decision only; scientific validity and shadow observation remain unvalidated.")
        _json(out / "research_report.json", report)
        audit = gov.validate_report(report, root)
        _json(out / "gate_audit.json", audit)
        return {"status": status, "reason": value["reason"], "report": _ref(root, out / "research_report.json"),
                "audit": audit, "output": str(out)}
