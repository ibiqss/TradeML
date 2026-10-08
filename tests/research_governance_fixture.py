"""Synthetic evidence for report-contract tests; never production evidence."""
import json
import hashlib
from datetime import datetime, timedelta, timezone
import pandas as pd
from analysis.strategy_factory.research_governance import CHECKS, STORE, file_hash, digest, read


def write_v1_registration_fixture(plan, root):
    """Seed an existing canonical v1 registration without calling register()."""
    if plan.get("schema_version") != "research_plan_v1":
        raise ValueError("v1 registration fixture requires research_plan_v1")
    folder = root / STORE / plan["experiment_id"]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "registration.json"
    value = {
        "schema_version": "research_registration_v1",
        "registered_at": "2025-01-01T00:00:00+00:00",
        "plan_hash": digest(plan),
        "plan": plan,
    }
    value["registration_hash"] = digest(value)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return target


def registered_report(root, blueprint, ledger, profile, parameters, candidate="CANDIDATE", version="v1"):
    def ref(path, **extra):
        return {"path": str(path.relative_to(root)), "sha256": file_hash(path), **extra}
    evidence = root / "input.json"
    scope = {
        "start": "2024-01-01T00:00:00Z",
        "end": "2025-01-01T00:00:00Z",
        "symbols": ["ETH"],
        "regimes": ["TRANSITION"],
        "timeframe": "1h",
    }
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    data_times = [(start + timedelta(hours=hour)).isoformat() for hour in range(8785)]
    evidence.write_text(json.dumps({
        "artifact_kind": "data_snapshot",
        "rows": len(data_times),
        "scope_rows": len(data_times),
        "scope": {"start": scope["start"], "end": scope["end"]},
        "symbols": ["ETH"],
        "timeframe": "1h",
        "records": [
            {"timestamp": stamp, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}
            for stamp in data_times
        ],
    }), encoding="utf-8")
    ledger_row = {
        "trade_id": "fixture-trade-1",
        "candidate_id": candidate,
        "candidate_version": version,
        "symbol": "ETH",
        "regime": "TRANSITION",
        "timeframe": "1h",
        "scenario_id": "base",
        "engine": "canonical",
        "signal_available_at": "2024-10-02T00:00:00Z",
        "entry_time": "2024-10-02T01:00:00Z",
        "exit_time": "2024-10-02T02:00:00Z",
        "outcome_available_at": "2024-10-02T02:00:00Z",
        "entry_price": 100.0,
        "exit_price": 99.0,
        "side": "LONG",
        "gross_return_bps": -100.0,
        "fee_bps": 10.0,
        "slippage_bps": 5.0,
        "funding_pnl_bps": 2.0,
        "net_return_bps": -113.0,
    }
    if ledger.suffix.lower() == ".parquet":
        pd.DataFrame([ledger_row]).to_parquet(ledger, index=False)
    else:
        ledger.write_text(json.dumps({"trades": [ledger_row]}), encoding="utf-8")
    plan = {
        "schema_version": "research_plan_v1", "experiment_id": "test_registered_run",
        "candidate_id": candidate, "candidate_version": version,
        "question": "test", "hypothesis": "test", "falsification": "test", "change_scope": ["validation"],
        "baseline": ref(evidence), "blueprint": ref(blueprint),
        "inputs": [ref(evidence, role=role) for role in ("data", "code", "execution", "catalog")],
        "scope": scope,
        "split": {"train_end": "2024-06-01T00:00:00Z", "evaluation_start": "2024-06-02T00:00:00Z", "holdout_start": "2024-10-01T00:00:00Z", "purge_bars": 100, "embargo_bars": 1, "holdout_previously_seen": True},
        "execution": {"profile_id": profile.profile_id, "profile_hash": digest(profile.to_dict()), "max_label_horizon_bars": 2, "entry_latency_bars": 0, "fee_model": "test", "slippage_model": "test", "funding_model": "test", "return_basis": "unlevered_fixed_notional_bps"},
        "selection": {"objective": "test", "threshold_source": "train_only", "max_trials": 1, "parameter_hash": digest(parameters)}, "seed": 1,
    }
    reg_path = write_v1_registration_fixture(plan, root)
    reg = read(reg_path)
    source_seed = ref(evidence)

    def write_mask(name, decisions, end):
        payload = {
            "candidate_id": candidate,
            "candidate_version": version,
            "symbol": "ETH",
            "registration_hash": reg["registration_hash"],
            "source_seed": source_seed,
            "scope_start": scope["start"],
            "scope_end": end,
            "rows": len(decisions),
            "true_count": sum(int(item["signal"]) for item in decisions),
            "decisions": decisions,
        }
        payload["sha256"] = hashlib.sha256(
            "\n".join(f"{item['time'].replace('Z', '+00:00')}|{int(item['signal'])}" for item in decisions).encode()
        ).hexdigest()
        path = root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return ref(path)

    times = [(start + timedelta(hours=hour)).isoformat() for hour in range(8784)]
    full_decisions = [
        {"time": stamp, "signal": hour in {1, 4}}
        for hour, stamp in enumerate(times)
    ]
    full_ref = write_mask("causality_full_mask.json", full_decisions, scope["end"])
    prefix_2_ref = write_mask("causality_prefix_2.json", full_decisions[:2], times[2])
    prefix_4_ref = write_mask("causality_prefix_4.json", full_decisions[:4], times[4])
    outcome_path = root / "causality_outcomes.json"
    outcome_path.write_text(json.dumps({
        "candidate_id": candidate,
        "candidate_version": version,
        "registration_hash": reg["registration_hash"],
        "source_seed": source_seed,
        "status": "PASS",
        "historical_receipt_proven": True,
        "outcome_count": 2,
        "rows": [
            {"trade_id": "outcome-1", "symbol": "ETH", "signal_available_at": times[1], "outcome_available_at": times[2]},
            {"trade_id": "outcome-2", "symbol": "ETH", "signal_available_at": times[4], "outcome_available_at": times[5]},
        ],
    }), encoding="utf-8")
    outcome_ref = ref(outcome_path)
    checks = {key: {"status": "NOT_VALIDATED", "reason": "not tested"} for key in CHECKS}
    for key in ("causality", "data_coverage", "ledger_arithmetic"):
        path = root / f"{key}.json"
        body = {"check_id": key, "method": CHECKS[key], "status": "PASS", "candidate_id": candidate, "candidate_version": version, "registration_hash": reg["registration_hash"]}
        if key == "causality":
            body.update(
                real_prefix_decisions_checked=6,
                source_seed=source_seed,
                historical_receipt_proven=True,
                prefix_checks=[
                    {"symbol": "ETH", "prefix_bars": 2, "full_signal_mask": full_ref, "prefix_signal_mask": prefix_2_ref},
                    {"symbol": "ETH", "prefix_bars": 4, "full_signal_mask": full_ref, "prefix_signal_mask": prefix_4_ref},
                ],
                outcome_availability_artifact=outcome_ref,
            )
        elif key == "data_coverage":
            body.update(
                scope=plan["scope"],
                inputs=[ref(evidence, role="data", status="PASS", rows=len(data_times), scope_rows=len(data_times),
                            duplicate_timestamps=0, grid_gaps=0, grid_extras=0)],
                failed_inputs=[], boundary="synthetic",
            )
        else:
            body.update(ledger_artifact=ref(ledger), ledger={"rows": 1}, rows=1, max_abs_price_error_bps=0.0, max_abs_cost_error_bps=0.0)
        path.write_text(json.dumps(body), encoding="utf-8")
        checks[key] = {"status": "PASS", "evidence": ref(path)}
        if key == "causality":
            checks[key].update(status="NOT_VALIDATED", reason="legacy supplied masks are diagnostic, not raw-prefix execution proof")
    metrics = {
        key: dict(
            return_basis="unlevered_fixed_notional_bps",
            trade_count=0 if key == "train_diagnostic" else 1,
            net_bps=0.0 if key == "train_diagnostic" else -113.0,
            gross_winner_bps=0.0,
            gross_loser_bps=0.0 if key == "train_diagnostic" else -113.0,
            max_dd_bps=0.0 if key == "train_diagnostic" else 113.0,
        )
        for key in ("train_diagnostic", "evaluation", "holdout", "recent_120d")
    }
    report = {"schema_version": "research_report_v1", "candidate_id": candidate, "candidate_version": version, "experiment_id": plan["experiment_id"], "registration": ref(reg_path), "started_at": reg["registered_at"], "finished_at": reg["registered_at"], "training_pnl_included_in_headline": False, "conclusion": "Synthetic contract test; quality not validated", "trials": [{"trial_id": "t1", "status": "FAIL", "artifact": ref(evidence)}], "selected_trial_id": "t1", "artifacts": {"ledger": ref(ledger), "baseline_comparison": ref(evidence), "environment": ref(evidence)}, "metrics": metrics, "checks": checks}
    report_path = root / "governed_report.json"
    report["ledger_dimensions"] = {"scenario_id": "base", "engine": "canonical"}
    human = root / "report.md"
    human.write_text("# Synthetic report\nQuality evidence is incomplete.\n", encoding="utf-8")
    report["artifacts"]["human_report"] = ref(human)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return report_path, plan, report
