"""Preregister and execute the complete fixed-risk LONG diagnostic test roster.

This CLI uses governance registration/claim/result/report for the selected
strategy. Its predeclared validation cases have durable claims, failures and
hash-bound results, but do NOT create a competing shadow admission boundary.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames
from research.execution.registered_inputs import verify_registered_inputs
from research.validation import economic_assessment as checks


_WORKER = None
_INPUTS = None
MODULE_PATH = "analysis/strategy_factory/registered_long_gate_assessment.py"
PINNED = {MODULE_PATH, checks.SOURCE_PATH, "research/validation/long_reference.py",
          "analysis/strategy_factory/registered_short_raw_reference.py", "research/validation/financial_long_independent.py"}


def prepare_plan(root, parent, experiment_id, random_runs=1000):
    from analysis.strategy_factory.registered_long_economic_execution import is_economic_plan
    if not is_economic_plan(parent):
        raise ValueError("assessment requires the current exact financial LONG version")
    plan = copy.deepcopy(parent)
    plan.update(experiment_id=experiment_id, change_scope=["validation"],
        question="Measure all executable controls on the unchanged fixed-risk LONG, separating numerical failures from unavailable historical market facts.",
        hypothesis="The same executable fixed LONG outperforms registered random/latency controls and survives funding/cost stress without retrospective parameter selection.",
        falsification="Nonpositive recent/forward/stress return, failure to beat random p90, excess risk or missing historical market facts prevents admission.")
    paths = {r["path"] for r in plan["inputs"] if r.get("role") == "code"} | PINNED
    plan["inputs"] = [r for r in plan["inputs"] if r.get("role") != "code"] + [
        dict(path=path, role="code", sha256=gov.file_hash(Path(root) / path)) for path in sorted(paths)]
    # Executable strategy/profile/recipe bytes are unchanged: this is a new
    # immutable validation registration, not a silently altered strategy.
    plan["financial_validation_schedule"] = checks.locked_schedule(plan, random_runs=random_runs)
    checks.validate_schedule(plan)
    gov.validate_plan(plan, root)
    return plan


def _binding(registration, result_ref):
    plan = registration["plan"]
    return dict(experiment_id=plan["experiment_id"], registration_hash=registration["registration_hash"],
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"], selected_result_artifact=result_ref,
        schedule_sha256=gov.digest(checks.validate_schedule(plan)))


def _initialize(root, registration_ref, result_ref):
    global _WORKER, _INPUTS
    root = Path(root)
    registration = runner._canonical_registration(root, registration_ref)
    plan = registration["plan"]
    inputs = verify_registered_inputs(root, plan["inputs"])
    for path in PINNED:
        ref = next(r for r in plan["inputs"] if r.get("path") == path and r.get("role") == "code")
        if (Path(__file__).resolve().parents[2] / path).read_bytes() != inputs.require(ref).verified_bytes:
            raise ValueError("validation worker source drift: " + path)
    result = gov._read_verified_json(root, result_ref)
    artifacts = result["execution_artifacts"]
    _, frame_bytes = gov._read_verified_bytes(root, artifacts["engine_frames_snapshot"], "financial validation frames")
    frames = checks.evaluation_frames(deserialize_engine_frames(frame_bytes), plan["split"]["evaluation_start"])
    marks, events = checks.load_financial_inputs(plan, inputs, frames)
    _WORKER = (plan, plan["trial_specs"][0], frames, marks, events)
    _INPUTS = inputs


def _execute_case(case):
    started = time.monotonic()
    actual_start = datetime.now(timezone.utc).isoformat()
    summary, engine = checks.run_case(*_WORKER, case)
    if case["kind"] == "baseline":
        plan, spec, frames, marks, events = _WORKER
        summary["source_audit"] = checks.source_audit(plan, _INPUTS)
        try:
            oracle_frames, independent = checks.independent_raw(plan, _INPUTS, frames)
            oracle = checks.run_case(plan, spec, oracle_frames, marks, events, case)[1]
            parity = {k: checks.lifecycle_semantics(oracle[k]) == checks.lifecycle_semantics(engine[k])
                for k in ("trades", "decisions", "events", "orders", "unfinished")}
            independent.update(lifecycle_parity=parity, numerical_status="PASS" if all(parity.values()) and independent["numerical_status"] == "PASS" else "FAIL")
        except Exception as exc:
            independent = dict(status="NOT_VALIDATED", numerical_status="NON_COMPARABLE", reason=str(exc))
        summary["independent_signal"] = independent
    # Wall time is operational metadata, not part of a deterministic comparison.
    return dict(summary=summary, elapsed_seconds=time.monotonic() - started, execution_started_at=actual_start)


def validate_case_payload(payload, binding, case, claim_ref, claim, result_started_at):
    if payload.get("binding") != binding or payload.get("case") != case or payload.get("claim") != claim_ref:
        raise ValueError("case result identity/claim binding mismatch")
    if (claim.get("binding") != binding or claim.get("case") != case
            or gov.instant(claim["claimed_at"]) > gov.instant(result_started_at)):
        raise ValueError("case execution did not follow its predeclared durable claim")
    if payload["status"] == "COMPLETED":
        summary = payload.get("summary")
        if not isinstance(summary, dict) or summary.get("case") != case:
            raise ValueError("validation case lacks actual calculation")
        metrics = checks.metrics(dict(trades=summary["trades"],
            final_equity_usdt=summary["metrics"]["final_equity_usdt"], final_cash_usdt=summary["metrics"]["final_cash_usdt"],
            wallet_timeline=[dict(drawdown_pct=summary["metrics"]["max_drawdown_pct"])],
            funding_cash_events=[dict(amount_usdt=r["funding_pnl_usdt"]) for r in summary["trades"]],
            risk_breaches=summary["metrics"]["risk_breaches"], unfinished=summary["metrics"]["unfinished"],
            lifecycle_violations=summary["metrics"].get("lifecycle_violations"),
            broker_cash_match=summary["metrics"]["lifecycle_status"] == "COMPARABLE"), 200.)
        for key in ("closed_trades", "net_pnl_usdt", "profit_factor", "stops", "funding_pnl_usdt"):
            actual, expected = summary["metrics"][key], metrics[key]
            if actual is None or expected is None:
                if actual != expected:
                    raise ValueError("case metric differs from its trade ledger")
            elif not math_isclose(actual, expected):
                raise ValueError("case metric differs from its trade ledger: " + key)
    elif payload["status"] != "ERROR" or not payload.get("reason"):
        raise ValueError("unknown/missing validation case outcome")


def math_isclose(a, b):
    import math
    return not isinstance(a, bool) and not isinstance(b, bool) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8)


def run_assessment(root, registration_ref, *, workers=6):
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report, _publish_text
    root = Path(root).resolve(strict=True)
    registration = runner._canonical_registration(root, registration_ref)
    plan = registration["plan"]
    schedule = checks.validate_schedule(plan)
    outcome = runner.run_registered_trial(root, registration_ref, plan["trial_specs"][0]["trial_id"])
    if outcome["status"] != "RESEARCH_MORE":
        raise ValueError("financial selected trial failed; inspect its registered error before validation")
    result_ref = outcome["result_artifact"]
    terminal = publish_terminal_report(root, registration_ref)
    binding = _binding(registration, result_ref)
    base = Path("analysis/research_protocol/financial_validation_replays_v2") / registration["registration_hash"]
    outcomes, pending = {}, []
    for case in schedule["cases"]:
        case_base = base / case["case_id"]
        claim_path, result_path = case_base / "claim.json", case_base / "result.json"
        if (root / claim_path).exists():
            claim = gov.read(root / claim_path)
            claim_ref = dict(path=claim_path.as_posix(), sha256=gov.file_hash(root / claim_path))
            if claim.get("case") != case or claim.get("binding") != binding:
                raise ValueError("validation case claim changed")
            if not (root / result_path).exists():
                # An interruption consumes a claim. Never erase or rerun it
                # unnoticed: explicit new registration is required.
                raise ValueError("interrupted validation claim requires a new registered roster: " + case["case_id"])
            ref = dict(path=result_path.as_posix(), sha256=gov.file_hash(root / result_path))
            value = gov._read_verified_json(root, ref)
            validate_case_payload(value, binding, case, claim_ref, claim, value.get("execution_started_at", value["started_at"]))
            outcomes[case["case_id"]] = ref
        else:
            pending.append((case, case_base))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    # Every submitted case has its durable claim BEFORE worker initialization,
    # input loading, null-mask generation or engine execution.
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize,
            initargs=(str(root), registration_ref, result_ref)) as pool:
        futures = {}
        for case, case_base in pending:
            now = datetime.now(timezone.utc).isoformat()
            claim = dict(schema_version="registered_validation_case_claim_v1", binding=binding, case=case, claimed_at=now)
            claim_ref = runner._publish_json_artifact(root, (case_base / "claim.json").as_posix(), claim)
            future = pool.submit(_execute_case, case)
            futures[future] = (case, case_base, claim_ref, now)
        for future in as_completed(futures):
            case, case_base, claim_ref, started = futures[future]
            payload = dict(binding=binding, case=case, claim=claim_ref, started_at=started,
                finished_at=datetime.now(timezone.utc).isoformat())
            try:
                payload.update(status="COMPLETED", **future.result())
                validate_case_payload(payload, binding, case, claim_ref, gov._read_verified_json(root, claim_ref), payload["execution_started_at"])
            except Exception as exc:
                payload.update(status="ERROR", reason=type(exc).__name__ + ": " + str(exc))
            ref = runner._publish_json_artifact(root, (case_base / "result.json").as_posix(), payload)
            outcomes[case["case_id"]] = ref
            count = len(outcomes)
            if case["kind"] != "random" or count % 25 == 0:
                print(json.dumps(dict(completed=count, total=len(schedule["cases"]), case=case["case_id"],
                    status=payload["status"], metrics=payload.get("summary", {}).get("metrics")), ensure_ascii=True), flush=True)
    _initialize(str(root), registration_ref, result_ref)
    full = gov._read_verified_json(root, gov._read_verified_json(root, result_ref)["execution_artifacts"]["execution"])["economic_engine_result"]
    cases = [gov._read_verified_json(root, outcomes[c["case_id"]]) for c in schedule["cases"]]
    errors = [c for c in cases if c["status"] != "COMPLETED"]
    values = {c["case"]["case_id"]: c["summary"] for c in cases if c["status"] == "COMPLETED"}
    plan, spec, frames, marks, events = _WORKER
    inputs = verify_registered_inputs(root, plan["inputs"])
    baseline_engine = checks.run_case(plan, spec, frames, marks, events, schedule["cases"][0])[1]
    # Warm-up removal must NOT silently change the registered financial result.
    if checks.lifecycle_semantics(baseline_engine["trades"]) != checks.lifecycle_semantics(full["trades"]):
        raise ValueError("evaluation-only gate execution differs from registered full warm-up lifecycle")
    baseline = values.get("baseline")
    if baseline is None:
        raise ValueError("baseline validation case failed; all durable errors have been retained")
    audit, independent = baseline["source_audit"], baseline["independent_signal"]
    random = checks.compare_random(baseline, [v for v in values.values() if v["case"]["kind"] == "random"], schedule["random_runs"]) if not errors else dict(numerical_status="NON_COMPARABLE", errors=len(errors))
    assessment = dict(schema_version=checks.SCHEMA, binding=binding, source_report=terminal["report_artifact"],
        case_results=outcomes, claimed_cases=len(cases), completed_cases=len(cases)-len(errors), errors=errors,
        source_audit=audit, independent_signal=independent,
        causality=dict(status="NOT_VALIDATED", reason="Historical observed availability clocks are missing. Exhaustive raw-prefix causality is not substitutable with a same-code replay or sampled prefixes.",
            checked_decisions=len(full["decisions"]), native_trial_validator_checked_declared_clock_order=True,
            verified_raw_prefixes=0, exhaustive_raw_prefix_status="NOT_EXECUTED_MISSING_POINT_IN_TIME_PREREQUISITE"),
        random_control=random, portfolio=checks.portfolio_bounds(baseline_engine, marks, spec["parameters"]["economic_profile"]),
        monte_carlo=gov._read_verified_json(root, gov._read_verified_json(root, result_ref)["execution_artifacts"]["portfolio_diagnostic"])["hourly_calendar_monte_carlo"],
        scientific_status="NOT_VALIDATED", shadow_permission="SHADOW_PAUSED", live_permission="BLOCKED")
    assessment_ref = runner._publish_json_artifact(root, (base / "assessment.json").as_posix(), assessment)
    lines = ["# LONG — aynı risk sürümünün toplu kontrolü", "", f"Deney: `{plan['experiment_id']}`; sürüm: `{plan['candidate_version']}`.",
        "", "200 USDT başlangıç, işlem başına 10 USDT teminat / 50 USDT pozisyon, 5x, %2 mark stop. Sinyal ve risk parametreleri değiştirilmedi.",
        "", f"Kayıt: {registration_ref['path']} ({registration_ref['sha256']})", f"Temel rapor: {terminal['report_artifact']['path']}",
        f"Toplu kanıt: {assessment_ref['path']} ({assessment_ref['sha256']})", "", "| Gerçek motor koşusu | İşlem | Net USDT | MTM DD % | Sayısal sonuç |", "|---|---:|---:|---:|---|"]
    for case in schedule["cases"]:
        if case["kind"] == "random":
            continue
        value = values.get(case["case_id"])
        if not value:
            lines.append(f"| {case['case_id']} | — | — | — | ERROR |")
            continue
        metric = value["metrics"]
        status = metric["lifecycle_status"] if metric["lifecycle_status"] != "COMPARABLE" else "PASS" if metric["net_pnl_usdt"] > 0 else "FAIL"
        lines.append(f"| {case['case_id']} | {metric['closed_trades']} | {metric['net_pnl_usdt']:.6f} | {metric['max_drawdown_pct']:.4f} | {status} |")
    lines += ["", "## Random", "", "```json", json.dumps(random, indent=2), "```", "", "## Bağımsız ham sinyal", "", "```json", json.dumps(independent, indent=2), "```",
        "", "## İleri dönemler (sabit kural, refit iddiası yok)", "", "```json", json.dumps(values.get("forward", {}).get("folds", []), indent=2), "```",
        "", "## Monte Carlo / portföy", "", "```json", json.dumps({k:v for k,v in assessment["monte_carlo"].items() if k != "paths"}, indent=2), "```", "", "```json", json.dumps(assessment["portfolio"], indent=2), "```",
        "", "## Kabul sınırı", "", "Sayısal PASS bilimsel/shadow PASS değildir. Kaynak receipt zamanları, tarihsel borsa filtre/tierleri, gerçek depth/partial-fill/liquidation kanıtı mevcut değil. Nedensellik tam prefix testi bu eksik PIT önkoşulu nedeniyle çalıştırılmadı. MC koşullu ortak saatlik MTM increment blok-bootstrap; blok birleşiminde strateji/risk yeniden simüle edilmiyor.",
        "", "Temel rapordaki son 120 gün FAIL'i korunur; bu batch başka kapıları sahte PASS yapmaz. Sunucu/live değişmedi."]
    human_ref = _publish_text(root, (base / "assessment.md").as_posix(), "\n".join(lines)+"\n")
    print(json.dumps(dict(assessment=assessment_ref, human=human_ref, random=random, independent=independent), indent=2, ensure_ascii=True), flush=True)
    return dict(assessment=assessment_ref, human=human_ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-plan")
    parser.add_argument("--experiment-id")
    parser.add_argument("--registration")
    parser.add_argument("--random-runs", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error("workers must be in [1,8]")
    if args.registration:
        path = Path(args.registration)
        ref = dict(path=path.as_posix(), sha256=gov.file_hash(gov.ROOT / path))
    else:
        if not args.base_plan or not args.experiment_id:
            parser.error("base-plan and experiment-id are required for a new registration")
        plan = prepare_plan(gov.ROOT, gov.read(gov.ROOT / args.base_plan), args.experiment_id, args.random_runs)
        runner._publish_json_artifact(gov.ROOT, f"analysis/research_protocol/plans/{args.experiment_id}/research_plan.json", plan)
        registration = gov.register(plan, gov.ROOT)
        ref = dict(path=registration.relative_to(gov.ROOT).as_posix(), sha256=gov.file_hash(registration))
    print(json.dumps(dict(registration=ref)), flush=True)
    if not args.prepare_only:
        run_assessment(gov.ROOT, ref, workers=args.workers)


if __name__ == "__main__":
    main()
