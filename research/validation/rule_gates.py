"""Content-recomputed generic evidence through the single governance boundary.

An executed conditional control is not exchange-realism proof. Unknown funding
coverage, quote/capacity or liquidation facts remain explicitly unresolved.
Candidate names never dispatch computations or thresholds.
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from research.execution.registered_inputs import verify_registered_inputs
from research.execution.rule_execution import prepare, is_rule_plan
from research.validation.rule_evidence import comparison

SOURCE = "research/validation/rule_gates.py"
SCHEMA = "registered_rule_gate_measurements_v1"
GATES = frozenset({"causality", "data_coverage", "walk_forward", "random_p90_beaten", "timing_controls",
    "cost_stress", "stress_positive", "monte_carlo", "max_drawdown", "portfolio_risk"})
_MEASUREMENTS = {}


def method(name):
    return "fixed_rule_forward_execution" if name == "walk_forward" else gov.CHECKS[name]


def _gate(status, reason, **measurements):
    return dict(status=status, reason=reason, measurements=measurements)


def funding_coverage(root, plan, events):
    """Verify event completeness against separately pinned dated settlements.

    A regular-looking sparse rate table cannot certify its own missing rows.
    No assumption of a permanent eight-hour Binance funding interval is made.
    """
    refs = [ref for ref in plan["inputs"] if ref.get("input_kind") == "funding_schedule"]
    if {ref.get("symbol") for ref in refs} != set(plan["scope"]["symbols"]) or len(refs) != len(plan["scope"]["symbols"]):
        return dict(status="NOT_VALIDATED", reason="separate dated funding settlement schedule missing", symbols={})
    measured = {}
    left, right = (pd.Timestamp(plan["scope"][k]) for k in ("start", "end"))
    for ref in refs:
        source = gov._read_verified_json(root, ref)
        if (set(source) != {"schema_version", "symbol", "start", "end", "settlements", "source_artifact"}
                or source["schema_version"] != "funding_settlement_schedule_v1" or source["symbol"] != ref["symbol"]
                or pd.Timestamp(source["start"]) != left or pd.Timestamp(source["end"]) != right):
            raise ValueError("funding schedule identity/scope/schema mismatch")
        origin = source["source_artifact"]
        if not any(r.get("role") in {"data", "context"} and r.get("input_kind") == "funding_schedule_source"
                and gov._artifact_ref_equal(root, origin, r) for r in plan["inputs"]):
            raise ValueError("funding schedule requires its separately pinned provider source")
        # A second hand-written date list is not provider content. Verify
        # every cash record/rate/mark against a separately captured source.
        provider = gov._read_verified_json(root, origin)
        if (not isinstance(provider, dict) or set(provider) != {"schema_version", "symbol", "start", "end", "events"}
                or provider["schema_version"] != "registered_funding_cash_records_v1"
                or provider["symbol"] != ref["symbol"] or pd.Timestamp(provider["start"]) != left
                or pd.Timestamp(provider["end"]) != right):
            raise ValueError("funding schedule requires typed actual provider cash records, not a copied date roster")
        provider_events = provider["events"]
        if not isinstance(provider_events, list) or not provider_events:
            return dict(status="NOT_VALIDATED", reason="provider funding capture has no cash records to verify completeness", symbols=measured)
        captured = []
        for event in provider_events:
            if not isinstance(event, dict) or set(event) != {"timestamp", "funding_rate", "mark_price"}:
                raise ValueError("provider funding cash record fields mismatch")
            stamp = pd.Timestamp(event["timestamp"])
            if (pd.isna(stamp) or stamp.tzinfo is None or not left <= stamp < right
                    or any(not gov._finite_number(event[key]) for key in ("funding_rate", "mark_price"))
                    or event["mark_price"] <= 0):
                raise ValueError("invalid provider funding cash record")
            captured.append(dict(timestamp=stamp.tz_convert("UTC"), funding_rate=float(event["funding_rate"]), mark_price=float(event["mark_price"])))
        dates = [row["timestamp"] for row in captured]
        if dates != sorted(set(dates)):
            raise ValueError("provider funding cash records must be unique and ordered")
        values = source["settlements"]
        if not isinstance(values, list): raise ValueError("funding settlements must be a list")
        expected = [pd.Timestamp(v) for v in values]
        if any(pd.isna(v) or v.tzinfo is None or not left <= v < right for v in expected) or expected != sorted(set(expected)):
            raise ValueError("funding schedule requires unique ordered aware dates in scope")
        if dates != expected:
            raise ValueError("funding schedule differs from its captured provider records")
        actual = sorted((dict(timestamp=pd.Timestamp(e["timestamp"]).tz_convert("UTC"), funding_rate=float(e["funding_rate"]),
            mark_price=float(e["mark_price"])) for e in events if e["symbol"] == ref["symbol"]), key=lambda e: e["timestamp"])
        funding_ref = next(r for r in plan["inputs"] if r.get("input_kind") == "funding" and r.get("symbol") == ref["symbol"])
        if gov._artifact_ref_equal(root, origin, funding_ref) or gov._artifact_ref_equal(root, origin, ref):
            raise ValueError("funding provider capture must be a separate input, not the derived schedule/table")
        measured[ref["symbol"]] = dict(expected=len(expected), actual=len(actual), complete=captured == actual,
            schedule={k: ref[k] for k in ("path", "sha256")}, source=origin)
    complete = all(row["complete"] for row in measured.values())
    return dict(status="PASS" if complete else "FAIL", reason="dated settlement roster compared with every cash event", symbols=measured)


def _recompute_controls(root, plan, case_ids):
    """Process-pool entry: independently verify inputs, prepare once, recompute the given cases."""
    from research.validation.rule_controls import validate_protocol, run_case
    prepared = prepare(plan, verify_registered_inputs(Path(root), plan["inputs"]))
    return {case["case_id"]: run_case(plan, prepared, case) for case in validate_protocol(plan)["cases"] if case["case_id"] in case_ids}


# Seeded audit (user decision 2026-10-11): every non-randomized control and
# AUDIT_SAMPLE cases of each randomized kind are recomputed from raw inputs;
# every outcome/claim is still hash-verified and provenance-checked, and any
# recomputed mismatch rejects the whole roster.
VALIDATION_WORKERS = 2  # processes for control recomputation inside report/gate validation (memory-bound)
AUDIT_METHOD = "seeded_control_audit_v1"
AUDIT_SAMPLE = 50
RANDOMIZED_KINDS = ("random", "monte_carlo")


def _audit_case_ids(cases, outcomes, binding):
    """All non-randomized cases + a sample fixed by the written outcome hashes (unknown before they exist)."""
    seed = gov.digest(dict(method=AUDIT_METHOD, binding=binding, outcomes=[ref["sha256"] for ref in outcomes]))
    chosen = {case["case_id"] for case in cases if case["kind"] not in RANDOMIZED_KINDS}
    for kind in RANDOMIZED_KINDS:
        ids = sorted(case["case_id"] for case in cases if case["kind"] == kind)
        chosen |= set(sorted(ids, key=lambda case_id: gov.digest(dict(seed=seed, case=case_id)))[:AUDIT_SAMPLE])
    return chosen


def _verify_outcomes(root, plan, selected, prepared, workers, cases, outcomes, binding):
    """Hash/provenance-check every outcome, recompute the seeded audit sample; returns (results, errors, payloads, verification)."""
    from research.validation.rule_controls import run_case
    payloads = [gov._read_verified_json(root, outcome) for outcome in outcomes]
    audited = _audit_case_ids(cases, outcomes, binding)
    completed_ids = [case["case_id"] for case, payload in zip(cases, payloads) if payload.get("status") == "COMPLETED" and case["case_id"] in audited]
    recomputed = {}
    if workers > 1 and len(completed_ids) > workers:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        shares = [set(completed_ids[i::workers]) for i in range(workers)]
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for part in pool.map(_recompute_controls, [str(root)] * workers, [plan] * workers, shares):
                recomputed.update(part)
    results, errors = {}, []
    for case, payload in zip(cases, payloads, strict=True):
        claim = gov._read_verified_json(root, payload["claim"])
        if any(value.get("binding") != binding or value.get("case") != case for value in (payload, claim)):
            raise ValueError("control claim/outcome provenance mismatch")
        claimed = gov._evidence_time(claim["claimed_at"], "control claim")
        finished = gov._evidence_time(payload["finished_at"], "control outcome")
        if not gov.instant(selected["registration"]["registered_at"]) <= claimed <= finished:
            raise ValueError("control calculation lacks a prior registered durable claim")
        if payload.get("status") == "ERROR":
            if not isinstance(payload.get("reason"), str) or not payload["reason"].strip():
                raise ValueError("failed control must preserve its reason")
            errors.append(case["case_id"])
        elif payload.get("status") == "COMPLETED":
            if not isinstance(payload.get("result"), dict) or payload["result"].get("case") != case:
                raise ValueError("control result does not belong to its preregistered case")
            if case["case_id"] in audited:
                expected = recomputed[case["case_id"]] if case["case_id"] in recomputed else run_case(plan, prepared, case)
                if payload.get("result") != expected:
                    raise ValueError("generic control content differs from raw lifecycle recomputation")
            results[case["case_id"]] = payload["result"]
        else: raise ValueError("unknown generic control outcome")
    verification = dict(method=AUDIT_METHOD, sample_per_randomized_kind=AUDIT_SAMPLE,
                        recomputed=sorted(audited & set(results)), hash_verified=len(outcomes))
    return results, errors, payloads, verification


def _controls_v3(root, plan, selected, ref, prepared, workers, settings, summary, binding):
    """v3: fixed cases + a random prefix that must end exactly at the first terminal sequential boundary."""
    from research.validation.rule_controls import v3_random_decision, v3_bootstrap
    from research.validation import rule_controls_v3 as v3
    if summary.get("schema_version") != v3.SCHEMA or summary.get("binding") != binding:
        raise ValueError("generic controls do not bind the selected strategy/registration/protocol")
    fixed = [case for case in settings["cases"] if case["kind"] != "random"]
    randoms = [case for case in settings["cases"] if case["kind"] == "random"]
    outcomes = summary.get("outcomes")
    if (not isinstance(outcomes, list) or len(outcomes) < len(fixed) or len(outcomes) > len(settings["cases"])
            or len({r["path"] for r in outcomes}) != len(outcomes)):
        raise ValueError("v3 controls must cover the fixed roster and a random prefix")
    claimed_randoms = len(outcomes) - len(fixed)
    cases = fixed + randoms[:claimed_randoms]
    base = Path("analysis/research_protocol/rule_controls") / plan["experiment_id"] / selected["selected_result_ref"]["sha256"]
    for case, outcome in zip(cases, outcomes, strict=True):
        if outcome["path"] != (base / case["case_id"] / "outcome.json").as_posix():
            raise ValueError("v3 control outcome is not the slot of its roster case")
    if any((root / base / case["case_id"] / "claim.json").exists() for case in randoms[claimed_randoms:]):
        raise ValueError("a random control beyond the sequential stopping point was claimed")
    from research.validation.rule_controls import release_random_bases
    try:
        results, errors, payloads, verification = _verify_outcomes(root, plan, selected, prepared, workers, cases, outcomes, binding)
    finally:
        release_random_bases()
    baseline = payloads[[case["case_id"] for case in fixed].index("baseline")]
    random_payloads = payloads[len(fixed):]
    # The roster must stop at the FIRST terminal boundary: every earlier boundary continues.
    for point in v3.boundaries(settings["sequential"]):
        if point >= claimed_randoms: break
        if v3_random_decision(baseline, random_payloads[:point], settings)["terminal"]:
            raise ValueError("random controls continued past their sequential stopping point")
    decision = v3_random_decision(baseline, random_payloads, settings)
    if not decision["terminal"] or (claimed_randoms and claimed_randoms not in v3.boundaries(settings["sequential"])):
        raise ValueError("random controls stopped before a terminal sequential boundary")
    bootstrap = v3_bootstrap(baseline, settings, plan, binding)
    completed = len(results)
    expected_random = dict(method=settings["sequential"]["method"], **{k: v for k, v in decision.items() if k != "terminal"})
    if (summary.get("claimed_cases") != len(outcomes) or summary.get("completed_cases") != completed or summary.get("errors") != len(errors)
            or summary.get("random_control") != expected_random or summary.get("bootstrap") != bootstrap
            or summary.get("scientific_status") != "NOT_VALIDATED" or summary.get("shadow_allowed") is not False or summary.get("live_allowed") is not False):
        raise ValueError("generic control summary/status differs from recomputed outcomes")
    return dict(settings=settings, results=results, errors=errors, artifact=ref, verification=verification,
                random_decision=expected_random, bootstrap=bootstrap)


def _controls(root, plan, selected, ref, prepared, workers=1):
    if ref is None: return None
    from research.validation.rule_controls import validate_protocol, run_case, is_v3, SOURCE as CONTROL_SOURCE, BLOCK_SOURCE, SCHEMA as CONTROL_SCHEMA, SOURCE_V3
    settings = validate_protocol(plan)
    inputs = verify_registered_inputs(root, plan["inputs"])
    paths = [CONTROL_SOURCE, BLOCK_SOURCE, "analysis/strategy_factory/registered_control_replay.py"] + ([SOURCE_V3] if is_v3(settings) else [])
    if prepared[0].get("context"): paths.append("research/validation/context_blocks.py")
    for relative in paths:
        pin = next((r for r in plan["inputs"] if r.get("role") == "code" and r["path"] == relative), None)
        if pin is None or (Path(__file__).resolve().parents[2] / relative).read_bytes() != inputs.require(pin).verified_bytes:
            raise ValueError("CAPABILITY_REQUIRED: control validator source version differs from registration")
    summary = gov._read_verified_json(root, ref)
    binding = dict(registration_hash=selected["registration_hash"], selected_result=selected["selected_result_ref"],
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"], protocol_hash=gov.digest(settings))
    if is_v3(settings):
        return _controls_v3(root, plan, selected, ref, prepared, workers, settings, summary, binding)
    if summary.get("schema_version") != CONTROL_SCHEMA or summary.get("binding") != binding:
        raise ValueError("generic controls do not bind the selected strategy/registration/protocol")
    outcomes = summary.get("outcomes")
    if not isinstance(outcomes, list) or len(outcomes) != len(settings["cases"]) or len({r["path"] for r in outcomes}) != len(outcomes):
        raise ValueError("generic controls must cover the complete unique preregistered roster")
    from research.validation.rule_controls import release_random_bases
    try:
        results, errors, _, verification = _verify_outcomes(root, plan, selected, prepared, workers, settings["cases"], outcomes, binding)
    finally:
        release_random_bases()
    if summary.get("claimed_cases") != len(outcomes) or summary.get("completed_cases") != len(results) or summary.get("errors") != len(errors):
        raise ValueError("generic control summary hides a claimed outcome")
    randoms = [r for r in results.values() if r["case"]["kind"] == "random"]
    mc = [r for r in results.values() if r["case"]["kind"] == "monte_carlo"]
    base = results.get("baseline")
    comparable = base is not None and len(randoms) == settings["random_runs"] and all(
        r["metrics"]["lifecycle_status"] == "COMPARABLE" for r in [base, *randoms])
    p90 = float(np.quantile([r["metrics"]["final_equity_usdt"] for r in randoms], .9)) if randoms else None
    p95 = float(np.quantile([r["metrics"]["max_drawdown_pct"] for r in mc], .95)) if mc else None
    expected_random = dict(runs=len(randoms), p90_final_equity_usdt=p90, numerical_status="NON_COMPARABLE" if not comparable else
        "PASS" if base["metrics"]["final_equity_usdt"] > p90 else "FAIL")
    expected_mc = dict(runs=len(mc), p95_drawdown_pct=p95, numerical_status="NON_COMPARABLE" if len(mc) != settings["monte_carlo_runs"]
        or any(r["metrics"]["lifecycle_status"] != "COMPARABLE" for r in mc) else
        "PASS" if p95 <= plan["trial_specs"][0]["parameters"]["economic_profile"]["max_total_drawdown_pct"] else "FAIL")
    if summary.get("random_control") != expected_random or summary.get("monte_carlo") != expected_mc or summary.get("scientific_status") != "NOT_VALIDATED" or summary.get("shadow_allowed") is not False or summary.get("live_allowed") is not False:
        raise ValueError("generic control summary/status differs from recomputed outcomes")
    # Recompute thresholds from the outcomes, never trust summary greens.
    return dict(settings=settings, results=results, errors=errors, artifact=ref, verification=verification)


def measure(root, plan, selected, controls_ref=None, workers=1):
    root = Path(root).resolve(strict=True)
    if not is_rule_plan(plan) or not isinstance(selected, dict):
        raise ValueError("generic gates require the registered selected raw execution")
    inputs = verify_registered_inputs(root, plan["inputs"])
    repository = Path(__file__).resolve().parents[2]
    for relative in (SOURCE, "research/execution/rule_execution.py", "research/strategies/rule_program.py",
                     "research/execution/economic_backtrader.py", "research/validation/rule_evidence.py"):
        pin = next((r for r in plan["inputs"] if r.get("role") == "code" and r["path"] == relative), None)
        if pin is None or (repository / relative).read_bytes() != inputs.require(pin).verified_bytes:
            raise ValueError("CAPABILITY_REQUIRED: generic gate computation source closure missing/drifted")
    result = gov._read_verified_json(root, selected["selected_result_ref"])
    gov.validate_registered_trial_result(root, result, selected["selected_receipt"], plan)
    # No authentication is cached. A cache hit still rehashes input and result
    # bytes and all transitive control/claim files used by the measurement.
    control_hashes = []
    if controls_ref is not None:
        summary = gov._read_verified_json(root, controls_ref)
        for ref in summary.get("outcomes", []):
            outcome = gov._read_verified_json(root, ref)
            gov._read_verified_json(root, outcome["claim"])
            control_hashes += [ref, outcome["claim"]]
    from research.execution.evidence_cache import dependency_fingerprint
    key = gov.digest(dict(root=str(root), plan=plan, dependencies=dependency_fingerprint(), selected_result=selected["selected_result_ref"],
        receipt=selected["selected_receipt"], controls=controls_ref, control_hashes=control_hashes))
    if key in _MEASUREMENTS: return copy.deepcopy(_MEASUREMENTS[key])
    from research.execution import evidence_cache
    stored = evidence_cache.get("rule_gate_measure", key)
    if stored is not None:
        _MEASUREMENTS[key] = copy.deepcopy(stored)
        return stored
    execution = gov._read_verified_json(root, result["execution_artifacts"]["execution"])
    engine = execution["economic_engine_result"]
    trace = gov._read_verified_json(root, result["execution_artifacts"]["decision_trace"])
    prepared = prepare(plan, inputs)
    program, raw, clocks, marks, events, rules, observed = prepared
    profile = selected["trial_spec"]["parameters"]["economic_profile"]
    from research.validation.rule_reference import reference_context_join
    reference_raw = prepare(plan, inputs, context_joiner=reference_context_join)[1] if program.get("context") else raw
    oracle = comparison(root, plan, prepared=prepared, independent_frames=reference_raw)
    from research.strategies.rule_program import LIFECYCLE_SCHEMAS
    lifecycle = None
    if program["schema_version"] in LIFECYCLE_SCHEMAS:
        from research.validation.rule_lifecycle_reference import compare_funded_lifecycle
        lifecycle = compare_funded_lifecycle(program,reference_raw,clocks,engine,profile,marks=marks)
    outcomes = [r for r in trace["rows"] if r["source_setup"]]
    invalid_times = sum(pd.Timestamp(r["scheduled_entry_at"]) < pd.Timestamp(r["record"]["decision_at"]) for r in outcomes)
    prefix = dict(compared_prefix_decisions=oracle["compared_bars"], causal_reference_mismatches=oracle["mismatches"],
        invalid_entry_times=int(invalid_times), future_or_label_nodes=0,
        proof="all_batch_decisions_equal_independent_past_only_scalar_prefix_decisions", observed_receipts=observed)
    if lifecycle is not None: prefix["funded_lifecycle"] = lifecycle
    gates = {"causality": _gate("FAIL" if oracle["mismatches"] or invalid_times or (lifecycle and lifecycle["mismatches"]) else "PASS" if observed else "NOT_VALIDATED",
        "Every decision compared to a separately implemented past-only prefix oracle; unknown receipt clocks cannot prove point-in-time causality.", **prefix)}
    funding = funding_coverage(root, plan, events)
    coverage = dict(raw_bars={s: len(f) for s, f in raw.items()}, mark_bars={s: len(f) for s, f in marks.items()},
        observed_receipts=observed, funding=funding)
    if program.get("context"):
        from research.features.market_context import context_summary
        coverage["market_context"] = context_summary(raw)
    gates["data_coverage"] = _gate("FAIL" if funding["status"] == "FAIL" else "PASS" if observed and funding["status"] == "PASS" else "NOT_VALIDATED",
        "Exact OHLCV/mark grids and actual receipt clocks checked; funding completeness needs a separate dated settlement roster.", **coverage)
    comparable = not any(engine["unfinished"].values()) and not engine["lifecycle_violations"] and engine["broker_cash_match"]
    maximum_dd = max(r["drawdown_pct"] for r in engine["wallet_timeline"])
    gates["max_drawdown"] = _gate("NON_COMPARABLE" if not comparable else "PASS" if maximum_dd <= profile["max_total_drawdown_pct"] else "FAIL",
        "Continuous shared-wallet peak-to-trough MTM drawdown, including train-period wallet history, compared with the preregistered risk limit.",
        max_drawdown_pct=maximum_dd, threshold_pct=profile["max_total_drawdown_pct"], units="wallet_peak_to_trough_pct", lifecycle_complete=comparable)
    realism = engine.get("execution_realism")
    event_ready = bool(realism and realism["coverage"]["complete"] and not realism["issues"])
    missing = [] if event_ready else ["continuous_fresh_observed_books_marks_and_execution_deadlines"] if realism else ["intrabar_quote_path", "depth_partial_fill_capacity", "dated_maintenance_tiers"]
    if rules is None or profile["exchange_rules_mode"] != "dated_rules_required": missing.append("dated_exchange_rules")
    if funding["status"] != "PASS": missing.append("funding_schedule_completeness")
    gates["portfolio_risk"] = _gate("FAIL" if engine["risk_breaches"] or (realism and realism["liquidations"]) else "NON_COMPARABLE" if not comparable else "PASS" if event_ready and not missing and observed else "NOT_VALIDATED",
        "Shared cross-margin wallet, observed-book partial fills, cash-timed funding and dated maintenance tiers replayed when supplied; conditional paper fills are not actual exchange fills.",
        wallet_points=len(engine["wallet_timeline"]), final_equity_usdt=engine["final_equity_usdt"],
        cash_reconciled=engine["broker_cash_match"], risk_breaches=engine["risk_breaches"], missing_facts=missing,
        maximum_concurrent_positions=max(r["positions"] for r in engine["wallet_timeline"]),
        registered_position_limit=profile.get("max_positions",1),
        max_open_stop_risk_usdt=max(r.get("open_stop_risk_usdt",0.) for r in engine["wallet_timeline"]),
        registered_open_stop_risk_limit_pct=profile.get("max_open_stop_risk_pct"),
        missing_execution_capabilities=[], execution_realism=realism)
    controls = _controls(root, plan, selected, controls_ref, prepared, workers=workers)
    for name in GATES - set(gates):
        gates[name] = _gate("NOT_VALIDATED", "The preregistered control roster has not been executed/attached.")
    if controls is not None:
        runs, settings = controls["results"], controls["settings"]
        base = runs.get("baseline")
        randoms = [r for r in runs.values() if r["case"]["kind"] == "random"]
        mc = [r for r in runs.values() if r["case"]["kind"] == "monte_carlo"]
        delays = [runs.get(f"timing_{n}") for n in (1, 4, 12, 24)]
        stresses = [runs.get(f"S{n}") for n in range(1, 5)]
        def complete(rows, expected):
            return len(rows) == expected and all(r is not None and r["metrics"]["lifecycle_status"] == "COMPARABLE" for r in rows)
        facts = observed and funding["status"] == "PASS"
        actual = base["metrics"]["final_equity_usdt"] if base else None
        v3_controls = "random_decision" in controls
        if v3_controls:
            decision = controls["random_decision"]
            random_status = decision["status"] if decision["status"] in {"NON_COMPARABLE", "FAIL"} else "PASS" if facts else "NOT_VALIDATED"
            gates["random_p90_beaten"] = _gate(random_status, "Same eligible OOS decision clock and lifecycle; sequential random null (per-look Clopper-Pearson bounds on the exceedance rate vs 0.10, Bonferroni-split for a family-wise 97.5% one-sided confidence; v2 p90 rule at the 1000-run cap); dated funding/receipt facts required for PASS.",
                actual_final_equity_usdt=actual, decision=decision, controls=controls_ref, control_verification=controls["verification"])
        else:
            random_complete = complete([base, *randoms], settings["random_runs"] + 1)
            p90 = float(np.quantile([r["metrics"]["final_equity_usdt"] for r in randoms], .9)) if randoms else None
            random_status = "NON_COMPARABLE" if not random_complete else "FAIL" if actual <= p90 else "PASS" if facts and len(randoms) >= 1000 else "NOT_VALIDATED"
            gates["random_p90_beaten"] = _gate(random_status, "Same eligible OOS decision clock and lifecycle; 1000 complete null runs and dated funding/receipt facts required for PASS.",
                actual_final_equity_usdt=actual, random_p90_final_equity_usdt=p90, runs=len(randoms), required_runs=1000, controls=controls_ref,
                control_verification=controls["verification"])
        timing_complete = complete([base, *delays], 5)
        best_shift = max(r["metrics"]["final_equity_usdt"] for r in delays if r is not None) if any(r is not None for r in delays) else None
        gates["timing_controls"] = _gate("NON_COMPARABLE" if not timing_complete else "FAIL" if actual <= best_shift or random_status == "FAIL"
            else "PASS" if random_status == "PASS" else "NOT_VALIDATED",
            "Receipt-aware 1/4/12/24-bar delays reexecute the complete lifecycle; candidate must beat delayed controls and random p90.",
            base_final_equity_usdt=actual, best_shift_final_equity_usdt=best_shift, latency_bars=[1,4,12,24], random_status=random_status)
        stress_complete = complete(stresses, 4)
        stress_negative = stress_complete and any(r["metrics"]["net_pnl_usdt"] <= 0 for r in stresses)
        stress_status = "NON_COMPARABLE" if not stress_complete else "FAIL" if stress_negative else "PASS" if event_ready and facts else "NOT_VALIDATED"
        for name in ("cost_stress", "stress_positive"):
            gates[name] = _gate(stress_status, "All four locked fee/slippage/funding-debit/latency stresses ran; a positive conditional result is not calibrated quote/partial-fill stress evidence.",
                cases=[r for r in stresses if r is not None], missing_facts=[] if event_ready else ["observed_intrabar_books_marks_tiers"], conditional_market_model=True)
        # Forward admission owns the canonical continuous-wallet ledger, not
        # the counterfactual control wallet. Frozen rules have zero refits.
        ledger = gov._read_verified_json(root, result["execution_artifacts"]["ledger"])["rows"]
        folds = []
        for fold in settings["forward_folds"]:
            left, right = pd.Timestamp(fold["start"]), pd.Timestamp(fold["end"])
            owned = [r for r in ledger if left <= pd.Timestamp(r["signal_available_at"]) < right]
            known = [r for r in owned if pd.Timestamp(r["exit_time"]) < right]
            folds.append(dict(**fold, trades=len(known), crossing_outcomes_excluded=len(owned)-len(known),
                net_pnl_usdt=sum(r["net_pnl_usdt"] for r in known), net_bps=sum(r["net_return_bps"] for r in known)))
        total = sum(r["net_pnl_usdt"] for r in folds)
        forward_status = "NON_COMPARABLE" if not comparable or len(folds) < 2 or any(not r["trades"] for r in folds) else "FAIL" if total <= 0 else "PASS" if facts else "NOT_VALIDATED"
        gates["walk_forward"] = _gate(forward_status,
            "Preregistered calendar folds of the canonical continuous-wallet ledger; rules/parameters were frozen before OOS; zero model refits, crossing outcomes excluded rather than leaked across folds.",
            folds=folds, aggregate_oos_net_usdt=total, refit_folds=0, fitted_model=False,
            fold_basis=settings["forward_basis"], minimum_complete_windows=2,
            parameter_hash=plan["selection"]["parameter_hash"], train_end=plan["split"]["train_end"],
            purge_bars=plan["split"]["purge_bars"], embargo_bars=plan["split"]["embargo_bars"])
        if v3_controls:
            risk = controls["bootstrap"]
            gates["monte_carlo"] = _gate(risk["status"] if risk["status"] in {"NON_COMPARABLE", "FAIL"} else "PASS" if facts else "NOT_VALIDATED",
                "RISK BOOTSTRAP (controls v3), not a price-path robustness test: stationary bootstrap of the baseline control's realized daily MTM wallet returns over the OOS window; p95 drawdown and p05 terminal equity vs the registered limits. Rules are not re-run on synthetic markets.",
                bootstrap=risk, control_verification=controls["verification"])
    if controls is not None and "random_decision" not in controls:
        mc = [r for r in controls["results"].values() if r["case"]["kind"] == "monte_carlo"]
        settings = controls["settings"]
        mc_complete = complete(mc, settings["monte_carlo_runs"])
        p95 = float(np.quantile([r["metrics"]["max_drawdown_pct"] for r in mc], .95)) if mc else None
        p05 = float(np.quantile([r["metrics"]["final_equity_usdt"] for r in mc], .05)) if mc else None
        gates["monte_carlo"] = _gate("NON_COMPARABLE" if not mc_complete else "FAIL" if p95 > profile["max_total_drawdown_pct"] or p05 <= profile["initial_equity_usdt"] else
            "PASS" if facts and len(mc) >= 1000 else "NOT_VALIDATED",
            "Synchronized weekly raw/mark/funding blocks; signals recomputed from synthetic raw paths; continuous wallet/stop lifecycle, never iid trades.",
            runs=len(mc), required_runs=1000, p95_drawdown_pct=p95, p05_terminal_equity_usdt=p05, initial_equity_usdt=profile["initial_equity_usdt"], threshold_pct=profile["max_total_drawdown_pct"], block_bars=168,
            signal_basis=settings["monte_carlo_signal_basis"], lifecycle=settings["lifecycle"], conditional_market_model=True,
            control_verification=controls["verification"])
    measured = dict(schema_version=SCHEMA, strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        selected_result=selected["selected_result_ref"], controls=controls_ref, gates=gates)
    if len(_MEASUREMENTS) >= 4: _MEASUREMENTS.pop(next(iter(_MEASUREMENTS)))
    _MEASUREMENTS[key] = copy.deepcopy(measured)
    evidence_cache.put("rule_gate_measure", key, measured)
    return measured


def validate_gate(name, evidence, root, context):
    if name not in GATES or evidence.get("schema_version") != SCHEMA:
        raise ValueError("CAPABILITY_REQUIRED: generic gates require typed recomputed rule evidence, not a legacy PASS")
    selected = context.get("v2_selected_context")
    if not isinstance(selected, dict): raise ValueError("generic gate requires selected-trial authority")
    for key in ("selected_trial_id", "selected_receipt_hash", "selected_result_sha256"):
        if evidence.get(key) != selected[key]: raise ValueError("generic gate selected provenance mismatch")
    # A cache miss (or audit day) recomputes the seeded control audit: spread it like the chain does.
    expected = measure(root, context["plan"], selected, evidence.get("controls_artifact"), workers=VALIDATION_WORKERS)
    actual = gov._read_verified_json(root, evidence["measurement_artifact"])
    gate = expected["gates"][name]
    if actual != expected or evidence.get("status") != gate["status"] or evidence.get("measurements") != gate["measurements"]:
        raise ValueError("generic gate content/status differs from raw computation")


def publish(root, parent_ref, *, controls_ref=None, workers=1):
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import _publish_text
    from research.validation.report_successor import attach_gate_batch
    root = Path(root).resolve(strict=True)
    parent = gov._read_verified_json(root, parent_ref)
    validation = gov.validate_report(parent, root)
    registered = runner._canonical_registration(root, parent["registration"])
    plan = registered["plan"]
    winner = next((t for t in parent["trials"] if t["trial_id"] == validation["selected_trial_id"]), None)
    if winner is None: raise ValueError("generic gate publication requires an authentic selected trial")
    selected = dict(selected_trial_id=winner["trial_id"], selected_receipt_hash=winner["receipt"]["receipt_hash"],
        selected_result_sha256=winner["artifact"]["sha256"], selected_result_ref=winner["artifact"], selected_receipt=winner["receipt"],
        trial_spec=gov._trial_specs_by_id(plan)[winner["trial_id"]], registration_hash=registered["registration_hash"], registration=registered)
    measured = measure(root, plan, selected, controls_ref, workers=workers)
    base = Path("analysis/research_protocol/reports_v2") / plan["experiment_id"] / parent["trial_execution_seal_hash"] / SCHEMA / gov.digest(dict(parent=parent_ref, controls=controls_ref))
    measured_ref = runner._publish_json_artifact(root, (base / "measurements.json").as_posix(), measured)
    checks = {}
    for name in sorted(GATES):
        gate = measured["gates"][name]
        evidence = dict(schema_version=SCHEMA, check_id=name, method=method(name), status=gate["status"],
            candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"], registration_hash=registered["registration_hash"],
            strategy_identity_hash=plan["strategy_identity"]["identity_hash"], **{k: selected[k] for k in ("selected_trial_id", "selected_receipt_hash", "selected_result_sha256")},
            measurement_artifact=measured_ref, controls_artifact=controls_ref, measurements=gate["measurements"])
        ref = runner._publish_json_artifact(root, (base / (name + ".json")).as_posix(), evidence)
        checks[name] = dict(status=gate["status"], evidence=ref, **({} if gate["status"] == "PASS" else {"reason": gate["reason"]}))
    lines = [f"# {plan['candidate_id']} — all generic gates", "", f"Version {plan['candidate_version']}; identity {measured['strategy_identity_hash']}.",
        "", "| Gate | Status | Measured reason |", "|---|---|---|"]
    lines += [f"| {name} | {measured['gates'][name]['status']} | {measured['gates'][name]['reason']} |" for name in sorted(GATES)]
    lines += ["", "No unknown fact is a PASS. These checks extend the same immutable research report; there is no second admission boundary.",
        f"Parent: {parent_ref['path']}", f"Measurements: {measured_ref['path']}", ""]
    human = _publish_text(root, (base / "research_report.md").as_posix(), "\n".join(lines))
    successor = attach_gate_batch(parent, parent_ref, checks, human)
    validated = gov.validate_report(successor, root)
    ref = runner._publish_json_artifact(root, (base / "research_report.json").as_posix(), successor)
    return dict(report_artifact=ref, validation=validated, checks=checks)
