"""Attach completed financial diagnostics to the EXISTING report/gate boundary.

No scientific PASS is inferred from a conditional numerical comparison. Every
change is a normal immutable single-gate successor; baseline metrics, trials,
selection and unrelated gates cannot be overwritten by this reporting adapter.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_trial_reporting import _publish_text
from research.validation.report_successor import attach_gate_update
from research.validation import economic_assessment as calc
from analysis.strategy_factory.registered_long_gate_assessment import validate_case_payload


def _ref(root, relative):
    root = Path(root).resolve(strict=True)
    path = Path(relative)
    if path.is_absolute() or path.suffix.lower() != ".json" or any(part.startswith(".") for part in path.parts):
        raise ValueError("report input must be a public root-relative JSON artifact")
    resolved = (root/path).resolve(strict=True)
    resolved.relative_to(root)
    return dict(path=path.as_posix(), sha256=gov.file_hash(resolved))


def _followup(root, reference, identity_hash, selected_engine):
    value = gov._read_verified_json(root, reference)
    registration = runner._canonical_registration(root, value["registration"])
    if registration["plan"]["strategy_identity"]["identity_hash"] != identity_hash:
        raise ValueError("supplemental proof has a different strategy identity")
    result = gov._read_verified_json(root, value["selected_result"])
    execution = gov._read_verified_json(root, result["execution_artifacts"]["execution"])
    if (execution["strategy_identity_hash"] != identity_hash or
            execution["economic_engine_result"]["economic_input_hash"] != selected_engine["economic_input_hash"]):
        raise ValueError("supplemental proof is not bound to the same selected financial input")
    return value, registration["plan"]


def publish(root, assessment_ref, independent_ref, *, causality_ref=None, portfolio_mc_ref=None):
    root = Path(root).resolve(strict=True)
    assessment = gov._read_verified_json(root, assessment_ref)
    independent = gov._read_verified_json(root, independent_ref)
    parent_ref = assessment["source_report"]
    report = gov._read_verified_json(root, parent_ref)
    validation = gov.validate_report(report, root)
    registration = runner._canonical_registration(root, report["registration"])
    plan = registration["plan"]
    schedule = calc.validate_schedule(plan)
    binding = assessment["binding"]
    if (binding["registration_hash"] != registration["registration_hash"]
            or binding["strategy_identity_hash"] != report["strategy_identity_hash"]
            or binding["schedule_sha256"] != gov.digest(schedule)):
        raise ValueError("assessment is not bound to this registered report")
    expected_ids = {c["case_id"] for c in schedule["cases"]}
    if set(assessment["case_results"]) != expected_ids or assessment["completed_cases"] != len(expected_ids) or assessment["errors"]:
        raise ValueError("cannot report an incomplete/failed validation roster as completed")
    cases = {}
    for case in schedule["cases"]:
        payload = gov._read_verified_json(root, assessment["case_results"][case["case_id"]])
        claim = gov._read_verified_json(root, payload["claim"])
        validate_case_payload(payload, binding, case, payload["claim"], claim, payload["execution_started_at"])
        if payload["status"] != "COMPLETED":
            raise ValueError("case is not completed")
        cases[case["case_id"]] = payload["summary"]
    if calc.compare_random(cases["baseline"], [v for v in cases.values() if v["case"]["kind"] == "random"], schedule["random_runs"]) != assessment["random_control"]:
        raise ValueError("random result is not derived from the complete null roster")
    oracle_reg = runner._canonical_registration(root, independent["registration"])
    if oracle_reg["plan"]["strategy_identity"]["identity_hash"] != report["strategy_identity_hash"]:
        raise ValueError("independent followup strategy identity differs from assessment")
    actual_result = gov._read_verified_json(root, binding["selected_result_artifact"])
    selected_execution = gov._read_verified_json(root, actual_result["execution_artifacts"]["execution"])
    selected_engine = selected_execution["economic_engine_result"]
    from research.execution.registered_inputs import verify_registered_inputs
    from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames
    from analysis.strategy_factory.registered_control_replay import _eligible_clock
    from analysis.strategy_factory.registered_long_economic_execution import _execution_contract
    from research.validation.financial_reconciliation import reconcile
    inputs = verify_registered_inputs(root,plan["inputs"])
    _, frame_bytes = gov._read_verified_bytes(root, actual_result["execution_artifacts"]["engine_frames_snapshot"], "assessment raw cash QA")
    frames = calc.evaluation_frames(deserialize_engine_frames(frame_bytes),plan["split"]["evaluation_start"])
    _, funding = calc.load_financial_inputs(plan,inputs,frames)
    profile = plan["trial_specs"][0]["parameters"]["economic_profile"]
    cash_qa = {name:reconcile(value["trades"],funding,profile,value["case"]) for name,value in cases.items()}
    if any(value["status"] != "PASS" for value in cash_qa.values()):
        raise ValueError("actual raw funding/price/cost cash reconciliation failed")
    _, config = _execution_contract(plan,plan["trial_specs"][0])
    for value in cases.values():
        for row in value["trades"]:
            extension = (config.get("extensions") or {}).get(row["symbol"])
            maximum = extension["horizon"] if extension else config["horizon"]
            if row["bars_held"] > maximum:
                raise ValueError("trade exceeds its own symbol-specific lifecycle horizon")
    eligible,_ = _eligible_clock(frames,config)
    clocks = {symbol:set(frames[symbol].index[indices]) for symbol,indices in eligible.items()}
    if any(pd_timestamp(row["signal_time"]) not in clocks[row["symbol"]] for row in cases["baseline"]["trades"]):
        raise ValueError("baseline includes trades outside the null placement clock; a newly claimed matched-clock execution is required")
    oracle_result = gov._read_verified_json(root, independent["selected_result"])
    for key in ("execution", "ledger"):
        actual = gov._read_verified_json(root, actual_result["execution_artifacts"][key])
        oracle = gov._read_verified_json(root, oracle_result["execution_artifacts"][key])
        if key == "execution":
            if actual["economic_engine_result"]["economic_input_hash"] != independent["selected_economic_input_hash"] or (
                    independent["selected_economic_input_hash"] != oracle["economic_engine_result"]["economic_input_hash"]):
                raise ValueError("independent proof does not compare this exact financial input")
        elif calc.lifecycle_semantics(actual["rows"]) != calc.lifecycle_semantics(oracle["rows"]):
            raise ValueError("independent followup ledger differs from selected assessment ledger")
    recent = report["metrics"]["recent_120d"]
    scenarios = {k: v["metrics"] for k, v in cases.items() if v["case"]["kind"] != "random"}
    worst = min(scenarios[k]["net_pnl_usdt"] for k in ("S1", "S2", "S3", "S4"))
    timing = scenarios["latency_1"]["net_pnl_usdt"]
    reason = {
        "walk_forward": f"Completed fixed-rule continuous financial forward: {scenarios['forward']['net_pnl_usdt']:.6f} USDT, {len(cases['forward']['folds'])} chronological windows, zero model refits. Previously-seen data and unknown PIT clocks; this diagnostic is not purged rolling model-refit acceptance.",
        "random_p90_beaten": f"Completed {schedule['random_runs']} real raw-null financial executions. Candidate {assessment['random_control']['candidate_net_usdt']:.6f} USDT vs random p90 {assessment['random_control']['random_p90_net_usdt']:.6f}; numerical {assessment['random_control']['numerical_status']}. Financial conditional diagnostic is not native raw-control gate acceptance.",
        "timing_controls": f"Completed extra latencies 1/4/12/24 hours. Base {scenarios['baseline']['net_pnl_usdt']:.6f} vs +1h {timing:.6f} USDT: base does not beat the shifted control. +12h breaches total DD. No retrospective latency parameter selection.",
        "stress_positive": f"Executable extra-cost scenario S2 completed: {scenarios['S2']['net_pnl_usdt']:.6f} USDT positive. This actual two-leg proportional-cost replay is not silently relabelled as the legacy fixed-additive-bps stress method. Combined funding/latency stress has separate negative S3/S4 results.",
        "cost_stress": f"S1/S2 cost-only returns {scenarios['S1']['net_pnl_usdt']:.6f}/{scenarios['S2']['net_pnl_usdt']:.6f} USDT; S3/S4 funding+latency negative. Historical depth/partial-fill/liquidation execution facts remain absent; stress completeness cannot PASS.",
        "independent_signal": f"Separate raw oracle completed {sum(d['bars'] for d in independent['by_symbol'].values())} bar masks and {independent['closed_trades']} financial trades: numerical {independent['numerical_status']}. Exact source/ledger binding checked; observed historical availability remains unknown.",
        "data_coverage": "Every registered parquet actually audited. OHLCV/flow/mark/funding scope continuity complete; OI gaps/nonfinite cells reported. No historical observed receipt clocks, so continuity is not point-in-time PASS.",
        "causality": "Unknown OHLCV/context receipt clocks block historical point-in-time proof. Declared engine chronology was validated, but exhaustive raw-prefix causality was not executed. Independent parity and same-code replay do not replace it.",
        "portfolio_risk": f"Real common-wallet funded stop execution and bar-range diagnostics completed, max one position; hourly MTM DD {scenarios['baseline']['max_drawdown_pct']:.6f}%. Historical exchange filters, maintenance tiers, executable depth and liquidation path remain missing.",
        "monte_carlo": f"Completed {assessment['monte_carlo']['runs']} joint hourly MTM-increment {assessment['monte_carlo']['block_length_bars']}h block paths. p95 initial-equity DD {assessment['monte_carlo']['max_drawdown_p95_initial_equity_bps']/100:.6f}% vs {assessment['monte_carlo']['threshold_initial_equity_bps']/100:.6f}%; numerical {assessment['monte_carlo']['numerical_threshold_status']}. Conditional path bootstrap does not resimulate policy/positions at block joins; not portfolio MC acceptance.",
        "max_drawdown": f"Hourly peak-equity MTM DD measured {scenarios['baseline']['max_drawdown_pct']:.6f}%; realized ledger DD is separately reconciled. Unobserved intrabar/exchange liquidation path prevents full portfolio-risk acceptance.",
    }
    followups = {}
    if causality_ref is not None:
        proof, _ = _followup(root, causality_ref, report["strategy_identity_hash"], selected_engine)
        if proof.get("calculation_status") != "COMPLETED" or proof.get("method") != "raw_single_row_stream_all_long_masks_v1":
            raise ValueError("causality followup calculation missing/unsupported")
        if set(proof["by_symbol"]) != set(plan["scope"]["symbols"]):
            raise ValueError("stream proof omits a registered asset")
        for symbol, detail in proof["by_symbol"].items():
            rows = [d for d in selected_engine["decisions"] if d["symbol"] == symbol]
            expected_hash = gov.digest([bool(d["setup"]) for d in rows])
            # The engine trace includes suppression but retains raw setup True.
            if detail["bars"] != len(rows) or detail["selected_mask_sha256"] != expected_hash:
                raise ValueError("stream proof does not cover the selected full raw mask")
        followups["stream_causality"] = causality_ref
        reason["causality"] = f"Completed one-row raw stream over {sum(d['bars'] for d in proof['by_symbol'].values())} symbol-bars: numerical {proof['numerical_status']}. All signal/context masks and consumed OI/shock fields compared. Observed historical receipts remain unknown; full execution-engine prefix proof is still not replaced by this stream arithmetic proof."
    if portfolio_mc_ref is not None:
        from research.validation.financial_portfolio_blocks import METHOD, protocol
        proof, mc_plan = _followup(root, portfolio_mc_ref, report["strategy_identity_hash"], selected_engine)
        settings = protocol(mc_plan)
        if (proof.get("method") != METHOD or proof["protocol"] != settings or proof["runs"] != settings["runs"]
                or set(proof["result_artifacts"]) != {str(i) for i in range(settings["runs"])} or proof["bad_paths"]):
            raise ValueError("portfolio block MC is not the completed locked roster")
        import numpy as np
        values = []
        for i in range(settings["runs"]):
            payload = gov._read_verified_json(root, proof["result_artifacts"][str(i)])
            claim = gov._read_verified_json(root, payload["claim"])
            if (payload["status"] != "COMPLETED" or payload["run_index"] != i or claim["run_index"] != i or
                    payload["registration"] != proof["registration"] or claim["registration"] != proof["registration"] or
                    payload["protocol"] != settings or claim["protocol"] != settings or
                    payload["selected_result"] != proof["selected_result"] or claim["selected_result"] != proof["selected_result"] or
                    gov.instant(claim["claimed_at"]) > gov.instant(payload["result"]["completed_at"]) or
                    payload["result"]["metrics"]["lifecycle_status"] != "COMPARABLE"):
                raise ValueError("portfolio MC path/claim/source binding differs")
            values.append(payload["result"]["max_drawdown_initial_equity_bps"])
        p95 = float(np.quantile(values,.95,method="linear"))
        expected_status = "PASS" if p95 <= settings["threshold_initial_equity_bps"] else "FAIL"
        if not math_isclose(p95, proof["p95_drawdown_initial_equity_bps"]) or proof["numerical_status"] != expected_status:
            raise ValueError("portfolio MC summary differs from the complete path calculations")
        followups["continuous_portfolio_mc"] = portfolio_mc_ref
        reason["monte_carlo"] = f"Completed {proof['runs']} joint raw-bar signal-calendar block paths through the REAL continuous stop/funding/wallet engine, with no position/risk reset at joins. p95 initial-equity DD {p95/100:.6f}% vs {settings['threshold_initial_equity_bps']/100:.6f}%; numerical {expected_status}; p05 net {proof['p05_final_pnl_usdt']:.6f} USDT. Conditional observed signal blocks and absent exchange/PIT/depth facts prevent full scientific acceptance. Earlier cash-increment bootstrap remains separately labelled."
        reason["portfolio_risk"] += f" Continuous {proof['runs']}-path portfolio/risk reexecution is attached; {proof['total_halt_paths']} paths triggered total-DD halt."
    base = Path("analysis/research_protocol/reports_v2")/plan["experiment_id"]/report["trial_execution_seal_hash"]/"financial_assessment_gate_successors_v1"
    cash_ref = runner._publish_json_artifact(root,(base/"cash_reconciliation.json").as_posix(),dict(
        assessment=assessment_ref,selected_result=binding["selected_result_artifact"],results=cash_qa,
        producer_source=dict(path="research/validation/financial_reconciliation.py",sha256=gov.file_hash(root/"research/validation/financial_reconciliation.py")),
        random_candidate_realized_trades_outside_eligible_clock=0))
    for i, (gate, explanation) in enumerate(reason.items()):
        status = "NOT_VALIDATED"
        evidence = dict(check_id=gate, method=gov.CHECKS[gate], status=status, candidate_id=plan["candidate_id"],
            candidate_version=plan["candidate_version"], registration_hash=registration["registration_hash"],
            calculation_status="NOT_EXECUTED" if gate == "causality" and causality_ref is None else "COMPLETED",
            assessment_artifact=assessment_ref, independent_followup_artifact=independent_ref, reason=explanation,
            supplemental_proofs=followups,
            independent_cash_reconciliation=cash_ref,
            scientific_status=status, numerical_results=scenarios if gate in {"timing_controls", "stress_positive", "cost_stress", "walk_forward"} else None,
            calculation_method=("fixed_rule_continuous_financial_raw_forward_diagnostic_v1" if gate == "walk_forward" else
                assessment["monte_carlo"]["method"] if gate == "monte_carlo" else
                "separate_raw_equations_full_mask_financial_lifecycle_v1" if gate == "independent_signal" else
                "registered_fixed_wallet_raw_execution_diagnostic_v1"))
        evidence_ref = runner._publish_json_artifact(root, (base/f"{i:02d}_{gate}_evidence.json").as_posix(), evidence)
        text = "# LONG — tamamlanan kontrollerin sonuçları\n\n"+"\n".join(f"- {name}: {desc}" for name, desc in reason.items())+"\n\n"
        text += f"Son 120 gün: {recent['net_bps']:.6f} fixed-notional bps, FAIL korunur. Bütün dönemler önceden görülmüştür; dokunulmamış yeni holdout değildir.\n\n"
        text += f"Toplu kanıt: {assessment_ref['path']}\nBağımsız kanıt: {independent_ref['path']}\n\nSHADOW_PAUSED; live BLOCKED. Sayısal PASS bilimsel PASS değildir.\n"
        text += "\n".join(f"{name}: {reference['path']} ({reference['sha256']})" for name,reference in followups.items())+"\n"
        human_ref = _publish_text(root, (base/f"{i:02d}_{gate}.md").as_posix(), text)
        report = attach_gate_update(report, parent_ref, gate, dict(status=status, reason=explanation, evidence=evidence_ref), human_ref)
        validation = gov.validate_report(report, root)
        parent_ref = runner._publish_json_artifact(root, (base/f"{i:02d}_{gate}_report.json").as_posix(), report)
        runner._publish_json_artifact(root, (base/f"{i:02d}_{gate}_validation.json").as_posix(), validation)
        print(json.dumps(dict(gate=gate,status=status,report=parent_ref)),flush=True)
    print(json.dumps(dict(final_report=parent_ref, final_human=human_ref, validation=validation), indent=2),flush=True)
    return parent_ref


def math_isclose(left,right):
    import math
    return (not isinstance(left,bool) and not isinstance(right,bool)
            and math.isfinite(left) and math.isfinite(right) and math.isclose(left,right,rel_tol=1e-10,abs_tol=1e-8))


def pd_timestamp(value):
    import pandas as pd
    return pd.Timestamp(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assessment")
    parser.add_argument("independent")
    parser.add_argument("--causality")
    parser.add_argument("--portfolio-mc")
    args = parser.parse_args()
    publish(gov.ROOT, _ref(gov.ROOT,args.assessment), _ref(gov.ROOT,args.independent),
        causality_ref=_ref(gov.ROOT,args.causality) if args.causality else None,
        portfolio_mc_ref=_ref(gov.ROOT,args.portfolio_mc) if args.portfolio_mc else None)


if __name__ == "__main__":
    main()
