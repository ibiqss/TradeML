"""Content-recomputed generic independent-signal evidence, one acceptance boundary."""
import copy
from pathlib import Path
import math
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from research.execution.registered_inputs import verify_registered_inputs
from research.execution.rule_execution import prepare, is_rule_plan
from research.strategies.rule_program import evaluate_program, component_records, PORTFOLIO_SCHEMAS, LIFECYCLE_SCHEMAS
from research.validation.rule_reference import reference_masks, reference_components, reference_context_join, reference_checkpoints

ORACLE = "research/validation/rule_reference.py"
SCHEMA = "registered_rule_independent_signal_v1"


def _checkpoint_equal(actual, reference):
    if not isinstance(actual, dict) or set(actual) != set(reference): return False
    for name, expected in reference.items():
        item = actual[name]
        if not isinstance(item, dict) or set(item) != {"value", "available_at"} or item["available_at"] != expected["available_at"]: return False
        if expected["value"] is None:
            if item["value"] is not None: return False
        elif type(item["value"]) not in (int,float) or not math.isclose(item["value"],expected["value"],rel_tol=1e-11,abs_tol=1e-12):
            return False
    return True


def comparison(root, plan, *, prepared=None, independent_frames=None):
    """``prepared``/``independent_frames`` may be passed by a caller that already built them
    from this plan's verified inputs (rule_gates.measure); they are never mutated here."""
    inputs = verify_registered_inputs(Path(root), plan["inputs"])
    refs = [ref for ref in plan["inputs"] if ref.get("role") == "code" and ref["path"] == ORACLE]
    if len(refs) != 1:
        raise ValueError("CAPABILITY_REQUIRED: separate scalar rule oracle was not registered")
    # The parent must not use an unpinned current oracle/interpreter against
    # the selected worker's captured version. No dynamic proposal code.
    repository = Path(__file__).resolve().parents[2]
    paths = (ORACLE, "research/strategies/rule_program.py", "data/decision_schedule.py",
                 "research/features/market_context.py", "research/execution/context_inputs.py",
                 "research/features/price_regime.py", "research/validation/regime_reference.py")
    if plan["execution"].get("adapter_version") in {"rule_program_economic_v8", "rule_program_release_v8"}:
        from research.execution.rule_execution import LIFECYCLE_SOURCES
        paths += tuple(sorted(LIFECYCLE_SOURCES))
    for path in paths:
        ref = next(ref for ref in plan["inputs"] if ref.get("role") == "code" and ref["path"] == path)
        if (repository / path).read_bytes() != inputs.require(ref).verified_bytes:
            raise ValueError("CAPABILITY_REQUIRED: evidence implementation version differs from registration")
    # Inputs and implementation were re-authenticated above on every call; only
    # the deterministic recomputation from those exact bytes is reused in-process
    # (report validation, gates and the portfolio test each ask for it again).
    from research.execution.evidence_cache import dependency_fingerprint
    key = gov.digest(dict(root=str(Path(root).resolve()), plan=plan, dependencies=dependency_fingerprint()))
    if key in _COMPARISONS:
        return copy.deepcopy(_COMPARISONS[key])
    from research.execution import evidence_cache
    stored = evidence_cache.get("rule_comparison", key)
    if stored is not None:
        _COMPARISONS.clear()
        _COMPARISONS[key] = copy.deepcopy(stored)
        return stored
    result = _compute(plan, inputs, refs, prepared, independent_frames)
    evidence_cache.put("rule_comparison", key, result)
    _COMPARISONS.clear()
    _COMPARISONS[key] = copy.deepcopy(result)
    return result


_COMPARISONS = {}


def _compute(plan, inputs, refs, prepared, independent_frames):
    program, frames, clocks, _, _, _, observed = prepared if prepared is not None else prepare(plan, inputs)
    if independent_frames is None:
        independent_frames = prepare(plan, inputs, context_joiner=reference_context_join)[1] if program.get("context") else frames
    masks, differences, component_bars, checkpoint_bars, signal_bars = {}, 0, 0, 0, 0
    checkpoint_comparisons, signal_comparisons = {}, {}
    for symbol, frame in frames.items():
        actual = evaluate_program(program, frame, observed_available_at=clocks[symbol], symbol=symbol)
        components = None
        reference_frame = independent_frames[symbol]
        if program["schema_version"] in PORTFOLIO_SCHEMAS:
            signal, eligible, components = reference_components(program, reference_frame, symbol)
        else: signal, eligible = reference_masks(program, reference_frame)
        # Independently apply receipt gating, not production timing masks.
        last_receipt = None
        rows = []
        # Per-bar values read once by label (KeyError on a missing bar, as .loc per stamp).
        at = lambda series: series.loc[frame.index].tolist()
        receipts, eligible_at, signal_at, setup_at, actual_eligible_at = (at(clocks[symbol]), at(eligible), at(signal),
            at(actual.setup), at(actual.eligible))
        delay = pd.Timedelta(hours=1, seconds=program["entry"]["max_receipt_delay_seconds"])
        if program.get("context"):
            context_at = {key: (at(frame[key]), at(reference_frame[key])) for key in program["context"]}
        if components is not None:
            component_at = {key: (definition, at(mask), at(child_known)) for key, (definition, mask, child_known) in components.items()}
            selected_at = at(actual.selected_component)
        for position, stamp in enumerate(frame.index):
            receipt = pd.Timestamp(receipts[position])
            last_receipt = max(receipt, last_receipt) if last_receipt is not None else receipt
            known = bool(eligible_at[position]) and last_receipt <= stamp + delay
            expected = bool(signal_at[position]) and known
            mismatch = expected != bool(setup_at[position]) or known != bool(actual_eligible_at[position])
            if program.get("context"):
                mismatch |= (frame.attrs["market_context"][stamp.isoformat()] != reference_frame.attrs["market_context"][stamp.isoformat()]
                    or any(not (pd.isna(produced[position]) and pd.isna(expected_values[position])) and
                           produced[position] != expected_values[position] for produced, expected_values in context_at.values()))
            differences += int(mismatch)
            rows.append(dict(bar_open=stamp.isoformat(), signal=bool(setup_at[position]),
                eligible=bool(actual_eligible_at[position]), reference_signal=expected, reference_eligible=known))
            if program.get("context"):
                rows[-1].update(market_context=frame.attrs["market_context"][stamp.isoformat()],
                    reference_market_context=reference_frame.attrs["market_context"][stamp.isoformat()])
            if components is not None:
                receipt_ready = last_receipt <= stamp + delay
                selected = next((key for key, (_,mask,_) in component_at.items() if known and mask[position]), None)
                records = component_records(actual, stamp)
                reference = []
                for key, (definition, mask, child_known) in component_at.items():
                    child_eligible = bool(child_known[position]) and receipt_ready
                    child_signal = bool(mask[position]) and child_eligible
                    reference.append(dict(component_id=key, candidate_id=definition["candidate_id"], candidate_version=definition["candidate_version"],
                        program_hash=definition["program_hash"], side=definition["program"]["side"], source_setup=child_signal,
                        eligible=child_eligible, selected=key == selected,
                        suppression="portfolio_required_data_unavailable" if child_signal and not known else
                        "component_priority_conflict" if child_signal and key != selected else None))
                compared = [{k:v for k,v in row.items() if k != "reason"} for row in records]
                differences += int(compared != reference or selected_at[position] != selected)
                component_bars += len(reference)
                rows[-1].update(components=compared, reference_components=reference, selected_component=selected)
        masks[symbol] = rows
        if program["schema_version"] in LIFECYCLE_SCHEMAS:
            owners = {key: (definition["program"], actual.checkpoint_inputs[key]) for key,(definition,_,_) in components.items()} if components is not None else {
                "__strategy__": (program,actual.checkpoint_inputs)}
            checkpoint_comparisons[symbol] = {}
            for owner,(child,measurements) in owners.items():
                if child["lifecycle"]["checkpoint_extension"] is None: continue
                expected = reference_checkpoints(child,reference_frame,clocks[symbol])
                comparisons = []
                for stamp,values in expected.items():
                    match = _checkpoint_equal(measurements.get(stamp),values)
                    differences += int(not match)
                    checkpoint_bars += 1
                    comparisons.append(dict(bar_open=stamp,measurements=measurements.get(stamp),reference_measurements=values,match=match))
                checkpoint_comparisons[symbol][owner] = comparisons
            # v2 lifecycle: closed exit/continuation envelopes from the separate oracle.
            from research.validation.rule_reference import reference_lifecycle_signals
            signal_owners = {key: (definition["program"], (actual.lifecycle_signals or {}).get(key))
                             for key,(definition,_,_) in components.items()} if components is not None else {
                "__strategy__": (program, actual.lifecycle_signals)}
            for owner,(child,produced) in signal_owners.items():
                if child["lifecycle"].get("schema_version") != "registered_rule_lifecycle_v2": continue
                expected = reference_lifecycle_signals(child, reference_frame, clocks[symbol])
                for kind in ("signal_exit", "continuation", "volatility"):
                    if expected.get(kind) is None: continue
                    values = (produced or {}).get(kind) or {}
                    rows = signal_comparisons.setdefault(symbol, {}).setdefault(owner, {}).setdefault(kind, [])
                    for stamp, envelope in expected[kind].items():
                        match = (_checkpoint_equal({"v": values.get(stamp)}, {"v": envelope}) if kind == "volatility"
                                 else values.get(stamp) == envelope)
                        differences += int(not match)
                        signal_bars += 1
                        rows.append(dict(bar_open=stamp, envelope=values.get(stamp), reference_envelope=envelope, match=match))
    return dict(schema_version=SCHEMA, strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        implementation={key: refs[0][key] for key in ("path", "sha256")}, observed_availability=observed,
        comparisons=masks, compared_bars=sum(len(rows) for rows in masks.values()), mismatches=differences,
        **({"compared_component_bars":component_bars} if component_bars else {}),
        **(dict(checkpoint_comparisons=checkpoint_comparisons, compared_checkpoint_bars=checkpoint_bars)
           if program["schema_version"] in LIFECYCLE_SCHEMAS else {}),
        **(dict(signal_lifecycle_comparisons=signal_comparisons, compared_signal_lifecycle_bars=signal_bars)
           if signal_bars else {}))


def validate_gate(evidence, root, context):
    if not isinstance(context, dict) or not is_rule_plan(context.get("plan", {})):
        raise ValueError("generic signal proof requires its registered rule plan")
    plan = context["plan"]
    selected = context.get("v2_selected_context")
    if not isinstance(selected, dict):
        raise ValueError("generic signal proof requires its selected raw result")
    for key in ("selected_trial_id", "selected_receipt_hash", "selected_result_sha256"):
        if evidence.get(key) != selected[key]:
            raise ValueError("generic signal proof selected provenance mismatch")
    expected = comparison(root, plan)
    actual = gov._read_verified_json(root, evidence["comparison_artifact"])
    if actual != expected or evidence.get("implementation") != expected["implementation"]:
        raise ValueError("generic signal comparison differs from complete raw mask recomputation")
    if not expected["compared_bars"] or expected["mismatches"] or not expected["observed_availability"]:
        raise ValueError("generic signal PASS needs every decision and observed receipt clocks")


def publish(root, source_report_ref):
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import _publish_text
    from research.validation.report_successor import attach_gate_update
    root = Path(root).resolve(strict=True)
    source = gov._read_verified_json(root, source_report_ref)
    validation = gov.validate_report(source, root)
    if validation["status"] != "REPORT_CONTRACT_PASS":
        raise ValueError("independent evidence requires a valid immutable parent report")
    registration = runner._canonical_registration(root, source["registration"])
    plan = registration["plan"]
    if not is_rule_plan(plan):
        raise ValueError("CAPABILITY_REQUIRED: generic evidence requires a rule plan")
    winner = next((trial for trial in source["trials"] if trial["trial_id"] == validation["selected_trial_id"]), None)
    if winner is None:
        raise ValueError("independent evidence requires an executed selected trial")
    measured = comparison(root, plan)
    status = "PASS" if measured["observed_availability"] and measured["compared_bars"] and not measured["mismatches"] else "FAIL" if measured["mismatches"] else "NOT_VALIDATED"
    reason = f"Compared all {measured['compared_bars']} signal/no-signal/blocked decisions; mismatches={measured['mismatches']}; observed receipts={measured['observed_availability']}. This is not strategy or shadow approval."
    base = Path("analysis/research_protocol/reports_v2") / plan["experiment_id"] / source["trial_execution_seal_hash"] / SCHEMA / source_report_ref["sha256"]
    comparison_ref = runner._publish_json_artifact(root, (base / "comparison.json").as_posix(), measured)
    evidence = dict(schema_version=SCHEMA, check_id="independent_signal", method=gov.CHECKS["independent_signal"],
        status=status, candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
        registration_hash=registration["registration_hash"], strategy_identity_hash=plan["strategy_identity"]["identity_hash"],
        selected_trial_id=winner["trial_id"], selected_receipt_hash=winner["receipt"]["receipt_hash"],
        selected_result_sha256=winner["artifact"]["sha256"], implementation=measured["implementation"], comparison_artifact=comparison_ref)
    ref = runner._publish_json_artifact(root, (base / "evidence.json").as_posix(), evidence)
    human_ref = _publish_text(root, (base / "report.md").as_posix(), f"# Rule independent-signal successor\n\n{status}: {reason}\n\nComparison: {comparison_ref['path']}\nParent: {source_report_ref['path']}\n")
    check = dict(status=status, evidence=ref)
    if status != "PASS": check["reason"] = reason
    successor = attach_gate_update(source, source_report_ref, "independent_signal", check, human_ref)
    validation = gov.validate_report(successor, root)
    report_ref = runner._publish_json_artifact(root, (base / "research_report.json").as_posix(), successor)
    return dict(report_artifact=report_ref, validation=validation, status=status, compared_bars=measured["compared_bars"], mismatches=measured["mismatches"])
