"""Receipt-honest financial LONG raw oracle diagnostic.

Separate raw feature and rule equations are used, with the existing source
normalization contract (not production feature/signal functions). Historical
unknown receipt clocks never become observed availability. Publication is a
new immutable validation registration; the earlier attempt remains unchanged.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames
from analysis.strategy_factory.registered_short_raw_reference import (
    ShortRawReferenceTables, prepare_registered_short_raw_reference,
)
from research.execution.long_inputs import _load_context, _find_ref, _json_payload
from research.execution.registered_inputs import verify_registered_inputs
from research.validation.long_reference import generate_reference_long_signal_masks
from research.validation.economic_assessment import load_financial_inputs, lifecycle_semantics
from analysis.strategy_factory.registered_long_economic_execution import _execution_contract
from research.execution.economic_backtrader import run_economic_engine


SOURCE_PATH = "research/validation/financial_long_independent.py"


def rebuild(plan, inputs, expected_frames, *, include_tables=False):
    refs, tables, receipts = plan["inputs"], {}, {}
    end = pd.Timestamp(plan["scope"]["end"])
    for symbol in plan["scope"]["symbols"]:
        ref = _find_ref(refs, input_kind="ohlcv_1h", symbol=symbol, adapter="LONG")
        ohlcv = inputs.load_ohlcv(ref, timeframe="1h", naive_timezone=plan["input_time_policy"]["naive_timezone"],
            expected_symbol=symbol, observed_available_at_column=ref.get("availability_column"))
        if "timestamp" in ohlcv:
            ohlcv = ohlcv.set_index("timestamp")
        ohlcv.index = pd.DatetimeIndex(pd.to_datetime(ohlcv.index, utc=True))
        local, status = {}, {}
        for kind in ("flow_1h", "oi_metrics_5m", "funding", "oi_1h"):
            ref = _find_ref(refs, input_kind=kind, symbol=symbol, required=kind != "oi_1h", adapter="LONG")
            if ref is None:
                continue
            kwargs = dict(input_kind=kind, symbol=symbol, naive_timezone="UTC",
                scope_start=pd.Timestamp(plan["scope"]["start"]), scope_end=end,
                unknown_context_availability=plan["input_time_policy"]["unknown_context_availability"], adapter="LONG")
            if kind == "funding":
                # Relevant feature history starts at the shared OHLCV/flow
                # clock, not at the first-ever exchange funding record.
                kwargs["consumed_start"] = max(ohlcv.index[0], pd.Timestamp(local["flow_1h"].timestamp.iloc[0]))
            table, pit, clocks = _load_context(inputs, ref, **kwargs)
            local[kind], status[kind] = table, pit
        start = max(ohlcv.index[0], pd.Timestamp(local["flow_1h"].timestamp.iloc[0]))
        clock = pd.date_range(start, end, freq="h", inclusive="left")
        if not clock.isin(ohlcv.index).all():
            raise ValueError("independent raw OHLCV has a relevant hourly gap")
        ohlcv = ohlcv.loc[clock].copy()
        flow = local["flow_1h"].loc[local["flow_1h"].timestamp.isin(clock)].copy()
        tables[symbol] = ShortRawReferenceTables(ohlcv, flow, local["oi_metrics_5m"], local["funding"], local.get("oi_1h"))
        receipts[symbol] = status
    fields = prepare_registered_short_raw_reference(tables)
    source = _json_payload(inputs, _find_ref(refs, input_kind="long_signal_source", adapter="LONG"), "LONG recipe")
    exclusions = _json_payload(inputs, _find_ref(refs, input_kind="long_exit_gates", adapter="LONG"), "LONG exclusions")
    masks = generate_reference_long_signal_masks(fields, source, exclusions)
    result, comparison = {}, {}
    for symbol, expected in expected_frames.items():
        raw = fields[symbol].reindex(expected.index)
        frame = raw[["open", "high", "low", "close", "volume"]].copy()
        frame["setup"] = masks[symbol].reindex(expected.index).astype(float)
        frame["context_available"] = raw.context_available.astype(bool)
        for dest, source_col in (("oi6", "oi_pct_6"), ("shock", "shock_ratio")):
            frame[dest] = raw[source_col].replace([np.inf, -np.inf], np.nan).fillna(0.)
        different = frame.setup.astype(bool) != expected.setup.astype(bool)
        context_diff = frame.context_available != expected.context_available
        comparison[symbol] = dict(bars=len(frame), setups=int(frame.setup.sum()), signal_mismatches=int(different.sum()),
            context_mismatches=int(context_diff.sum()), first_mismatches=[s.isoformat() for s in frame.index[different | context_diff][:10]])
        result[symbol] = frame
    return (result, comparison, receipts, tables) if include_tables else (result, comparison, receipts)


def execute(root, parent_plan, experiment_id):
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report, _publish_text
    root = Path(root)
    plan = copy.deepcopy(parent_plan)
    plan.update(experiment_id=experiment_id, change_scope=["validation"],
        question="Does the separately implemented LONG raw oracle match every full-scope financial decision and lifecycle?",
        hypothesis="Relevant historical source normalization and independent raw feature/rule arithmetic reproduce the fixed-risk LONG without using accepted trade times.",
        falsification="Any signal/context/lifecycle mismatch fails numerical parity; unknown receipt clocks continue to prevent scientific PIT acceptance.")
    plan.pop("financial_validation_schedule", None)
    required = {SOURCE_PATH, "research/validation/economic_assessment.py", "research/validation/long_reference.py",
                "analysis/strategy_factory/registered_short_raw_reference.py"}
    paths = {r["path"] for r in plan["inputs"] if r.get("role") == "code"} | required
    plan["inputs"] = [r for r in plan["inputs"] if r.get("role") != "code"] + [dict(path=p, sha256=gov.file_hash(root/p), role="code") for p in sorted(paths)]
    plan["independent_diagnostic_protocol"] = dict(method="separate_raw_equations_full_mask_financial_lifecycle_v1", max_attempts=1,
        scope=plan["scope"], implementation_source=SOURCE_PATH, received_at_unknown_policy="NOT_VALIDATED")
    runner._publish_json_artifact(root, f"analysis/research_protocol/plans/{experiment_id}/research_plan.json", plan)
    registration_path = gov.register(plan, root)
    registration_ref = dict(path=registration_path.relative_to(root).as_posix(), sha256=gov.file_hash(registration_path))
    output = runner.run_registered_trial(root, registration_ref, plan["trial_specs"][0]["trial_id"])
    if output["status"] != "RESEARCH_MORE":
        raise ValueError("independent diagnostic selected financial trial failed")
    result = gov._read_verified_json(root, output["result_artifact"])
    artifacts = result["execution_artifacts"]
    _, frame_bytes = gov._read_verified_bytes(root, artifacts["engine_frames_snapshot"], "independent selected full clock")
    expected_frames = deserialize_engine_frames(frame_bytes)
    inputs = verify_registered_inputs(root, plan["inputs"])
    base = Path("analysis/research_protocol/financial_independent_replays_v2") / output["receipt"]["receipt_hash"]
    # Separate diagnostic claim before oracle calculation; durable errors stay.
    claim = dict(registration=registration_ref, selected_result=output["result_artifact"], protocol=plan["independent_diagnostic_protocol"])
    runner._publish_json_artifact(root, (base/"claim.json").as_posix(), claim)
    try:
        frames, comparison, receipts = rebuild(plan, inputs, expected_frames)
        marks, events = load_financial_inputs(plan, inputs, frames)
        _, config = _execution_contract(plan, plan["trial_specs"][0])
        actual = run_economic_engine(frames, marks, events, plan["trial_specs"][0]["parameters"]["economic_profile"], **config)
        expected = gov._read_verified_json(root, artifacts["execution"])["economic_engine_result"]
        parity = {key: lifecycle_semantics(actual[key]) == lifecycle_semantics(expected[key]) for key in
                  ("trades", "decisions", "orders", "events", "unfinished")}
        status = "PASS" if all(parity.values()) and all(d["signal_mismatches"] == d["context_mismatches"] == 0 for d in comparison.values()) else "FAIL"
        proof = dict(status="NOT_VALIDATED", calculation_status="COMPLETED", numerical_status=status,
            registration=registration_ref, selected_result=output["result_artifact"], by_symbol=comparison,
            lifecycle_comparison=parity, source_receipt_status=receipts, closed_trades=len(actual["trades"]),
            independent_economic_input_hash=actual["economic_input_hash"], selected_economic_input_hash=expected["economic_input_hash"],
            reason="Full raw mask and financial lifecycle compared; unknown receipt clocks are not historical PIT proof.")
    except Exception as exc:
        proof = dict(status="NOT_VALIDATED", calculation_status="ERROR", numerical_status="NON_COMPARABLE",
            registration=registration_ref, selected_result=output["result_artifact"], reason=type(exc).__name__+": "+str(exc))
    reference = runner._publish_json_artifact(root, (base/"comparison.json").as_posix(), proof)
    terminal = publish_terminal_report(root, registration_ref)
    human = _publish_text(root, (base/"comparison.md").as_posix(), "# Finansal LONG — bağımsız ham sinyal\n\n"+
        f"Kanıt: {reference['path']} ({reference['sha256']})\n\n```json\n"+json.dumps(proof,indent=2)+"\n```\n\nSayısal parity bilimsel PIT/shadow PASS değildir. Önceki başarısız girişim silinmedi.\n")
    print(json.dumps(dict(evidence=reference, human=human, terminal=terminal, comparison=proof), indent=2), flush=True)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_plan")
    parser.add_argument("--experiment-id", required=True)
    args = parser.parse_args()
    execute(gov.ROOT, gov.read(gov.ROOT/args.base_plan), args.experiment_id)


if __name__ == "__main__":
    main()
