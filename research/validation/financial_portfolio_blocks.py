"""Joint calendar-block conditional portfolio MC through the real risk engine.

Not an alpha-search engine: observed raw-bar setup/context blocks are sampled
jointly across assets. Price paths are linked by asset-specific positive scale
factors; relative OHLC/mark envelopes, funding rates and settlement offsets are
preserved inside each block. Orders/positions/pause/stop/wallet are NEVER reset
at joins. This is conditional on the historical signal blocks, not a claim of
fresh synthetic-market signal discovery or historical exchange/PIT acceptance.
"""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory import registered_trial_runner as runner
from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames
from analysis.strategy_factory.registered_long_economic_execution import _execution_contract
from research.execution.registered_inputs import verify_registered_inputs
from research.execution.economic_backtrader import run_economic_engine
from research.validation.economic_assessment import evaluation_frames, load_financial_inputs, metrics

SOURCE_PATH = "research/validation/financial_portfolio_blocks.py"
METHOD = "joint_phase_locked_raw_signal_calendar_blocks_continuous_financial_risk_reexecution_v2"
_STATE = None


def protocol(plan):
    execution = plan["execution"]
    return dict(method=METHOD, seed=plan["seed"], runs=execution["monte_carlo_runs"],
        block_length_bars=execution["monte_carlo_block_length_bars"],
        path_length_bars=execution["monte_carlo_path_length_bars"],
        threshold_initial_equity_bps=execution["monte_carlo_max_drawdown_p95_bps"],
        signal_basis="joint_observed_raw_bar_masks_and_context_conditional_not_synthetic_alpha",
        calendar_phase="source_and_destination_same_UTC_weekday_and_hour",
        risk_lifecycle="one_continuous_engine_wallet_no_join_reset", terminal_runoff_bars=102)


def sampled_starts(source_length,block,length,rng):
    if any(type(v) is not int or v <= 0 for v in (source_length,block,length)) or block != 168 or block > source_length:
        raise ValueError("phase-locked MC requires complete 168-hour calendar blocks")
    # Destination blocks always advance a full week. Selecting source offsets
    # that are also full weeks preserves settlement time and day/week limits.
    choices = tuple(range(0,source_length-block+1,168))
    return [rng.choice(choices) for _ in range(math.ceil(length/block))]


def block_inputs(frames, marks, funding, starts, block, length):
    if not frames or set(frames) != set(marks) or not starts or type(block) is not int or block < 1:
        raise ValueError("invalid joint block inputs")
    source_clock = next(iter(frames.values())).index
    if any(not f.index.equals(source_clock) for f in frames.values()) or any(not f.index.equals(source_clock) for f in marks.values()):
        raise ValueError("block MC requires synchronized raw/mark clocks")
    if length < 1 or block > len(source_clock) or len(starts) != math.ceil(length/block):
        raise ValueError("block MC requires a complete path schedule")
    if any(type(i) is not int or not 0 <= i <= len(source_clock)-block for i in starts):
        raise ValueError("block offset outside captured source")
    target_clock = pd.date_range(source_clock[0], periods=length, freq="h")
    chunks, mark_chunks, events = {s: [] for s in frames}, {s: [] for s in frames}, []
    last_close = {s: float(f.open.iloc[0]) for s, f in frames.items()}
    # Source event ownership is by actual timestamp, never rounded settlement.
    buckets = {}
    for event in funding:
        stamp = pd.Timestamp(event["timestamp"])
        i = source_clock.get_indexer([stamp.floor("h")])[0]
        if i < 0:
            raise ValueError("funding outside block source")
        buckets.setdefault(i, []).append(event)
    used = 0
    for start in starts:
        count = min(block, length-used)
        destination = target_clock[used:used+count]
        scales = {}
        for symbol in frames:
            raw = frames[symbol].iloc[start:start+count].copy(deep=True)
            mark = marks[symbol].iloc[start:start+count].copy(deep=True)
            scale = last_close[symbol]/float(raw.open.iloc[0])
            scales[symbol] = scale
            for name in ("open", "high", "low", "close"):
                raw[name] *= scale
                mark[name] *= scale
            raw.index, mark.index = destination, destination
            last_close[symbol] = float(raw.close.iloc[-1])
            chunks[symbol].append(raw)
            mark_chunks[symbol].append(mark)
        for offset in range(count):
            for event in buckets.get(start+offset, ()):
                remainder = pd.Timestamp(event["timestamp"])-source_clock[start+offset]
                events.append({**event, "timestamp": destination[offset]+remainder,
                    "mark_price": event["mark_price"]*scales[event["symbol"]]})
        used += count
    return {s: pd.concat(values) for s, values in chunks.items()}, {s: pd.concat(values) for s, values in mark_chunks.items()}, events


def _initialize(root, registration_ref, result_ref):
    global _STATE
    root = Path(root)
    registration = runner._canonical_registration(root, registration_ref)
    plan = registration["plan"]
    if plan["portfolio_block_protocol"] != protocol(plan):
        raise ValueError("MC protocol differs from locked execution settings")
    inputs = verify_registered_inputs(root, plan["inputs"])
    ref = next(r for r in plan["inputs"] if r.get("path") == SOURCE_PATH and r.get("role") == "code")
    if Path(__file__).read_bytes() != inputs.require(ref).verified_bytes:
        raise ValueError("portfolio block source changed after registration")
    result = gov._read_verified_json(root, result_ref)
    _, raw = gov._read_verified_bytes(root, result["execution_artifacts"]["engine_frames_snapshot"], "MC raw masks")
    frames = evaluation_frames(deserialize_engine_frames(raw), plan["split"]["evaluation_start"])
    # Exclude the prior closing bar from the synthetic evaluation-length clock.
    frames = {s: f.loc[f.index >= pd.Timestamp(plan["split"]["evaluation_start"])].copy() for s,f in frames.items()}
    marks, events = load_financial_inputs(plan, inputs, frames)
    _, config = _execution_contract(plan, plan["trial_specs"][0])
    _STATE = (plan, frames, marks, events, config)


def _run(run_index):
    plan, frames, marks, events, config = _STATE
    settings = protocol(plan)
    length, block = settings["path_length_bars"], settings["block_length_bars"]
    # Independent per-path seed prevents process completion order changing MC.
    seed = int(gov.digest(dict(seed=settings["seed"], run_index=run_index, method=METHOD)),16)
    rng = random.Random(seed)
    starts = sampled_starts(len(next(iter(frames.values()))),block,length,rng)
    raw, mark, funding = block_inputs(frames, marks, events, starts, block, length)
    for frame in raw.values():
        frame.loc[frame.index[-settings["terminal_runoff_bars"]:], "setup"] = 0
    profile = copy.deepcopy(plan["trial_specs"][0]["parameters"]["economic_profile"])
    engine = run_economic_engine(raw, mark, funding, profile, **config)
    metric = metrics(engine, profile["initial_equity_usdt"])
    equity = np.array([profile["initial_equity_usdt"], *[r["equity_usdt"] for r in engine["wallet_timeline"]]])
    dd = float(np.max(np.maximum.accumulate(equity)-equity)/profile["initial_equity_usdt"]*10000)
    return dict(run_index=run_index, block_starts=starts, metrics=metric, max_drawdown_initial_equity_bps=dd,
        equity_path_sha256=gov.digest(equity.tolist()), economic_input_hash=engine["economic_input_hash"],
        completed_at=datetime.now(timezone.utc).isoformat())


def execute(root, parent, experiment_id, workers):
    root = Path(root)
    plan = copy.deepcopy(parent)
    plan.update(experiment_id=experiment_id, change_scope=["validation"],
        question="How does the unchanged financial LONG wallet behave under joint calendar-block paths with every order/risk rule reexecuted?",
        hypothesis="Calendar-block path ordering preserves acceptable funded wallet risk without resetting positions or selecting parameters.",
        falsification="Missing paths, lifecycle/cash violations or p95 DD exceeding the locked 1000-bps initial-equity threshold fails numerical conditional risk.")
    plan.pop("financial_validation_schedule", None)
    paths = {r["path"] for r in plan["inputs"] if r.get("role") == "code"} | {SOURCE_PATH, "research/validation/economic_assessment.py"}
    plan["inputs"] = [r for r in plan["inputs"] if r.get("role") != "code"] + [dict(path=p, role="code", sha256=gov.file_hash(root/p)) for p in sorted(paths)]
    plan["portfolio_block_protocol"] = protocol(plan)
    runner._publish_json_artifact(root, f"analysis/research_protocol/plans/{experiment_id}/research_plan.json", plan)
    path = gov.register(plan, root)
    registration_ref = dict(path=path.relative_to(root).as_posix(), sha256=gov.file_hash(path))
    result = runner.run_registered_trial(root, registration_ref, plan["trial_specs"][0]["trial_id"])
    if result["status"] != "RESEARCH_MORE":
        raise ValueError("selected financial trial failed before block MC")
    base = Path("analysis/research_protocol/financial_portfolio_blocks_v3")/result["receipt"]["receipt_hash"]
    if (root/base).exists():
        raise ValueError("portfolio MC roster already claimed; no hidden retries")
    binding = dict(registration=registration_ref, selected_result=result["result_artifact"], protocol=plan["portfolio_block_protocol"])
    outcomes, futures = {}, {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_initialize, initargs=(str(root),registration_ref,result["result_artifact"])) as pool:
        for i in range(plan["execution"]["monte_carlo_runs"]):
            claim = dict(**binding, run_index=i, claimed_at=datetime.now(timezone.utc).isoformat())
            claim_ref = runner._publish_json_artifact(root, (base/f"run_{i:04d}/claim.json").as_posix(), claim)
            futures[pool.submit(_run,i)] = (i,claim_ref)
        for future in as_completed(futures):
            i, claim_ref = futures[future]
            payload = dict(**binding, claim=claim_ref, run_index=i)
            try:
                payload.update(status="COMPLETED", result=future.result())
            except Exception as exc:
                payload.update(status="ERROR", reason=type(exc).__name__+": "+str(exc))
            outcomes[i] = runner._publish_json_artifact(root,(base/f"run_{i:04d}/result.json").as_posix(),payload)
            if len(outcomes)%50 == 0:
                print(json.dumps(dict(completed=len(outcomes),total=len(futures),status=payload["status"])),flush=True)
    verify_registered_inputs(root,plan["inputs"])
    rows = [gov._read_verified_json(root,outcomes[i]) for i in sorted(outcomes)]
    bad = [r["run_index"] for r in rows if r["status"] != "COMPLETED" or r["result"]["metrics"]["lifecycle_status"] != "COMPARABLE"]
    valid = [r["result"] for r in rows if r["status"] == "COMPLETED"]
    p95 = float(np.quantile([r["max_drawdown_initial_equity_bps"] for r in valid],.95,method="linear")) if valid else None
    limit = protocol(plan)["threshold_initial_equity_bps"]
    proof = dict(**binding, status="NOT_VALIDATED", method=METHOD, calculation_status="COMPLETED" if not bad else "NON_COMPARABLE",
        runs=len(rows), result_artifacts={str(i):ref for i,ref in outcomes.items()}, bad_paths=bad,
        numerical_status="NON_COMPARABLE" if bad else "PASS" if p95 <= limit else "FAIL",
        p95_drawdown_initial_equity_bps=p95, threshold_initial_equity_bps=limit,
        p05_final_pnl_usdt=float(np.quantile([r["metrics"]["net_pnl_usdt"] for r in valid],.05)) if valid else None,
        total_halt_paths=sum(any(b["period"] == "total" for b in r["metrics"]["risk_breaches"]) for r in valid),
        reason="Real portfolio/risk lifecycle reexecuted across joins; conditional observed signal blocks, unknown receipts/exchange tiers/depth/intrabar order prevent full scientific acceptance.")
    ref = runner._publish_json_artifact(root,(base/"assessment.json").as_posix(),proof)
    print(json.dumps(dict(evidence=ref,summary={k:v for k,v in proof.items() if k != "result_artifacts"}),indent=2),flush=True)
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_plan")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--workers",type=int,default=8,choices=range(1,9))
    args = parser.parse_args()
    execute(gov.ROOT, gov.read(gov.ROOT/args.base_plan),args.experiment_id,args.workers)
