"""Financial LONG validation calculations, not an admission or search engine.

All execution delegates to the registered shared Backtrader financial engine.
Unknown publication clocks/exchange facts remain unknown. Numerical comparisons
are deliberately separate from formal scientific gate acceptance.
"""
from __future__ import annotations

import copy
import hashlib
import math
from io import BytesIO

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_control_replay import (
    _eligible_clock, _sample_setup_frames, _setup_mask_hashes,
)
from analysis.strategy_factory.registered_long_economic_execution import (
    _captured_table, _execution_contract,
)
from research.execution.economic_backtrader import run_economic_engine


SCHEMA = "registered_financial_long_assessment_v1"
SOURCE_PATH = "research/validation/economic_assessment.py"


def locked_schedule(plan, *, random_runs=1000):
    """Lock controls before execution. These are tests, not strategy candidates."""
    if type(random_runs) is not int or not 1 <= random_runs <= 1000:
        raise ValueError("random_runs must be an exact integer in [1,1000]")
    start, end = pd.Timestamp(plan["split"]["evaluation_start"]), pd.Timestamp(plan["scope"]["end"])
    forward_end = pd.Timestamp(plan["split"]["holdout_start"]) - pd.Timedelta(hours=102)
    folds, left = [], start
    while left < forward_end:
        right = min(left + pd.DateOffset(months=3), forward_end)
        folds.append(dict(fold_id=f"forward_{len(folds):02d}", start=left.isoformat(), end=right.isoformat()))
        left = right
    cases = [dict(case_id="baseline", kind="baseline"), dict(case_id="forward", kind="forward")]
    cases += [dict(case_id=f"latency_{delay}", kind="timing", extra_latency_bars=delay) for delay in (1, 4, 12, 24)]
    cases += [dict(case_id=name, kind="stress", fee=fee, slippage=slip, extra_latency_bars=delay,
                   funding_debit_multiplier=debit) for name, fee, slip, delay, debit in (
        ("S1", 7.5, 7.5, 0, 1.), ("S2", 10., 10., 0, 1.),
        ("S3", 5., 5., 4, 2.), ("S4", 10., 20., 12, 2.))]
    cases += [dict(case_id=f"random_{i:04d}", kind="random", run_index=i) for i in range(random_runs)]
    if not folds:
        raise ValueError("forward scope must have OOS bars and complete holdout-safe runoff")
    return dict(schema_version=SCHEMA, seed=plan["seed"], random_runs=random_runs,
        scope=copy.deepcopy(plan["scope"]), evaluation_start=start.isoformat(), end=end.isoformat(),
        forward_method="fixed_rule_continuous_financial_raw_forward_diagnostic_v1", folds=folds,
        random_sampling="sha256_ranked_raw_bar_clock_without_replacement_v1",
        random_count_basis="eligible_actionable_evaluation_setup_mask_not_closed_trades",
        random_min_complete_runs=random_runs, cases=cases,
        scientific_status="NOT_VALIDATED",
        limitations=["historical_source_receipt_times_unknown", "historical_exchange_rules_and_tiers_missing",
                     "no_observed_intrabar_quote_path_or_depth_capacity_proof"])


def validate_schedule(plan):
    schedule = plan.get("financial_validation_schedule")
    if not isinstance(schedule, dict) or schedule != locked_schedule(plan, random_runs=schedule.get("random_runs")):
        raise ValueError("financial assessment schedule differs from the locked static protocol")
    return schedule


def load_financial_inputs(plan, inputs, frames):
    start, end = next(iter(frames.values())).index[[0, -1]]
    end += pd.Timedelta(hours=1)
    marks, events = {}, []
    for symbol in plan["scope"]["symbols"]:
        for kind in ("mark_price_1h", "funding"):
            ref = next(r for r in plan["inputs"] if r.get("symbol") == symbol and r.get("input_kind") == kind)
            table = _captured_table(inputs, ref, plan)
            table = table.loc[(table.index >= start) & (table.index < end)]
            if kind == "mark_price_1h":
                marks[symbol] = table[["open", "high", "low", "close"]]
            else:
                for key in ("funding_rate", "mark_price"):
                    if not pd.api.types.is_numeric_dtype(table[key]) or pd.api.types.is_bool_dtype(table[key]):
                        raise ValueError("funding source must have non-boolean numeric columns")
                events.extend(dict(symbol=symbol, timestamp=stamp, funding_rate=float(row.funding_rate),
                    mark_price=float(row.mark_price)) for stamp, row in table.iterrows())
    return marks, events


def evaluation_frames(frames, start):
    """Keep raw prices/context; no pre-evaluation trading or future-dependent mask."""
    result = {}
    for symbol, frame in frames.items():
        result[symbol] = frame.loc[frame.index + pd.Timedelta(hours=1) >= pd.Timestamp(start)].copy(deep=True)
    return result


def complete(engine):
    return (not any(engine["unfinished"].get(k) for k in ("open", "pending", "broker_positions"))
            and engine.get("lifecycle_violations") == []
            and engine.get("broker_cash_match") is True)


def lifecycle_semantics(value):
    """Backtrader's process-global order counter is not strategy information."""
    if isinstance(value, dict):
        return {k: lifecycle_semantics(v) for k, v in value.items() if k != "entry_ref"}
    if isinstance(value, list):
        return [lifecycle_semantics(v) for v in value]
    return value


def metrics(engine, initial):
    rows = engine["trades"]
    winners = math.fsum(max(0., row["net_pnl_usdt"]) for row in rows)
    losers = -math.fsum(min(0., row["net_pnl_usdt"]) for row in rows)
    return dict(closed_trades=len(rows), net_pnl_usdt=math.fsum(row["net_pnl_usdt"] for row in rows),
        final_equity_usdt=engine["final_equity_usdt"], final_cash_usdt=engine["final_cash_usdt"],
        return_pct=100 * (engine["final_equity_usdt"] / initial - 1),
        profit_factor=winners / losers if losers else None,
        max_drawdown_pct=max(row["drawdown_pct"] for row in engine["wallet_timeline"]),
        stops=sum(row["exit_reason"] == "PROTECTIVE_MARK_STOP" for row in rows),
        funding_pnl_usdt=math.fsum(row["amount_usdt"] for row in engine["funding_cash_events"]),
        funding_events=len(engine["funding_cash_events"]), risk_breaches=engine["risk_breaches"],
        lifecycle_status="COMPARABLE" if complete(engine) else "NON_COMPARABLE",
        lifecycle_violations=engine.get("lifecycle_violations"),
        unfinished=engine["unfinished"])


def run_case(plan, spec, frames, marks, events, case):
    schedule = validate_schedule(plan)
    if case not in schedule["cases"]:
        raise ValueError("unregistered validation case")
    _, config = _execution_contract(plan, spec)
    profile = copy.deepcopy(spec["parameters"]["economic_profile"])
    selected = {s: frame.copy(deep=True) for s, frame in frames.items()}
    cash_events = copy.deepcopy(events)
    config["delay"] += case.get("extra_latency_bars", 0)
    extra = {}
    if case["kind"] == "stress":
        profile.update(fee_bps_per_side=case["fee"], slippage_bps_per_side=case["slippage"])
        config["cost_bps"] = 2 * (case["fee"] + case["slippage"])
        for event in cash_events:
            # LONG: positive funding rates debit; negative rates remain credits.
            if event["funding_rate"] > 0:
                event["funding_rate"] *= case["funding_debit_multiplier"]
    if case["kind"] == "forward":
        last_setup = pd.Timestamp(schedule["folds"][-1]["end"])
        for frame in selected.values():
            # Ownership uses signal availability, not signal candle-open time.
            frame.loc[frame.index + pd.Timedelta(hours=1) >= last_setup, "setup"] = 0
    if case["kind"] == "random":
        eligible, eligible_counts = _eligible_clock(selected, config)
        # Both candidate counts and null placements obey the SAME runoff clock.
        counts = {s: sum(bool(selected[s].iloc[i].setup) for i in indices) for s, indices in eligible.items()}
        selected = _sample_setup_frames(selected, eligible, counts, seed=schedule["seed"], run_index=case["run_index"])
        extra = dict(setup_counts=counts, eligible_counts=eligible_counts)
    engine = run_economic_engine(selected, marks, cash_events, profile, **config)
    summary = dict(case=case, metrics=metrics(engine, profile["initial_equity_usdt"]),
        raw_engine_input_hash=engine["engine_input_hash"], economic_input_hash=engine["economic_input_hash"],
        setup_mask_hashes=_setup_mask_hashes(selected), trace_counts=dict(
            decisions=len(engine["decisions"]), events=len(engine["events"]), orders=len(engine["orders"])),
        decision_sha256=gov.digest(engine["decisions"]), trades=engine["trades"], **extra)
    if case["kind"] == "forward":
        folds = []
        owned = set()
        for fold in schedule["folds"]:
            rows = [row for row in engine["trades"] if pd.Timestamp(fold["start"]) <=
                    pd.Timestamp(row["signal_time"]) + pd.Timedelta(hours=1) < pd.Timestamp(fold["end"])]
            ids = [(row["symbol"], row["signal_time"]) for row in rows]
            if owned.intersection(ids):
                raise ValueError("forward duplicate trade ownership")
            owned.update(ids)
            folds.append(dict(**fold, closed_trades=len(rows), net_pnl_usdt=math.fsum(r["net_pnl_usdt"] for r in rows)))
        if len(owned) != len(engine["trades"]):
            raise ValueError("forward trade outside preregistered OOS windows")
        summary.update(folds=folds, refit_folds=0, lifecycle="continuous_single_shared_wallet")
    return summary, engine


def compare_random(baseline, runs, requested):
    if len(runs) != requested or {r["case"]["run_index"] for r in runs} != set(range(requested)):
        raise ValueError("random assessment must include every registered run exactly once")
    bad = [r["case"]["case_id"] for r in runs if r["metrics"]["lifecycle_status"] != "COMPARABLE"]
    values = [r["metrics"]["net_pnl_usdt"] for r in runs]
    p90 = float(np.quantile(values, .9, method="linear"))
    actual = baseline["metrics"]["net_pnl_usdt"]
    return dict(runs=requested, candidate_net_usdt=actual, random_p90_net_usdt=p90,
        random_median_net_usdt=float(np.median(values)), exceedance_fraction=sum(v >= actual for v in values) / requested,
        numerical_status="NON_COMPARABLE" if bad else "PASS" if actual > p90 else "FAIL", incomplete_cases=bad)


def source_audit(plan, inputs):
    results = []
    start, end = (pd.Timestamp(plan["scope"][k]) for k in ("start", "end"))
    for ref in plan["inputs"]:
        if ref.get("role") not in {"data", "context"} or not ref["path"].endswith(".parquet"):
            continue
        table = pd.read_parquet(BytesIO(inputs.require(ref).verified_bytes))
        column = ref.get("timestamp_column", "timestamp")
        clock = pd.DatetimeIndex(pd.to_datetime(table[column], utc=True))
        keep = (clock >= start) & (clock < end)
        window = clock[keep]
        step = {"oi_metrics_5m": "5min", "funding": "8h"}.get(ref["input_kind"], "h")
        # Funding settlement milliseconds and metric publication jitter are
        # reported, not silently relabelled as exact observed receipt times.
        aligned = window.round(step) if ref["input_kind"] in {"funding", "oi_metrics_5m"} else window.floor(step)
        grid = pd.date_range(start.ceil(step), end, freq=step, inclusive="left")
        numeric = table.select_dtypes(include="number").loc[keep]
        results.append(dict(input=dict(ref), scoped_rows=len(window), duplicates=int(window.duplicated().sum()),
            out_of_order=not clock.is_monotonic_increasing, expected_grid_rows=len(grid),
            missing_grid_rows=int((~grid.isin(aligned)).sum()), source_jitter_rows=int((window != aligned).sum()),
            nonfinite_numeric_cells=int((~np.isfinite(numeric.to_numpy(dtype=float))).sum()),
            observed_available_at=bool(ref.get("availability_column") and ref["availability_column"] in table)))
    return dict(status="NOT_VALIDATED", inputs=results,
        reason="Observed historical source receipt times are missing; numeric continuity is not point-in-time acceptance.")


def independent_raw(plan, inputs, expected_frames):
    """Restated feature/rule implementations; never call production builders.

    Raw events have their real timestamps; unknown receipts are not fabricated.
    This produces diagnostic parity and cannot award independent_signal PASS.
    """
    from research.validation.financial_long_independent import rebuild
    frames, detail, receipts = rebuild(plan, inputs, expected_frames)
    return frames, dict(status="NOT_VALIDATED", numerical_status="PASS" if all(
        d["signal_mismatches"] == d["context_mismatches"] == 0 for d in detail.values()) else "FAIL",
        by_symbol=detail, source_receipt_status=receipts,
        reason="Independent raw arithmetic parity is measured; source receipt clocks remain unknown.")


def portfolio_bounds(engine, marks, profile):
    """Independent conservative bar-range risk diagnostic; no exchange tiers invented."""
    min_equity, max_exposure, max_margin, max_positions = profile["initial_equity_usdt"], 0., 0., 0
    stop_losses = []
    # Entry/exit intervals below are outcome-availability intervals. Intrabar
    # fills cannot be located precisely: include exit-bar extremes conservatively.
    for point in engine["wallet_timeline"]:
        closed = pd.Timestamp(point["time"])
        opened = closed - pd.Timedelta(hours=1)
        live = [r for r in engine["trades"] if pd.Timestamp(r["entry_time"]) <= opened < pd.Timestamp(r["exit_time"])]
        max_positions = max(max_positions, len(live))
        gross, margin, adverse = 0., 0., point["equity_usdt"]
        for row in live:
            mark = marks[row["symbol"]].loc[opened]
            quantity = row["quantity"]
            gross += quantity * mark.close
            margin += quantity * row["entry_price"] / profile["leverage"]
            adverse -= quantity * (mark.close - mark.low)
        min_equity = min(min_equity, adverse)
        if point["equity_usdt"] > 0:
            max_exposure = max(max_exposure, gross / point["equity_usdt"] * 100)
            max_margin = max(max_margin, margin / point["equity_usdt"] * 100)
    for row in engine["trades"]:
        if row["exit_reason"] == "PROTECTIVE_MARK_STOP":
            stop_losses.append(-row["net_pnl_usdt"])
    return dict(status="NOT_VALIDATED", calculation_executed=True, maximum_positions=max_positions,
        max_gross_exposure_pct=max_exposure, max_reserved_margin_pct=max_margin,
        conservative_mark_bar_range_min_equity_usdt=min_equity,
        worst_stop_cash_loss_usdt=max(stop_losses, default=0.), risk_breaches=engine["risk_breaches"],
        reason="Dated exchange filters/tiers, intrabar ordering, liquidation fee and executable depth are absent; no liquidation/capacity PASS.")
