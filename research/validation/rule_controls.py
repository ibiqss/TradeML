"""Preregistered generic financial controls, never an alternative approval.

Raw rules are recomputed on synthetic MC prices. Wallet/order/stop/funding
lifecycle is the shared engine, including across calendar-block joins. Results
remain conditional diagnostics until the central method validators admit them.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import math
from pathlib import Path
import random

import numpy as np
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from research.execution.registered_inputs import verify_registered_inputs
from research.execution.rule_execution import prepare, run_raw, is_rule_plan, engine_config, study_signal_end
from research.strategies.rule_program import execution_frames, PORTFOLIO_SCHEMAS, portfolio_components, signal_policy
from research.execution.economic_backtrader import RELEASE_PROFILE_SCHEMAS

SOURCE = "research/validation/rule_controls.py"
BLOCK_SOURCE = "research/validation/financial_portfolio_blocks.py"
SCHEMA = "registered_rule_controls_v2"
# v3 statistics live in rule_controls_v3, imported only on v3 paths: v2 registrations do not pin that file
# and their isolated workers stage exactly the pinned closure.
SCHEMA_V3 = "registered_rule_controls_v3"
SOURCE_V3 = "research/validation/rule_controls_v3.py"


def protocol(plan, *, random_runs=1000, monte_carlo_runs=1000, block_bars=168):
    if any(type(v) is not int or not 1 <= v <= 1000 for v in (random_runs, monte_carlo_runs)) or block_bars != 168:
        raise ValueError("rule control protocol requires bounded run counts and 168h phase-locked blocks")
    cases = [dict(case_id="baseline", kind="baseline"), dict(case_id="forward", kind="forward")]
    cases += [dict(case_id=f"timing_{n}", kind="timing", extra_latency=n) for n in (1, 4, 12, 24)]
    cases += [dict(case_id=f"S{i}", kind="stress", fee_multiplier=fee, slippage_multiplier=slip,
                   funding_debit_multiplier=funding, extra_latency=latency)
              for i, fee, slip, funding, latency in ((1, 1.5, 1.5, 1., 0), (2, 2., 2., 1., 0),
                   (3, 1., 1., 2., 4), (4, 2., 4., 2., 12))]
    cases += [dict(case_id=f"random_{i:04d}", kind="random", run_index=i) for i in range(random_runs)]
    cases += [dict(case_id=f"mc_{i:04d}", kind="monte_carlo", run_index=i) for i in range(monte_carlo_runs)]
    left = pd.Timestamp(plan["split"]["evaluation_start"])
    right = pd.Timestamp(plan["split"]["holdout_start"])
    folds = []
    while left < right:
        end = min(left + pd.DateOffset(months=3), right)
        folds.append(dict(fold_id=f"fixed_forward_{len(folds):03d}", start=left.isoformat(), end=end.isoformat()))
        left = end
    return dict(schema_version=SCHEMA, seed=plan["seed"], random_runs=random_runs, monte_carlo_runs=monte_carlo_runs,
        block_bars=block_bars, calendar_phase="same_utc_weekday_hour", cases=cases,
        forward_method="fixed_rule_forward_no_model_fit_v1", refit_folds=0,
        forward_folds=folds, forward_basis="canonical_continuous_wallet_signal_available_cohorts",
        controls_window=dict(start=plan["split"]["evaluation_start"], end=plan["scope"]["end"]),
        lifecycle="continuous_wallet_orders_stops_funding_no_block_join_reset",
        monte_carlo_signal_basis="recompute_rule_program_from_rebased_joint_raw_price_blocks",
        scientific_status="NOT_VALIDATED")


def protocol_v3(plan, *, random_runs=1000, batch_runs=30, bootstrap_runs=10000, mean_block_days=7):
    """Controls v3: v2 full-engine cases, sequential random null, MTM bootstrap instead of price-path MC."""
    from research.validation import rule_controls_v3 as v3
    base = protocol(plan, random_runs=random_runs, monte_carlo_runs=1)
    kept = {k: v for k, v in base.items() if k not in {"monte_carlo_runs", "block_bars", "calendar_phase", "monte_carlo_signal_basis"}}
    return dict(kept, schema_version=v3.SCHEMA, cases=[case for case in base["cases"] if case["kind"] != "monte_carlo"],
        sequential=v3.sequential_settings(max_runs=random_runs, batch_runs=batch_runs),
        bootstrap=v3.bootstrap_settings(runs=bootstrap_runs, mean_block_days=mean_block_days))


def is_v3(settings):
    return settings.get("schema_version") == SCHEMA_V3


def validate_protocol(plan):
    declared = plan.get("rule_gate_protocol")
    if isinstance(declared, dict) and is_v3(declared):
        sequential, bootstrap = declared.get("sequential") or {}, declared.get("bootstrap") or {}
        if declared != protocol_v3(plan, random_runs=sequential.get("max_runs"), batch_runs=sequential.get("batch_runs"),
                                   bootstrap_runs=bootstrap.get("runs"), mean_block_days=bootstrap.get("mean_block_days")):
            raise ValueError("rule controls require their exact preregistered protocol")
        return declared
    if not isinstance(declared, dict) or declared != protocol(plan, random_runs=declared.get("random_runs"),
            monte_carlo_runs=declared.get("monte_carlo_runs"), block_bars=declared.get("block_bars")):
        raise ValueError("rule controls require their exact preregistered protocol")
    return declared


def _metric(engine, initial):
    comparable = (not any(engine["unfinished"].values()) and not engine["lifecycle_violations"] and engine["broker_cash_match"])
    if engine.get("execution_realism"):
        comparable = comparable and engine["execution_realism"]["coverage"]["complete"] and not engine["execution_realism"]["issues"]
    return dict(closed_trades=len(engine["trades"]), net_pnl_usdt=math.fsum(row["net_pnl_usdt"] for row in engine["trades"]),
        final_equity_usdt=engine["final_equity_usdt"], max_drawdown_pct=max(row["drawdown_pct"] for row in engine["wallet_timeline"]),
        funding_pnl_usdt=math.fsum(row["amount_usdt"] for row in engine["funding_cash_events"]),
        lifecycle_status="COMPARABLE" if comparable else "NON_COMPARABLE", unfinished=engine["unfinished"],
        risk_breaches=engine["risk_breaches"], input_hash=engine["economic_input_hash"])


def run_case(plan, prepared, case):
    settings = validate_protocol(plan)
    if case not in settings["cases"]:
        raise ValueError("unregistered rule control case")
    program, raw, clocks, marks, events, rules, observed = prepared
    program, profile = copy.deepcopy(program), copy.deepcopy(plan["trial_specs"][0]["parameters"]["economic_profile"])
    if case["kind"] == "monte_carlo" and profile["stop_fill_model"] == "mark_cross_first_5m_close_diagnostic_v1":
        raise ValueError("CAPABILITY_REQUIRED: joint 5m mark/trade block transport is not implemented; hourly MC cannot validate subbar stops")
    # Non-MC cases only read the prepared inputs (execution_frames and the
    # engine copy what they touch); MC rebuilds them from its own copies and a
    # non-portfolio stress copies the funding events it rescales.
    if case["kind"] == "monte_carlo":
        raw, clocks, marks, events = copy.deepcopy(raw), copy.deepcopy(clocks), copy.deepcopy(marks), copy.deepcopy(events)
    program["entry"]["latency_bars"] += case.get("extra_latency", 0)
    if program["schema_version"] in PORTFOLIO_SCHEMAS:
        for component in program["components"]:
            component["program"]["entry"]["latency_bars"] += case.get("extra_latency",0)
            component["program_hash"] = gov.digest(component["program"])
    debit_multiplier = 1.
    if case["kind"] == "stress":
        profile["fee_bps_per_side"] *= case["fee_multiplier"]
        profile["slippage_bps_per_side"] *= case["slippage_multiplier"]
        if program["schema_version"] in PORTFOLIO_SCHEMAS:
            debit_multiplier = case["funding_debit_multiplier"]
        else:
            events = copy.deepcopy(events)
            for event in events:
                debit = event["funding_rate"] > 0 if program["side"] == "LONG" else event["funding_rate"] < 0
                if debit: event["funding_rate"] *= case["funding_debit_multiplier"]
        if profile["stop_fill_model"] == "observed_depth_mark_events_v1":
            rules = copy.deepcopy(rules)
            # The locked liquidity stress reduces available displayed size;
            # residual slippage remains the explicitly additional cost model.
            for rows in rules["capture"]["streams"].values():
                for row in rows:
                    for side in ("bids", "asks"):
                        for level in row[side]: level[1] /= case["slippage_multiplier"]
    if profile["schema_version"] in RELEASE_PROFILE_SCHEMAS:
        # A preregistered counterfactual has its own derived profile hash;
        # never overwrite the canonical release/profile artifact.
        profile["entry_latency_bars"] = program["entry"]["latency_bars"]
        profile["profile_hash"] = gov.digest({k:v for k,v in profile.items() if k != "profile_hash"})
    if case["kind"] == "monte_carlo":
        from research.validation.financial_portfolio_blocks import block_inputs, sampled_starts
        length = len(next(iter(raw.values())))
        starts = sampled_starts(length, settings["block_bars"], length,
            random.Random(int(gov.digest(dict(seed=settings["seed"], case=case)), 16)))
        original_raw = raw
        original_frames, _ = execution_frames(program, raw, observed_clocks=clocks)
        rebased, marks, events = block_inputs(original_frames, marks, events, starts, settings["block_bars"], length)
        raw = {symbol: frame[["open", "high", "low", "close", "volume"]].copy() for symbol, frame in rebased.items()}
        # Preserve actual per-observation receipt offsets and synchronize the
        # same sampled block clock across assets; never invent faster receipt.
        selected = [i for start in starts for i in range(start, start + settings["block_bars"])][:length]
        for symbol, frame in raw.items():
            offsets = [clocks[symbol].iloc[i] - clocks[symbol].index[i] for i in selected]
            clocks[symbol] = pd.Series([stamp + offset for stamp, offset in zip(frame.index, offsets, strict=True)], index=frame.index)
        if program.get("context"):
            from research.validation.context_blocks import block_context_sources
            from research.execution.context_inputs import attach_context, deserialize_sources
            from research.features.price_regime import KIND, HISTORY
            source_clock = next(iter(original_raw.values())).index
            scales = {s:[float(raw[s].iloc[j*settings["block_bars"]].open/original_raw[s].iloc[start].open)
                for j,start in enumerate(starts)] for s in raw}
            source_prices = next(iter(original_raw.values())).attrs.get("context_prices", {})
            for peer, prices in source_prices.items():
                if peer in scales: continue
                factors, last = [], prices[source_clock[0].isoformat()][0]
                for j,start in enumerate(starts):
                    count = min(settings["block_bars"], length-j*settings["block_bars"])
                    factor = last/prices[source_clock[start].isoformat()][0]
                    factors.append(factor)
                    last = prices[source_clock[start+count-1].isoformat()][1]*factor
                scales[peer] = factors
            sources = block_context_sources(deserialize_sources(next(iter(original_raw.values())).attrs["context_sources"]),
                source_clock, next(iter(raw.values())).index, starts, settings["block_bars"], scales,
                warmup_hours=HISTORY - 1 if any(b["input_kind"] == KIND for b in program["context"].values()) else 24)
            raw = attach_context(program, raw, clocks, sources)
        if profile["stop_fill_model"] == "observed_depth_mark_events_v1":
            rules = copy.deepcopy(rules)
            old_capture = rules["capture"]
            streams = {}
            for symbol, frame in raw.items():
                buckets = {}
                for event in old_capture["streams"][symbol]:
                    buckets.setdefault(pd.Timestamp(event["available_at"]).floor("h"), []).append(event)
                mapped = []
                for dest, source_i in zip(frame.index, selected, strict=True):
                    origin = original_raw[symbol].index[source_i]
                    factor = float(frame.loc[dest,"open"] / original_raw[symbol].loc[origin,"open"])
                    for event in buckets.get(origin, ()):
                        row = copy.deepcopy(event)
                        row["sequence"] = len(mapped)
                        for field in ("available_at", "exchange_at", "mark_at"):
                            row[field] = (dest + (pd.Timestamp(row[field])-origin)).isoformat()
                        row["mark_price"] *= factor
                        for side in ("bids", "asks"):
                            row[side] = [[price*factor, quantity/factor] for price,quantity in row[side]]
                        mapped.append(row)
                streams[symbol] = mapped
            rules["capture"] = dict(old_capture, streams=streams)
    # All controls own one preregistered OOS signal window and a common
    # worst-latency runoff. Past raw bars still warm up every feature.
    left = pd.Timestamp(settings["controls_window"]["start"])
    from research.strategies.rule_program import LIFECYCLE_SCHEMAS
    max_horizon = program["exit"]["horizon_bars"]
    if program["schema_version"] in LIFECYCLE_SCHEMAS:
        from research.strategies.rule_lifecycle_contract import maximum_horizon
        max_horizon = maximum_horizon(program)
    right = pd.Timestamp(settings["controls_window"]["end"]) - pd.Timedelta(hours=max_horizon + plan["execution"]["entry_latency_bars"] + 26)
    declared_end = study_signal_end(plan)
    if declared_end is not None: right = min(right, declared_end)
    if right <= left:
        raise ValueError("NON_COMPARABLE: OOS window lacks worst-latency lifecycle runoff")
    if case["kind"] == "random":
        frames = _random_base(prepared, program, raw, clocks, left, right, settings["seed"]).sample(case["run_index"])
    else:
        frames, decisions = execution_frames(program, raw, observed_clocks=clocks)
        _mask_outside(frames, decisions, left, right)
    if case["kind"] == "forward":
        # Fixed-rule forward evaluation is NOT rolling model refit. Holdout
        # remains excluded and the same wallet is carried through all windows.
        cutoff = min(right, pd.Timestamp(plan["split"]["holdout_start"]))
        for symbol, frame in frames.items():
            _drop_setups(frame, [owner for owner, origin in frame.attrs["signal_origins"].items()
                                 if decisions[symbol].decision_at.loc[pd.Timestamp(origin)] >= cutoff])
    from research.execution.economic_backtrader import run_economic_engine
    engine = run_economic_engine(frames, marks, events, profile, exchange_rules=rules,
        funding_debit_multiplier=debit_multiplier, **engine_config(program, profile,
            portfolio_wallet_policy=plan["execution"].get("portfolio_wallet_policy")))
    metric = _metric(engine, profile["initial_equity_usdt"])
    output = dict(case=case, metrics=metric, observed_receipts=observed,
        signal_window=dict(start=left.isoformat(), end=right.isoformat()),
        ownership_basis="observed_source_available_clock", comparison_scope="preregistered_oos_counterfactual_controls",
        scientific_status="NOT_VALIDATED", numerical_status="NON_COMPARABLE" if metric["lifecycle_status"] != "COMPARABLE" else
            "PASS" if engine["final_equity_usdt"] > profile["initial_equity_usdt"] else "FAIL")
    if is_v3(settings) and case["kind"] == "baseline":
        # The v3 risk bootstrap resamples this OOS control wallet's daily MTM returns.
        from research.validation.portfolio_hypothesis import daily_mtm_returns
        daily = daily_mtm_returns(engine["wallet_timeline"], [dict(period_id="controls", **settings["controls_window"])])[0]
        output["daily_mtm_returns"] = [[stamp.isoformat(), float(value)] for stamp, value in daily.items()]
    return output


def v3_random_decision(baseline, randoms, settings):
    """Sequential decision for a claimed prefix of the random roster (executor and gates share it)."""
    from research.validation import rule_controls_v3 as v3
    def comparable(value):
        return value.get("status") == "COMPLETED" and value["result"]["metrics"]["lifecycle_status"] == "COMPARABLE"
    if baseline is None or not comparable(baseline):
        return dict(status="NON_COMPARABLE", reason="baseline_control_not_comparable", runs=len(randoms), terminal=True)
    if not all(comparable(value) for value in randoms):
        return dict(status="NON_COMPARABLE", reason="random_control_error_or_non_comparable", runs=len(randoms), terminal=True)
    if not randoms:
        return dict(status="CONTINUE", reason="no_random_runs_yet", runs=0, terminal=False)
    step = v3.decide(baseline["result"]["metrics"]["final_equity_usdt"],
                     [value["result"]["metrics"]["final_equity_usdt"] for value in randoms], settings["sequential"])
    return dict(step, terminal=step["status"] != "CONTINUE")


def v3_bootstrap(baseline, settings, plan, binding):
    """Stationary bootstrap of the baseline control wallet; seeded by the protocol seed and binding."""
    from research.validation import rule_controls_v3 as v3
    profile = plan["trial_specs"][0]["parameters"]["economic_profile"]
    if baseline is None or baseline.get("status") != "COMPLETED" or baseline["result"]["metrics"]["lifecycle_status"] != "COMPARABLE":
        return dict(status="NON_COMPARABLE", reason="baseline_control_not_comparable")
    try:
        risk = v3.bootstrap_risk([value for _, value in baseline["result"]["daily_mtm_returns"]], profile["initial_equity_usdt"],
                                 settings["bootstrap"], gov.digest(dict(seed=settings["seed"], binding=binding)))
    except ValueError as exc:
        return dict(status="NON_COMPARABLE", reason=str(exc))
    failed = risk["p95_drawdown_pct"] > profile["max_total_drawdown_pct"] or risk["p05_terminal_equity_usdt"] <= profile["initial_equity_usdt"]
    return dict(risk, status="FAIL" if failed else "PASS", threshold_pct=profile["max_total_drawdown_pct"],
                initial_equity_usdt=profile["initial_equity_usdt"])


def _drop_setups(frame, owners):
    """Clear the setup flag on these owner bars with one column write.

    A per-cell ``frame.loc[...] =`` makes pandas deep-copy the frame's
    lifecycle attrs on every access; owners always come from the frame's own
    signal_origins, so a missing label is an error, never a row insert.
    """
    if not owners:
        return
    positions = frame.index.get_indexer([pd.Timestamp(owner) for owner in owners])
    if (positions < 0).any():
        raise ValueError("setup owner outside the execution clock")
    setup = pd.DataFrame(frame, copy=False)["setup"].to_numpy(copy=True)
    setup[positions] = False
    frame["setup"] = setup


def _mask_outside(frames, decisions, left, right):
    """Drop setups whose source decision is outside the preregistered OOS signal window."""
    for symbol, frame in frames.items():
        _drop_setups(frame, [owner for owner, origin in frame.attrs["signal_origins"].items()
                             if not left <= decisions[symbol].decision_at.loc[pd.Timestamp(origin)] < right])


class _RandomBase:
    """Everything a random control needs that does not depend on its run index.

    Signals, OOS masking, eligible owner bars and per-component sources are
    computed once per prepared input set; ``sample`` then only ranks with the
    case's run index, exactly as the per-case computation did. The cached
    frames are never mutated after construction.
    """

    def __init__(self, program, raw, clocks, left, right, seed):
        frames, decisions = execution_frames(program, raw, observed_clocks=clocks)
        _mask_outside(frames, decisions, left, right)
        eligible = {}
        for symbol, frame in frames.items():
            decision = decisions[symbol]
            owners = {decision.entry_at.loc[stamp] - pd.Timedelta(hours=1 + program["entry"]["latency_bars"])
                      for stamp in decision.eligible.index[decision.eligible]
                      if left <= decision.decision_at.loc[stamp] < right}
            eligible[symbol] = [i for i, stamp in enumerate(frame.index) if stamp in owners]
        self.seed, self.eligible, self.portfolio = seed, eligible, program["schema_version"] in PORTFOLIO_SCHEMAS
        if not self.portfolio:
            self.frames = frames
            self.counts = {symbol: int(frame["setup"].to_numpy(dtype=bool)[eligible[symbol]].sum()) for symbol, frame in frames.items()}
            return
        # Randomize EACH raw component before deterministic conflict arbitration.
        template = copy.deepcopy(frames)
        for frame in template.values():
            frame["setup"] = False
            frame.attrs.update(signal_origins={}, signal_scheduling={}, signal_policies={})
        self.template, self.components = template, []
        for component in portfolio_components(program):
            selected_raw = {s: raw[s] for s in component["symbols"]}
            source, component_decisions = execution_frames(component["program"], selected_raw,
                observed_clocks={s: clocks[s] for s in selected_raw})
            _mask_outside(source, component_decisions, left, right)
            if any(not frame.index.equals(template[symbol].index) for symbol, frame in source.items()):
                raise ValueError("component signal clock differs from the portfolio clock")
            allowed = {symbol: eligible[symbol] for symbol in source}
            counts = {symbol: int(frame["setup"].to_numpy(dtype=bool)[allowed[symbol]].sum()) for symbol, frame in source.items()}
            component_seed = int(gov.digest(dict(seed=seed, component=component["component_id"])), 16)
            stamps = {s: [f.index[p].isoformat() for p in allowed[s]] for s, f in source.items()}  # run-index independent
            self.components.append((component, {s: f.index for s, f in source.items()}, allowed, counts, component_seed, stamps))

    def sample(self, run_index):
        from analysis.strategy_factory.registered_control_replay import _sample_setup_frames, _sample_setup_indices
        if not self.portfolio:
            return _sample_setup_frames(self.frames, self.eligible, self.counts, seed=self.seed, run_index=run_index)
        output = copy.deepcopy(self.template)
        # Setup flags live in plain arrays until the end: every pandas cell read
        # would deep-copy the frame's lifecycle attrs (seconds per bar).
        flags = {symbol: np.zeros(len(frame), dtype=bool) for symbol, frame in output.items()}
        for component, indexes, allowed, counts, component_seed, stamps in self.components:
            policy = signal_policy(component)
            for symbol in sorted(indexes):
                selected = _sample_setup_indices(indexes[symbol], allowed[symbol], counts[symbol], symbol,
                                                 seed=component_seed, run_index=run_index, clock_stamps=stamps[symbol])
                attrs, taken = output[symbol].attrs, flags[symbol]
                for position in sorted(selected):
                    if taken[position]: continue
                    taken[position] = True
                    stamp = indexes[symbol][position].isoformat()
                    attrs["signal_policies"][stamp] = dict(policy)
                    attrs["signal_origins"][stamp] = stamp
        for symbol, frame in output.items():
            frame["setup"] = flags[symbol]
        return output


_RANDOM_BASES = {}


def release_random_bases():
    """Drop the cached random-control base (it pins the multi-GB prepared inputs) once a roster is done."""
    _RANDOM_BASES.clear()


def _random_base(prepared, program, raw, clocks, left, right, seed):
    """Per-process cache keyed by the prepared input object and the exact case program/window."""
    key = (id(prepared), gov.digest(program), left.isoformat(), right.isoformat(), seed)
    entry = _RANDOM_BASES.get(key)
    if entry is None or entry[0] is not prepared:
        _RANDOM_BASES.clear()  # one prepared input set per worker; never hold two
        entry = _RANDOM_BASES[key] = (prepared, _RandomBase(program, raw, clocks, left, right, seed))
    return entry[1]


def execute(root, source_report_ref, *, workers=1):
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.trial_receipts import trial_dispatch_lock
    root = Path(root).resolve(strict=True)
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError("control workers must be an integer in 1..16")
    source = gov._read_verified_json(root, source_report_ref)
    registration = runner._canonical_registration(root, source["registration"])
    # Parent reports can acquire more gates without acquiring another budget.
    # Serialize the whole fixed assessment as well as individual case slots.
    with trial_dispatch_lock(root, registration, "rule_control_assessment"):
        try:
            return _execute_locked(root, source_report_ref, workers=workers)
        finally:
            release_random_bases()


def _control_context(root, source_report_ref):
    """Authenticate the selected raw report and derive the immutable control binding."""
    from analysis.strategy_factory import registered_trial_runner as runner
    source = gov._read_verified_json(root, source_report_ref)
    validation = gov.validate_report(source, root)
    registration = runner._canonical_registration(root, source["registration"])
    plan = registration["plan"]
    if not is_rule_plan(plan) or validation["status"] != "REPORT_CONTRACT_PASS":
        raise ValueError("rule controls require a validated selected raw rule report")
    settings = validate_protocol(plan)
    winner = next(trial for trial in source["trials"] if trial["trial_id"] == validation["selected_trial_id"])
    result = gov._read_verified_json(root, winner["artifact"])
    gov.validate_registered_trial_result(root, result, winner["receipt"], plan)
    inputs = verify_registered_inputs(root, plan["inputs"])
    closure = (SOURCE, BLOCK_SOURCE, "analysis/strategy_factory/registered_control_replay.py") + ((SOURCE_V3,) if is_v3(settings) else ())
    for relative in closure:
        ref = next((ref for ref in plan["inputs"] if ref.get("role") == "code" and ref["path"] == relative), None)
        if ref is None or (Path(__file__).resolve().parents[2] / relative).read_bytes() != inputs.require(ref).verified_bytes:
            raise ValueError("CAPABILITY_REQUIRED: registered control source closure missing/drifted")
    base = Path("analysis/research_protocol/rule_controls") / plan["experiment_id"] / winner["artifact"]["sha256"]
    binding = dict(registration_hash=registration["registration_hash"], selected_result=winner["artifact"],
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"], protocol_hash=gov.digest(settings))
    return registration, plan, settings, winner, inputs, base, binding


def _run_slot(root, registration, plan, inputs, base, binding, case, prepared):
    """One durable slot: claim before computation; errors and interruptions consume it."""
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.trial_receipts import trial_dispatch_lock
    # Existing receipt-store lock serializes the control claim/outcome
    # sequence as well; these are immutable validation slots, not trials.
    with trial_dispatch_lock(root, registration, "control_" + case["case_id"]):
        target = (base / case["case_id"] / "outcome.json").as_posix()
        if (root / target).exists():
            ref = dict(path=target, sha256=gov.file_hash(root / target))
            payload = gov._read_verified_json(root, ref)
            if payload.get("binding") != binding or payload.get("case") != case:
                raise ValueError("control restart provenance mismatch")
            return ref
        claim_path = (base / case["case_id"] / "claim.json").as_posix()
        prior = (root / claim_path).exists()
        claim = runner._publish_json_artifact(root, claim_path, dict(binding=binding, case=case,
            claimed_at=datetime.now(timezone.utc).isoformat())) if not prior else dict(path=claim_path, sha256=gov.file_hash(root / claim_path))
        if prior:
            prior_claim = gov._read_verified_json(root, claim)
            if prior_claim.get("binding") != binding or prior_claim.get("case") != case:
                raise ValueError("interrupted control claim identity mismatch")
            payload = dict(status="ERROR", reason="Interrupted control claim; slot consumed, no hidden rerun.")
        else:
            try:
                if prepared[0] is None: prepared[0] = prepare(plan, inputs)
                payload = dict(status="COMPLETED", result=run_case(plan, prepared[0], case))
            except Exception as exc:
                payload = dict(status="ERROR", reason=f"{type(exc).__name__}: {exc}")
        payload.update(binding=binding, case=case, claim=claim, finished_at=datetime.now(timezone.utc).isoformat())
        return runner._publish_json_artifact(root, target, payload)


_WORKER_STATE = {}


def _slot_worker(root, source_report_ref, case_ids):
    """Process-pool entry: authenticate independently, prepare once per worker process, run its share.

    A pool kept alive across sequential batches reuses the worker's own authentication and
    prepared inputs (the same single authentication a v2 worker used for its whole share).
    """
    root = Path(root)
    key = gov.digest(dict(root=str(root.resolve()), report=source_report_ref))
    if key not in _WORKER_STATE:
        registration, plan, settings, _, inputs, base, binding = _control_context(root, source_report_ref)
        # Prepare once, then drop the verified raw input bytes for the worker's lifetime.
        _WORKER_STATE.clear()
        _WORKER_STATE[key] = (registration, plan, settings, base, binding, [prepare(plan, inputs)])
        del inputs
    registration, plan, settings, base, binding, prepared = _WORKER_STATE[key]
    for case in settings["cases"]:
        if case["case_id"] in case_ids:
            _run_slot(root, registration, plan, None, base, binding, case, prepared)
    return len(case_ids)


def _run_roster(root, source_report_ref, context, cases, workers, pool=None):
    """Claim/compute/publish ``cases`` in order; with a pool, workers compute and outcomes are read back.

    ``context`` is the mutable [registration, plan, settings, winner, inputs, base, binding] list; while a
    pool is used the main process holds no verified input bytes and re-authenticates only if a slot
    still has to be computed here.
    """
    base = context[5]
    pending = [case["case_id"] for case in cases if not (root / base / case["case_id"] / "outcome.json").exists()]
    if pool is not None and pending:
        shares = [pending[i::workers] for i in range(workers) if pending[i::workers]]
        for future in [pool.submit(_slot_worker, str(root), source_report_ref, set(share)) for share in shares]:
            future.result()
    if context[4] is None and any(not (root / base / case["case_id"] / "outcome.json").exists() for case in cases):
        context[:] = _control_context(root, source_report_ref)
    registration, plan, settings, winner, inputs, base, binding = context
    prepared = [None]
    return [_run_slot(root, registration, plan, inputs, base, binding, case, prepared) for case in cases]


def _execute_sequential(root, source_report_ref, context, workers):
    """v3: full-engine fixed cases, then random batches until the preregistered stopping rule is terminal."""
    from research.validation import rule_controls_v3 as v3
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import _publish_text
    settings, base_dir, binding = context[2], context[5], context[6]
    fixed = [case for case in settings["cases"] if case["kind"] != "random"]
    randoms = [case for case in settings["cases"] if case["kind"] == "random"]
    pool = None
    if workers > 1:
        # One pool for the whole sequential run: workers authenticate and prepare once, not per batch.
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        context[4] = None
    try:
        outcomes = _run_roster(root, source_report_ref, context, fixed, workers, pool)
        values = [gov._read_verified_json(root, ref) for ref in outcomes]
        baseline = next(value for value in values if value["case"]["case_id"] == "baseline")
        random_values, decision = [], v3_random_decision(baseline, [], settings)
        for point in v3.boundaries(settings["sequential"]):
            if decision["terminal"]:
                break
            refs = _run_roster(root, source_report_ref, context, randoms[len(random_values):point], workers, pool)
            outcomes += refs
            random_values += [gov._read_verified_json(root, ref) for ref in refs]
            decision = v3_random_decision(baseline, random_values, settings)
    finally:
        if pool is not None:
            pool.shutdown()
    plan = context[1]
    bootstrap = v3_bootstrap(baseline, settings, plan, binding)
    values += random_values
    completed = [value for value in values if value["status"] == "COMPLETED"]
    summary = dict(schema_version=v3.SCHEMA, binding=binding, source_report=source_report_ref, outcomes=outcomes,
        claimed_cases=len(outcomes), completed_cases=len(completed), errors=len(values) - len(completed),
        random_control=dict(method=settings["sequential"]["method"], **{k: v for k, v in decision.items() if k != "terminal"}),
        bootstrap=bootstrap, scientific_status="NOT_VALIDATED", shadow_allowed=False, live_allowed=False,
        missing_facts=["funding_schedule_completeness", "intrabar_quote_sequence", "depth_partial_fill_capacity", "historical_liquidation_tiers"],
        reason="Numerical controls are executed, not substituted for the central scientific evidence contracts.")
    profile = plan["trial_specs"][0]["parameters"]["economic_profile"]
    lines = [f"# {plan['candidate_id']} — generic financial controls (v3)", "",
        f"Version: {plan['candidate_version']}; identity: {binding['strategy_identity_hash']}",
        f"Registered OOS controls: {settings['controls_window']['start']} → {settings['controls_window']['end']}.",
        f"Initial equity {profile['initial_equity_usdt']} USDT; margin {profile['margin_per_trade_usdt']} USDT; leverage {profile['leverage']}x.",
        "", "| Case | Execution | Closed trades | Net USDT | MTM DD % | Numerical result |", "|---|---|---:|---:|---:|---|"]
    for value in values:
        if value["case"]["kind"] == "random": continue
        row = value.get("result")
        if row is None:
            lines.append(f"| {value['case']['case_id']} | ERROR | — | — | — | {value.get('reason', '')} |")
        else:
            metric = row["metrics"]
            lines.append(f"| {value['case']['case_id']} | {metric['lifecycle_status']} | {metric['closed_trades']} | {metric['net_pnl_usdt']:.6f} | {metric['max_drawdown_pct']:.6f} | {row['numerical_status']} |")
    random_control = summary["random_control"]
    lines += ["", f"Random (sequential, {random_control['runs']} of max {settings['sequential']['max_runs']} runs): "
              f"{random_control['status']} — {random_control['reason']}" + (f"; exceedances {random_control['exceedances']}, "
              f"97.5% bounds [{random_control['lower']:.4f}, {random_control['upper']:.4f}] vs 0.10" if "exceedances" in random_control else ""),
        f"Risk bootstrap: {bootstrap}",
        f"Slots: {summary['claimed_cases']} claimed; {summary['completed_cases']} completed; {summary['errors']} errors. Unclaimed random slots beyond the stopping point are never run.",
        "", "Scientific: NOT_VALIDATED. Shadow/live remain blocked.", "", f"Parent report: {source_report_ref['path']}",
        *[f"- {ref['path']} ({ref['sha256']})" for ref in outcomes], ""]
    summary["human_report"] = _publish_text(root, (base_dir / "assessment.md").as_posix(), "\n".join(lines))
    return runner._publish_json_artifact(root, (base_dir / "assessment.json").as_posix(), summary)


def _execute_locked(root, source_report_ref, *, workers=1):
    """Claim each rostered control before calculation; errors consume slots."""
    from analysis.strategy_factory import registered_trial_runner as runner
    root = Path(root).resolve(strict=True)
    registration, plan, settings, winner, inputs, base, binding = _control_context(root, source_report_ref)
    assessment_path = (base / "assessment.json").as_posix()
    if (root / assessment_path).exists():
        reference = dict(path=assessment_path, sha256=gov.file_hash(root / assessment_path))
        existing = gov._read_verified_json(root, reference)
        parent = gov._read_verified_json(root, existing["source_report"])
        parent_validation = gov.validate_report(parent, root)
        if existing.get("binding") != binding or parent_validation["selected_trial_id"] != winner["trial_id"]:
            raise ValueError("existing control assessment selected authority mismatch")
        from research.validation.rule_gates import _controls
        selected = dict(registration=registration, registration_hash=registration["registration_hash"],
            selected_result_ref=winner["artifact"], selected_trial_id=winner["trial_id"])
        _controls(root, plan, selected, reference, prepare(plan, inputs), workers=workers)
        return reference
    if is_v3(settings):
        return _execute_sequential(root, source_report_ref, [registration, plan, settings, winner, inputs, base, binding], workers)
    pending = [case["case_id"] for case in settings["cases"]
               if not (root / base / case["case_id"] / "outcome.json").exists()]
    if workers > 1 and len(pending) > 1:
        # Same per-slot claim/lock/publish sequence spread over processes; each
        # worker authenticates and prepares once. Outcomes are read back below.
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        shares = [pending[i::workers] for i in range(workers) if pending[i::workers]]
        del inputs  # not held for hours while workers run; re-authenticated below
        with ProcessPoolExecutor(max_workers=len(shares), mp_context=multiprocessing.get_context("spawn")) as pool:
            for future in [pool.submit(_slot_worker, str(root), source_report_ref, set(share)) for share in shares]:
                future.result()
        registration, plan, settings, winner, inputs, base, binding = _control_context(root, source_report_ref)
    outcomes, prepared = [], [None]
    for case in settings["cases"]:
        outcomes.append(_run_slot(root, registration, plan, inputs, base, binding, case, prepared))
    values = [gov._read_verified_json(root, ref) for ref in outcomes]
    completed = {row["case"]["case_id"]: row["result"] for row in values if row["status"] == "COMPLETED"}
    random_results = [row for row in completed.values() if row["case"]["kind"] == "random"]
    mc = [row for row in completed.values() if row["case"]["kind"] == "monte_carlo"]
    baseline = completed.get("baseline")
    compared = baseline is not None and len(random_results) == settings["random_runs"] and all(
        row["metrics"]["lifecycle_status"] == "COMPARABLE" for row in [baseline, *random_results])
    p90 = float(np.quantile([row["metrics"]["final_equity_usdt"] for row in random_results], .9)) if random_results else None
    p95 = float(np.quantile([row["metrics"]["max_drawdown_pct"] for row in mc], .95)) if mc else None
    summary = dict(schema_version=SCHEMA, binding=binding, source_report=source_report_ref, outcomes=outcomes,
        claimed_cases=len(settings["cases"]), completed_cases=len(completed), errors=len(values)-len(completed),
        random_control=dict(runs=len(random_results), p90_final_equity_usdt=p90,
            numerical_status="NON_COMPARABLE" if not compared else "PASS" if baseline["metrics"]["final_equity_usdt"] > p90 else "FAIL"),
        monte_carlo=dict(runs=len(mc), p95_drawdown_pct=p95,
            numerical_status="NON_COMPARABLE" if len(mc) != settings["monte_carlo_runs"] or any(row["metrics"]["lifecycle_status"] != "COMPARABLE" for row in mc)
                else "PASS" if p95 <= plan["trial_specs"][0]["parameters"]["economic_profile"]["max_total_drawdown_pct"] else "FAIL"),
        scientific_status="NOT_VALIDATED", shadow_allowed=False, live_allowed=False,
        missing_facts=["funding_schedule_completeness", "intrabar_quote_sequence", "depth_partial_fill_capacity", "historical_liquidation_tiers"],
        reason="Numerical controls are executed, not substituted for the central scientific evidence contracts.")
    from analysis.strategy_factory.registered_trial_reporting import _publish_text
    profile = plan["trial_specs"][0]["parameters"]["economic_profile"]
    lines = [f"# {plan['candidate_id']} — generic financial controls", "",
        f"Version: {plan['candidate_version']}; identity: {binding['strategy_identity_hash']}",
        f"Registered OOS controls: {settings['controls_window']['start']} → {settings['controls_window']['end']}.",
        f"Initial equity {profile['initial_equity_usdt']} USDT; margin {profile['margin_per_trade_usdt']} USDT; leverage {profile['leverage']}x.",
        "", "These are preregistered OOS counterfactual numerical controls, not replacement canonical metrics or gate PASS.",
        "", "| Case | Execution | Closed trades | Net USDT | MTM DD % | Numerical result |", "|---|---|---:|---:|---:|---|"]
    for value in values:
        if value["case"]["kind"] in {"random", "monte_carlo"}: continue
        row = value.get("result")
        if row is None:
            lines.append(f"| {value['case']['case_id']} | ERROR | — | — | — | {value.get('reason', '')} |")
        else:
            metric = row["metrics"]
            lines.append(f"| {value['case']['case_id']} | {metric['lifecycle_status']} | {metric['closed_trades']} | {metric['net_pnl_usdt']:.6f} | {metric['max_drawdown_pct']:.6f} | {row['numerical_status']} |")
    lines += ["", f"Random: {summary['random_control']}", f"Monte Carlo: {summary['monte_carlo']}",
        f"Slots: {summary['claimed_cases']} claimed; {summary['completed_cases']} completed; {summary['errors']} errors. Failed/interrupted slots are never hidden/retried.",
        "", "Missing facts: " + ", ".join(summary["missing_facts"]),
        "", "Scientific: NOT_VALIDATED. All required historical gates must independently pass the central validator; shadow/live remain blocked.",
        "", f"Parent report: {source_report_ref['path']}",
        *[f"- {ref['path']} ({ref['sha256']})" for ref in outcomes], ""]
    summary["human_report"] = _publish_text(root, (base / "assessment.md").as_posix(), "\n".join(lines))
    return runner._publish_json_artifact(root, (base / "assessment.json").as_posix(), summary)
