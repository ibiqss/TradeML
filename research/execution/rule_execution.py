"""Candidate-independent raw-rule adapter for the existing funded engine.

No strategy names, trade lists, arbitrary imports, or quality promotion. Every
source decision survives scheduling, collisions, and engine suppression.
"""
from __future__ import annotations

import base64
import copy
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import sqlite3
import hashlib

import pandas as pd

from analysis.pipeline_contracts import DecisionRecord, StrategyIdentity
from analysis.strategy_factory import research_governance as gov
from research.execution.registered_inputs import verify_registered_inputs
from research.execution.economic_backtrader import run_economic_engine, validate_profile, RELEASE_PROFILE_SCHEMAS, SUBBAR_STOP_MODEL
from research.strategies.rule_program import ADAPTER, VERSION, PORTFOLIO_SCHEMAS, adapter_version, validate_program, execution_frames, component_records
from research.execution.context_inputs import bindings, load_context_sources, validate_context_inputs, serialize_sources, required_sources, complete_observation
from research.features.market_context import join_context, context_summary
from research.execution.rule_release import RUNTIME_SOURCES

MODULE = "research/execution/rule_execution.py"
CORE_SOURCES = frozenset({MODULE, "research/strategies/rule_program.py", "research/execution/evidence_cache.py",
    "research/validation/context_blocks.py", "research/validation/regime_reference.py",
    "research/execution/economic_backtrader.py", "research/execution/lean_backtrader.py", "research/execution/registered_inputs.py",
    "analysis/strategy_factory/backtrader_reference_strategy.py",
    "analysis/strategy_factory/registered_control_frames.py", "analysis/pipeline_contracts.py",
    "data/historical_loader.py", "data/historical_schema.py", "data/candle_clock.py", "data/decision_schedule.py",
    "research/validation/rule_reference.py", "research/validation/rule_gates.py", "research/validation/rule_evidence.py", "research/execution/rule_release.py",
    "live_trading/core/rule_observer.py", "live_trading/strategies/declarative.py", "data/candle_observation_store.py"}) | RUNTIME_SOURCES
# key -> canonical JSON text of the worker payload. A hit is re-parsed (cheaper than deep-copying the
# multi-hundred-MB nested payload, and the payload came from the worker's JSON output anyway).
_VERIFIED_REPLAYS = {}


def _replay_text(payload):
    return json.dumps(payload, separators=(",", ":"))


LIFECYCLE_SOURCES = CORE_SOURCES | frozenset({
    "research/strategies/rule_primitives.py", "research/strategies/rule_expression_graph.py",
    "research/strategies/rule_lifecycle_contract.py", "research/execution/rule_lifecycle.py",
    "research/execution/rule_lifecycle_inputs.py", "research/validation/rule_primitives_reference.py",
    "research/validation/rule_expression_reference.py", "research/validation/rule_lifecycle_reference.py",
})


def required_rule_sources(program):
    from research.strategies.rule_program import LIFECYCLE_SCHEMAS
    return CORE_SOURCES | (LIFECYCLE_SOURCES if program.get("schema_version") in LIFECYCLE_SCHEMAS else frozenset())


def is_rule_plan(plan):
    return plan.get("execution", {}).get("adapter") == ADAPTER


def _one(plan, kind, symbol=None):
    matches = [ref for ref in plan["inputs"] if ref.get("input_kind") == kind
               and (symbol is None or ref.get("symbol") == symbol)]
    if len(matches) != 1:
        raise ValueError("missing/ambiguous registered input: " + str(symbol) + ":" + kind)
    return matches[0]


def study_signal_end(plan):
    """Optional preregistered measurement boundary, not a strategy-rule change."""
    window = plan["execution"].get("study_window")
    if window is None: return None
    if (not isinstance(window, dict) or set(window) != {"schema_version", "signal_end"}
            or window["schema_version"] != "closed_lifecycle_study_v1"):
        raise ValueError("unsupported registered lifecycle study window")
    cutoff = pd.Timestamp(window["signal_end"])
    left, end = pd.Timestamp(plan["split"]["evaluation_start"]), pd.Timestamp(plan["scope"]["end"])
    runoff = pd.Timedelta(hours=plan["execution"]["max_label_horizon_bars"] + 1)
    if (pd.isna(cutoff) or cutoff.tzinfo is None or cutoff.utcoffset().total_seconds() != 0
            or cutoff != cutoff.floor("h") or not left < cutoff <= end - runoff):
        raise ValueError("study cutoff must be UTC/hour aligned and leave the full registered lifecycle runoff")
    return cutoff


def validate_rule_plan(plan, root):
    execution = plan["execution"]
    released = execution.get("profile_encoding") in RELEASE_PROFILE_SCHEMAS
    if not is_rule_plan(plan):
        raise ValueError("CAPABILITY_REQUIRED: unsupported rule execution capability")
    if execution.get("profile_encoding") not in {"registered_rule_economic_profile_v1"} | RELEASE_PROFILE_SCHEMAS:
        raise ValueError("unsupported rule economic profile encoding")
    program_ref = _one(plan, "strategy_program")
    if execution.get("program_artifact") != {k: program_ref[k] for k in ("path", "sha256")}:
        raise ValueError("program artifact must bind the exact registered definition")
    program = gov._read_verified_json(root, program_ref)
    validate_program(program)
    from research.strategies.rule_program import HEDGED_POLICY, LIFECYCLE_SCHEMAS
    if needs_books(program):
        raise ValueError("CAPABILITY_REQUIRED: hedged/scale-out books run in the research engine; the registered report chain is not book-aware")
    advanced = program["schema_version"] in LIFECYCLE_SCHEMAS
    if advanced and released:
        raise ValueError("CAPABILITY_REQUIRED: v8 lifecycle release/runtime integration is not complete")
    if execution.get("adapter_version") != adapter_version(program, released):
        raise ValueError("CAPABILITY_REQUIRED: rule/context adapter version mismatch")
    if not bindings(program) and set(program["fields"]) != {"open", "high", "low", "close", "volume"}:
        raise ValueError("CAPABILITY_REQUIRED: context fields need a registered point-in-time join capability")
    validate_context_inputs(program, plan)
    if released and any(b["availability"] != "observed" for b in bindings(program).values()):
        raise ValueError("diagnostic context cannot become a release/shadow program")
    profile_ref = execution.get("profile_artifact")
    if not any(ref.get("role") == "execution" and gov._artifact_ref_equal(root, ref, profile_ref)
               for ref in plan["inputs"]):
        raise ValueError("economic profile must be an immutable execution input")
    profile = gov._read_verified_json(root, profile_ref)
    validate_profile(profile)
    if advanced and profile["stop_fill_model"] not in {"mark_cross_adverse_trade_range_v1", SUBBAR_STOP_MODEL}:
        raise ValueError("CAPABILITY_REQUIRED: observed event v8 lifecycle integration is not complete")
    if profile["stop_fill_model"] == SUBBAR_STOP_MODEL:
        for symbol in plan["scope"]["symbols"]:
            for kind in ("ohlcv_5m", "mark_price_5m"):
                ref = _one(plan, kind, symbol)
                if ref.get("role") != "data":
                    raise ValueError("5m trade/mark must be registered data inputs")
    if program["schema_version"] in PORTFOLIO_SCHEMAS:
        declared_symbols = {s for c in program["components"] for s in c["symbols"]}
        single_compat = (advanced and not released
            and profile["schema_version"] == "fixed_margin_mark_stop_cash_funding_v1"
            and execution.get("portfolio_wallet_policy") == "explicit_single_position_v1_compatibility")
        if declared_symbols != set(plan["scope"]["symbols"]) or not (single_compat or profile["schema_version"] in {"fixed_margin_mark_stop_cash_funding_v2", "registered_rule_execution_profile_v2"}):
            raise ValueError("mixed portfolio requires exact component symbol coverage and a v2 shared-wallet profile")
        if "portfolio_wallet_policy" in execution and not single_compat:
            raise ValueError("explicit single-position compatibility requires a diagnostic v3 portfolio and exact v1 profile")
    elif "portfolio_wallet_policy" in execution:
        raise ValueError("single-position portfolio compatibility cannot be applied to a scalar program")
    if profile["stop_fill_model"] == "observed_depth_mark_events_v1":
        for kind in ("observed_execution_events", "observed_market_capture", "historical_maintenance_tiers", "historical_exchange_rules"):
            _one(plan, kind)
    if released != (profile["schema_version"] in RELEASE_PROFILE_SCHEMAS) or (released and execution["profile_encoding"] != profile["schema_version"]):
        raise ValueError("raw/release profile encodings must not be silently interchanged")
    if released and profile["profile_id"] != execution["profile_id"]:
        raise ValueError("release profile identifier differs from the registered execution")
    if gov.digest(profile) != execution["profile_hash"] or profile["symbol_priority"] != plan["scope"]["symbols"]:
        raise ValueError("rule profile hash/ordered symbol scope mismatch")
    if profile["portfolio_start"] is not None:
        raise ValueError("rule trials require continuous train/evaluation wallet lifecycle")
    max_horizon = program["exit"]["horizon_bars"]
    if advanced:
        from research.strategies.rule_lifecycle_contract import maximum_horizon
        max_horizon = maximum_horizon(program)
    if (execution["entry_latency_bars"] != program["entry"]["latency_bars"]
            or execution["max_label_horizon_bars"] < max_horizon + program["entry"]["latency_bars"] + int(program["entry"]["max_receipt_delay_seconds"] > 0)
            or plan["scope"]["timeframe"] != program["timeframe"]):
        raise ValueError("program/plan lifecycle timing mismatch")
    if plan.get("input_time_policy", {}).get("decision_clock_policy") != "observed_receipt_next_open_v1":
        raise ValueError("rule plans require the explicit observed-receipt clock policy")
    if execution.get("cohort_policy") != "continuous_wallet_signal_cohorts_v1":
        raise ValueError("rule plans require an explicit continuous-wallet cohort policy")
    study_signal_end(plan)
    specs = gov._trial_specs_by_id(plan)
    if not specs:
        raise ValueError("rule execution requires a preregistered trial_specs roster")
    from research.execution.rule_release import parameters
    codes = {ref["path"]: ref for ref in plan["inputs"] if ref.get("role") == "code"}
    if profile["stop_fill_model"] == SUBBAR_STOP_MODEL and "research/execution/subbar_stops.py" not in codes:
        raise ValueError("5m stop helper must be a captured source-hash input")
    if not required_rule_sources(program) <= codes.keys():
        raise ValueError("rule execution requires its captured first-party source closure")
    expected_parameters = parameters(program, profile, engine_config(program, profile, portfolio_wallet_policy=execution.get("portfolio_wallet_policy")), execution["program_artifact"],
        plan["executable_source_artifacts"], plan["scope"]["start"], runtime_sources={p:codes[p]["sha256"] for p in RUNTIME_SOURCES},
        forward_policy=execution.get("forward_observation_policy"),
        lifecycle_sources={p:codes[p]["sha256"] for p in LIFECYCLE_SOURCES if p in codes})
    for spec in specs.values():
        if (spec["parameters"] != expected_parameters
                or gov.digest(spec["parameters"]) != plan["selection"]["parameter_hash"]):
            raise ValueError("rule trial differs from the locked program/profile")
    codes = {ref["path"]: ref for ref in plan["inputs"] if ref.get("role") == "code"}
    if not required_rule_sources(program) <= codes.keys():
        raise ValueError("rule execution requires its captured first-party source closure")
    expected = {"signal": "research/strategies/rule_program.py", **{
        role: "research/execution/economic_backtrader.py" for role in ("entry", "exit", "suppression", "sizing", "risk")}}
    for role, path in expected.items():
        if plan["executable_source_artifacts"][role] != {k: codes[path][k] for k in ("path", "sha256")}:
            raise ValueError("rule executable role mismatch: " + role)
    for symbol in plan["scope"]["symbols"]:
        for kind in ("ohlcv_1h", "mark_price_1h", "funding"):
            _one(plan, kind, symbol)
    if "rule_gate_protocol" in plan:
        from research.validation.rule_controls import validate_protocol, SOURCE, BLOCK_SOURCE
        settings = validate_protocol(plan)
        required_controls = {SOURCE, BLOCK_SOURCE, "analysis/strategy_factory/registered_control_replay.py"}
        if settings["schema_version"] == "registered_rule_controls_v3":
            required_controls |= {"research/validation/rule_controls_v3.py", "research/validation/portfolio_hypothesis.py"}
        if bindings(program): required_controls.add("research/validation/context_blocks.py")
        if not required_controls <= codes.keys():
            raise ValueError("rule controls require their registered source closure")
        if bindings(program):
            for peer in {key[1] for key in required_sources(program, plan["scope"]["symbols"])}:
                _one(plan, "ohlcv_1h", peer)


def engine_config(program, profile, *, portfolio_wallet_policy=None):
    from research.strategies.rule_program import LIFECYCLE_SCHEMAS
    config = dict(side=program["side"], delay=program["entry"]["latency_bars"],
        horizon=program["exit"]["horizon_bars"], extensions=None, loss_pause=False,
        legacy_reservations=False, exit_mode="next_open" if program["exit"]["mode"] == "open" else "close",
        cost_bps=2 * (profile["fee_bps_per_side"] + profile["slippage_bps_per_side"]))
    if program.get("schema_version") in LIFECYCLE_SCHEMAS:
        from research.strategies.rule_lifecycle_contract import engine_contract
        config["rule_lifecycle"] = engine_contract(program)
    if portfolio_wallet_policy is not None:
        if (portfolio_wallet_policy != "explicit_single_position_v1_compatibility"
                or program.get("schema_version") != "tradebotu_rule_portfolio_v3"
                or profile["schema_version"] != "fixed_margin_mark_stop_cash_funding_v1"):
            raise ValueError("single-wallet compatibility requires explicit diagnostic v3/v1 contracts")
        config["portfolio_wallet_policy"] = portfolio_wallet_policy
    return config


def _table(inputs, ref, plan):
    entry = inputs.require(ref)
    if entry.path.suffix.lower() == ".parquet":
        table = pd.read_parquet(BytesIO(entry.verified_bytes))
    elif entry.path.suffix.lower() == ".csv":
        table = pd.read_csv(BytesIO(entry.verified_bytes))
    else:
        raise ValueError("economic market tables must be CSV or parquet")
    column = table[ref.get("timestamp_column", "timestamp")]
    if pd.api.types.is_numeric_dtype(column):
        unit = ref.get("timestamp_unit")
        if pd.api.types.is_bool_dtype(column) or unit not in {"s", "ms", "us", "ns"}:
            raise ValueError("CAPABILITY_REQUIRED: numeric market timestamps require an explicit epoch unit")
        stamps = pd.to_datetime(column, errors="raise", unit=unit, utc=True)
    else:
        stamps = pd.to_datetime(column, errors="raise")
    if stamps.dt.tz is None:
        if plan["input_time_policy"].get("naive_timezone") != "UTC":
            raise ValueError("naive source requires the explicit UTC compatibility adapter")
        stamps = stamps.dt.tz_localize("UTC")
    else:
        stamps = stamps.dt.tz_convert("UTC")
    if stamps.isna().any() or stamps.duplicated().any() or not stamps.is_monotonic_increasing:
        raise ValueError("economic timestamps must be ordered, unique and present")
    if "symbol" in table and not table.symbol.eq(ref["symbol"] + "USDT").all():
        raise ValueError("economic source symbol mismatch")
    table.index = pd.DatetimeIndex(stamps)
    return table


def _receipt_snapshot(inputs, plan, ref, frame):
    """A column named available_at is not evidence of an observed receipt."""
    proof = ref.get("receipt_artifact")
    if proof is None: return None
    if not isinstance(proof, dict) or set(proof) != {"path", "sha256"}:
        raise ValueError("closed receipt snapshot reference requires path and sha256")
    matches = [r for r in plan["inputs"] if r.get("input_kind") == "observed_closed_candle_receipts" and r.get("symbol") == ref["symbol"]
               and r.get("path") == proof["path"] and r.get("sha256") == proof["sha256"]]
    if len(matches) != 1:
        raise ValueError("closed receipt snapshot is not an exact registered source")
    raw = inputs.require(matches[0]).verified_bytes
    if not raw.startswith(b"SQLite format 3\x00"):
        raise ValueError("observed receipt proof requires the actual collector SQLite snapshot, not metadata JSON")
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(raw)
        shape = db.execute("SELECT type,sql FROM sqlite_master WHERE name='observations'").fetchone()
        if shape is None or shape[0] != "table" or "VIRTUAL" in shape[1].upper():
            raise ValueError("closed receipt snapshot must contain the concrete collector table")
        records = db.execute("SELECT bar_open,revision,available_at,source_hash,raw_json FROM observations WHERE symbol=? AND timeframe='1h' ORDER BY bar_open,revision", (ref["symbol"] + "USDT",)).fetchall()
        latest = {}
        for row in records:
            opened = pd.Timestamp(row[0])
            clock = pd.Timestamp(row[2])
            if opened.tzinfo is None or pd.isna(opened) or type(row[1]) is not int or row[1] < 0:
                raise ValueError("invalid collector receipt/revision")
            opened = opened.tz_convert("UTC")
            prior = latest.get(opened)
            if (clock.tzinfo is None or pd.isna(clock) or clock < opened + pd.Timedelta(hours=1)
                    or row[3] != hashlib.sha256(row[4].encode()).hexdigest()
                    or row[1] != (prior[1] + 1 if prior else 0)
                    or (prior and clock < pd.Timestamp(prior[2]))):
                raise ValueError("invalid collector receipt hash or revision chain")
            latest[opened] = row
        clocks = []
        for stamp, values in frame.iterrows():
            record = latest.get(stamp)
            expected = json.dumps([float(values[k]) for k in ("open","high","low","close","volume")], separators=(",", ":"), allow_nan=False)
            if record is None or record[4] != expected or record[3] != hashlib.sha256(expected.encode()).hexdigest():
                raise ValueError("observed receipt snapshot does not match every raw OHLCV revision")
            clock = pd.Timestamp(record[2])
            if clock.tzinfo is None or clock < stamp + pd.Timedelta(hours=1):
                raise ValueError("collector receipt must actually follow candle close")
            clocks.append(clock.tz_convert("UTC"))
        return pd.Series(pd.to_datetime(clocks, utc=True), index=frame.index)
    except sqlite3.DatabaseError as exc:
        raise ValueError("invalid closed receipt database") from exc
    finally: db.close()


def _context_price_path(table, start, end, symbol):
    """MC peer rebasing needs the same complete hourly scope as the wallet."""
    table = table.loc[(table.index >= start) & (table.index < end)]
    fields = ("open", "high", "low", "close", "volume")
    if not table.index.equals(pd.date_range(start, end, inclusive="left", freq="h")):
        raise ValueError(f"NON_COMPARABLE: {symbol} context price path lacks the exact registered hourly scope")
    if not set(fields) <= set(table.columns):
        raise ValueError(f"NON_COMPARABLE: {symbol} context price path contains invalid OHLCV")
    from research.execution.context_inputs import _complete_mask, _iso_list
    # Column-wise complete_observation("ohlcv_1h", row) for every row (same checks).
    if not bool(_complete_mask("ohlcv_1h", table.loc[:, list(fields)]).all()):
        raise ValueError(f"NON_COMPARABLE: {symbol} context price path contains invalid OHLCV")
    opens, closes = table["open"].astype(float).tolist(), table["close"].astype(float).tolist()
    return {text: [o, c] for text, o, c in zip(_iso_list(table.index), opens, closes)}


def prepare(plan, inputs, *, context_joiner=join_context):
    program = json.loads(inputs.require(_one(plan, "strategy_program")).verified_bytes)
    raw, clocks, marks, events = {}, {}, {}, []
    observed = True
    for symbol in plan["scope"]["symbols"]:
        ref = _one(plan, "ohlcv_1h", symbol)
        table = _table(inputs, ref, plan)
        start, end = pd.Timestamp(plan["scope"]["start"]), pd.Timestamp(plan["scope"]["end"])
        table = table.loc[(table.index >= start) & (table.index < end)]
        index = table.index
        if not index.equals(pd.date_range(start, end, inclusive="left", freq="h")):
            raise ValueError("NON_COMPARABLE: OHLCV does not cover the exact registered hourly scope")
        raw[symbol] = table[["open", "high", "low", "close", "volume"]].copy()
        column = ref.get("availability_column")
        receipt = table[column] if column else None
        proven_clock = _receipt_snapshot(inputs, plan, ref, raw[symbol])
        raw[symbol].attrs["receipt_observed"] = proven_clock is not None
        raw[symbol].attrs["clock_basis"] = "observed-receipt" if proven_clock is not None else "unverified-declared-times" if receipt is not None else "bar-close-assumed"
        if proven_clock is not None:
            if receipt is not None and not pd.Series(pd.to_datetime(receipt, utc=True), index=index).equals(proven_clock):
                raise ValueError("declared source clock differs from the captured receipt snapshot")
            clocks[symbol] = proven_clock
        elif receipt is None:
            observed = False
            clocks[symbol] = pd.Series(index + pd.Timedelta(hours=1), index=index)
        else:
            observed = False
            if any(pd.isna(v) or pd.Timestamp(v).tzinfo is None for v in receipt):
                raise ValueError("observed receipts require explicit timezone-aware times")
            clocks[symbol] = pd.Series(pd.to_datetime(receipt, utc=True), index=index)
        mark = _table(inputs, _one(plan, "mark_price_1h", symbol), plan)
        marks[symbol] = mark.loc[(mark.index >= index[0]) & (mark.index <= index[-1]), ["open", "high", "low", "close"]]
        funding = _table(inputs, _one(plan, "funding", symbol), plan)
        for stamp, row in funding.loc[(funding.index >= index[0]) & (funding.index < index[-1] + pd.Timedelta(hours=1))].iterrows():
            if any(isinstance(row[k], bool) or not pd.api.types.is_number(row[k]) for k in ("funding_rate", "mark_price")):
                raise ValueError("funding requires numeric cash settlement facts")
            events.append(dict(symbol=symbol, timestamp=stamp.isoformat(), funding_rate=float(row.funding_rate), mark_price=float(row.mark_price)))
    if bindings(program):
        sources = load_context_sources(program, plan, inputs, _table)
        context_prices = {}
        if "rule_gate_protocol" in plan:
            for peer in {key[1] for key in sources}:
                peer_table = _table(inputs, _one(plan, "ohlcv_1h", peer), plan)
                context_prices[peer] = _context_price_path(peer_table, start, end, peer)
        # Shallow-copied attrs: pandas would otherwise deep-copy every serialized
        # source observation on each frame operation (the dominant runtime cost).
        from research.strategies.rule_program import _ShallowCopyDict, _ShallowCopyList
        source_records = _ShallowCopyList(serialize_sources(sources))
        context_prices = _ShallowCopyDict(context_prices)
        for symbol in raw:
            raw[symbol] = context_joiner(bindings(program), symbol, raw[symbol], clocks[symbol], sources)
            raw[symbol].attrs["context_sources"] = source_records
            raw[symbol].attrs["context_prices"] = context_prices
        observed = observed and all(v["status"] == "OBSERVED" for v in context_summary(raw).values()) and all(
            b["availability"] == "observed" for b in bindings(program).values())
    rules_refs = [ref for ref in plan["inputs"] if ref.get("input_kind") == "historical_exchange_rules"]
    if len(rules_refs) > 1:
        raise ValueError("ambiguous dated exchange rules")
    rules = json.loads(inputs.require(rules_refs[0]).verified_bytes) if rules_refs else None
    profile = json.loads(inputs.require(next(r for r in plan["inputs"] if r.get("path") == plan["execution"]["profile_artifact"]["path"])).verified_bytes)
    if profile["stop_fill_model"] == SUBBAR_STOP_MODEL:
        pairs = {}
        for symbol in raw:
            pairs[symbol] = {}
            for label, kind in (("trade", "ohlcv_5m"), ("mark", "mark_price_5m")):
                table = _table(inputs, _one(plan, kind, symbol), plan)
                pairs[symbol][label] = table.loc[(table.index >= start) & (table.index < end), ["open", "high", "low", "close"]]
        rules = dict(filters=rules, stop_subbars=pairs)
    if profile["stop_fill_model"] == "observed_depth_mark_events_v1":
        capture = json.loads(inputs.require(_one(plan, "observed_execution_events")).verified_bytes)
        tiers = json.loads(inputs.require(_one(plan, "historical_maintenance_tiers")).verified_bytes)
        proof = inputs.require(_one(plan, "observed_market_capture")).verified_bytes
        if not proof.startswith(b"SQLite format 3\x00"):
            raise ValueError("observed books require their actual collector SQLite snapshot, not metadata")
        from research.execution.event_contract import validate_capture
        validate_capture(capture, raw, start, end, profile["event_execution"])
        db = sqlite3.connect(":memory:")
        try:
            db.deserialize(proof)
            shape = db.execute("SELECT type,sql FROM sqlite_master WHERE name='market_evidence'").fetchone()
            if shape is None or shape[0] != "table" or "VIRTUAL" in shape[1].upper():
                raise ValueError("observed books require a concrete collector table")
            for symbol, rows in capture["streams"].items():
                values = db.execute("SELECT event_time,first_received_at,payload FROM market_evidence WHERE kind='rule_book' AND symbol=?",(symbol+'USDT',)).fetchall()
                selected = sorted((r for r in values if start <= pd.Timestamp(r[0]) < end), key=lambda r:pd.Timestamp(r[0]))
                if len(selected) != len(rows): raise ValueError("observed book roster differs from collector snapshot")
                for record,row in zip(selected,rows,strict=True):
                    if (json.loads(record[2]) != row or pd.Timestamp(record[0]) != pd.Timestamp(row['available_at'])
                            or pd.Timestamp(record[1]) != pd.Timestamp(row['available_at'])):
                        raise ValueError("observed book content/receipt differs from collector snapshot")
        except sqlite3.DatabaseError as exc:
            raise ValueError("invalid observed book collector SQLite snapshot") from exc
        finally: db.close()
        rules = dict(filters=rules, maintenance=tiers, capture=capture)
    return program, raw, clocks, marks, events, rules, observed


BOOK_SIDES = ("LONG", "SHORT")
BOOK_PARTS = ("A", "B")


def needs_books(program):
    from research.strategies.rule_program import HEDGED_POLICY, LIFECYCLE_PORTFOLIO_SCHEMA
    # Books exist only for v3 portfolios; older workers do not stage lifecycle sources.
    if program.get("schema_version") != LIFECYCLE_PORTFOLIO_SCHEMA:
        return False
    if program.get("conflict_policy") == HEDGED_POLICY:
        return True
    from research.strategies.rule_lifecycle_contract import is_v2
    from research.execution.rule_lifecycle import SCALE_OUT_SCHEMA
    # Expanded views carry scale-out *parts*; only an unexpanded policy needs books.
    return any(
        is_v2(c["program"].get("lifecycle")) and ((c["program"].get("lifecycle") or {}).get("scale_out") or {}).get("schema_version") == SCALE_OUT_SCHEMA
        for c in program["components"])


def book_view(program, raw, clocks, marks, events, profile, rules=None):
    """Re-key a portfolio into engine books: one net position per book.

    Hedged sides: LONG and SHORT components on a coin use separate books
    (SOLLONG, SOLSHORT), so both can be held at once. Scale-out: a component
    becomes a target part A (its registered fraction, with the take profit)
    and a runner part B (the rest) on books ...A / ...B, entered on the same
    signal. Prices, marks, clocks, funding, dated rules and 5m subbars are
    copied per book; the wallet stays one. Returns book inputs and {book: symbol}.
    """
    from analysis.pipeline_contracts import canonical_hash
    from research.strategies.rule_program import HEDGED_POLICY
    from research.execution.rule_lifecycle import SCALE_PART_SCHEMA
    from research.strategies.rule_lifecycle_contract import is_v2
    hedged = program.get("conflict_policy") == HEDGED_POLICY
    view = copy.deepcopy(program)
    view["conflict_policy"] = "registered_component_priority_one_net_position"
    books, components, priority = {}, [], []
    by_id = {c["component_id"]: c for c in view["components"]}
    for identifier in view["component_priority"]:
        component = by_id[identifier]
        side = component["program"]["side"] if hedged else ""
        scale = component["program"]["lifecycle"].get("scale_out") if is_v2(component["program"]["lifecycle"]) else None
        parts = BOOK_PARTS if scale is not None else ("",)
        for part in parts:
            child = copy.deepcopy(component)
            if part:
                child["component_id"] = f"{identifier}#{part}"
                child["candidate_version"] = f"{component['candidate_version']}#{part}"
                child["program"]["lifecycle"]["scale_out"] = dict(scale, schema_version=SCALE_PART_SCHEMA, part=part)
                child["program_hash"] = canonical_hash(child["program"])
            child["symbols"] = [symbol + side + part for symbol in component["symbols"]]
            books.update({symbol + side + part: symbol for symbol in component["symbols"]})
            components.append(child)
            priority.append(child["component_id"])
    view.update(components=components, component_priority=priority)
    suffixes = [side + part for side in (BOOK_SIDES if hedged else ("",)) for part in ("",) + BOOK_PARTS]
    order = [s + suffix for s in profile["symbol_priority"] for suffix in suffixes if s + suffix in books]
    book_profile = dict(copy.deepcopy(profile), symbol_priority=order)
    if "max_positions" in book_profile:
        # The profile counts positions per coin; a coin's sides/parts share that slot budget.
        per_symbol = max(sum(1 for symbol in books.values() if symbol == s) for s in set(books.values()))
        book_profile["max_positions"] = min(book_profile["max_positions"] * per_symbol, len(order))
    pick = lambda mapping: {book: mapping[symbol] for book, symbol in books.items()}
    book_events = [dict(event, symbol=book) for event in events for book, symbol in books.items() if event["symbol"] == symbol]
    book_rules = None
    if rules is not None:
        if set(rules) == {"filters", "stop_subbars"}:
            book_rules = dict(filters=None if rules["filters"] is None else pick(rules["filters"]), stop_subbars=pick(rules["stop_subbars"]))
        else:
            book_rules = pick(rules)
    return view, pick(raw), pick(clocks), pick(marks), book_events, book_profile, book_rules, books


hedged_view = book_view


def run_raw(program, raw, clocks, marks, events, profile, rules=None, *, signal_end=None, signal_start=None, portfolio_wallet_policy=None):
    if needs_books(program):
        view, raw, clocks, marks, events, profile, rules, books = book_view(program, raw, clocks, marks, events, profile, rules)
        result, frames, decisions = run_raw(view, raw, clocks, marks, events, profile, rules, signal_end=signal_end,
            signal_start=signal_start, portfolio_wallet_policy=portfolio_wallet_policy)
        for row in result["trades"]:
            row.update(underlying_symbol=books[row["symbol"]], book=row["symbol"])
        result["hedge_books"] = books
        return result, frames, decisions
    frames, decisions = execution_frames(program, raw, observed_clocks=clocks)
    if signal_start is not None:
        for symbol, frame in frames.items():
            decision = decisions[symbol]
            for owner, origin in frame.attrs["signal_origins"].items():
                if decision.decision_at.loc[pd.Timestamp(origin)] < signal_start:
                    frame.loc[pd.Timestamp(owner), "setup"] = False
            # The trace must not call a setup the engine never received "scheduled" (mirrors signal_end).
            for stamp in decision.setup.index[decision.setup]:
                if decision.decision_at.loc[stamp] < signal_start:
                    frame.attrs["signal_scheduling"][stamp.isoformat()] = "before_preregistered_signal_start"
    if signal_end is not None:
        for symbol, frame in frames.items():
            decision = decisions[symbol]
            for owner, origin in frame.attrs["signal_origins"].items():
                if decision.decision_at.loc[pd.Timestamp(origin)] >= signal_end:
                    frame.loc[pd.Timestamp(owner), "setup"] = False
            for stamp in decision.setup.index[decision.setup]:
                if decision.decision_at.loc[stamp] >= signal_end:
                    frame.attrs["signal_scheduling"][stamp.isoformat()] = "preregistered_lifecycle_runoff"
    result = run_economic_engine(frames, marks, events, profile, exchange_rules=rules,
        **engine_config(program, profile, portfolio_wallet_policy=portfolio_wallet_policy))
    return result, frames, decisions


def execute_rule_trial(plan, spec, receipt, inputs):
    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    if (receipt["strategy_identity_hash"] != identity.identity_hash or spec != gov._trial_specs_by_id(plan).get(receipt["trial_id"])
            or receipt["parameter_hash"] != spec["trial_config_hash"]):
        raise ValueError("rule execution requires an authentic rostered claim")
    program, raw, clocks, marks, events, rules, observed = prepare(plan, inputs)
    profile = spec["parameters"]["economic_profile"]
    if profile["stop_fill_model"] == "observed_depth_mark_events_v1" and any(pd.Timestamp(row['available_at']) > pd.Timestamp(receipt['claimed_at'])
            for rows in rules['capture']['streams'].values() for row in rows):
        raise ValueError("observed historical books cannot be captured after their trial claim")
    if any(raw[symbol].attrs.get("receipt_observed", False) and (clock > pd.Timestamp(receipt["claimed_at"])).any()
           for symbol,clock in clocks.items()):
        raise ValueError("historical raw execution cannot use observed receipts from after its trial claim")
    if bindings(program) and any(pd.Timestamp(row["available_at"]) > pd.Timestamp(receipt["claimed_at"])
            for source in next(iter(raw.values())).attrs["context_sources"] for row in source["observations"] if row["proven"]):
        raise ValueError("historical context cannot be received after its trial claim")
    engine, frames, decisions = run_raw(program, raw, clocks, marks, events, profile, rules,
        signal_end=study_signal_end(plan), portfolio_wallet_policy=plan["execution"].get("portfolio_wallet_policy"))
    trace_rows = []
    engine_decisions = {(row["symbol"], row["bar_open"]): row for row in engine["decisions"]}
    for symbol, decision in decisions.items():
        origins = frames[symbol].attrs["signal_origins"]
        owners = {v: k for k, v in origins.items()}
        scheduling = frames[symbol].attrs["signal_scheduling"]
        index = raw[symbol].index
        # Each decision series read once by label (KeyError on a missing bar, as per-stamp .loc).
        setup_at, eligible_at, reason_at = (decision.setup.loc[index].tolist(), decision.eligible.loc[index].tolist(),
                                            decision.reason.loc[index].tolist())
        decided_at, entry_at = decision.decision_at.loc[index].tolist(), decision.entry_at.loc[index].tolist()
        observed_here = raw[symbol].attrs.get("receipt_observed", False)
        for position, stamp in enumerate(index):
            signal = bool(setup_at[position])
            record = DecisionRecord(candidate_id=identity.candidate_id, symbol=symbol, timeframe="1h",
                decision="SIGNAL" if signal else "NO_SIGNAL" if eligible_at[position] else "BLOCKED",
                reason=str(reason_at[position]), bar_open=stamp.isoformat(),
                bar_close=(stamp + pd.Timedelta(hours=1)).isoformat(),
                available_at=decided_at[position].isoformat() if observed_here else None,
                decision_at=decided_at[position].isoformat(), strategy_identity_hash=identity.identity_hash)
            owner = owners.get(stamp.isoformat())
            execution = engine_decisions.get((symbol, owner)) if owner else None
            trace_rows.append(dict(record=record.to_dict(), availability_basis=raw[symbol].attrs["clock_basis"],
                scheduled_entry_at=entry_at[position].isoformat(), source_setup=signal,
                scheduling=scheduling.get(stamp.isoformat(), "not_signaled"), engine_owner_bar=owner,
                engine_decision=execution))
            if bindings(program):
                trace_rows[-1]["market_context"] = raw[symbol].attrs["market_context"][stamp.isoformat()]
            if decision.components is not None:
                trace_rows[-1]["component_decisions"] = component_records(decision, stamp)
                trace_rows[-1]["selected_component"] = decision.selected_component.loc[stamp]
    trace = dict(schema_version="registered_rule_decision_trace_v1", candidate_id=identity.candidate_id,
                 strategy_identity_hash=identity.identity_hash, rows=trace_rows)
    if plan["execution"].get("study_window") is not None:
        trace["study_window"] = copy.deepcopy(plan["execution"]["study_window"])
    trace["trace_hash"] = gov.digest(trace)
    rows = []
    for trade in engine["trades"]:
        symbol = trade["symbol"]
        origin = frames[symbol].attrs["signal_origins"][trade["signal_time"]]
        row = dict(trade, candidate_id=identity.candidate_id, candidate_version=identity.candidate_version,
            strategy_identity_hash=identity.identity_hash, engine_signal_time=trade["signal_time"], signal_time=origin,
            signal_available_at=decisions[symbol].decision_at.loc[pd.Timestamp(origin)].isoformat(), regime="ALL",
            timeframe="1h", scenario_id=plan["execution"]["profile_id"], engine="backtrader_economic_reference_v1")
        row["trade_id"] = gov.digest({k: row[k] for k in ("strategy_identity_hash", "symbol", "side", "signal_time", "entry_time", "exit_time")})
        rows.append(row)
    from analysis.strategy_factory.registered_control_frames import serialize_engine_frames
    return dict(status="RESEARCH_MORE", reason="Raw declarative strategy executed; gate acceptance is separate.",
        decision_trace=trace, engine_result=engine, ledger_rows=rows,
        point_in_time_status="OBSERVED" if observed else "NOT_VALIDATED", context_point_in_time=context_summary(raw),
        cost_model=dict(fee_bps_per_side=profile["fee_bps_per_side"], slippage_bps_per_side=profile["slippage_bps_per_side"],
                        funding_model="actual_timestamped_events", funding_status="ACTUAL_CASH_TIMED"),
        engine_frames_snapshot_base64=base64.b64encode(serialize_engine_frames(frames)).decode("ascii"))


def execute_rule_trial_isolated(plan, spec, receipt, inputs, *, project_root):
    # Stage captured code only. Data is authenticated inside the worker after
    # the parent has committed the durable claim. Never use mutable imports.
    from research.execution.evidence_cache import dependency_fingerprint
    key = gov.digest(dict(root=str(Path(project_root).resolve()), plan=plan, spec=spec, receipt=receipt,
        dependencies=dependency_fingerprint()))
    if key in _VERIFIED_REPLAYS:
        # Cache computations, never authentication. Rehash all exact input
        # bytes on every hit; result callers receive detached copies.
        verify_registered_inputs(Path(project_root), plan["inputs"])
        return json.loads(_VERIFIED_REPLAYS[key])
    from research.execution import evidence_cache
    stored = evidence_cache.get("rule_replay", key)
    if stored is not None:
        # Same authentication as an in-memory hit; the value came from an earlier process.
        verify_registered_inputs(Path(project_root), plan["inputs"])
        _VERIFIED_REPLAYS[key] = _replay_text(stored)
        return stored
    with tempfile.TemporaryDirectory(prefix="tradebotu-registered-rule-") as temporary:
        stage = Path(temporary)
        for ref in plan["inputs"]:
            if ref.get("role") != "code":
                continue
            target = stage / ref["path"]
            target.resolve().relative_to(stage.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(inputs.require(ref).verified_bytes)
        (stage / "request.json").write_text(json.dumps(dict(plan=plan, spec=spec, receipt=receipt, root=str(Path(project_root).resolve())), allow_nan=False), encoding="utf-8")
        child = '''import json,os,sys,types,importlib.machinery
from pathlib import Path
stage=Path(sys.argv[1]).resolve()
sys.path[:]=[str(stage)]+[p for p in sys.path if p and Path(p).resolve()!=Path(sys.argv[2]).resolve()]
os.chdir(stage)
def package(name,path):
    module=types.ModuleType(name)
    module.__path__=[str(path)]
    module.__package__=name
    module.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True)
    module.__spec__.submodule_search_locations=[str(path)]
    sys.modules[name]=module
package('analysis',stage/'analysis')
package('analysis.strategy_factory',stage/'analysis'/'strategy_factory')
package('data',stage/'data')
from research.execution.rule_execution import execute_rule_trial
from research.execution.registered_inputs import verify_registered_inputs
from analysis.strategy_factory import research_governance as gov
r=json.loads((stage/'request.json').read_text(encoding='utf-8'))
gov.validate_plan(r['plan'],Path(r['root']))
payload=execute_rule_trial(r['plan'],r['spec'],r['receipt'],verify_registered_inputs(Path(r['root']),r['plan']['inputs']))
def convert(v):
    for name in ('item','tolist','isoformat'):
        f=getattr(v,name,None)
        if callable(f): return f()
    raise TypeError(type(v).__name__)
(stage/'output.json').write_text(json.dumps(payload,default=convert,allow_nan=False),encoding='utf-8')
'''
        result = subprocess.run([sys.executable, "-I", "-c", child, str(stage), str(project_root)], cwd=stage,
            env={**os.environ, "PYTHONPATH": str(stage)}, capture_output=True, text=True)
        if result.returncode:
            raise ValueError("registered rule worker failed: " + result.stderr[-3000:])
        payload = json.loads((stage / "output.json").read_text(encoding="utf-8"))
        if len(_VERIFIED_REPLAYS) >= 4:
            _VERIFIED_REPLAYS.pop(next(iter(_VERIFIED_REPLAYS)))
        _VERIFIED_REPLAYS[key] = _replay_text(payload)
        evidence_cache.put("rule_replay", key, payload)
        return payload


def validate_execution(root, result, receipt, plan):
    artifacts = result["execution_artifacts"]
    if set(artifacts) != {"execution", "ledger", "decision_trace", "engine_frames_snapshot", "portfolio_diagnostic"}:
        raise ValueError("rule execution requires exact artifact roles")
    execution = gov._read_verified_json(root, artifacts["execution"])
    ledger = gov._read_verified_json(root, artifacts["ledger"])
    trace = gov._read_verified_json(root, artifacts["decision_trace"])
    for key, value in dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
            experiment_id=plan["experiment_id"], trial_id=receipt["trial_id"], receipt_hash=receipt["receipt_hash"],
            parameter_hash=receipt["parameter_hash"], strategy_identity_hash=plan["strategy_identity"]["identity_hash"]).items():
        if execution.get(key) != value or ledger.get(key) != value:
            raise ValueError("rule evidence identity mismatch: " + key)
    if (execution.get("execution_hash") != gov.digest({k: v for k, v in execution.items() if k != "execution_hash"})
            or ledger.get("ledger_hash") != gov.digest({k: v for k, v in ledger.items() if k != "ledger_hash"})):
        raise ValueError("rule execution/ledger hash mismatch")
    spec = gov._trial_specs_by_id(plan)[receipt["trial_id"]]
    captured = verify_registered_inputs(Path(root), [ref for ref in plan["inputs"] if ref.get("role") == "code"])
    expected = execute_rule_trial_isolated(plan, spec, receipt, captured, project_root=root)
    if (ledger.get("rows") != expected["ledger_rows"] or trace != expected["decision_trace"]
            or execution.get("economic_engine_result") != expected["engine_result"]
            or execution.get("engine_trades") != expected["ledger_rows"]
            or execution.get("engine_decisions") != expected["engine_result"]["decisions"]
            or execution.get("engine_unfinished") != expected["engine_result"]["unfinished"]
            or execution.get("context_point_in_time") != expected["context_point_in_time"]
            or execution.get("trade_count") != len(expected["ledger_rows"])
            or execution.get("decision_count") != len(expected["engine_result"]["decisions"])
            or execution.get("execution_contract") != spec["parameters"]["execution_contract"]
            or execution.get("cost_model") != expected["cost_model"]
            or execution.get("point_in_time_status") != expected["point_in_time_status"]
            or execution.get("decision_trace_hash") != expected["decision_trace"]["trace_hash"]
            or execution.get("input_artifacts") != sorted(({k: ref[k] for k in ("path", "sha256")} for ref in plan["inputs"]), key=lambda ref: ref["path"])):
        raise ValueError("rule evidence differs from recomputed raw execution")
    for key, alias in (("ledger", "ledger_artifact"), ("decision_trace", "decision_trace_artifact"), ("engine_frames_snapshot", "engine_frames_snapshot_artifact")):
        if execution.get(alias) != artifacts[key]:
            raise ValueError("rule execution artifact alias mismatch")
    _, raw = gov._read_verified_bytes(root, artifacts["engine_frames_snapshot"], "rule frames")
    if raw != base64.b64decode(expected["engine_frames_snapshot_base64"], validate=True):
        raise ValueError("rule frame snapshot differs from raw replay")
    if gov._read_verified_json(root, artifacts["portfolio_diagnostic"]) != diagnostic(expected["engine_result"], spec["parameters"]["economic_profile"]):
        raise ValueError("rule portfolio diagnostic differs from replay")


def validate_trace_roster(root, report, registered):
    """Structural E2E authority for the existing ResearchRun gate."""
    plan = registered["plan"]
    roster = gov._trial_specs_by_id(plan)
    trials = report.get("trials", [])
    if not trials or len(trials) != len(roster) or {t.get("trial_id") for t in trials} != set(roster):
        return dict(status="NOT_VALIDATED", reason="raw trace roster is incomplete")
    expected_clock = pd.date_range(plan["scope"]["start"], plan["scope"]["end"], freq="h", inclusive="left")
    keys = {(s, stamp.isoformat()) for s in plan["scope"]["symbols"] for stamp in expected_clock}
    verified = []
    for trial in trials:
        if trial.get("status") != "RESEARCH_MORE":
            return dict(status="NOT_VALIDATED", reason="a claimed trial has no complete raw execution")
        result = gov._read_verified_json(root, trial["artifact"])
        gov.validate_registered_trial_result(root, result, trial["receipt"], plan)
        refs = result["execution_artifacts"]
        trace = gov._read_verified_json(root, refs["decision_trace"])
        actual = [(row["record"]["symbol"], pd.Timestamp(row["record"]["bar_open"]).isoformat()) for row in trace["rows"]]
        if len(actual) != len(keys) or set(actual) != keys:
            raise ValueError("generic raw trace does not cover every registered candle exactly once")
        ledger = gov._read_verified_json(root, refs["ledger"])
        verified.append(dict(trial_id=trial["trial_id"], receipt_hash=trial["receipt"]["receipt_hash"],
            execution_artifact=refs["execution"], decision_trace_artifact=refs["decision_trace"], ledger_artifact=refs["ledger"],
            portfolio_diagnostic_artifact=refs["portfolio_diagnostic"], engine_frames_snapshot_artifact=refs["engine_frames_snapshot"],
            decision_count=len(actual), trade_count=len(ledger["rows"]), trace_hash=trace["trace_hash"],
            raw_input_replay="PASS", execution_and_ledger_replay="PASS"))
    return dict(status="PASS", method="registered_complete_raw_data_execution_ledger_replay_v3",
        reason="Every raw rule decision, scheduling/suppression, funded engine output and ledger recomputed from captured inputs; not scientific acceptance.",
        candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
        strategy_identity_hash=plan["strategy_identity"]["identity_hash"], scope=plan["scope"], trials=verified)


def diagnostic(engine, profile):
    return dict(status="NOT_VALIDATED", shadow_allowed=False, live_allowed=False,
        missing_market_facts=["intrabar_quote_path", "depth_capacity", "maintenance_tiers_and_liquidation"],
        exchange_rules_status=engine["exchange_rules_status"], final_equity_usdt=engine["final_equity_usdt"],
        max_drawdown_pct=max(row["drawdown_pct"] for row in engine["wallet_timeline"]),
        risk_breaches=engine["risk_breaches"], closed_trades=len(engine["trades"]),
        funding_pnl_usdt=sum(row["amount_usdt"] for row in engine["funding_cash_events"]),
        funding_cash_events=len(engine["funding_cash_events"]), broker_cash_match=engine["broker_cash_match"],
        unfinished=engine["unfinished"], applied_profile=copy.deepcopy(profile))
