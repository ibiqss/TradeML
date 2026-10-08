"""Registered risk-version LONG adapter; shared raw rules and Backtrader engine."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import os
import random
import hashlib
import numpy as np
import copy

import pandas as pd

from analysis.pipeline_contracts import StrategyIdentity
from analysis.strategy_factory import registered_long_execution as legacy
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
from analysis.strategy_factory.decision_trace import bind_decision_trace, _observed_availability_for_trace
from research.execution.economic_backtrader import run_economic_engine, validate_profile


VERSION = "long_69k_risk_overlay_v3"
MODULE_PATH = "analysis/strategy_factory/registered_long_economic_execution.py"
REQUIRED_SOURCES = legacy._REQUIRED_RUNTIME_SOURCE_PATHS | {
    MODULE_PATH, "research/execution/economic_backtrader.py",
    "analysis/strategy_factory/registered_control_frames.py",
    "analysis/strategy_factory/ledger_reconciliation.py",
    "analysis/strategy_factory/registered_trial_reporting.py",
    "analysis/strategy_factory/registered_long_risk_plan.py",
}
_VERIFIED_REPLAY_CACHE = {}


def is_economic_plan(plan):
    return plan.get("candidate_id") == "LONG_FROZEN_CORE_69K" and plan.get("candidate_version") == VERSION


def validate_economic_plan(plan, root):
    if not is_economic_plan(plan):
        raise ValueError("economic adapter candidate/version mismatch")
    execution = plan["execution"]
    if execution.get("profile_encoding") != "registered_economic_profile_v1":
        raise ValueError("economic execution requires its registered profile encoding")
    profile = gov._read_verified_json(root, execution["profile_artifact"])
    validate_profile(profile)
    if profile["portfolio_start"] != plan["split"]["evaluation_start"]:
        raise ValueError("economic wallet must start in its preregistered evaluation window")
    if gov.digest(profile) != execution["profile_hash"]:
        raise ValueError("economic profile hash mismatch")
    if not any(ref.get("role") == "execution" and ref.get("path") == execution["profile_artifact"]["path"]
               and ref.get("sha256") == execution["profile_artifact"]["sha256"] for ref in plan["inputs"]):
        raise ValueError("economic profile is not an immutable registered input")
    for spec in gov._trial_specs_by_id(plan).values():
        if spec["parameters"].get("economic_profile") != profile:
            raise ValueError("economic trial parameters differ from the locked profile")
        if gov.digest(spec["parameters"]) != plan["selection"]["parameter_hash"]:
            raise ValueError("economic parameter hash differs from selection identity")
        _execution_contract(plan, spec)
    source_refs = {ref["path"]: ref for ref in plan["inputs"] if ref.get("role") == "code"}
    if not REQUIRED_SOURCES <= set(source_refs):
        raise ValueError("economic adapter requires its full captured source closure")
    expected = {"signal": "research/strategies/long_core.py", **{
        role: "research/execution/economic_backtrader.py" for role in ("entry", "exit", "suppression", "sizing", "risk")}}
    for role, path in expected.items():
        if plan["executable_source_artifacts"][role] != {key: source_refs[path][key] for key in ("path", "sha256")}:
            raise ValueError("economic StrategyIdentity executable role mismatch: " + role)
    for symbol in plan["scope"]["symbols"]:
        for kind in ("mark_price_1h", "funding"):
            refs = [ref for ref in plan["inputs"] if ref.get("input_kind") == kind and ref.get("symbol") == symbol]
            if len(refs) != 1:
                raise ValueError("economic input missing or ambiguous: " + symbol + ":" + kind)


def _execution_contract(plan, spec):
    parameters = spec["parameters"]
    contract = parameters["execution_contract"]
    if contract.get("funding_model") != "actual_timestamped_events":
        raise ValueError("economic contract must apply actual timestamped funding")
    diagnostic = json.loads(json.dumps(spec))
    diagnostic["parameters"]["execution_contract"]["funding_model"] = "excluded_raw_diagnostic"
    _, config = legacy._execution_contract(plan, diagnostic)
    profile = validate_profile(parameters["economic_profile"])
    for key in ("fee_bps_per_side", "slippage_bps_per_side"):
        if profile[key] != contract[key]:
            raise ValueError("economic profile and execution cost differ")
    if profile["symbol_priority"] != plan["scope"]["symbols"]:
        raise ValueError("economic priority must bind the ordered symbol scope")
    return dict(contract), config


def _captured_table(inputs, ref, plan):
    table = pd.read_parquet(BytesIO(inputs.require(ref).verified_bytes))
    if "timestamp" not in table:
        raise ValueError("economic raw snapshot needs its timestamp column")
    stamps = pd.to_datetime(table.timestamp, errors="raise")
    if stamps.dt.tz is None:
        if plan.get("input_time_policy", {}).get("naive_timezone") != "UTC":
            raise ValueError("naive economic source needs the explicit UTC compatibility adapter")
        stamps = stamps.dt.tz_localize("UTC")
    else:
        stamps = stamps.dt.tz_convert("UTC")
    if stamps.isna().any() or stamps.duplicated().any() or not stamps.is_monotonic_increasing:
        raise ValueError("economic snapshot contains duplicate/unordered/missing timestamps")
    if "symbol" in table and not table.symbol.eq(ref["symbol"] + "USDT").all():
        raise ValueError("economic snapshot symbol mismatch")
    table = table.copy()
    table.index = pd.DatetimeIndex(stamps)
    return table


def execute_economic_trial(plan, spec, receipt, inputs):
    if not is_economic_plan(plan):
        raise ValueError("unsupported economic candidate/version")
    identity = StrategyIdentity.from_dict(plan["strategy_identity"])
    if (receipt["strategy_identity_hash"] != identity.identity_hash
            or receipt["trial_id"] != spec["trial_id"]
            or receipt["parameter_hash"] != gov.digest({"parameters": spec["parameters"], "seed": spec["seed"]})
            or gov._trial_specs_by_id(plan).get(spec["trial_id"]) != spec):
        raise ValueError("economic execution requires its authentic registered claim")
    root = Path(__file__).resolve().parents[2]
    for path in REQUIRED_SOURCES:
        ref = next(ref for ref in plan["inputs"] if ref.get("role") == "code" and ref["path"] == path)
        if (root / path).read_bytes() != inputs.require(ref).verified_bytes:
            raise ValueError("economic worker source drift: " + path)
    contract, config = _execution_contract(plan, spec)
    prepared = legacy.prepare_registered_long_inputs(plan, inputs)
    return execute_prepared_economic_trial(plan, spec, identity, prepared, inputs, config=config)


def execute_prepared_economic_trial(plan, spec, identity, prepared, inputs, *, config=None, frames=None):
    """Reusable gate worker path; raw preparation never consumes a trade list."""
    contract, default_config = _execution_contract(plan, spec)
    if config is None:
        config = default_config
    frames = prepared.engine_frames if frames is None else frames
    marks, events = {}, []
    start, end = next(iter(frames.values())).index[[0, -1]]
    end += pd.Timedelta(hours=1)
    for symbol in plan["scope"]["symbols"]:
        for kind in ("mark_price_1h", "funding"):
            ref = next(ref for ref in plan["inputs"] if ref.get("input_kind") == kind and ref.get("symbol") == symbol)
            table = _captured_table(inputs, ref, plan)
            table = table.loc[(table.index >= start) & (table.index < end)]
            if kind == "mark_price_1h":
                marks[symbol] = table[["open", "high", "low", "close"]]
            else:
                if any(not pd.api.types.is_numeric_dtype(table[key]) or pd.api.types.is_bool_dtype(table[key])
                       for key in ("funding_rate", "mark_price")):
                    raise ValueError("funding source requires non-boolean numeric columns")
                events.extend(dict(symbol=symbol, timestamp=stamp, funding_rate=float(row.funding_rate),
                                   mark_price=float(row.mark_price)) for stamp, row in table.iterrows())
    rules_refs = [ref for ref in plan["inputs"] if ref.get("input_kind") == "historical_exchange_rules"]
    if len(rules_refs) > 1:
        raise ValueError("ambiguous historical exchange rules")
    rules = json.loads(inputs.require(rules_refs[0]).verified_bytes) if rules_refs else None
    engine = run_economic_engine(frames, marks, events, spec["parameters"]["economic_profile"],
                                 exchange_rules=rules, **config)
    availability = _observed_availability_for_trace(frames, prepared.observed_available_at,
        unknown_ohlcv_availability=plan["input_time_policy"].get("unknown_ohlcv_availability", "require_observed"))
    trace = bind_decision_trace(engine, frames, identity, observed_available_at=availability)
    rows = []
    for raw in engine["trades"]:
        row = {**raw, "candidate_id": identity.candidate_id, "candidate_version": identity.candidate_version,
               "strategy_identity_hash": identity.identity_hash,
               "signal_available_at": (pd.Timestamp(raw["signal_time"]) + pd.Timedelta(hours=1)).isoformat(),
               "regime": "ALL", "timeframe": "1h", "scenario_id": plan["execution"]["profile_id"],
               "engine": "backtrader_economic_reference_v1"}
        row["trade_id"] = gov.digest({key: row[key] for key in ("candidate_id", "strategy_identity_hash", "symbol", "side", "signal_time", "entry_time", "exit_time")})
        rows.append(row)
    from analysis.strategy_factory.registered_control_frames import serialize_engine_frames
    return dict(status="RESEARCH_MORE", reason="Sized mark-stop/cash-funding execution completed; historical market-fact and scientific acceptance remain separate.",
        decision_trace=trace.to_dict(), engine_result=engine, ledger_rows=rows,
        point_in_time_status=prepared.point_in_time_status, context_point_in_time=prepared.context_point_in_time,
        cost_model=dict(fee_bps_per_side=contract["fee_bps_per_side"], slippage_bps_per_side=contract["slippage_bps_per_side"],
                        funding_model="actual_timestamped_events", funding_status="ACTUAL_CASH_TIMED"),
        engine_frames_snapshot_base64=base64.b64encode(serialize_engine_frames(frames)).decode("ascii"))


def execute_economic_trial_isolated(plan, spec, receipt, inputs, *, project_root):
    # Repeated validators in one process may reuse the exact captured replay,
    # but EVERY hit re-authenticates all source/data bytes. No cross-process or
    # metadata-only acceptance; forged/rehashed evidence is still recomputed.
    cache_key = (str(Path(project_root).resolve()), gov.digest(dict(plan=plan, spec=spec, receipt=receipt)))
    if cache_key in _VERIFIED_REPLAY_CACHE:
        verify_registered_inputs(Path(project_root), plan["inputs"])
        return copy.deepcopy(_VERIFIED_REPLAY_CACHE[cache_key])
    with tempfile.TemporaryDirectory(prefix="tradebotu-long-economic-") as temporary:
        staged = Path(temporary)
        for ref in plan["inputs"]:
            if ref.get("role") != "code":
                continue
            target = staged / ref["path"]
            target.resolve().relative_to(staged.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(inputs.require(ref).verified_bytes)
        request = staged / "request.json"
        request.write_text(json.dumps(dict(plan=plan, spec=spec, receipt=receipt, root=str(Path(project_root).resolve())), allow_nan=False), encoding="utf-8")
        child = '''import json,sys,os,types,importlib.machinery
from pathlib import Path
staged=Path(sys.argv[1]).resolve()
sys.path[:]=[str(staged)]+[p for p in sys.path if p and Path(p).resolve()!=Path(sys.argv[2]).resolve()]
os.chdir(staged)
def package(name, path):
    module=types.ModuleType(name)
    module.__path__=[str(path)]
    module.__package__=name
    module.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True)
    module.__spec__.submodule_search_locations=[str(path)]
    sys.modules[name]=module
package('analysis',staged/'analysis')
package('analysis.strategy_factory',staged/'analysis'/'strategy_factory')
package('data',staged/'data')
from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.registered_trial_inputs import verify_registered_inputs
from analysis.strategy_factory.registered_long_economic_execution import execute_economic_trial
r=json.loads((staged/'request.json').read_text())
gov.validate_plan(r['plan'],Path(r['root']))
inputs=verify_registered_inputs(Path(r['root']),r['plan']['inputs'])
payload=execute_economic_trial(r['plan'],r['spec'],r['receipt'],inputs)
def json_default(value):
    for method in ('item','tolist','isoformat'):
        operation=getattr(value,method,None)
        if callable(operation):
            return operation()
    raise TypeError('unsupported economic JSON value '+type(value).__name__)
(staged/'output.json').write_text(json.dumps(payload,default=json_default,allow_nan=False),encoding='utf-8')
'''
        environment = {**os.environ, "PYTHONPATH": str(staged), "PYTHONWARNINGS": "ignore::DeprecationWarning"}
        completed = subprocess.run([sys.executable, "-c", child, str(staged), str(project_root)],
                                   cwd=staged, env=environment, capture_output=True, text=True)
        if completed.returncode:
            raise RuntimeError("isolated economic worker failed: " + completed.stderr[-4000:])
        result = json.loads((staged / "output.json").read_text(encoding="utf-8"))
        if len(_VERIFIED_REPLAY_CACHE) >= 2:
            _VERIFIED_REPLAY_CACHE.pop(next(iter(_VERIFIED_REPLAY_CACHE)))
        _VERIFIED_REPLAY_CACHE[cache_key] = copy.deepcopy(result)
        return result


def validate_economic_execution_artifacts(root, result, receipt, plan):
    """Re-run the captured raw strategy, not merely artifact metadata/hash checks."""
    artifacts = result["execution_artifacts"]
    required = {"execution", "ledger", "decision_trace", "engine_frames_snapshot", "portfolio_diagnostic"}
    if set(artifacts) != required or result["status"] != "RESEARCH_MORE":
        raise ValueError("economic result requires exact execution artifact roles")
    execution = gov._read_verified_json(root, artifacts["execution"])
    ledger = gov._read_verified_json(root, artifacts["ledger"])
    trace = gov._read_verified_json(root, artifacts["decision_trace"])
    for key, value in dict(candidate_id=plan["candidate_id"], candidate_version=VERSION, experiment_id=plan["experiment_id"],
                           trial_id=receipt["trial_id"], receipt_hash=receipt["receipt_hash"],
                           strategy_identity_hash=plan["strategy_identity"]["identity_hash"], parameter_hash=receipt["parameter_hash"]).items():
        if execution.get(key) != value or ledger.get(key) != value:
            raise ValueError("economic evidence identity mismatch: " + key)
    if (execution.get("execution_hash") != gov.digest({k: v for k, v in execution.items() if k != "execution_hash"})
            or ledger.get("ledger_hash") != gov.digest({k: v for k, v in ledger.items() if k != "ledger_hash"})
            or execution.get("ledger_artifact") != artifacts["ledger"]
            or execution.get("decision_trace_artifact") != artifacts["decision_trace"]):
        raise ValueError("economic execution/ledger/trace hash binding mismatch")
    spec = gov._trial_specs_by_id(plan)[receipt["trial_id"]]
    code_inputs = verify_registered_inputs(Path(root), [ref for ref in plan["inputs"] if ref.get("role") == "code"])
    expected = execute_economic_trial_isolated(plan, spec, receipt, code_inputs, project_root=root)
    if (ledger.get("rows") != expected["ledger_rows"] or trace != expected["decision_trace"]
            or execution.get("economic_engine_result") != expected["engine_result"]
            or execution.get("execution_contract") != spec["parameters"]["execution_contract"]):
        raise ValueError("economic evidence differs from the recomputed raw execution")
    expected_fields = dict(artifact_kind="registered_long_economic_execution", schema_version=VERSION,
        execution_version=VERSION, input_artifacts=sorted(({"path": ref["path"], "sha256": ref["sha256"]} for ref in plan["inputs"]), key=lambda row: row["path"]),
        engine_frames_snapshot_artifact=artifacts["engine_frames_snapshot"], engine_input_hash=expected["engine_result"]["engine_input_hash"],
        engine_trades=expected["ledger_rows"], engine_decisions=expected["engine_result"]["decisions"],
        engine_unfinished=expected["engine_result"]["unfinished"], decision_count=len(expected["engine_result"]["decisions"]),
        trade_count=len(expected["ledger_rows"]), point_in_time_status=expected["point_in_time_status"],
        context_point_in_time=expected["context_point_in_time"], decision_trace_hash=expected["decision_trace"]["trace_hash"],
        availability_basis=expected["decision_trace"]["rows"][0]["availability_basis"], cost_model=expected["cost_model"])
    if any(execution.get(key) != value for key, value in expected_fields.items()):
        raise ValueError("economic execution aliases/source contract differ from raw replay")
    if (ledger.get("artifact_kind") != "registered_long_economic_trade_ledger"
            or ledger.get("schema_version") != "registered_long_economic_trade_ledger_v1"
            or not (gov.instant(result["started_at"]) <= gov.instant(execution["execution_started_at"])
                    <= gov.instant(execution["execution_finished_at"]))
            or execution["execution_finished_at"] != result["finished_at"]):
        raise ValueError("economic artifact type or receipt execution chronology mismatch")
    from analysis.strategy_factory.registered_control_frames import deserialize_engine_frames, hash_engine_inputs
    _, raw_frames = gov._read_verified_bytes(Path(root), artifacts["engine_frames_snapshot"], "economic engine frames")
    if hash_engine_inputs(deserialize_engine_frames(raw_frames)) != expected["engine_result"]["engine_input_hash"]:
        raise ValueError("economic engine snapshot differs from the raw decision source")
    diagnostic = gov._read_verified_json(root, artifacts["portfolio_diagnostic"])
    if diagnostic != economic_diagnostic(expected["engine_result"], spec["parameters"]["economic_profile"], plan=plan):
        raise ValueError("economic portfolio diagnostic differs from its cash execution")


def economic_diagnostic(engine, profile, *, plan=None):
    diagnostic = dict(status="NOT_VALIDATED", calculation_executed=True,
        reasons=["historical_source_receipt_times_unproved", "depth_capacity_and_liquidation_market_facts_not_verified"]
            + (["historical_exchange_filters_and_tiers_missing"] if engine["exchange_rules_status"] == "NOT_VALIDATED" else []),
        risk_breaches=engine["risk_breaches"], final_equity_usdt=engine["final_equity_usdt"],
        max_drawdown_pct=max(row["drawdown_pct"] for row in engine["wallet_timeline"]),
        closed_trades=len(engine["trades"]), funding_cash_events=len(engine["funding_cash_events"]),
        funding_pnl_usdt=sum(row["amount_usdt"] for row in engine["funding_cash_events"]),
        broker_cash_match=engine["broker_cash_match"], applied_profile=profile)
    if plan is not None:
        diagnostic["hourly_calendar_monte_carlo"] = hourly_calendar_monte_carlo(engine, profile, plan)
    return diagnostic


def hourly_calendar_monte_carlo(engine, profile, plan):
    """Reproducible conditional wallet-path diagnostic, NEVER a gate PASS.

    Synchronised wallet increments (not trade iid bootstrap); conservative
    stops/funding are already in the source cash path. Missing subbar paths,
    edge-position continuity and reapplication of risk rules prevent acceptance.
    """
    settings = plan["execution"]
    runs, block, length = (settings[key] for key in ("monte_carlo_runs", "monte_carlo_block_length_bars", "monte_carlo_path_length_bars"))
    if any(type(value) is not int or value <= 0 for value in (runs, block, length)) or type(plan["seed"]) is not int:
        raise ValueError("calendar Monte Carlo needs locked positive integers and seed")
    start, end = pd.Timestamp(plan["split"]["evaluation_start"]), pd.Timestamp(plan["scope"]["end"])
    source = [row for row in engine["wallet_timeline"] if start < pd.Timestamp(row["time"]) <= end]
    expected = pd.date_range(start + pd.Timedelta(hours=1), end, freq="h")
    if [pd.Timestamp(row["time"]) for row in source] != list(expected) or len(source) != length or block > length:
        raise ValueError("calendar Monte Carlo source must cover its exact registered hourly scope")
    equity = np.array([profile["initial_equity_usdt"], *[row["equity_usdt"] for row in source]], dtype=float)
    increments = np.diff(equity)
    rng = random.Random(plan["seed"])
    summaries = []
    for run in range(runs):
        starts, chunks, remaining = [], [], length
        while remaining:
            offset = rng.randrange(length - block + 1)
            count = min(remaining, block)
            starts.append(offset)
            chunks.append(increments[offset:offset + count])
            remaining -= count
        path = profile["initial_equity_usdt"] + np.cumsum(np.concatenate(chunks))
        peak = np.maximum.accumulate(np.concatenate(([profile["initial_equity_usdt"]], path)))
        dd = np.max(peak[1:] - path) / profile["initial_equity_usdt"] * 10000
        summaries.append(dict(run=run, block_starts=starts, path_sha256=hashlib.sha256(path.astype('<f8').tobytes()).hexdigest(),
            final_pnl_usdt=float(path[-1] - profile["initial_equity_usdt"]), max_drawdown_initial_equity_bps=float(dd)))
    p95 = float(np.quantile([row["max_drawdown_initial_equity_bps"] for row in summaries], .95, method="linear"))
    limit = settings["monte_carlo_max_drawdown_p95_bps"]
    return dict(status="NOT_VALIDATED", calculation_executed=True, runs=runs, seed=plan["seed"], block_length_bars=block,
        path_length_bars=length, source_economic_input_hash=engine["economic_input_hash"],
        method="conditional_joint_wallet_hourly_cash_increment_calendar_blocks_v1",
        numerical_threshold_status="PASS" if p95 <= limit else "FAIL", max_drawdown_p95_initial_equity_bps=p95,
        threshold_initial_equity_bps=limit, p05_final_pnl_usdt=float(np.quantile([row["final_pnl_usdt"] for row in summaries], .05, method="linear")),
        reasons=["subbar_mark_funding_path_unobserved", "block_edges_do_not_reexecute_position_and_risk_lifecycle"], paths=summaries)
