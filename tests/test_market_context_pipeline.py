"""Broad context is a maintained capability, not an alpha/PASS fixture."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory import research_governance as gov
from analysis.strategy_factory.rule_plan import bind_rule_plan, lock_rule_controls
from research.features.market_context import join_context, validate_bindings, context_summary
from research.execution.context_inputs import load_context_sources, attach_context, capture_records, normalized_records
from research.execution.rule_execution import prepare, _table, run_raw
from research.strategies.rule_program import CONTEXT_PROGRAM_SCHEMA, CONTEXT_PORTFOLIO_SCHEMA, evaluate_program, validate_program
from research.validation.rule_reference import reference_context_join
from tests.test_rule_program_pipeline import frame, program, rule_plan
from tests.test_economic_backtrader import profile


def binding(kind="open_interest_5m", symbol="SELF", column="open_interest", availability="observed", age=600):
    return dict(input_kind=kind, symbol=symbol, column=column, max_age_seconds=age,
                availability=availability, diagnostic_delay_seconds=0)


def context_program(**contexts):
    p = program()
    p.update(schema_version=CONTEXT_PROGRAM_SCHEMA, context=contexts or {"oi_level": binding()})
    p["fields"] += list(p["context"])
    p["setup"] = dict(left={"field": next(iter(p["context"]))}, op="gt", right={"value": 0})
    return p


def source(index, values=100., delay=0, proven=True):
    if np.isscalar(values): values = [values]*len(index)
    return pd.DataFrame(dict(observed_at=index, available_at=index+pd.Timedelta(seconds=delay), value=values,
        source_hash=[gov.digest(dict(i=i, value=None if pd.isna(v) else float(v) if np.isfinite(v) else str(v))) for i,v in enumerate(values)], proven=proven))


def fixture_plan(root, *, diagnostic=False, peer=False):
    plan = rule_plan(root)
    p = context_program(oi_level=binding(availability="diagnostic" if diagnostic else "observed"))
    raw = pd.read_parquet(root/"SOL_ohlcv_1h.parquet")
    index = pd.date_range(raw.timestamp.iloc[0], raw.timestamp.iloc[-1]+pd.Timedelta(hours=1), freq="5min")
    oi = pd.DataFrame(dict(timestamp=index, open_interest=100.+np.arange(len(index))*.01, notional=10000.))
    oi.to_parquet(root/"oi.parquet", index=False)
    from live_trading.core.reference_market_store import ReferenceMarketStore
    store = ReferenceMarketStore(root/"context.sqlite3")
    store.record_many([("oi", "SOLUSDT", row.timestamp.isoformat(), (row.timestamp+pd.Timedelta(seconds=2)).isoformat(),
                     dict(open_interest=row.open_interest, notional=row.notional)) for row in oi.itertuples(index=False)])
    refs = [dict(path="oi.parquet", sha256=gov.file_hash(root/"oi.parquet"), role="context", input_kind="open_interest_5m", symbol="SOL")]
    if peer:
        p["context"]["btc_close"] = binding("ohlcv_1h", "BTC", "close", age=7200)
        p["fields"].append("btc_close")
        raw.to_parquet(root/"BTC.parquet", index=False)
        for row in raw.itertuples(index=False):
            store.record("candle_1h", "BTCUSDT", row.timestamp.isoformat(), row.available_at.isoformat(),
                {k:float(getattr(row,k)) for k in ("open","high","low","close","volume")})
        refs.append(dict(path="BTC.parquet", sha256=gov.file_hash(root/"BTC.parquet"), role="context", input_kind="ohlcv_1h", symbol="BTC"))
    # Freeze actual committed SQLite without its WAL. No fabricated JSON proof.
    store.snapshot(root/"context_snapshot.sqlite3")
    proof = dict(path="context_snapshot.sqlite3", sha256=gov.file_hash(root/"context_snapshot.sqlite3"))
    if not diagnostic:
        for ref in refs: ref["context_receipt_artifact"] = proof
        refs.append(dict(proof, role="context", input_kind="observed_market_context"))
    plan["inputs"] += refs
    (root/"program.json").write_text(json.dumps(p), encoding="utf-8")
    plan["candidate_version"] = "context_v2"
    return bind_rule_plan(plan, root, dict(path="program.json",sha256=gov.file_hash(root/"program.json")), plan["execution"]["profile_artifact"])


def test_peer_receipts_not_event_time_only_and_no_older_favourable_fallback():
    raw = frame(5)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1), index=raw.index)
    p = context_program(btc_close=binding("ohlcv_1h", "BTC", "close", age=7200))
    dates = raw.index+pd.Timedelta(hours=1)
    table = source(dates, [100., 0., 120., 130., 140.], delay=2)
    tables = {("ohlcv_1h", "BTC", "close"): table}
    joined = join_context(p["context"], "SOL", raw, clocks, tables)
    oracle = reference_context_join(p["context"], "SOL", raw, clocks, tables)
    pd.testing.assert_frame_equal(joined, oracle)
    assert np.isnan(joined.btc_close.iloc[0])  # The same-hour BTC close is not received yet.
    assert joined.btc_close.iloc[1] == 100.
    assert np.isnan(joined.btc_close.iloc[2])  # Zero price must not fall back to 100.
    decision = evaluate_program(p, joined, observed_available_at=clocks, symbol="SOL")
    assert decision.eligible.tolist() == [False,True,False,True,True]
    prefix = join_context(p["context"], "SOL", raw.iloc[:3], clocks.iloc[:3], tables)
    pd.testing.assert_frame_equal(prefix, joined.iloc[:3])


@pytest.mark.parametrize("problem", ["stale", "gap", "late", "null", "zero", "unproven"])
def test_context_blocks_are_not_silent_no_signal(problem):
    raw = frame(4)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1), index=raw.index)
    index = pd.date_range(raw.index[0], periods=49, freq="5min")
    table = source(index)
    if problem == "stale": table = table.iloc[:2]
    if problem == "gap": table = table.drop(index=23).reset_index(drop=True)
    if problem == "late": table.available_at = table.observed_at+pd.Timedelta(days=1)
    if problem == "null": table.value = np.nan
    if problem == "zero": table.value = 0.
    if problem == "unproven": table.proven = False
    p = context_program()
    joined = join_context(p["context"],"SOL",raw,clocks,{("open_interest_5m","SOL","open_interest"):table})
    oracle = reference_context_join(p["context"],"SOL",raw,clocks,{("open_interest_5m","SOL","open_interest"):table})
    pd.testing.assert_frame_equal(joined,oracle)
    decisions = evaluate_program(p,joined,observed_available_at=clocks,symbol="SOL")
    if problem == "gap": assert not decisions.eligible.iloc[1]
    else: assert not decisions.eligible.any()
    assert decisions.reason.loc[~decisions.eligible].eq("required_data_missing_or_stale").all()


def test_extra_prefilled_column_and_wrong_join_clock_are_rejected():
    p, raw = context_program(), frame(4)
    raw["oi_level"] = 100.
    with pytest.raises(ValueError,match="join binding"):
        evaluate_program(p,raw)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)
    dates = pd.date_range(raw.index[0],periods=49,freq="5min")
    joined = join_context(p["context"],"SOL",raw,clocks,{("open_interest_5m","SOL","open_interest"):source(dates)})
    with pytest.raises(ValueError,match="different decision clock"):
        evaluate_program(p,joined,observed_available_at=clocks+pd.Timedelta(seconds=1))
    p["context"]["oi_level"]["column"] = "forward_return"
    with pytest.raises(ValueError,match="CAPABILITY_REQUIRED"):
        validate_program(p)


def fallback_program(*, required_primary=False):
    from tests.test_rule_lifecycle_program import staged_program
    p = staged_program()
    p["context"] = dict(primary=dict(binding("aggtrades_1h",column="agg_large_delta_quote_10k",age=3600),
                                     required_for_decision=required_primary),
                        fallback=dict(binding("ohlcv_1h",column="delta_ratio",age=3600),required_for_decision=False))
    p["fields"] += list(p["context"])
    p["features"] = dict(flow=dict(op="coalesce",args=[dict(field="primary"),dict(field="fallback")]))
    p["setup"] = dict(left=dict(feature="flow"),op="ge",right=dict(value=0))
    return p


@pytest.mark.parametrize("required",[False,True])
def test_v3_fallback_is_explicit_and_cannot_hide_required_context(required):
    from research.validation.rule_reference import reference_masks
    p,raw = fallback_program(required_primary=required),frame(5)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)
    sources = {("aggtrades_1h","SOL","agg_large_delta_quote_10k"):source(clocks,[.3,np.nan,0,np.inf,np.nan]),
               ("ohlcv_1h","SOL","delta_ratio"):source(clocks,[-.2,.4,-.9,.5,np.nan])}
    joined = join_context(p["context"],"SOL",raw,clocks,sources)
    oracle = reference_context_join(p["context"],"SOL",raw,clocks,sources)
    pd.testing.assert_frame_equal(joined,oracle)
    actual = evaluate_program(p,joined,observed_available_at=clocks,symbol="SOL")
    signal,known = reference_masks(p,oracle)
    np.testing.assert_array_equal(actual.setup,signal)
    np.testing.assert_array_equal(actual.eligible,known)
    assert actual.eligible.tolist() == ([True,False,True,False,False] if required else [True,True,True,True,False])
    # Invalid newest rows never use an older .3 primary. Finite zero is not missing.
    assert actual.setup.tolist() == ([True,False,True,False,False] if required else [True,True,True,True,False])
    assert joined.attrs["market_context"][raw.index[1].isoformat()]["primary"]["status"] == "INVALID_VALUE"
    assert actual.reason.iloc[-1] == "required_data_missing_or_stale"


@pytest.mark.parametrize("problem",["late","stale","unproven","gap"])
def test_optional_primary_can_only_fall_back_to_available_same_row(problem):
    from research.validation.rule_reference import reference_masks
    p,raw = fallback_program(),frame(4)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)
    table = source(clocks,.4)
    if problem == "late": table.available_at += pd.Timedelta(days=1)
    if problem == "stale": table = table.iloc[:1]; p["context"]["primary"]["max_age_seconds"] = 1
    if problem == "unproven": table.proven = False
    if problem == "gap": table = table.drop(index=table.index[1]).reset_index(drop=True)
    sources = {("aggtrades_1h","SOL","agg_large_delta_quote_10k"):table,
               ("ohlcv_1h","SOL","delta_ratio"):source(clocks,[.1,.2,.3,np.nan])}
    joined = join_context(p["context"],"SOL",raw,clocks,sources)
    actual = evaluate_program(p,joined,observed_available_at=clocks,symbol="SOL")
    signal,known = reference_masks(p,reference_context_join(p["context"],"SOL",raw,clocks,sources))
    np.testing.assert_array_equal(actual.setup,signal)
    np.testing.assert_array_equal(actual.eligible,known)
    assert actual.setup.iloc[:3].all()
    if problem in {"late","stale","unproven"}: assert not actual.eligible.iloc[-1]
    assert context_summary({"SOL":joined})["SOL"]["status"] == "NOT_VALIDATED"


def test_optional_context_and_canonical_delta_do_not_implicitly_upgrade_v2():
    p = fallback_program()
    p["context"]["primary"]["required_for_decision"] = 0
    with pytest.raises(ValueError,match="explicit required/optional"): validate_program(p)
    p = fallback_program()
    p["schema_version"] = CONTEXT_PROGRAM_SCHEMA
    p.pop("lifecycle")
    with pytest.raises(ValueError,match="exact context binding"): validate_program(p)
    for ref in p["context"].values(): ref.pop("required_for_decision")
    with pytest.raises(ValueError,match="canonical candle flow"): validate_program(p)


@pytest.mark.parametrize("diagnostic",[False,True])
def test_registered_context_raw_engine_full_trace_and_oracle(tmp_path,diagnostic):
    from analysis.strategy_factory import registered_trial_runner as runner
    from analysis.strategy_factory.registered_trial_reporting import publish_terminal_report
    from research.validation.rule_evidence import publish
    plan = fixture_plan(tmp_path,diagnostic=diagnostic)
    assert plan["execution"]["adapter_version"] == "rule_program_economic_v7"
    registered = gov.register(plan,tmp_path)
    ref = dict(path=registered.relative_to(tmp_path).as_posix(),sha256=gov.file_hash(registered))
    outcome = runner.run_registered_trial(tmp_path,ref,"fixed_rules")
    result = gov._read_verified_json(tmp_path,outcome["result_artifact"])
    assert outcome["status"] == "RESEARCH_MORE",result.get("reason")
    gov.validate_registered_trial_result(tmp_path,result,outcome["receipt"],plan)
    trace = gov._read_verified_json(tmp_path,result["execution_artifacts"]["decision_trace"])
    assert len(trace["rows"]) == 216
    assert all("market_context" in r for r in trace["rows"])
    report = publish_terminal_report(tmp_path,ref)
    evidence = publish(tmp_path,report["report_artifact"])
    assert evidence["status"] == ("NOT_VALIDATED" if diagnostic else "PASS"),evidence


def test_forged_context_artifact_contents_cannot_pass(tmp_path):
    from research.execution.registered_inputs import verify_registered_inputs
    plan = fixture_plan(tmp_path)
    ref = next(r for r in plan["inputs"] if r.get("input_kind") == "open_interest_5m")
    table = pd.read_parquet(tmp_path/ref["path"])
    table.loc[0,"open_interest"] += 1
    table.to_parquet(tmp_path/ref["path"],index=False)
    ref["sha256"] = gov.file_hash(tmp_path/ref["path"])
    with pytest.raises(ValueError,match="differs from.*receipt proof"):
        prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))


def test_nontraded_btc_context_requires_exact_registered_peer(tmp_path):
    from research.execution.registered_inputs import verify_registered_inputs
    plan = fixture_plan(tmp_path,peer=True)
    prepared = prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))
    assert prepared[1]["SOL"].btc_close.notna().all()
    assert prepared[1]["SOL"].attrs["market_context"][prepared[1]["SOL"].index[0].isoformat()]["btc_close"]["source_symbol"] == "BTC"
    plan["inputs"] = [r for r in plan["inputs"] if not (r.get("input_kind") == "ohlcv_1h" and r.get("symbol") == "BTC")]
    with pytest.raises(ValueError,match="missing/ambiguous registered context"):
        prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))


@pytest.mark.parametrize("self_availability", ["observed", "diagnostic"])
def test_self_and_nontraded_peer_have_separate_availability_policies(tmp_path, self_availability):
    from research.execution.registered_inputs import verify_registered_inputs
    plan = fixture_plan(tmp_path, diagnostic=self_availability == "diagnostic")
    p = json.loads((tmp_path/"program.json").read_text(encoding="utf-8"))
    if self_availability == "diagnostic": p["context"]["oi_level"]["diagnostic_delay_seconds"] = 15
    p["context"]["btc_oi"] = binding(symbol="BTC", availability="diagnostic")
    p["context"]["btc_oi"]["diagnostic_delay_seconds"] = 30
    p["fields"].append("btc_oi")
    (tmp_path/"program.json").write_text(json.dumps(p), encoding="utf-8")
    pd.read_parquet(tmp_path/"oi.parquet").to_parquet(tmp_path/"BTC_oi.parquet", index=False)
    plan["inputs"].append(dict(path="BTC_oi.parquet", sha256=gov.file_hash(tmp_path/"BTC_oi.parquet"),
        role="context", input_kind="open_interest_5m", symbol="BTC"))
    plan = bind_rule_plan(plan, tmp_path, dict(path="program.json", sha256=gov.file_hash(tmp_path/"program.json")),
        plan["execution"]["profile_artifact"])
    sources = load_context_sources(p, plan, verify_registered_inputs(tmp_path, plan["inputs"]), _table)
    btc = sources[("open_interest_5m", "BTC", "open_interest")]
    sol = sources[("open_interest_5m", "SOL", "open_interest")]
    assert (btc.available_at-btc.observed_at).eq(pd.Timedelta(seconds=30)).all()
    assert not btc.proven.any()
    assert sol.proven.eq(self_availability == "observed").all()
    if self_availability == "diagnostic":
        assert (sol.available_at-sol.observed_at).eq(pd.Timedelta(seconds=15)).all()


def test_same_context_contract_mixed_direction_priority():
    child = context_program()
    short = copy.deepcopy(child)
    short["side"] = "SHORT"
    components = [dict(component_id=s,candidate_id=s,candidate_version="v2",symbols=["SOL"],program=p,program_hash=gov.digest(p))
                  for s,p in (("long",child),("short",short))]
    p = {k:copy.deepcopy(child[k]) for k in ("timeframe","fields","entry","exit","context")}
    p.update(schema_version=CONTEXT_PORTFOLIO_SCHEMA,side="MIXED",components=components,
             component_priority=["short","long"],conflict_policy="registered_component_priority_one_net_position")
    validate_program(p)
    raw = frame(4)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)
    dates = pd.date_range(raw.index[0],periods=49,freq="5min")
    joined = attach_context(p,{"SOL":raw},{"SOL":clocks},{("open_interest_5m","SOL","open_interest"):source(dates)})
    decision = evaluate_program(p,joined["SOL"],observed_available_at=clocks,symbol="SOL")
    assert decision.selected_component.eq("short").all()


@pytest.mark.parametrize("diagnostic", [False, True])
def test_context_release_runtime_reads_actual_capture_or_rejects_diagnostic(tmp_path, diagnostic):
    from research.execution.rule_release import create_profile
    from live_trading.strategies.declarative import RuleProgramAdapter
    plan = fixture_plan(tmp_path, diagnostic=diagnostic)
    p = json.loads((tmp_path/"program.json").read_text(encoding="utf-8"))
    risk = create_profile(profile(), p, plan["execution"]["profile_id"])
    (tmp_path/"release.json").write_text(json.dumps(risk), encoding="utf-8")
    risk_ref = dict(path="release.json", sha256=gov.file_hash(tmp_path/"release.json"))
    if diagnostic:
        with pytest.raises(ValueError, match="diagnostic context.*release/shadow"):
            bind_rule_plan(plan, tmp_path, plan["execution"]["program_artifact"], risk_ref)
        return
    plan = bind_rule_plan(plan, tmp_path, plan["execution"]["program_artifact"], risk_ref)
    assert plan["execution"]["adapter_version"] == "rule_program_release_v7"
    bundle = dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
        blueprint_hash=plan["strategy_identity"]["blueprint_hash"], execution_profile=risk,
        strategy_parameters=plan["trial_specs"][0]["parameters"], side="LONG", timeframe="1h", symbols=["SOL"], component="fixture")
    adapter = RuleProgramAdapter(tmp_path, bundle)
    table = pd.read_parquet(tmp_path/"SOL_ohlcv_1h.parquet").iloc[-8:]
    raw = table.set_index("timestamp")[["open", "high", "low", "close", "volume"]]
    raw.attrs["rule_receipt_records"] = tuple(dict(bar_open=row.timestamp.isoformat(), available_at=row.available_at.isoformat(),
        source_hash=hashlib.sha256(json.dumps([float(getattr(row,k)) for k in ("open","high","low","close","volume")],
            allow_nan=False, separators=(",",":")).encode()).hexdigest(), revision=0) for row in table.itertuples(index=False))
    clock = raw.index[-1]+pd.Timedelta(hours=1)
    absent = adapter.analyze_closed(raw, "SOL", decision_at=clock)
    assert absent.signal is None and absent.reason == "observed_market_context_capture_missing"
    decision = adapter.analyze_closed(raw, "SOL", decision_at=clock, context_capture=(tmp_path/"context_snapshot.sqlite3").read_bytes())
    assert decision.signal == "LONG" and not decision.metadata["execution_allowed"]
    assert decision.metadata["market_context"]["oi_level"]["proven"]


def test_context_portfolio_runtime_validates_component_binding(tmp_path):
    from research.execution.rule_release import create_profile
    from live_trading.strategies.declarative import RuleProgramAdapter
    plan = fixture_plan(tmp_path)
    child = json.loads((tmp_path/"program.json").read_text(encoding="utf-8"))
    p = {k:copy.deepcopy(child[k]) for k in ("timeframe","fields","entry","exit","context")}
    p.update(schema_version=CONTEXT_PORTFOLIO_SCHEMA, side="MIXED",
        components=[dict(component_id="long", candidate_id="long", candidate_version="v2", symbols=["SOL"],
                         program=child, program_hash=gov.digest(child))],
        component_priority=["long"], conflict_policy="registered_component_priority_one_net_position")
    (tmp_path/"program.json").write_text(json.dumps(p), encoding="utf-8")
    risk = create_profile(profile(), p, plan["execution"]["profile_id"])
    (tmp_path/"release.json").write_text(json.dumps(risk), encoding="utf-8")
    plan = bind_rule_plan(plan, tmp_path, dict(path="program.json", sha256=gov.file_hash(tmp_path/"program.json")),
        dict(path="release.json", sha256=gov.file_hash(tmp_path/"release.json")))
    bundle = dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
        blueprint_hash=plan["strategy_identity"]["blueprint_hash"], execution_profile=risk,
        strategy_parameters=copy.deepcopy(plan["trial_specs"][0]["parameters"]), side="MIXED", timeframe="1h", symbols=["SOL"], component="fixture")
    assert RuleProgramAdapter(tmp_path, bundle).program["side"] == "MIXED"
    bundle["strategy_parameters"]["rule_portfolio"]["program_hash"] = "0"*64
    with pytest.raises(ValueError, match="runtime portfolio definitions"):
        RuleProgramAdapter(tmp_path, bundle)


def lock_fixture_controls(plan, tmp_path):
    root = Path(__file__).resolve().parents[1]
    for relative in ("research/validation/rule_controls.py", "research/validation/financial_portfolio_blocks.py",
                     "research/validation/economic_assessment.py", "analysis/strategy_factory/registered_control_replay.py"):
        target = tmp_path/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((root/relative).read_bytes())
    return lock_rule_controls(plan,tmp_path,random_runs=1,monte_carlo_runs=1)


def test_registered_controls_recompute_context_and_shared_lifecycle(tmp_path):
    from research.execution.registered_inputs import verify_registered_inputs
    from research.validation.rule_controls import run_case
    plan = lock_fixture_controls(fixture_plan(tmp_path), tmp_path)
    prepared = prepare(plan,verify_registered_inputs(tmp_path,plan["inputs"]))
    for case in plan["rule_gate_protocol"]["cases"]:
        result = run_case(plan,prepared,case)
        assert result["metrics"]["input_hash"]
        assert result["scientific_status"] == "NOT_VALIDATED"


@pytest.mark.parametrize("problem", ["gap", "negative", "null", "envelope", "volume", "missing_column"])
def test_nonprice_peer_context_cannot_hide_invalid_mc_price_basis(tmp_path, problem):
    from research.execution.registered_inputs import verify_registered_inputs
    plan = fixture_plan(tmp_path, diagnostic=True)
    p = json.loads((tmp_path/"program.json").read_text(encoding="utf-8"))
    p["context"]["btc_oi"] = binding(symbol="BTC", availability="diagnostic")
    p["fields"].append("btc_oi")
    (tmp_path/"program.json").write_text(json.dumps(p), encoding="utf-8")
    prices = pd.read_parquet(tmp_path/"SOL_ohlcv_1h.parquet")
    if problem == "gap": prices = prices.drop(index=23)
    if problem == "negative": prices.loc[23, "open"] = -1.
    if problem == "null": prices.loc[23, "close"] = np.nan
    if problem == "envelope": prices.loc[23, "high"] = prices.loc[23, "low"] / 2
    if problem == "volume": prices.loc[23, "volume"] = -1.
    if problem == "missing_column": prices = prices.drop(columns="high")
    prices.to_parquet(tmp_path/"BTC.parquet", index=False)
    pd.read_parquet(tmp_path/"oi.parquet").to_parquet(tmp_path/"BTC_oi.parquet", index=False)
    # OI itself is valid. BTC prices are not consumed by a signal predicate;
    # they must still be checked before the joint-block financial controls.
    plan["inputs"] += [dict(path="BTC_oi.parquet", sha256=gov.file_hash(tmp_path/"BTC_oi.parquet"),
        role="context", input_kind="open_interest_5m", symbol="BTC"),
        dict(path="BTC.parquet", sha256=gov.file_hash(tmp_path/"BTC.parquet"),
        role="context", input_kind="ohlcv_1h", symbol="BTC")]
    plan = bind_rule_plan(plan, tmp_path, dict(path="program.json", sha256=gov.file_hash(tmp_path/"program.json")),
        plan["execution"]["profile_artifact"])
    plan = lock_fixture_controls(plan, tmp_path)
    with pytest.raises(ValueError, match="NON_COMPARABLE: BTC context price path"):
        prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))


def test_observer_context_restart_and_correction_invalidates(tmp_path):
    from live_trading.core.rule_observer import RuleEconomicObserver
    p, raw = context_program(), frame(12)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)
    dates = pd.date_range(raw.index[0],periods=145,freq="5min")
    sources = {("open_interest_5m","SOL","open_interest"):source(dates)}
    risk = profile()
    marks = raw[["open","high","low","close"]]
    now = raw.index[-1]+pd.Timedelta(hours=1)
    policy = dict(schema_version="registered_rule_forward_window_v1",duration_hours=1,minimum_closed_trades=80)
    observer = RuleEconomicObserver(tmp_path,program=p,profile=risk,strategy_identity_hash="a"*64,history_origin=raw.index[0].isoformat(),
        observation_start=raw.index[2].isoformat(),forward_policy=policy)
    first = observer.advance({"SOL":raw},{"SOL":clocks},{"SOL":marks},[],decision_at=now,context_sources=sources)
    from research.validation.rule_forward import recompute
    summary = recompute(observer.snapshot(tmp_path/"forward.sqlite3").read_bytes(),dict(identity="a"*64,forward_policy=policy))
    assert summary["status"] == "FORWARD_WINDOW_COMPLETE" and not summary["live_allowed"]
    restart = RuleEconomicObserver(tmp_path,program=p,profile=risk,strategy_identity_hash="a"*64,history_origin=raw.index[0].isoformat(),
        observation_start=raw.index[2].isoformat(),forward_policy=policy)
    again = restart.advance({"SOL":raw},{"SOL":clocks},{"SOL":marks},[],decision_at=now,context_sources=sources)
    assert again["already_committed"] and first["input_hash"] == again["input_hash"]
    sources[("open_interest_5m","SOL","open_interest")].loc[3,"value"] += 1
    with pytest.raises(ValueError,match="market facts changed"):
        restart.advance({"SOL":raw},{"SOL":clocks},{"SOL":marks},[],decision_at=now,context_sources=sources)


def test_joint_block_peer_price_uses_peer_scale_and_preserves_receipt_delay():
    from research.validation.context_blocks import block_context_sources
    clock = frame(336).index
    data = source(clock+pd.Timedelta(hours=1),100.,delay=9)
    result = block_context_sources({("ohlcv_1h","BTC","close"):data},clock,clock,[168,0],168,{"BTC":[2.,3.],"SOL":[7.,11.]})
    transported = result[("ohlcv_1h","BTC","close")]
    assert transported.iloc[-1].value == 300.
    assert (pd.to_datetime(transported.available_at)-pd.to_datetime(transported.observed_at)).eq(pd.Timedelta(seconds=9)).all()
    assert 700. not in transported.value.values


@pytest.mark.parametrize("scales", [{}, {"BTC": [np.nan]}, {"BTC": [0.]}, {"BTC": [-1.]}, {"BTC": [True]}])
def test_joint_block_missing_or_invalid_peer_scale_is_not_neutral(scales):
    from research.validation.context_blocks import block_context_sources
    clock = frame(168).index
    tables = {("open_interest_5m", "BTC", "open_interest"): source(clock)}
    with pytest.raises(ValueError, match="NON_COMPARABLE: BTC.*peer price scale"):
        block_context_sources(tables, clock, clock, [0], 168, scales)


def test_metrics_period_end_and_funding_known_last_settlement_only():
    raw = frame(4)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)
    p = context_program(rate=binding("funding","SELF","funding_rate",age=36000))
    dates = pd.DatetimeIndex([raw.index[0],raw.index[0]+pd.Timedelta(hours=8)])
    table = source(dates,[.0001,-.005],delay=10)
    joined = join_context(p["context"],"SOL",raw,clocks,{("funding","SOL","funding_rate"):table})
    assert joined.rate.eq(.0001).all()  # Not the next realized funding payment.
    records = [("metrics_5m","SOLUSDT",raw.index[0].isoformat(),(raw.index[0]+pd.Timedelta(minutes=5)).isoformat(),
                json.dumps(dict(sum_open_interest=100.)))]
    normalized = normalized_records(records,"metrics_5m","SOL","sum_open_interest")
    assert normalized.observed_at.iloc[0] == raw.index[0]+pd.Timedelta(minutes=5)
    records[0] = (*records[0][:3],raw.index[0].isoformat(),records[0][4])
    with pytest.raises(ValueError,match="completed observation"):
        normalized_records(records,"metrics_5m","SOL","sum_open_interest")


def test_real_oi_and_premium_canonical_column_names_and_incomplete_flow():
    opened = frame(2).index[0]
    records = [("oi","SOLUSDT",opened.isoformat(),opened.isoformat(),json.dumps(dict(open_interest=321.,notional=32100.)))]
    result = normalized_records(records,"open_interest_5m","SOL","sum_open_interest")
    assert result.value.iloc[0] == 321.
    p = context_program(premium=binding("premium_index_1h","SELF","premium_index_close",availability="diagnostic"))
    validate_program(p)
    rows = [("flow_1h","SOLUSDT",opened.isoformat(),(opened+pd.Timedelta(hours=1)).isoformat(),
             json.dumps(dict(agg_delta_quote_volume=30.,coverage_verified=False)))]
    assert pd.isna(normalized_records(rows,"aggtrades_1h","SOL","agg_delta_quote_volume").value.iloc[0])


def test_independent_comparison_detects_wrong_join_even_when_signals_match(tmp_path,monkeypatch):
    from research.validation import rule_evidence
    plan = fixture_plan(tmp_path)
    original = rule_evidence.prepare
    def incorrect(*args,**kwargs):
        result = original(*args,**kwargs)
        if "context_joiner" not in kwargs:
            result[1]["SOL"]["oi_level"] += 1.  # Masks still all True; input parity must detect it.
        return result
    monkeypatch.setattr(rule_evidence,"prepare",incorrect)
    result = rule_evidence.comparison(tmp_path,plan)
    assert result["mismatches"] == 216


def test_depth_context_does_not_accept_incomplete_book_as_execution_proof():
    opened = frame(2).index[0]
    records = [("bookdepth_1h","SOLUSDT",opened.isoformat(),(opened+pd.Timedelta(hours=1)).isoformat(),
                json.dumps(dict(book_snapshot_count=3,book_max_gap_seconds=120,book_imbalance_0_2_mean=.2)))]
    normalized = normalized_records(records,"bookdepth_1h","SOL","book_imbalance_0_2_mean")
    assert pd.isna(normalized.value.iloc[0])


@pytest.mark.parametrize("seed",range(8))
def test_random_arrivals_prefix_and_independent_join_agree(seed):
    rng = np.random.default_rng(seed)
    raw = frame(35)
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1),index=raw.index)
    dates = pd.date_range(raw.index[0],periods=421,freq="5min")
    table = source(dates,100.+rng.standard_normal(len(dates)))
    table.available_at += pd.to_timedelta(rng.integers(0,20000,len(dates)),unit="s")
    table.loc[rng.choice(len(table),size=10,replace=False),"value"] = np.nan
    p = context_program()
    tables = {("open_interest_5m","SOL","open_interest"):table}
    actual = join_context(p["context"],"SOL",raw,clocks,tables)
    expected = reference_context_join(p["context"],"SOL",raw,clocks,tables)
    pd.testing.assert_frame_equal(actual,expected)
    prefix = join_context(p["context"],"SOL",raw.iloc[:20],clocks.iloc[:20],tables)
    pd.testing.assert_frame_equal(prefix,actual.iloc[:20])


def test_context_snapshot_nonoverwrite_and_receipt_first_seen(tmp_path):
    from live_trading.core.reference_market_store import ReferenceMarketStore
    store = ReferenceMarketStore(tmp_path/"market.sqlite3")
    first = frame(2).index[0]
    values = dict(open_interest=123.,notional=12300.)
    store.record_many([("oi","BTCUSDT",first.isoformat(),(first+pd.Timedelta(seconds=3)).isoformat(),values)])
    store.record_many([("oi","BTCUSDT",first.isoformat(),(first+pd.Timedelta(seconds=8)).isoformat(),values)])
    path = store.snapshot(tmp_path/"snapshot.sqlite3")
    records = capture_records(path.read_bytes())
    assert pd.Timestamp(records[0][3]) == first+pd.Timedelta(seconds=3)
    with pytest.raises(FileExistsError): store.snapshot(path)


def test_collector_completed_common_metrics_actual_receipt(tmp_path,monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock
    from live_trading.core import reference_collector as collector
    worker = collector.ReferenceCollector(tmp_path,extended_context=True)
    opened = pd.Timestamp("2026-10-01T00:00:00Z")
    received = opened+pd.Timedelta(minutes=5,seconds=3)
    monkeypatch.setattr(collector,"now",lambda:received.isoformat())
    async def response(path,**kwargs):
        fields = {"sumOpenInterest":"100", "sumOpenInterestValue":"10000"} if path.endswith("openInterestHist") else {
            "buySellRatio":"1.1"} if path.endswith("takerlongshortRatio") else {"longShortRatio":"1.2"}
        return [dict(symbol="BTCUSDT",timestamp=int(opened.timestamp()*1000),**fields)]
    worker.rest.get = AsyncMock(side_effect=response)
    asyncio.run(worker.poll_metrics("BTCUSDT"))
    records = capture_records(worker.store.snapshot(tmp_path/"capture.sqlite3").read_bytes())
    table = normalized_records(records,"metrics_5m","BTC","sum_open_interest")
    assert table.available_at.iloc[0] == received
    assert table.observed_at.iloc[0] == opened+pd.Timedelta(minutes=5)
    assert table.value.iloc[0] == 100.


@pytest.mark.parametrize("enabled", [False, True])
def test_opt_in_metrics_health_cannot_hide_missing_or_stale_source(tmp_path, enabled):
    from live_trading.core import reference_collector as collector
    worker = collector.ReferenceCollector(tmp_path, extended_context=enabled)
    received = collector.now()
    for symbol in collector.SYMBOLS:
        for kind in ("oi", "funding"):
            worker.store.health(kind+"_poll:"+symbol, received, dict(status="OK"))
    worker.snapshot_health()
    health = worker.store.status("rest")["payload"]
    assert health["status"] == ("WAITING_DATA" if enabled else "OK")
    if enabled:
        assert set(health["pending_sources"]) == {"metrics_poll:"+s for s in collector.SYMBOLS}
        for symbol in collector.SYMBOLS:
            worker.store.health("metrics_poll:"+symbol, received, dict(status="OK"))
        worker.snapshot_health()
        assert worker.store.status("rest")["payload"]["status"] == "OK"
        worker.store.health("metrics_poll:BTCUSDT", (pd.Timestamp(received)-pd.Timedelta(seconds=181)).isoformat(), dict(status="OK"))
        worker.snapshot_health()
        assert worker.store.status("rest")["payload"]["pending_sources"] == ["metrics_poll:BTCUSDT"]


def test_context_inventory_is_diagnostic_and_funding_is_not_assumed_8h(tmp_path):
    from tools.context_inventory import inspect
    index = pd.date_range("2026-10-01T00:00:00Z",periods=4,freq="4h")
    path = tmp_path/"funding.parquet"
    pd.DataFrame(dict(timestamp=index,funding_rate=.001,mark_price=100.)).to_parquet(path,index=False)
    report = inspect(path,"funding","BTC",as_of=index[-1],days=2)
    assert report["status"] == "HISTORICAL_ONLY"
    assert report["internal_window_missing_intervals"] is None
    assert report["point_in_time_status"] == "NOT_VALIDATED" and not report["shadow_allowed"]
