"""Recomputed forward SQLite feedback, linked to central registered authority.

It does not replace historical gates, confer shadow permission, or approve live.
The observer database is a frozen snapshot, never a mutable collector path.
"""
import json
from pathlib import Path
import sqlite3
import pandas as pd

from analysis.strategy_factory import research_governance as gov
from analysis.pipeline_contracts import canonical_hash
from research.execution.rule_execution import run_raw
from research.execution.rule_release import verify_runtime_sources
from research.strategies.rule_program import component_records

SCHEMA = "registered_rule_shadow_feedback_v1"


def recompute(raw, expected):
    if not raw.startswith(b"SQLite format 3\x00"): raise ValueError("forward evidence requires actual observer SQLite, not metadata")
    db = sqlite3.connect(":memory:")
    try:
        db.deserialize(raw)
        for table in ("metadata", "facts", "trades", "checkpoints", "lifecycle_events"):
            shape = db.execute("SELECT type,sql FROM sqlite_master WHERE name=?",(table,)).fetchone()
            if shape is None or shape[0] != "table" or "VIRTUAL" in shape[1].upper(): raise ValueError("concrete observer tables required")
        if db.execute("SELECT value FROM metadata WHERE key='invalidated'").fetchone(): raise ValueError("invalidated forward evidence cannot certify continuity")
        binding = json.loads(db.execute("SELECT value FROM metadata WHERE key='binding'").fetchone()[0])
        for key,value in expected.items():
            if binding.get(key) != value: raise ValueError("forward observer identity/source/profile differs from registration: "+key)
        verify_runtime_sources(binding["sources"])
        if not binding.get("observation_start"): raise ValueError("diagnostic historical observer cannot claim forward observation")
        facts = {k:json.loads(v) for k,v in db.execute("SELECT key,body FROM facts")}
        latest = db.execute("SELECT end,body FROM checkpoints ORDER BY end DESC LIMIT 1").fetchone()
        if latest is None: raise ValueError("forward observation has no completed checkpoint")
        end, checkpoint = pd.Timestamp(latest[0]),json.loads(latest[1])
        start = pd.Timestamp(binding["observation_start"])
        if start.tzinfo is None or not pd.Timestamp(binding["origin"]) <= start < end: raise ValueError("incomplete forward window")
        if checkpoint["input_hash"] != canonical_hash(facts): raise ValueError("forward facts differ from checkpoint")
        index = pd.date_range(binding["origin"],end,inclusive="left",freq="h")
        raw_frames,marks,clocks,streams = {},{},{},{}
        for symbol in binding["profile"]["symbol_priority"]:
            rows = [facts.get(f"bar:{symbol}:{t.isoformat()}") for t in index]
            if any(r is None for r in rows): raise ValueError("forward bar history is incomplete")
            raw_frames[symbol] = pd.DataFrame([r["raw"] for r in rows],index=index,columns=["open","high","low","close","volume"])
            marks[symbol] = pd.DataFrame([r["mark"] for r in rows],index=index,columns=["open","high","low","close"])
            clocks[symbol] = pd.Series(pd.to_datetime([r["available_at"] for r in rows],utc=True),index=index)
            streams[symbol] = sorted((v for k,v in facts.items() if k.startswith(f"quote:{symbol}:")),key=lambda v:pd.Timestamp(v["available_at"]))
        funding = [v for k,v in facts.items() if k.startswith("funding:")]
        if binding["program"].get("context"):
            from research.execution.context_inputs import deserialize_sources, attach_context
            groups = {}
            for key, value in facts.items():
                if key.startswith("context:"):
                    groups.setdefault(tuple(value["source"]), []).append(value["observation"])
            sources = deserialize_sources([dict(key=list(key), observations=sorted(rows, key=lambda r:pd.Timestamp(r["observed_at"])))
                for key,rows in groups.items()])
            if any(not row.proven for table in sources.values() for row in table.itertuples(index=False)):
                raise ValueError("forward context lacks actual receipt evidence")
            raw_frames = attach_context(binding["program"], raw_frames, clocks, sources)
            for symbol,frame in raw_frames.items():
                for t in index:
                    if facts[f"bar:{symbol}:{t.isoformat()}"].get("market_context") != frame.attrs["market_context"][t.isoformat()]:
                        raise ValueError("forward market context differs from point-in-time source recomputation")
        rules = facts["exchange_rules"]
        if binding["profile"]["stop_fill_model"] == "observed_depth_mark_events_v1":
            from research.execution.event_contract import SCHEMA as CAPTURE_SCHEMA
            rules = dict(rules,capture=dict(schema_version=CAPTURE_SCHEMA,start=binding["origin"],end=end.isoformat(),streams=streams))
        policy = binding.get("forward_policy")
        window_end = start+pd.Timedelta(hours=policy["duration_hours"]) if policy else None
        if policy:
            from research.execution.rule_release import validate_forward_policy
            validate_forward_policy(policy)
        engine,frames,decisions = run_raw(binding["program"],raw_frames,clocks,marks,funding,binding["profile"],rules,signal_start=start,signal_end=window_end)
        expected_trades = {}
        for row in engine["trades"]:
            value = {k:v for k,v in row.items() if k != "entry_ref"}
            value["strategy_identity_hash"] = binding["identity"]
            origin = frames[row["symbol"]].attrs["signal_origins"].get(row["signal_time"],row["signal_time"])
            value["decision_id"] = canonical_hash(dict(strategy_identity_hash=binding["identity"],symbol=row["symbol"],source_bar_open=origin))
            trade_id = canonical_hash({k:value[k] for k in ("strategy_identity_hash","symbol","side","signal_time","entry_time","exit_time")})
            expected_trades[trade_id] = value
        actual_trades = {k:json.loads(v) for k,v in db.execute("SELECT trade_id,body FROM trades")}
        if expected_trades != actual_trades: raise ValueError("forward trade ledger differs from raw execution recomputation")
        # Observer hashes serialized row bodies, not a caller-supplied count.
        serialized = {k:json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False) for k,v in expected_trades.items()}
        if checkpoint["ledger_hash"] != canonical_hash(serialized): raise ValueError("forward ledger hash differs from committed trades")
        for field in ("final_cash_usdt","final_equity_usdt","economic_input_hash","unfinished","risk_breaches"):
            if checkpoint[field] != engine[field]: raise ValueError("forward checkpoint measurement differs from recomputation: "+field)
        events = db.execute("SELECT event_id,decision_id,kind,body FROM lifecycle_events").fetchall()
        wanted = {}
        def append(decision_id,kind,value):
            event_id = canonical_hash(dict(decision_id=decision_id,kind=kind,body=value))
            wanted[event_id] = (decision_id,kind,json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False))
        def owner_id(symbol,source): return canonical_hash(dict(strategy_identity_hash=binding["identity"],symbol=symbol,source_bar_open=source))
        for symbol,decision in decisions.items():
            for t in decision.setup.index:
                if decision.decision_at.loc[t] < start: continue
                value = dict(strategy_identity_hash=binding["identity"],symbol=symbol,bar_open=t.isoformat(),
                    decision_at=decision.decision_at.loc[t].isoformat(),source_setup=bool(decision.setup.loc[t]),reason=str(decision.reason.loc[t]),
                    scheduled_entry_at=decision.entry_at.loc[t].isoformat())
                if decision.components is not None:
                    value["component_decisions"] = component_records(decision,t)
                    value["selected_component"] = decision.selected_component.loc[t]
                if binding["program"].get("context"):
                    value["market_context"] = raw_frames[symbol].attrs["market_context"][t.isoformat()]
                append(owner_id(symbol,t.isoformat()),"decision",value)
        for kind,values in (("order",engine["orders"]),("fill",engine.get("execution_realism",{}).get("fill_events",[]))):
            for value in values:
                symbol=value["symbol"]
                origin=frames[symbol].attrs["signal_origins"].get(value["signal_time"],value["signal_time"])
                append(owner_id(symbol,origin),kind,dict(value,strategy_identity_hash=binding["identity"]))
        for value in expected_trades.values(): append(value["decision_id"],"closed_position",value)
        if {key:(decision_id,kind,body) for key,decision_id,kind,body in events} != wanted:
            raise ValueError("forward lifecycle decision/order/fill roster differs from execution recomputation")
        kinds = {}
        for event_id,decision_id,kind,body in events:
            value = json.loads(body)
            if event_id != canonical_hash(dict(decision_id=decision_id,kind=kind,body=value)): raise ValueError("forward lifecycle event hash mismatch")
            if value.get("strategy_identity_hash") != binding["identity"]: raise ValueError("forward lifecycle event strategy mismatch")
            kinds[kind] = kinds.get(kind,0)+1
        # Lifecycle programs can hold past the base exit (checkpoint extensions, continuations): the window is
        # complete only after the LONGEST registered holding time has run off.
        from research.strategies.rule_program import LIFECYCLE_SCHEMAS
        horizon = binding["program"]["exit"]["horizon_bars"]
        if binding["program"]["schema_version"] in LIFECYCLE_SCHEMAS:
            from research.strategies.rule_lifecycle_contract import maximum_horizon
            horizon = maximum_horizon(binding["program"])
        complete = window_end is not None and end >= window_end+pd.Timedelta(hours=horizon+binding["program"]["entry"]["latency_bars"]+2)
        status = "DIAGNOSTIC_NOT_PREREGISTERED" if policy is None else "FORWARD_IN_PROGRESS" if not complete else "FORWARD_WINDOW_COMPLETE"
        return dict(schema_version=SCHEMA,strategy_identity_hash=binding["identity"],start=start.isoformat(),end=end.isoformat(),
            status=status,window_end=window_end.isoformat() if window_end is not None else None,forward_policy=policy,
            minimum_trade_threshold_met=bool(policy and len(actual_trades) >= policy["minimum_closed_trades"]),
            closed_trades=len(actual_trades),event_counts=kinds,
            final_equity_usdt=engine["final_equity_usdt"],net_pnl_usdt=sum(r["net_pnl_usdt"] for r in actual_trades.values()),
            max_drawdown_pct=max(r["drawdown_pct"] for r in engine["wallet_timeline"]),unfinished=engine["unfinished"],
            execution_realism=engine.get("execution_realism"),actual_exchange_fills_verified=False,shadow_admission_granted=False,live_allowed=False)
    except sqlite3.DatabaseError as exc:
        raise ValueError("invalid forward observer SQLite snapshot") from exc
    finally: db.close()


def publish(root, source_report, observer_snapshot):
    root = Path(root).resolve(strict=True)
    parent = gov._read_verified_json(root,source_report)
    validation = gov.validate_report(parent,root)
    if validation["status"] != "REPORT_CONTRACT_PASS": raise ValueError("forward feedback needs registered report authority")
    if any(parent.get("checks",{}).get(name,{}).get("status") != "PASS" for name in gov.CHECKS):
        raise ValueError("forward shadow feedback requires all historical admission gates PASS")
    registration = gov._read_verified_json(root,parent["registration"])
    plan = registration["plan"]
    selected = next(t for t in parent["trials"] if t["trial_id"] == validation["selected_trial_id"])
    spec = gov._trial_specs_by_id(plan)[selected["trial_id"]]
    from research.execution.rule_release import runtime_safety
    if runtime_safety(spec["parameters"],spec["parameters"]["economic_profile"])["status"] != "PASS":
        raise ValueError("forward shadow feedback requires the exact safe event execution release")
    from research.execution.registered_inputs import verify_registered_inputs
    from research.execution.rule_execution import _one
    inputs = verify_registered_inputs(root,plan["inputs"])
    pin = next(r for r in plan["inputs"] if r.get("role") == "code" and r["path"] == "research/validation/rule_forward.py")
    if inputs.require(pin).verified_bytes != Path(__file__).read_bytes(): raise ValueError("forward validator source differs from registration")
    program = json.loads(inputs.require(_one(plan,"strategy_program")).verified_bytes)
    _,raw = gov._read_verified_bytes(root,observer_snapshot,"forward SQLite")
    summary = recompute(raw,dict(identity=plan["strategy_identity"]["identity_hash"],program=program,
        profile=spec["parameters"]["economic_profile"],origin=plan["scope"]["start"],sources=spec["parameters"]["runtime_source_hashes"],
        forward_policy=spec["parameters"]["forward_observation_policy"]))
    report = dict(summary,source_report=source_report,observer_snapshot=observer_snapshot,
        historical_checks=parent["checks"],registration=parent["registration"],selected_trial_id=selected["trial_id"])
    from analysis.strategy_factory.registered_trial_runner import _publish_json_artifact
    from analysis.strategy_factory.registered_trial_reporting import _publish_text
    directory = Path("analysis/research_protocol/rule_forward_feedback")/plan["experiment_id"]/gov.digest(report)
    human = "\n".join(["# Forward shadow feedback", "",f"Candidate: {plan['candidate_id']}",f"Window: {summary['start']} → {summary['end']}",
        f"Closed trades: {summary['closed_trades']}; net: {summary['net_pnl_usdt']:.6f} USDT", "",
        "Captured-book conditional paper replay; not actual exchange fills. Historical checks are preserved, not upgraded. No live permission.",""])
    report["human_summary"] = _publish_text(root,(directory/"feedback.md").as_posix(),human)
    return _publish_json_artifact(root,(directory/"feedback.json").as_posix(),report)
