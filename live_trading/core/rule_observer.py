"""Restart-safe financial conformance observer using the research engine.

No exchange orders. This replays committed closed OHLC/mark/funding facts and
publishes each funded trade once. It is an explicit conditional hourly model,
not a claim that aggregate bars contain real quotes or exchange fills.
"""
import copy
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import contextmanager
from importlib.metadata import version
import sys

import pandas as pd

from analysis.pipeline_contracts import canonical_hash
from research.execution.rule_execution import run_raw
from research.execution.economic_backtrader import validate_profile, RELEASE_PROFILE_SCHEMAS
from research.strategies.rule_program import validate_program, component_records
from research.execution.rule_release import RUNTIME_SOURCES, verify_runtime_sources


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class RuleEconomicObserver:
    def __init__(self, runtime_dir, *, program, profile, strategy_identity_hash, history_origin, expected_source_hashes=None, observation_start=None, forward_policy=None):
        validate_program(program)
        from research.strategies.rule_program import LIFECYCLE_SCHEMAS
        if program["schema_version"] in LIFECYCLE_SCHEMAS:
            raise ValueError("CAPABILITY_REQUIRED: v8 lifecycle observer/runtime integration is not complete")
        validate_profile(profile)
        if profile["schema_version"] in RELEASE_PROFILE_SCHEMAS:
            verify_runtime_sources(expected_source_hashes)
        if not isinstance(strategy_identity_hash, str) or len(strategy_identity_hash) != 64 or any(c not in "0123456789abcdef" for c in strategy_identity_hash):
            raise ValueError("observer requires the exact strategy identity hash")
        origin = pd.Timestamp(history_origin)
        if origin.tzinfo is None or origin != origin.floor("h"):
            raise ValueError("observer requires an explicit aware hourly history origin")
        self.program, self.profile = copy.deepcopy(program), copy.deepcopy(profile)
        self.origin = origin.tz_convert("UTC")
        self.identity = strategy_identity_hash
        self.observation_start = pd.Timestamp(observation_start) if observation_start is not None else None
        self.forward_policy = copy.deepcopy(forward_policy)
        self.observation_end = None
        if forward_policy is not None:
            from research.execution.rule_release import validate_forward_policy
            validate_forward_policy(forward_policy)
            if self.observation_start is None: raise ValueError("forward window needs its durable start clock")
            self.observation_end = self.observation_start+pd.Timedelta(hours=forward_policy["duration_hours"])
        if self.observation_start is not None and (self.observation_start.tzinfo is None or self.observation_start < self.origin):
            raise ValueError("explicit forward observation start must follow anchored history origin")
        self.directory = Path(runtime_dir).absolute()
        for path in (self.directory, *self.directory.parents):
            if path.is_symlink() or (path.exists() and getattr(path, "is_junction", lambda: False)()):
                raise ValueError("observer cannot follow a reparse path")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "rule_economic_observer.sqlite3"
        if self.path.is_symlink() or (self.path.exists() and getattr(self.path, "is_junction", lambda: False)()):
            raise ValueError("observer database cannot be a reparse path")
        repository = Path(__file__).resolve().parents[2]
        self.binding = dict(identity=strategy_identity_hash, program=copy.deepcopy(program), profile=copy.deepcopy(profile), origin=self.origin.isoformat(),
            python=sys.version, dependencies={k:version(k) for k in ("pandas", "numpy", "backtrader")},
            sources={p: hashlib.sha256((repository/p).read_bytes()).hexdigest() for p in RUNTIME_SOURCES},
            observation_start=self.observation_start.isoformat() if self.observation_start is not None else None,
            forward_policy=self.forward_policy)
        self._binding_hash = canonical_hash(self.binding)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS facts (key TEXT PRIMARY KEY, body TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS checkpoints (end TEXT PRIMARY KEY, body TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS trades (trade_id TEXT PRIMARY KEY, body TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS lifecycle_events (event_id TEXT PRIMARY KEY, decision_id TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL)")
            prior = db.execute("SELECT value FROM metadata WHERE key='binding'").fetchone()
            if prior is None: db.execute("INSERT INTO metadata VALUES ('binding',?)", (_json(self.binding),))
            elif prior[0] != _json(self.binding): raise ValueError("observer restart profile/identity/source version mismatch; new release required")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db: yield db
        finally: db.close()

    def advance(self, raw, clocks, marks, funding, *, decision_at, exchange_rules=None, context_sources=None):
        expected_end = self.observation_start+pd.Timedelta(hours=self.forward_policy["duration_hours"]) if self.forward_policy else None
        if (canonical_hash(self.binding) != self._binding_hash or self.identity != self.binding["identity"]
                or self.origin.isoformat() != self.binding["origin"] or self.forward_policy != self.binding["forward_policy"]
                or (self.observation_start.isoformat() if self.observation_start is not None else None) != self.binding["observation_start"]
                or self.observation_end != expected_end):
            raise ValueError("observer identity/forward window changed without a new release")
        verify_runtime_sources(self.binding["sources"])
        if self.program != self.binding["program"] or self.profile != self.binding["profile"]:
            raise ValueError("observer operational contract changed without a new release")
        now = pd.Timestamp(decision_at)
        if now.tzinfo is None: raise ValueError("observer decision requires an actual aware receipt time")
        universe = set(self.profile["symbol_priority"])
        if set(raw) != universe or set(clocks) != universe or set(marks) != universe:
            raise ValueError("observer inputs require the exact shared-wallet symbol universe")
        first = next(iter(raw.values()))
        if first.empty or first.index.tz is None or first.index[0] != self.origin:
            raise ValueError("complete anchored raw history required, no reseeding after restart")
        end = first.index[-1] + pd.Timedelta(hours=1)
        if end > now: raise ValueError("an open candle cannot be committed to the observer")
        event_mode = self.profile["stop_fill_model"] == "observed_depth_mark_events_v1"
        facts = {"exchange_rules": copy.deepcopy({k:v for k,v in exchange_rules.items() if k != "capture"} if event_mode and exchange_rules else exchange_rules)}
        if self.program.get("context"):
            from research.execution.context_inputs import attach_context, serialize_sources
            if context_sources is None: raise ValueError("SOURCE_INCOMPLETE: observed market context required")
            if any(b["availability"] != "observed" for b in self.program["context"].values()):
                raise ValueError("diagnostic historical context cannot enter forward observation")
            for source in serialize_sources(context_sources):
                for row in source["observations"]:
                    if not row["proven"] or pd.Timestamp(row["available_at"]) > now:
                        raise ValueError("unknown/future context receipt cannot enter observer")
                    key = "context:" + ":".join(source["key"]) + ":" + row["observed_at"]
                    facts[key] = dict(source=source["key"], observation=row)
            raw = attach_context(self.program, raw, clocks, context_sources)
        if event_mode:
            from research.execution.event_contract import validate_capture
            capture = validate_capture(exchange_rules["capture"], universe, self.origin, end, self.profile["event_execution"])
            for symbol, rows in capture["streams"].items():
                for row in rows:
                    if pd.Timestamp(row["available_at"]) > now: raise ValueError("future observed book cannot enter observer")
                    facts[f"quote:{symbol}:{row['available_at']}"] = row
        for symbol in sorted(universe):
            if not raw[symbol].index.equals(first.index) or not marks[symbol].index.equals(first.index) or not clocks[symbol].index.equals(first.index):
                raise ValueError("observer OHLC/mark/receipt facts require synchronized clocks")
            for stamp, row in raw[symbol].iterrows():
                clock = pd.Timestamp(clocks[symbol].loc[stamp])
                if clock.tzinfo is None or clock > now: raise ValueError("unknown/future receipt cannot enter observer")
                facts[f"bar:{symbol}:{stamp.isoformat()}"] = dict(raw=[float(row[k]) for k in ("open","high","low","close","volume")],
                    mark=[float(marks[symbol].loc[stamp,k]) for k in ("open","high","low","close")], available_at=clock.isoformat())
                if self.program.get("context"):
                    facts[f"bar:{symbol}:{stamp.isoformat()}"]["market_context"] = raw[symbol].attrs["market_context"][stamp.isoformat()]
        for event in funding:
            stamp = pd.Timestamp(event["timestamp"])
            key = f"funding:{event['symbol']}:{stamp.isoformat()}"
            if key in facts: raise ValueError("duplicate observer funding settlement")
            facts[key] = {**event, "timestamp": stamp.isoformat()}
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT value FROM metadata WHERE key='invalidated'").fetchone():
                raise ValueError("observer evidence invalidated; automatic reactivation/replay forbidden")
            prior = db.execute("SELECT end,body FROM checkpoints ORDER BY end DESC LIMIT 1").fetchone()
            known = dict(db.execute("SELECT key,body FROM facts").fetchall())
            if prior and end < pd.Timestamp(prior[0]):
                raise ValueError("observer cannot roll back its committed clock")
            if prior and json.loads(prior[1])["input_hash"] != canonical_hash({k:json.loads(v) for k,v in known.items()}):
                raise ValueError("persisted observer facts differ from the checkpoint hash")
            changed = [key for key,body in known.items() if key not in facts or _json(facts[key]) != body]
            if prior:
                boundary = pd.Timestamp(prior[0])
                changed += [key for key,event in facts.items() if key not in known and key.startswith("funding:") and pd.Timestamp(event["timestamp"]) < boundary]
                changed += [key for key,event in facts.items() if key not in known and key.startswith("quote:") and pd.Timestamp(event["available_at"]) < boundary]
                changed += [key for key,event in facts.items() if key not in known and key.startswith("context:") and pd.Timestamp(event["observation"]["available_at"]) < boundary]
            if changed:
                db.execute("INSERT INTO metadata VALUES ('invalidated',?)", (_json(dict(reason="consumed_market_facts_changed", keys=sorted(set(changed)))),))
                db.commit()
                raise ValueError("consumed market facts changed; old decisions/ledger preserved, observer invalidated")
            if prior and end <= pd.Timestamp(prior[0]):
                if end != pd.Timestamp(prior[0]) or len(facts) != len(known): raise ValueError("observer cannot roll back its committed clock")
                return dict(json.loads(prior[1]), already_committed=True, newly_published_trades=0)
            engine, frames, decisions = run_raw(self.program, raw, clocks, marks, funding, self.profile, exchange_rules, signal_start=self.observation_start, signal_end=self.observation_end)
            lifecycle = []
            def owner_id(symbol, source_time):
                return canonical_hash(dict(strategy_identity_hash=self.identity, symbol=symbol, source_bar_open=source_time))
            for symbol, decision in decisions.items():
                for stamp in decision.setup.index:
                    if self.observation_start is not None and decision.decision_at.loc[stamp] < self.observation_start: continue
                    value = dict(strategy_identity_hash=self.identity, symbol=symbol, bar_open=stamp.isoformat(),
                        decision_at=decision.decision_at.loc[stamp].isoformat(), source_setup=bool(decision.setup.loc[stamp]),
                        reason=str(decision.reason.loc[stamp]), scheduled_entry_at=decision.entry_at.loc[stamp].isoformat())
                    if decision.components is not None:
                        value["component_decisions"] = component_records(decision,stamp)
                        value["selected_component"] = decision.selected_component.loc[stamp]
                    if self.program.get("context"):
                        value["market_context"] = raw[symbol].attrs["market_context"][stamp.isoformat()]
                    lifecycle.append((owner_id(symbol, stamp.isoformat()), "decision", value))
            for event in engine.get("execution_realism", {}).get("fill_events", []):
                symbol = event["symbol"]
                origin = frames[symbol].attrs["signal_origins"].get(event["signal_time"], event["signal_time"])
                lifecycle.append((owner_id(symbol, origin), "fill", dict(event, strategy_identity_hash=self.identity)))
            for event in engine["orders"]:
                symbol = event["symbol"]
                origin = frames[symbol].attrs["signal_origins"].get(event["signal_time"], event["signal_time"])
                lifecycle.append((owner_id(symbol, origin), "order", dict(event, strategy_identity_hash=self.identity)))
            rows = []
            for row in engine["trades"]:
                value = {k:v for k,v in row.items() if k != "entry_ref"}
                value["strategy_identity_hash"] = self.identity
                origin = frames[row["symbol"]].attrs["signal_origins"].get(row["signal_time"], row["signal_time"])
                value["decision_id"] = owner_id(row["symbol"], origin)
                trade_id = canonical_hash({k:value[k] for k in ("strategy_identity_hash","symbol","side","signal_time","entry_time","exit_time")})
                rows.append((trade_id, _json(value)))
                lifecycle.append((value["decision_id"], "closed_position", value))
            previous_trades = dict(db.execute("SELECT trade_id,body FROM trades").fetchall())
            if any(dict(rows).get(key) != value for key,value in previous_trades.items()):
                raise ValueError("observer replay changed a previously committed trade")
            for key,body in rows:
                if key not in previous_trades: db.execute("INSERT INTO trades VALUES (?,?)", (key,body))
            for key,value in facts.items():
                if key not in known: db.execute("INSERT INTO facts VALUES (?,?)", (key,_json(value)))
            for decision_id, kind, value in lifecycle:
                event_id = canonical_hash(dict(decision_id=decision_id, kind=kind, body=value))
                existing = db.execute("SELECT decision_id,kind,body FROM lifecycle_events WHERE event_id=?", (event_id,)).fetchone()
                payload = (decision_id, kind, _json(value))
                if existing is not None and tuple(existing) != payload: raise ValueError("lifecycle event integrity mismatch")
                if existing is None: db.execute("INSERT INTO lifecycle_events VALUES (?,?,?,?)", (event_id,*payload))
            result = dict(status="CONDITIONAL_OBSERVED_BOOK_REPLAY" if event_mode else "CONDITIONAL_HOURLY_CONFORMANCE_REPLAY", strategy_identity_hash=self.identity,
                end=end.isoformat(), input_hash=canonical_hash(facts), economic_input_hash=engine["economic_input_hash"],
                decision_count=sum(len(d.setup) for d in decisions.values()), closed_trades=len(rows), newly_published_trades=len(rows)-len(previous_trades),
                ledger_hash=canonical_hash(dict(rows)), final_cash_usdt=engine["final_cash_usdt"], final_equity_usdt=engine["final_equity_usdt"],
                max_drawdown_pct=max(r["drawdown_pct"] for r in engine["wallet_timeline"]), funding_cash_events=len(engine["funding_cash_events"]),
                unfinished=engine["unfinished"], risk_breaches=engine["risk_breaches"], actual_exchange_fills_verified=False,
                shadow_admission_granted=False, live_execution_enabled=False)
            if event_mode: result["execution_realism"] = engine["execution_realism"]
            db.execute("INSERT INTO checkpoints VALUES (?,?)", (end.isoformat(), _json(result)))
        return dict(result, already_committed=False)

    def snapshot(self, destination):
        from live_trading.core.durable_storage import freeze_sqlite
        return freeze_sqlite(self.path, destination)
