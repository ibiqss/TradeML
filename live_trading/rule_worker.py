"""Generic admitted-bundle observation worker. No exchange/order client.

Reads one consistent public market SQLite snapshot and drives the SAME funded
rule engine. This is forward conditional book replay, not actual trade fills.
Startup/freeze/admission are checked before state creation and every cycle.
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sqlite3
import pandas as pd

from analysis.pipeline_contracts import canonical_hash
from live_trading.core.rule_observer import RuleEconomicObserver
from live_trading.core.runtime_store import RuntimeStore
from live_trading.core.shadow_bundle import load_shadow_bundle
from live_trading.strategies.declarative import RuleProgramAdapter
from research.execution.event_contract import SCHEMA, stamp


def utc_now(): return pd.Timestamp.now(tz="UTC")


def market_snapshot(path, *, symbols, origin, end, now, program=None):
    """Read collector facts atomically, never infer a receipt from bar labels."""
    path = Path(path).absolute()
    if not path.is_file() or any(p.is_symlink() or (p.exists() and getattr(p, "is_junction", lambda: False)()) for p in (path,*path.parents)):
        raise ValueError("existing non-reparse market capture required")
    db = sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)
    try:
        db.execute("BEGIN")
        records = db.execute("SELECT kind,symbol,event_time,first_received_at,payload FROM market_evidence").fetchall()
    finally: db.close()
    raw, clocks, marks, funding, streams = {}, {}, {}, [], {}
    for symbol in symbols:
        relevant = [r for r in records if r[1] == symbol+"USDT"]
        def rows(kind):
            return [(stamp(t),stamp(received),json.loads(payload)) for k,s,t,received,payload in relevant
                    if k == kind and origin <= stamp(t) < end and stamp(received) <= now]
        candles, mark_rows = rows("candle_1h"), rows("mark_1h")
        index = pd.date_range(origin,end,inclusive="left",freq="h")
        def table(values, fields):
            values = sorted(values, key=lambda r:r[0])
            if [v[0] for v in values] != list(index): raise ValueError("SOURCE_INCOMPLETE: exact synchronized closed-hour history missing")
            return pd.DataFrame([{k:float(v[2][k]) for k in fields} for v in values], index=index)
        raw[symbol] = table(candles, ("open","high","low","close","volume"))
        ordered = sorted(candles, key=lambda r:r[0])
        if any(received < opened+pd.Timedelta(hours=1) for opened,received,p in ordered): raise ValueError("candle receipt precedes close")
        clocks[symbol] = pd.Series([v[1] for v in ordered], index=index)
        for t,received,p in rows("funding"):
            if received < t: raise ValueError("funding capture receipt precedes settlement")
            funding.append(dict(symbol=symbol,timestamp=t.isoformat(),funding_rate=float(p["funding_rate"]),mark_price=float(p["mark_price"])))
        stream = []
        for t,received,p in rows("rule_book"):
            if p.get("available_at") != received.isoformat(): raise ValueError("book receipt differs from durable collector envelope")
            stream.append(p)
        streams[symbol] = sorted(stream,key=lambda r:stamp(r["available_at"]))
        if mark_rows:
            marks[symbol] = table(mark_rows, ("open","high","low","close"))
        else:
            # Event mode uses each captured mark for stops/liquidation/MTM.
            # The hourly feed is only a sampled projection of those facts,
            # never an invented Binance mark-kline or intrabar ordering.
            projected = []
            grouped = {}
            for row in streams[symbol]: grouped.setdefault(stamp(row["mark_at"]).floor("h"),[]).append(float(row["mark_price"]))
            for opened in index:
                prices = grouped.get(opened,[])
                if not prices: raise ValueError("SOURCE_INCOMPLETE: observed mark/book hour missing")
                projected.append(dict(open=prices[0],high=max(prices),low=min(prices),close=prices[-1]))
            marks[symbol] = pd.DataFrame(projected,index=index)
    snapshot = (raw,clocks,marks,funding,dict(schema_version=SCHEMA,start=origin.isoformat(),end=end.isoformat(),streams=streams))
    if program and program.get("context"):
        from research.execution.context_inputs import required_sources, normalized_records
        sources = {key: normalized_records(records, *key) for key in required_sources(program, symbols)}
        sources = {key: table.loc[table.available_at.map(stamp) <= now].copy() for key,table in sources.items()}
        return (*snapshot, sources)
    return snapshot


class RuleShadowWorker:
    def __init__(self, *, bundle_path, market_path, runtime_dir):
        self.bundle_path, self.market_path = Path(bundle_path), Path(market_path)
        bundle = load_shadow_bundle(self.bundle_path, require_unfrozen=True, verify_manifest=True)
        self.adapter = RuleProgramAdapter(Path(bundle["_source_path"]).parent,bundle)
        if bundle["execution_profile"]["stop_fill_model"] != "observed_depth_mark_events_v1":
            raise ValueError("generic shadow worker requires observed-book execution, not hourly diagnostics")
        self.bundle_hash = bundle["bundle_hash"]
        # Operational exchange facts must match separately packaged immutable
        # artifacts, not an arbitrary caller's plausible rules JSON.
        manifest = json.loads((Path(bundle["_source_path"]).parent/"artifact_manifest.json").read_text(encoding="utf-8"))
        from live_trading.strategies.declarative import _read_program
        root = Path(bundle["_source_path"]).parent
        registrations = [r for r in manifest["run"]["artifacts"] if r["kind"] == "research_registration"]
        if len(registrations) != 1: raise ValueError("one immutable research registration required")
        registration = json.loads(_read_program(root,bundle,registrations[0]))
        if registration["plan"]["strategy_identity"]["identity_hash"] != self.adapter.identity.identity_hash:
            raise ValueError("worker registration differs from its executable strategy identity")
        self.facts = {}
        for name,kind in (("filters","historical_exchange_rules"),("maintenance","historical_maintenance_tiers")):
            refs = [r for r in registration["plan"]["inputs"] if r.get("input_kind") == kind]
            if len(refs) != 1: raise ValueError("one exact registered "+kind+" input required")
            self.facts[name] = json.loads(_read_program(root,bundle,refs[0]))
        self._facts_hash = canonical_hash(self.facts)
        self.directory = Path(runtime_dir).absolute()
        if any(p.is_symlink() or (p.exists() and getattr(p,"is_junction",lambda:False)()) for p in (self.directory,*self.directory.parents)):
            raise ValueError("worker cannot follow a reparse path")
        self.owner = RuntimeStore(self.directory/"owner", runtime_id="rule:"+self.adapter.identity.identity_hash)
        self.owner.acquire_owner()
        try:
            params = bundle["strategy_parameters"]
            from research.execution.rule_release import validate_forward_policy
            validate_forward_policy(params.get("forward_observation_policy"))
            start_path = self.directory/"forward_start.json"
            if start_path.exists():
                record = json.loads(start_path.read_text(encoding="utf-8"))
                if record["bundle_hash"] != self.bundle_hash or record.get("forward_policy") != params["forward_observation_policy"]: raise ValueError("worker restart release/window mismatch")
                self.started = stamp(record["started_at"])
            else:
                self.started = utc_now().ceil("h")
                record = dict(bundle_hash=self.bundle_hash,started_at=self.started.isoformat(),forward_policy=params["forward_observation_policy"])
                from live_trading.core.durable_storage import atomic_json_write
                atomic_json_write(start_path,record)
            self.observer = RuleEconomicObserver(self.directory/"observer", program=self.adapter.program, profile=bundle["execution_profile"],
                strategy_identity_hash=self.adapter.identity.identity_hash, history_origin=params["feature_history_origin"],
                expected_source_hashes=params["runtime_source_hashes"], observation_start=self.started,forward_policy=params["forward_observation_policy"])
        except BaseException:
            self.owner.release_owner()
            raise

    def advance(self):
        if canonical_hash(self.facts) != self._facts_hash: raise ValueError("worker exchange facts changed without a new registered release")
        current = load_shadow_bundle(self.bundle_path, require_unfrozen=True,verify_manifest=True)
        if current["bundle_hash"] != self.bundle_hash: raise ValueError("worker release changed; explicit new runtime required")
        self.owner.heartbeat_owner()
        now = utc_now()
        end = now.floor("h")
        runoff = pd.Timedelta(hours=self.adapter.program["exit"]["horizon_bars"]+self.adapter.program["entry"]["latency_bars"]+2)
        end = min(end,self.observer.observation_end+runoff)
        with self.observer._db() as db:
            row = db.execute("SELECT end FROM checkpoints ORDER BY end DESC LIMIT 1").fetchone()
        if row and end > stamp(row[0])+pd.Timedelta(hours=1):
            raise ValueError("FORWARD_GAP_REQUIRES_RECONCILIATION: missed decisions cannot become retrospective entries")
        snapshot = market_snapshot(self.market_path, symbols=current["execution_profile"]["symbol_priority"],
            origin=self.observer.origin,end=end,now=now,program=self.adapter.program)
        raw,clocks,marks,funding,capture = snapshot[:5]
        result = self.observer.advance(raw,clocks,marks,funding,decision_at=now,exchange_rules=dict(self.facts,capture=capture),
            context_sources=snapshot[5] if len(snapshot) == 6 else None)
        # Deterministic envelope: retry after a SQLite-commit/export crash
        # must not change body/time for the same checkpoint event_id.
        durable = {k:v for k,v in result.items() if k not in {"already_committed", "newly_published_trades"}}
        self.owner.append_event("rule_observation_checkpoint",durable,event_id=canonical_hash(dict(bundle_hash=self.bundle_hash,end=result["end"],input_hash=result["input_hash"])),event_time=result["end"])
        return result

    def close(self): self.owner.release_owner()


async def serve(worker):
    try:
        while True:
            try: worker.advance()
            except ValueError as exc:
                if not str(exc).startswith("SOURCE_INCOMPLETE:"): raise
                worker.owner.heartbeat_owner()
            await asyncio.sleep(10)
    finally: worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "market-db", "runtime-dir"): parser.add_argument("--"+name,required=True)
    parser.add_argument("--once",action="store_true")
    args = parser.parse_args()
    worker = RuleShadowWorker(bundle_path=args.bundle,market_path=args.market_db,runtime_dir=args.runtime_dir)
    if args.once:
        try: print(json.dumps(worker.advance(),ensure_ascii=False,indent=2))
        finally: worker.close()
    else: asyncio.run(serve(worker))


if __name__ == "__main__": main()
