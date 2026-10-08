"""One public-data collector for the three frozen references.

No credentials, exchange order methods, private endpoints or strategy decisions.
Run separately from the worker; incomplete input is evidence, never a no-signal.
"""
import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import time
import urllib.error
import urllib.parse
import urllib.request

from .reference_flow_stream import ReferenceFlowStream, AggregateGap, iso
from .reference_market_store import ReferenceMarketStore
from .runtime_store import RuntimeStore
from .reference_diagnostics import append as append_diagnostic
from .reference_wake import (
    ReferenceWakeEmitter,
    WakePathError,
    WakeTelemetry,
    resolve_wake_socket_path,
)

SYMBOLS=("BTCUSDT","ETHUSDT","SOLUSDT")
ENDPOINTS={"/fapi/v1/time","/fapi/v1/klines","/fapi/v1/aggTrades",
           "/futures/data/openInterestHist","/fapi/v1/openInterest",
           "/fapi/v1/fundingRate","/fapi/v1/depth",
           "/futures/data/globalLongShortAccountRatio", "/futures/data/topLongShortAccountRatio",
           "/futures/data/topLongShortPositionRatio", "/futures/data/takerlongshortRatio"}


def now():
    return datetime.now(timezone.utc).isoformat()


class PublicREST:
    def __init__(self):
        # Lock only request admission, never network I/O or retry sleeps.
        self.lock=asyncio.Lock()
        self.slots=asyncio.Semaphore(6)
        self.next_request=0.
        self.cooldown_until=0.

    async def admit(self):
        while True:
            async with self.lock:
                clock=time.monotonic()
                delay=max(self.next_request,self.cooldown_until)-clock
                if delay<=0:
                    self.next_request=clock+.25
                    return
            await asyncio.sleep(delay)

    async def get(self,path,**params):
        if path not in ENDPOINTS:
            raise ValueError("PUBLIC_ENDPOINT_NOT_ALLOWED")
        url="https://fapi.binance.com"+path+"?"+urllib.parse.urlencode(params)
        for attempt in range(5):
            try:
                async with self.slots:
                    await self.admit()
                    def fetch():
                        with urllib.request.urlopen(url,timeout=15) as response:
                            return json.load(response)
                    result=await asyncio.to_thread(fetch)
                return result
            except urllib.error.HTTPError as exc:
                if exc.code not in (418,429,500,502,503,504):
                    raise RuntimeError("PUBLIC_HTTP_"+str(exc.code)) from None
                retry=exc.headers.get("Retry-After","0")
                delay=max(60 if exc.code==418 else 2**attempt,float(retry) if retry.isdigit() else 0)
                if exc.code in (418,429):
                    # Every lane respects the same server-requested cooldown.
                    self.cooldown_until=max(self.cooldown_until,time.monotonic()+delay)
                await asyncio.sleep(delay+random.random())
            except (urllib.error.URLError,TimeoutError):
                await asyncio.sleep(2**attempt+random.random())
        raise RuntimeError("PUBLIC_RETRY_EXHAUSTED")


def oi_poll_delay(clock, latest_event=None):
    """Poll missing 5m boundaries promptly, without changing decision deadlines."""
    seconds=clock.timestamp()
    phase=seconds%300
    boundary=seconds-phase
    known=datetime.fromisoformat(latest_event).timestamp() if latest_event else -1
    interval=5 if phase<120 and known<boundary else 30
    return max(.1,min(interval,300-phase))


class ReferenceCollector:
    def __init__(self,directory,wake_socket=None,*,wake_path=None,rule_capture=False,extended_context=False):
        self.extended_context = bool(extended_context)
        if wake_socket is None:
            wake_socket=wake_path
        self.directory=Path(directory)
        self.store=ReferenceMarketStore(self.directory/"market.sqlite3")
        self.owner=RuntimeStore(self.directory/"collector_owner",runtime_id="three_reference_collector")
        self.rest=PublicREST()
        self.wake_telemetry=WakeTelemetry()
        self.wake_socket_error=None
        try:
            self.wake_socket_path=resolve_wake_socket_path(self.directory,wake_socket)
        except WakePathError:
            # A wake hint is an optimization only.  An unsafe operator/env
            # path disables that optimization and leaves the normal checkpoint
            # loop as the fail-safe ingestion path.
            self.wake_socket_path=None
            self.wake_socket_error='WAKE_SOCKET_PATH_UNSAFE'
            self.wake_telemetry.record_dropped()
        self.wake_emitter=ReferenceWakeEmitter(self.wake_socket_path,self.wake_telemetry)
        self.wake_sender=self.wake_emitter
        self.wake_path=self.wake_socket_path
        self.flows={}
        self.latest={}
        self.rule_capture=bool(rule_capture)
        self.rule_marks={}
        # WebSocket connection state and data heartbeat are separate.  A
        # CONNECTED transition can be hours old while the socket is wedged;
        # the worker must gate entries on the last successfully decoded event.
        self.socket_state={lane:'DISCONNECTED' for lane in ('market','public')}
        self.socket_heartbeat={lane:None for lane in ('market','public')}
        self.socket_event_time={lane:None for lane in ('market','public')}
        self.socket_persisted_heartbeat={lane:None for lane in ('market','public')}
        self.completed={symbol:[] for symbol in SYMBOLS}
        # Gap repair awaits REST while mutating the in-memory cursor and
        # completed bars.  Checkpoint flush must not observe half a repair;
        # one lock per symbol gives us an atomic repair/flush boundary without
        # serializing the three independent market streams.
        self.flow_locks={symbol:asyncio.Lock() for symbol in SYMBOLS}
        self.diagnostic_path=self.directory/'reference_collector_diagnostics.jsonl'
        for symbol in SYMBOLS:
            saved=self.store.status("flow_state:"+symbol)
            self.flows[symbol]=ReferenceFlowStream(saved["payload"] if saved else None)

    async def aggregate(self,symbol,payload):
        async with self.flow_locks[symbol]:
            stream=self.flows[symbol]
            try:
                done=stream.accept(payload)
            except AggregateGap as gap:
                self.store.health("gap:"+symbol,now(),dict(status="REPAIRING",first=gap.first,last=gap.last))
                cursor=gap.first
                # Bounded work; unrepaired gaps remain blocked on the next reconnect.
                for _ in range(120):
                    rows=await self.rest.get("/fapi/v1/aggTrades",symbol=symbol,fromId=cursor,limit=1000)
                    if not rows or rows[0]["a"]!=cursor:
                        raise RuntimeError("AGGREGATE_REPAIR_UNAVAILABLE")
                    for row in rows:
                        if row["a"]>gap.last: break
                        self.completed[symbol].extend(stream.accept(row))
                        cursor=row["a"]+1
                    if cursor>gap.last: break
                if cursor<=gap.last:
                    raise RuntimeError("AGGREGATE_REPAIR_BUDGET_EXHAUSTED")
                done=stream.accept(payload)
                self.store.health("gap:"+symbol,now(),dict(status="REPAIRED",through=gap.last))
            self.completed[symbol].extend(done)

    def _emit_closed_candle_wake(self, symbol, record, received):
        """Best-effort post-commit wake; never turn a hint error into a gap."""
        try:
            self.wake_emitter.emit_candle(symbol,record["bar_open"],record["bar_close"],received)
        except Exception:
            # Keep this boundary defensive even if a test/alternate emitter
            # implementation raises an unexpected transport exception.
            self.wake_telemetry.record_dropped()

    def _wake_transport_status(self):
        """Return bounded, secret-free wake telemetry for collector health.

        The wake channel is only a latency hint; this diagnostic must never
        become an admission dependency.  In particular, do not expose the
        filesystem socket path or raw exception text in the health payload.
        """
        return {
            "enabled": self.wake_socket_path is not None,
            # The collector owns only the sender.  It cannot prove that the
            # worker has bound the peer, so "CONFIGURED" is intentionally
            # weaker than the worker's "LISTENING" status.
            "status": "CONFIGURED" if self.wake_socket_path is not None else "DISABLED",
            "error": self.wake_socket_error,
            "telemetry": self.wake_telemetry.snapshot(),
        }

    def flush(self):
        for symbol,stream in self.flows.items():
            self.store.commit_flow(symbol,now(),deepcopy(stream.state),self.completed[symbol])
            self.completed[symbol].clear()
        # Coalesce high-frequency bookTicker updates; persisted quotes retain
        # their real receipt time, so an old quote still fails the 2s gate.
        for name,(received,payload) in self.latest.items():
            self.store.health(name,received,payload)
        self.latest.clear()
        # Persist at most once per collector checkpoint tick while retaining
        # the actual receipt time as updated_at.  If no event arrives, the
        # old receipt remains stale and runtime health fails closed.
        for lane in ('market','public'):
            heartbeat=self.socket_heartbeat[lane]
            if heartbeat is None or heartbeat==self.socket_persisted_heartbeat[lane]:
                continue
            self.store.health('socket:'+lane,heartbeat,dict(
                status=self.socket_state[lane],last_message_at=heartbeat,
                last_event_time=self.socket_event_time[lane]))
            self.socket_persisted_heartbeat[lane]=heartbeat

    async def flush_consistent(self):
        """Flush only after every symbol's gap repair has yielded its lock."""
        locks=[self.flow_locks[symbol] for symbol in SYMBOLS]
        for lock in locks:
            await lock.acquire()
        try:
            self.flush()
        finally:
            for lock in reversed(locks):
                lock.release()

    async def message(self,data):
        if not isinstance(data,dict):
            raise ValueError("PUBLIC_MESSAGE_MAPPING_REQUIRED")
        symbol=data.get("s")
        if symbol not in SYMBOLS: raise ValueError("UNEXPECTED_PUBLIC_SYMBOL")
        received=now()
        event=data.get("e")
        if event=="aggTrade":
            await self.aggregate(symbol,data)
        elif event=="kline" and data["k"]["x"]:
            k=data["k"]
            volume=float(k["v"])
            record=dict(bar_open=iso(k["t"]),bar_close=iso(k["T"]+1),
                open=float(k["o"]),high=float(k["h"]),low=float(k["l"]),close=float(k["c"]),
                volume=volume,quote_volume=float(k["q"]),taker_buy_base_volume=float(k["V"]),
                delta_ratio=(2*float(k["V"])-volume)/volume if volume else 0.,
                exchange_event_time=iso(data["E"]))
            self.store.record("candle_"+k["i"],symbol,iso(k["t"]),received,record)
            # The datagram is sent only after ReferenceMarketStore.record has
            # returned from its fully committed transaction.  It carries no
            # candle values or credentials, and all transport failures are
            # intentionally swallowed by the best-effort emitter.
            if k["i"]=="1h":
                self._emit_closed_candle_wake(symbol,record,received)
        elif event=="bookTicker":
            self.latest["quote:"+symbol]=(received,dict(event_time=iso(data["E"]),
                received_at=received,bids=[[float(data["b"]),float(data["B"])]],
                asks=[[float(data["a"]),float(data["A"])]],source="bookTicker"))
            if self.rule_capture and symbol in self.rule_marks:
                mark=self.rule_marks[symbol]
                self.store.record_rule_book(symbol,exchange_at=iso(data['E']),received_at=received,
                    mark_at=mark['event_time'],mark_price=mark['price'],
                    bids=[[float(data['b']),float(data['B'])]],asks=[[float(data['a']),float(data['A'])]])
        elif event=="markPriceUpdate":
            if self.rule_capture:
                self.rule_marks[symbol]=dict(event_time=iso(data['E']),price=float(data['p']))
            self.latest["mark:"+symbol]=(received,dict(event_time=iso(data["E"]),
                received_at=received,
                price=float(data["p"]),estimated_funding=float(data["r"]),
                next_funding_time=iso(data["T"])))

    async def stream(self,lane,names):
        import websockets
        delay=1
        url="wss://fstream.binance.com/"+lane+"/stream?streams="+"/".join(names)
        while True:
            try:
                async with websockets.connect(url,open_timeout=15,ping_interval=20,
                        ping_timeout=20,max_queue=64,max_size=1048576) as socket:
                    self.socket_state[lane]='CONNECTED'
                    self.socket_heartbeat[lane]=None
                    self.socket_event_time[lane]=None
                    self.socket_persisted_heartbeat[lane]=None
                    self.store.health("socket:"+lane,now(),dict(
                        status="CONNECTED",last_message_at=None,last_event_time=None))
                    append_diagnostic(self.diagnostic_path,'SOCKET_CONNECTED',dict(lane=lane))
                    async for raw in socket:
                        data=json.loads(raw)["data"]
                        await self.message(data)
                        self.socket_heartbeat[lane]=now()
                        event_time=data.get('E')
                        self.socket_event_time[lane]=iso(event_time) if isinstance(event_time,int) else None
                        delay=1
            except (OSError,TimeoutError,RuntimeError,ValueError,KeyError,TypeError,
                    AttributeError,IndexError,OverflowError,
                    websockets.exceptions.WebSocketException) as exc:
                self.socket_state[lane]='RECONNECTING'
                self.store.health("socket:"+lane,now(),dict(
                    status="RECONNECTING",error_type=type(exc).__name__,
                    last_message_at=self.socket_heartbeat[lane],
                    last_event_time=self.socket_event_time[lane]))
                append_diagnostic(self.diagnostic_path,'SOCKET_RECONNECTING',dict(
                    lane=lane,error_type=type(exc).__name__))
                await asyncio.sleep(delay+random.random())
                delay=min(60,delay*2)

    async def poll_oi(self,symbol):
        started=now()
        point=time.monotonic()
        rows=await self.rest.get("/futures/data/openInterestHist",symbol=symbol,period="5m",limit=3)
        received=now()
        if not isinstance(rows,list) or not rows: raise ValueError('OI_RESPONSE_EMPTY')
        normalized=[]
        for row in rows:
            if (not isinstance(row,dict) or row.get('symbol',symbol)!=symbol
                    or type(row.get('timestamp')) is not int):
                raise ValueError('OI_RESPONSE_IDENTITY')
            quantity,notional=float(row['sumOpenInterest']),float(row['sumOpenInterestValue'])
            if not math.isfinite(quantity) or not math.isfinite(notional) or quantity<=0 or notional<=0:
                raise ValueError('OI_RESPONSE_VALUE')
            normalized.append((iso(row['timestamp']),dict(open_interest=quantity,unit='BASE_QUANTITY',notional=notional)))
        for stamp,payload in normalized: self.store.record('oi',symbol,stamp,received,payload)
        stamp=datetime.fromisoformat(started)
        boundary=iso(int(stamp.timestamp()//300)*300000)
        latest=max(t for t,_ in normalized)
        found=any(t==boundary for t,_ in normalized)
        proof=dict(status='OK',request_started_at=started,response_received_at=received,
            request_seconds=time.monotonic()-point,expected_boundary=boundary,latest_event_time=latest,
            # Keep the complete bounded response window.  The request made
            # after an hourly close may have 00:00 available even though its
            # own 5m floor is 00:05; consumers must check the requested
            # boundary against these receipt-bounded event times.
            available_event_times=sorted(stamp for stamp,_ in normalized),
            boundary_present=found,decision_window_seconds=60)
        # Compact receipt evidence, only around hourly boundaries. An absent
        # response is not proof of the exchange's exact publication timestamp.
        if stamp.minute<2:
            self.store.record('oi_poll',symbol,started,received,proof)
        self.store.health('oi_poll:'+symbol,received,proof)
        if stamp.minute < 2 or not found:
            append_diagnostic(self.diagnostic_path,'OI_BOUNDARY',dict(
                symbol=symbol,expected_boundary=boundary,boundary_present=found,
                latest_event_time=latest,available_event_times=sorted(stamp for stamp,_ in normalized),
                response_received_at=received))
        return latest

    async def poll_oi_live(self,symbol):
        """Capture the current OI snapshot; hist OI is not a live feed."""
        started=now()
        point=time.monotonic()
        row=await self.rest.get('/fapi/v1/openInterest',symbol=symbol)
        received=now()
        if not isinstance(row,dict) or row.get('symbol',symbol)!=symbol:
            raise ValueError('OI_LIVE_RESPONSE_IDENTITY')
        if type(row.get('time')) is not int:
            raise ValueError('OI_LIVE_RESPONSE_TIME')
        quantity=float(row.get('openInterest'))
        if not math.isfinite(quantity) or quantity<=0:
            raise ValueError('OI_LIVE_RESPONSE_VALUE')
        event=iso(row['time'])
        self.store.record('oi_live',symbol,event,received,dict(
            open_interest=quantity,unit='BASE_QUANTITY',source='LIVE_SNAPSHOT'))
        self.store.health('oi_live_poll:'+symbol,received,dict(
            status='OK',event_time=event,request_started_at=started,
            response_received_at=received,request_seconds=time.monotonic()-point))
        return event

    async def poll_funding(self,symbol):
        rows=await self.rest.get('/fapi/v1/fundingRate',symbol=symbol,limit=3)
        received=now()
        if not isinstance(rows,list) or not rows: raise ValueError('FUNDING_RESPONSE_EMPTY')
        seen=set()
        normalized=[]
        for row in rows:
            if not isinstance(row,dict) or row.get('symbol',symbol)!=symbol or type(row.get('fundingTime')) is not int:
                raise ValueError('FUNDING_RESPONSE_IDENTITY')
            event=iso(row['fundingTime'])
            if event in seen:
                raise ValueError('FUNDING_RESPONSE_DUPLICATE')
            seen.add(event)
            rate=float(row['fundingRate']); mark=float(row['markPrice'])
            if not math.isfinite(rate) or not math.isfinite(mark) or mark<=0:
                raise ValueError('FUNDING_RESPONSE_VALUE')
            normalized.append((event,dict(funding_rate=rate,mark_price=mark)))
        for event,payload in normalized:
            self.store.record('funding',symbol,event,received,payload)
        self.store.health('funding_poll:'+symbol,received,dict(status='OK'))

    async def poll_metrics(self, symbol):
        """Opt-in composite 5m facts; no neutral missing fields or secret API.

        Only common completed periods from ALL endpoints are published. The
        combined receipt is after the slowest response, not the event label.
        These endpoints are documented in Binance USD-M market-data REST.
        """
        declarations = (
            ("/futures/data/openInterestHist", {"sum_open_interest":"sumOpenInterest", "sum_open_interest_value":"sumOpenInterestValue"}),
            ("/futures/data/topLongShortAccountRatio", {"count_toptrader_long_short_ratio":"longShortRatio"}),
            ("/futures/data/topLongShortPositionRatio", {"sum_toptrader_long_short_ratio":"longShortRatio"}),
            ("/futures/data/globalLongShortAccountRatio", {"count_long_short_ratio":"longShortRatio"}),
            ("/futures/data/takerlongshortRatio", {"sum_taker_long_short_vol_ratio":"buySellRatio"}),
        )
        responses = await asyncio.gather(*(self.rest.get(path,symbol=symbol,period="5m",limit=3) for path,_ in declarations))
        received = now()
        groups = []
        for response, (_, columns) in zip(responses,declarations,strict=True):
            if not isinstance(response,list) or not response: raise ValueError("METRICS_RESPONSE_EMPTY")
            group = {}
            for row in response:
                if (not isinstance(row,dict) or row.get("symbol",symbol) != symbol or type(row.get("timestamp")) is not int
                        or row["timestamp"] % 300000 != 0 or row["timestamp"] in group):
                    raise ValueError("METRICS_RESPONSE_IDENTITY")
                values = {field:float(row[provider]) for field,provider in columns.items()}
                if any(not math.isfinite(v) or v <= 0 for v in values.values()): raise ValueError("METRICS_RESPONSE_VALUE")
                group[row["timestamp"]] = values
            groups.append(group)
        common = sorted(set.intersection(*(set(group) for group in groups)))
        completed = [t for t in common if datetime.fromisoformat(iso(t+300000)) <= datetime.fromisoformat(received)]
        if not completed: raise ValueError("METRICS_COMPLETED_COMMON_PERIOD_MISSING")
        for event in completed:
            payload = {k:v for group in groups for k,v in group[event].items()}
            self.store.record("metrics_5m",symbol,iso(event),received,payload)
        self.store.health("metrics_poll:"+symbol,received,dict(status="OK",latest_event_time=iso(completed[-1]),
            completed_common_periods=len(completed),clock_basis="actual_combined_response_receipt"))
        return iso(completed[-1])

    async def poll_clock(self):
        clock=await self.rest.get('/fapi/v1/time')
        local=int(datetime.now(timezone.utc).timestamp()*1000)
        self.store.health('clock',now(),dict(server_time=iso(clock['serverTime']),offset_ms=clock['serverTime']-local))

    async def snapshot_lane(self,kind,symbol=None):
        while True:
            latest=None
            try:
                if kind=='oi': latest=await self.poll_oi(symbol)
                elif kind=='oi_live': latest=await self.poll_oi_live(symbol)
                elif kind=='funding': await self.poll_funding(symbol)
                elif kind=='metrics': latest=await self.poll_metrics(symbol)
                else: await self.poll_clock()
            except (RuntimeError,ValueError,KeyError,TypeError,AttributeError,
                    IndexError,OverflowError) as exc:
                key=kind+'_poll:'+symbol if symbol else 'clock'
                self.store.health(key,now(),dict(status='WAITING_DATA',error_type=type(exc).__name__))
                append_diagnostic(self.diagnostic_path,'SOURCE_WAITING_DATA',dict(
                    source=kind,symbol=symbol,error_type=type(exc).__name__))
            delay=(oi_poll_delay(datetime.now(timezone.utc),latest) if kind=='oi'
                   else 15 if kind=='oi_live' else 60 if kind in ('funding','metrics') else 10)
            await asyncio.sleep(delay)

    async def snapshots(self):
        # Independent coin/source lanes; slow funding cannot hold SOL OI or
        # clock hostage. Request starts remain paced by the shared REST gate.
        tasks=[asyncio.create_task(self.snapshot_lane('clock'))]
        tasks += [asyncio.create_task(self.snapshot_lane(kind,symbol))
                  for kind in ('oi','oi_live','funding') for symbol in SYMBOLS]
        if self.extended_context:
            tasks += [asyncio.create_task(self.snapshot_lane('metrics',symbol)) for symbol in SYMBOLS]
        try: await asyncio.gather(*tasks)
        finally:
            for task in tasks: task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)

    def snapshot_health(self):
        clock=datetime.now(timezone.utc)
        missing=[]
        required=(('oi',90),('funding',180))
        if self.extended_context: required += (('metrics',180),)
        for kind,ttl in required:
            for symbol in SYMBOLS:
                key=kind+'_poll:'+symbol
                item=self.store.status(key)
                historical_ok=(bool(item) and item['payload'].get('status')=='OK' and
                    0<=(clock-datetime.fromisoformat(item['updated_at'])).total_seconds()<=ttl)
                # Historical OI is delayed and is not required when a causal
                # live snapshot was received before the decision boundary.
                # Funding still has no equivalent live replacement here.
                if kind=='oi':
                    live_key='oi_live_poll:'+symbol
                    live=self.store.status(live_key)
                    live_ok=(bool(live) and live['payload'].get('status')=='OK' and
                        0<=(clock-datetime.fromisoformat(live['updated_at'])).total_seconds()<=45)
                    if not (historical_ok or live_ok):
                        missing.append(key)
                elif not historical_ok:
                    missing.append(key)
        self.store.health('rest',clock.isoformat(),dict(status='WAITING_DATA' if missing else 'OK',pending_sources=missing))

    async def checkpoint(self):
        import shutil
        while True:
            self.owner.heartbeat_owner()
            await self.flush_consistent()
            self.snapshot_health()
            free=shutil.disk_usage(self.directory).free
            self.store.health("collector",now(),dict(status="COLLECTING",strategies_enabled=False,
                disk_free_gib=free/1024**3,entry_blocked_disk=free<2*1024**3,
                wake_transport=self._wake_transport_status()))
            await asyncio.sleep(1)

    async def depth_requests(self):
        while True:
            for symbol in SYMBOLS:
                request=self.store.status('depth_request:'+symbol)
                if not request: continue
                age=(datetime.now(timezone.utc)-datetime.fromisoformat(request['updated_at'])).total_seconds()
                if not 0<=age<=5: continue
                try:
                    value=await self.rest.get('/fapi/v1/depth',symbol=symbol,limit=20)
                    received=now()
                    # USDⓈ-M REST depth responses carry ``lastUpdateId`` but
                    # do not guarantee an exchange event timestamp.  The
                    # receipt timestamp is the only causal freshness proof in
                    # that fallback lane; never invent an exchange time.
                    event_time=iso(value['E']) if type(value.get('E')) is int else received
                    self.store.health('depth:'+symbol,received,dict(event_time=event_time,received_at=received,
                        event_time_source='EXCHANGE' if type(value.get('E')) is int else 'RECEIPT_ONLY',
                        last_update_id=value.get('lastUpdateId'),
                        bids=[[float(p),float(q)] for p,q in value['bids']],
                        asks=[[float(p),float(q)] for p,q in value['asks']],source='REST_DEPTH'))
                    self.store.health('depth_request:'+symbol,received,dict(
                        status='RESOLVED', reason='TOP_QUANTITY_INSUFFICIENT', resolved_at=received))
                except (RuntimeError,ValueError,KeyError):
                    self.store.health('depth_error:'+symbol,now(),dict(status='DEPTH_UNAVAILABLE'))
            await asyncio.sleep(1)

    async def run(self):
        self.owner.acquire_owner()
        try:
            market=[s.lower()+"@"+feed for s in SYMBOLS for feed in
                    ("aggTrade","kline_1h","kline_5m","markPrice@1s")]
            public=[s.lower()+"@bookTicker" for s in SYMBOLS]
            tasks=[asyncio.create_task(coro) for coro in (self.stream("market",market),
                self.stream("public",public),self.snapshots(),self.checkpoint(),self.depth_requests())]
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in tasks: task.cancel()
                await asyncio.gather(*tasks,return_exceptions=True)
                await self.flush_consistent()
        finally:
            self.owner.release_owner()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--state-dir",required=True)
    parser.add_argument("--wake-socket","--wake-path",dest="wake_socket")
    parser.add_argument("--rule-capture",action="store_true",help="Persist observed top-book/mark history; no strategy activation")
    parser.add_argument("--extended-context",action="store_true",help="Capture completed OI/ratio 5m context with actual receipts; no strategy activation")
    args=parser.parse_args()
    asyncio.run(ReferenceCollector(args.state_dir,wake_socket=args.wake_socket,rule_capture=args.rule_capture,extended_context=args.extended_context).run())


if __name__=="__main__": main()
