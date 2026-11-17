"""CROWD live executor (Binance USD-M futures, one-way mode, isolated margin). Standard library only.

Follows the paper recorder's decisions (STATE_PAPER/decisions.jsonl, read-only), leg A by default:
  target weight per coin = CROWD_MA200 / 3 (x DVT multiplier from STATE_PAPER/legs/legs.json for leg B) x SCALE;
  target qty = weight x equity_of_the_day / decision close, rounded to the lot step (0 when below min notional or when rounding more than
  doubles the size).
Execution per day D (decision at 00:00 UTC):
  D .. D+60 min : post-only (GTX) limit at the decision close (or better: buy min(P, bid), sell max(P, ask)); a sign flip first closes with
                  reduceOnly, then opens. Re-posted if expired; at most MAX_LIMIT limit orders per coin per day.
  first run >= D+60 min : cancel the limit, MARKET for the rest (at most MAX_MARKET), then the disaster stop.
  disaster stop : exchange-side STOP_MARKET closePosition (Algo Service, MARK_PRICE) at decision close -/+ 4 x sigma(60 daily returns);
                  a stopped coin stays flat until the next decision.
  while a limit rests and the coin has no stop: countdownCancelAll dead-man switch (DEAD_MAN_MS), off at settle.
  every run after settle: a position closed outside the executor is reported from userTrades / the stop's algo record (STOP, Binance app,
                  liquidation or unknown) and the coin stays flat; an open position whose exchange stop vanished gets it back.
  outside the window the executor never trades except: kill-switch (equity <= peak x (1 - KILL_DD) or STATE/KILL file) -> flatten,
  cancel everything, stay flat; missing decisions by D+2h -> flatten (fail closed).
Legs (CROWD_LIVE_LEG): A, B (A x DVT), F (A only when |z24| >= 0.75, CROWD-F1), or C, D, E (A x the leg's per-coin multiplier from STATE_PAPER/ext/ext.json).
Modes (CROWD_LIVE_MODE): dry (default; public data, simulated fills / fees / funding / stops and marked equity, no keys), testnet, live. live requires CROWD_LIVE_CONFIRM=I_ACCEPT_REAL_ORDERS
and CODE_DIR/live_allowed.json {"allow_live_orders": true}, written by the installer only from config/pipeline_freeze.json.
Usage: python3 crowd_live.py --state DIR --paper-state DIR [--now-ms MS]
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from pathlib import Path

SYMBOLS = ("BTC", "ETH", "SOL")
H = 3_600_000
DAY = 24 * H
BASES = dict(live="https://fapi.binance.com", demo="https://demo-fapi.binance.com", testnet="https://testnet.binancefuture.com",
             dry="https://fapi.binance.com")
MAX_LIMIT, MAX_MARKET = 4, 2
STOP_SIGMA, SIGMA_DAYS = 4.0, 60
FALLBACK_STOP = 0.15  # stop distance when sigma is missing (4 sigma is ~9-13 %); far inside the 2x isolated liquidation distance
ONE_X_BUFFER = 0.97  # at CROWD_LIVE_LEVERAGE=1 the position is sized to 97 % of the capital (fee and price drift room)
MAX_WEIGHT, MAX_PRICE_GAP = 1.0, 0.20  # plan sanity: per-coin |weight| and decision close vs current mark
LEVERAGE = 2  # exchange setting only; exposure is set by the target weights (sum |w| <= 1 x SCALE)
THROUGH, MAKER_FEE, TAKER_FEE = 1e-4, 0.00018, 0.00045  # dry-mode fills: research limit-fill rule; real USD-M fees with BNB (2026-10-18)
F1_THRESHOLD = 0.75  # leg F (CROWD-F1): trade only when |z24| >= 0.75, as tools/crowd_paper_legs.py
DEAD_MAN_MS = 20 * 60_000  # countdownCancelAll while a limit rests; runs every 5 min in the order hour refresh it
STOP_RETRIES = 100  # stop placement retries (one per run; runs every 15 min outside the order hour since 2026-11-17)
APP_PREFIXES = ("ios", "android", "web", "electron", "mac", "win", "app")  # clientOrderId prefixes of orders from the Binance apps


class ApiError(Exception):
    def __init__(self, status, code, msg):
        super().__init__(f"{status} {code} {msg}")
        self.status, self.code, self.msg = status, code, msg


def iso(ms):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ms / 1000))


def atomic_write(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def dq(x):
    return Decimal(str(x))


def round_step(x, step, mode=ROUND_HALF_UP):
    s = dq(step)
    return float((dq(x) / s).to_integral_value(rounding=mode) * s)


class Binance:
    """Thin REST client. Signed calls need keys; every response is JSON."""

    def __init__(self, base, key=None, secret=None):
        self.base, self.key, self.secret, self.offset = base, key, secret, 0
        self.leverage = LEVERAGE  # exchange setting; main() sets it from CROWD_LIVE_LEVERAGE

    def _request(self, method, path, params, signed):
        params = dict(params or {})
        if signed:
            params["timestamp"] = int(time.time() * 1000) + self.offset
            params["recvWindow"] = 5000
        qs = urllib.parse.urlencode(params)
        if signed:
            qs += "&signature=" + hmac.new(self.secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
        return urllib.request.Request(self.base + path + ("?" + qs if qs else ""), method=method,
                                      headers={"User-Agent": "tradebotu-crowd-live", **({"X-MBX-APIKEY": self.key} if signed else {})})

    def _call(self, method, path, params=None, signed=False):
        tries = 2 if method == "GET" else 1  # a network blip on a read is retried once (freshly signed); orders are never resent
        for i in range(tries):
            try:
                with urllib.request.urlopen(self._request(method, path, params, signed), timeout=20) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as e:
                try:
                    b = json.loads(e.read())
                except Exception:
                    b = {}
                raise ApiError(e.code, b.get("code"), b.get("msg")) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if i + 1 == tries:
                    raise
                time.sleep(2)

    def sync_time(self):
        self.offset = int(self._call("GET", "/fapi/v1/time")["serverTime"]) - int(time.time() * 1000)

    def filters(self):
        out = {}
        for x in self._call("GET", "/fapi/v1/exchangeInfo")["symbols"]:
            if x["symbol"] in {f"{s}USDT" for s in SYMBOLS}:
                f = {k["filterType"]: k for k in x["filters"]}
                out[x["symbol"][:-4]] = dict(step=float(f["LOT_SIZE"]["stepSize"]), min_qty=float(f["LOT_SIZE"]["minQty"]),
                                             mkt_step=float(f["MARKET_LOT_SIZE"]["stepSize"]), tick=float(f["PRICE_FILTER"]["tickSize"]),
                                             min_notional=float(f["MIN_NOTIONAL"]["notional"]))
        return out

    def book(self, s):
        b = self._call("GET", "/fapi/v1/ticker/bookTicker", dict(symbol=f"{s}USDT"))
        return float(b["bidPrice"]), float(b["askPrice"])

    def mark(self, s):
        return float(self._call("GET", "/fapi/v1/premiumIndex", dict(symbol=f"{s}USDT"))["markPrice"])

    def equity(self):
        return float(self._call("GET", "/fapi/v2/account", signed=True)["totalMarginBalance"])

    def position(self, s):
        rows = self._call("GET", "/fapi/v2/positionRisk", dict(symbol=f"{s}USDT"), signed=True)
        return sum(float(r["positionAmt"]) for r in rows)

    def entry_price(self, s):
        rows = self._call("GET", "/fapi/v2/positionRisk", dict(symbol=f"{s}USDT"), signed=True)
        return next((float(r["entryPrice"]) for r in rows if float(r["positionAmt"])), None)

    def income(self, start, end):
        """{incomeType: sum} over [start, end) for the three coins (REALIZED_PNL, COMMISSION, FUNDING_FEE, ...); None when unavailable."""
        out = {}
        rows = self._call("GET", "/fapi/v1/income", dict(startTime=start, endTime=end - 1, limit=1000), signed=True)
        for r in rows or []:
            if r.get("symbol", "")[:-4] in SYMBOLS:
                out[r["incomeType"]] = out.get(r["incomeType"], 0.0) + float(r["income"])
        return out

    def one_way(self):
        return not self._call("GET", "/fapi/v1/positionSide/dual", signed=True)["dualSidePosition"]

    def setup(self, s):
        try:
            self._call("POST", "/fapi/v1/marginType", dict(symbol=f"{s}USDT", marginType="ISOLATED"), signed=True)
        except ApiError as e:
            # already isolated / cannot change while a position is open / Multi-Assets mode allows cross only (2026-11-16 live account)
            if e.code not in (-4046, -4048, -4168):
                raise
        self._call("POST", "/fapi/v1/leverage", dict(symbol=f"{s}USDT", leverage=self.leverage), signed=True)

    def order(self, s, side, qty, kind, cid, price=None, reduce_only=False):
        p = dict(symbol=f"{s}USDT", side=side, type=kind, quantity=f"{qty:.8f}".rstrip("0").rstrip("."), newClientOrderId=cid)
        if kind == "LIMIT":
            p.update(timeInForce="GTX", price=f"{price:.8f}".rstrip("0").rstrip("."))
        if reduce_only:
            p["reduceOnly"] = "true"
        return self._call("POST", "/fapi/v1/order", p, signed=True)

    def get_order(self, s, cid):
        try:
            return self._call("GET", "/fapi/v1/order", dict(symbol=f"{s}USDT", origClientOrderId=cid), signed=True)
        except ApiError as e:
            if e.code == -2013:  # order does not exist
                return None
            raise

    def cancel(self, s, cid):
        try:
            return self._call("DELETE", "/fapi/v1/order", dict(symbol=f"{s}USDT", origClientOrderId=cid), signed=True)
        except ApiError as e:
            if e.code in (-2011, -2013):  # already gone
                return None
            raise

    def cancel_all(self, s):
        """Both cancels are always attempted (a failure of the first must not leave the stops); the first error is raised afterwards."""
        err = None
        for path in ("/fapi/v1/allOpenOrders", "/fapi/v1/algoOpenOrders"):
            try:
                self._call("DELETE", path, dict(symbol=f"{s}USDT"), signed=True)
            except ApiError as e:
                if e.code not in (-2011, -2013):  # nothing to cancel
                    err = err or e
            except Exception as e:  # network
                err = err or e
        if err:
            raise err

    def stops(self, s):
        return [x for x in self._call("GET", "/fapi/v1/openAlgoOrders", dict(symbol=f"{s}USDT"), signed=True) or []
                if str(x.get("clientAlgoId", "")).startswith("cs")]

    def place_stop(self, s, side, trigger, cid):
        return self._call("POST", "/fapi/v1/algoOrder", dict(symbol=f"{s}USDT", side=side, algoType="CONDITIONAL", type="STOP_MARKET",
                                                              triggerPrice=f"{trigger:.8f}".rstrip("0").rstrip("."), closePosition="true",
                                                              workingType="MARK_PRICE", clientAlgoId=cid), signed=True)

    def cancel_stop(self, s, cid):
        try:
            self._call("DELETE", "/fapi/v1/algoOrder", dict(symbol=f"{s}USDT", clientAlgoId=cid), signed=True)
        except ApiError as e:
            if e.code not in (-2011, -2013):
                raise

    # ---- reporting and safety extras (2026-11-17); none of them places an order
    def algo_status(self, s, cid):
        """The stop's algo order record (algoStatus, triggerTime, actualOrderId, ...), None when unknown. Checked on the live account
        2026-11-17: a stop removed by Binance after a manual close reads algoStatus EXPIRED, triggerTime 0, actualOrderId ''."""
        try:
            return self._call("GET", "/fapi/v1/algoOrder", dict(clientAlgoId=cid), signed=True)
        except ApiError as e:
            if e.code in (-2011, -2013):
                return None
            raise

    def trades(self, s, start):
        """Own fills on the symbol since start (userTrades: price, qty, side, realizedPnl, commission, orderId)."""
        return self._call("GET", "/fapi/v1/userTrades", dict(symbol=f"{s}USDT", startTime=start, limit=100), signed=True) or []

    def order_cid(self, s, order_id):
        """clientOrderId of an order: ours start with c (cl / cm / cx / ck), the Binance app's with ios_ / android_ / web_,
        exchange liquidations with autoclose- / adl_autoclose."""
        return self._call("GET", "/fapi/v1/order", dict(symbol=f"{s}USDT", orderId=order_id), signed=True).get("clientOrderId", "")

    def countdown(self, s, ms):
        """Dead-man switch: Binance cancels the symbol's open (non-algo) orders when not refreshed within ms; 0 disarms it."""
        self._call("POST", "/fapi/v1/countdownCancelAll", dict(symbol=f"{s}USDT", countdownTime=int(ms)), signed=True)

    def fee_info(self, s):
        c = self._call("GET", "/fapi/v1/commissionRate", dict(symbol=f"{s}USDT"), signed=True)
        burn = self._call("GET", "/fapi/v1/feeBurn", signed=True).get("feeBurn")
        bnb = sum(float(a["walletBalance"]) for a in self._call("GET", "/fapi/v2/account", signed=True)["assets"] if a["asset"] == "BNB")
        return dict(maker=float(c["makerCommissionRate"]), taker=float(c["takerCommissionRate"]), bnb_fee_burn=burn, bnb_balance=bnb)


class DryBinance(Binance):
    """Simulated account on public Binance data (STATE/dry_account.json), close to what the paper legs assume (2026-10-23 audit U3):
    LIMIT (post-only) fills at its price only when 1m bars after placement trade through it by THROUGH; MARKET fills at the book; fees
    MAKER_FEE / TAKER_FEE; funding settled on the open position; exchange stops trigger when a 1m bar reaches the trigger and close at it;
    equity = wallet + unrealised PnL at the mark. Public-data calls (klines_1m, funding_rates, book, mark) are methods so tests replace them."""

    def __init__(self, base, path, equity, now_ms):
        super().__init__(base)
        self.path, self.now = path, now_ms
        a = json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(equity=equity, pos={}, orders={}, stops={})
        new = "last_tick" not in a
        a.setdefault("wallet", a.get("equity", equity))  # v1 accounts (instant fills, no PnL) carry over their balance
        for k, v in (("entry", {}), ("fills", []), ("last_tick", now_ms), ("schema", "dry_account_v2")):
            a.setdefault(k, v)
        self.acct = a
        if new:  # the simulation clock must be on disk before the next run, or every run restarts it at 'now'
            self._save()

    def _save(self):
        atomic_write(self.path, json.dumps(self.acct, indent=1))

    # ---- public data (network)
    def klines_1m(self, s, start, end):
        out, t = [], start
        while t < end:
            rows = self._call("GET", "/fapi/v1/klines", dict(symbol=f"{s}USDT", interval="1m", startTime=t, endTime=end - 1, limit=1000))
            if not rows:
                break
            out += [(int(r[0]), float(r[2]), float(r[3])) for r in rows]
            t = int(rows[-1][0]) + 60_000
        return out

    def funding_rates(self, s, start, end):
        rows = self._call("GET", "/fapi/v1/fundingRate", dict(symbol=f"{s}USDT", startTime=start, endTime=end, limit=1000))
        return [(int(r["fundingTime"]), float(r["fundingRate"]), float(r.get("markPrice") or 0) or self.mark(s)) for r in rows]

    # ---- accounting
    def _fill(self, s, side, qty, px, fee_rate, kind, cid):
        a = self.acct
        q = qty if side == "BUY" else -qty
        pos, entry = a["pos"].get(s, 0.0), a["entry"].get(s) or px
        if pos and (pos > 0) != (q > 0):  # reducing (or flipping): realise PnL on the closed part
            closed = min(abs(q), abs(pos))
            a["wallet"] += closed * (px - entry) * (1 if pos > 0 else -1)
        new = round(pos + q, 8)
        if new == 0:
            a["entry"].pop(s, None)
        elif pos == 0 or (pos > 0) != (new > 0):
            a["entry"][s] = px
        elif (pos > 0) == (q > 0):
            a["entry"][s] = (abs(pos) * entry + abs(q) * px) / abs(new)
        a["pos"][s] = new
        fee = qty * px * fee_rate
        a["wallet"] -= fee
        a["fills"].append(dict(at=iso(self.now), symbol=s, side=side, qty=qty, price=px, fee=round(fee, 6), kind=kind, cid=cid))

    def sync_time(self):
        """Advance the simulation from the last run to now: funding, resting limit fills, stop triggers."""
        a, t0, t1 = self.acct, int(self.acct["last_tick"]), self.now
        if t1 <= t0:
            self._save()
            return
        for s in SYMBOLS:
            if a["pos"].get(s):
                for ft, rate, mk in self.funding_rates(s, t0 + 1, t1):
                    a["wallet"] -= a["pos"][s] * rate * mk
            live = [(cid, o) for cid, o in a["orders"].items() if o.get("symbol") == s and o["status"] == "NEW"]
            stops = [cid for cid, x in a["stops"].items() if x["symbol"] == s]
            if not live and not (stops and a["pos"].get(s)):
                continue
            for ot, hi, lo in self.klines_1m(s, t0, t1):
                for cid, o in live:
                    if o["status"] == "NEW" and ot >= o["placed"] and \
                            (lo < o["price"] * (1 - THROUGH) if o["side"] == "BUY" else hi > o["price"] * (1 + THROUGH)):
                        o["status"], o["executedQty"] = "FILLED", str(o["qty"])
                        self._fill(s, o["side"], o["qty"], o["price"], MAKER_FEE, "LIMIT", cid)
                pos = a["pos"].get(s, 0.0)
                for cid, x in list(a["stops"].items()):
                    if x["symbol"] != s or ot < x.get("placed", 0) or not pos:
                        continue
                    if (x["side"] == "SELL" and pos > 0 and lo <= x["triggerPrice"]) or (x["side"] == "BUY" and pos < 0 and hi >= x["triggerPrice"]):
                        self._fill(s, "SELL" if pos > 0 else "BUY", abs(pos), x["triggerPrice"], TAKER_FEE, "STOP", cid)
                        a["stops"].pop(cid)
                        a.setdefault("fired", {})[cid] = ot
                        pos = 0.0
        a["last_tick"] = t1
        self._save()

    def equity(self):
        a = self.acct
        return a["wallet"] + sum(q * (self.mark(s) - (a["entry"].get(s) or self.mark(s))) for s, q in a["pos"].items() if q)

    def position(self, s):
        return self.acct["pos"].get(s, 0.0)

    def entry_price(self, s):
        return self.acct["entry"].get(s) if self.acct["pos"].get(s) else None

    def income(self, start, end):
        fees = sum(f["fee"] for f in self.acct["fills"] if iso(start) <= f["at"] < iso(end))
        return {"COMMISSION": -fees}  # dry fills keep no realised-PnL log: the summary uses the equity change

    def one_way(self):
        return True

    def setup(self, s):
        pass

    def order(self, s, side, qty, kind, cid, price=None, reduce_only=False):
        if kind == "MARKET":
            bid, ask = self.book(s)
            self._fill(s, side, qty, ask if side == "BUY" else bid, TAKER_FEE, kind, cid)
            self.acct["orders"][cid] = dict(symbol=s, side=side, qty=qty, price=None, status="FILLED", executedQty=str(qty), type=kind, placed=self.now)
        else:
            self.acct["orders"][cid] = dict(symbol=s, side=side, qty=qty, price=price, status="NEW", executedQty="0", type=kind, placed=self.now,
                                            reduce_only=reduce_only)
        self._save()
        return dict(clientOrderId=cid, status=self.acct["orders"][cid]["status"])

    def get_order(self, s, cid):
        return self.acct["orders"].get(cid)

    def cancel(self, s, cid):
        o = self.acct["orders"].get(cid)
        if o and o["status"] == "NEW":
            o["status"] = "CANCELED"
            self._save()

    def cancel_all(self, s):
        for o in self.acct["orders"].values():
            if o.get("symbol") == s and o["status"] == "NEW":
                o["status"] = "CANCELED"
        self.acct["stops"] = {k: v for k, v in self.acct["stops"].items() if v["symbol"] != s}
        self._save()

    def stops(self, s):
        return [dict(clientAlgoId=k, **v) for k, v in self.acct["stops"].items() if v["symbol"] == s]

    def place_stop(self, s, side, trigger, cid):
        self.acct["stops"][cid] = dict(symbol=s, side=side, triggerPrice=trigger, placed=self.now)
        self._save()

    def cancel_stop(self, s, cid):
        self.acct["stops"].pop(cid, None)
        self._save()

    def algo_status(self, s, cid):
        t = self.acct.get("fired", {}).get(cid)
        if t is not None:
            return dict(clientAlgoId=cid, algoStatus="FINISHED", triggerTime=t, actualOrderId=f"dry-{cid}")
        return dict(clientAlgoId=cid, algoStatus="NEW", triggerTime=0, actualOrderId="") if cid in self.acct["stops"] else None

    def trades(self, s, start):
        return [dict(symbol=f"{s}USDT", side=f["side"], price=str(f["price"]), qty=str(f["qty"]), realizedPnl="0", commission=str(f["fee"]),
                     orderId=f["cid"], clientOrderId=f["cid"], time=f["at"]) for f in self.acct["fills"] if f["symbol"] == s and f["at"] >= iso(start)]

    def order_cid(self, s, order_id):
        return str(order_id)

    def countdown(self, s, ms):
        pass

    def fee_info(self, s):
        return dict(maker=MAKER_FEE, taker=TAKER_FEE, bnb_fee_burn=None, bnb_balance=0.0)


def telegram(text):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return None
    data = urllib.parse.urlencode(dict(chat_id=chat, text=text, disable_web_page_preview="true")).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage", data=data), timeout=20) as r:
            return bool(json.loads(r.read()).get("ok"))
    except Exception:
        return False


def sigma(paper, s, t):
    """Std of the last SIGMA_DAYS daily close-to-close returns up to the decision close at t (paper store, 1h klines keyed by open time)."""
    p = paper / f"store_{s}.json"
    if not p.exists():
        return None
    k = json.loads(p.read_text(encoding="utf-8"))["kline"]
    c = [k.get(str(t - H - i * DAY)) for i in range(SIGMA_DAYS + 1)][::-1]
    r = [b / a - 1 for a, b in zip(c, c[1:]) if a and b]
    if len(r) < SIGMA_DAYS // 2:
        return None
    m = sum(r) / len(r)
    return math.sqrt(sum((x - m) ** 2 for x in r) / (len(r) - 1))


def decisions_for(paper, day_ms):
    p = paper / "decisions.jsonl"
    if not p.exists():
        return {}
    day = iso(day_ms)
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d["time"] == day:
                out[d["symbol"]] = d
    return out if len(out) == len(SYMBOLS) else {}


def dvt_mult(paper, day_ms):
    p = paper / "legs" / "legs.json"
    if not p.exists():
        return None
    for d in json.loads(p.read_text(encoding="utf-8")).get("days", []):
        if d["time"] == iso(day_ms):
            return float(d["dvt_mult"])
    return None


def ext_mult(paper, day_ms, leg):
    """{coin: multiplier of leg C / D / E} for the day from the extended paper legs, None until that day is written."""
    p = paper / "ext" / "ext.json"
    if not p.exists():
        return None
    for d in json.loads(p.read_text(encoding="utf-8")).get("days", []):
        if d["time"] == iso(day_ms):
            return {s: float(m[leg]) for s, m in d["mult"].items()}
    return None


class Executor:
    def __init__(self, ex, state_dir, paper_dir, cfg, now_ms):
        self.ex, self.dir, self.paper, self.cfg, self.now = ex, state_dir, paper_dir, cfg, now_ms
        p = state_dir / "state.json"
        self.st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else dict(day=None, peak=None, killed=False, coins={}, notes=[])
        self.msgs, self.events = [], []

    def save(self):
        atomic_write(self.dir / "state.json", json.dumps(self.st, indent=1))

    def event(self, **kw):
        kw["at"] = iso(self.now)
        self.events.append(kw)
        with (self.dir / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(kw) + "\n")

    def say(self, text):
        self.msgs.append(text)

    def flatten(self, why):
        """Closes every coin; an error on one coin (cancel or close) never stops the others. True when every coin was handled."""
        failed = []
        for s in SYMBOLS:
            try:
                self.ex.cancel_all(s)
            except Exception as e:  # the position is still closed below; a leftover closePosition stop cannot open anything
                self.event(kind="FLATTEN_CANCEL_ERROR", symbol=s, error=str(e))
            try:
                pos = self.ex.position(s)
                if pos:
                    cid = f"ck{self.now // 1000}{s}"
                    self.ex.order(s, "SELL" if pos > 0 else "BUY", abs(pos), "MARKET", cid, reduce_only=True)
                    self.event(kind="FLATTEN", symbol=s, qty=-pos, why=why, cid=cid)
            except Exception as e:
                failed.append(s)
                self.event(kind="FLATTEN_ERROR", symbol=s, error=str(e))
        if failed:
            self.say(f"UYARI {'/'.join(failed)} kapatilamadi ({why}); bir sonraki calismada yeniden denenecek")
        else:
            self.say(f"Tum pozisyonlar kapatildi: {why}")
        return not failed

    def new_day(self, day, dec, equity):
        f = self.filters
        mult = 1.0
        if self.cfg["leg"] in ("B", "G"):
            mult = dvt_mult(self.paper, day)
            if mult is None:
                return False
        coin_mult = None
        if self.cfg["leg"] in ("C", "D", "E"):
            coin_mult = ext_mult(self.paper, day, self.cfg["leg"])
            if coin_mult is None:
                return False
        bad = []  # a corrupt decision row must not size an order: signal in [-1, 1], weight <= MAX_WEIGHT, price near the mark
        for s in SYMBOLS:
            try:
                sig, P0, mk = float(dec[s]["CROWD_MA200"]), float(dec[s]["close_at_decision_time"]), self.ex.mark(s)
            except (KeyError, TypeError, ValueError):
                bad.append(f"{s} eksik / bozuk alan")
                continue
            w0 = sig / 3 * mult * (coin_mult[s] if coin_mult else 1.0) * self.cfg["scale"]
            if not abs(sig) <= 1.0 or not abs(w0) <= MAX_WEIGHT:
                bad.append(f"{s} sinyal {sig:g} agirlik {w0:g}")
            elif self.cfg["mode"] not in ("testnet", "demo") and not (P0 > 0 and abs(P0 / mk - 1) <= MAX_PRICE_GAP):
                bad.append(f"{s} karar fiyati {P0:g} guncel fiyat {mk:g}")
        if bad:
            if self.st.get("rejected_day") != day:
                self.st["rejected_day"] = day
                self.event(kind="PLAN_REJECTED", day=iso(day), reasons=bad)
                self.say(f"UYARI {iso(day)[:10]} karari reddedildi ({'; '.join(bad)}); emir yok, 02:00'den sonra acik pozisyon kapatilir")
            return False
        eq = min(equity, self.cfg["equity_cap"]) if self.cfg["equity_cap"] else equity
        coins, lines, small = {}, [], []
        for s in SYMBOLS:
            d = dec[s]
            if s not in self.cfg.get("symbols", SYMBOLS):  # CROWD_LIVE_SYMBOLS: coins this account does not trade stay flat, no message
                coins[s] = dict(P=float(d["close_at_decision_time"]), w=0.0, target=0.0, why="NOT_TRADED", sigma=None, phase="LIMIT", n_limit=0,
                                n_market=0, cid=None, stop_cid=None, stopped=False, alerted=False, start_pos=self.ex.position(s))
                continue
            P = float(d["close_at_decision_time"]) if self.cfg["mode"] not in ("testnet", "demo") else self.ex.mark(s)  # demo prices differ
            w = d["CROWD_MA200"] / 3 * mult * (coin_mult[s] if coin_mult else 1.0) * self.cfg["scale"]
            if self.cfg["leg"] in ("F", "G") and abs(float(d.get("z24") or 0.0)) < F1_THRESHOLD:
                w = 0.0
            notional = w * eq
            if self.cfg.get("leverage", LEVERAGE) <= 1:  # 1x (no leverage, 2026-11-16): the margin must cover the whole position and the fee,
                notional *= ONE_X_BUFFER              # so size 3 % under the capital and round the lot down, never up
                q = round_step(notional / P, f[s]["step"], ROUND_FLOOR if notional > 0 else ROUND_CEILING) if notional else 0.0
            else:
                q = round_step(notional / P, f[s]["step"]) if notional else 0.0
            why = "BELOW_ONE_LOT" if notional and not q else None
            if q and (abs(q) * P < f[s]["min_notional"] or abs(q) < f[s]["min_qty"]):
                q, why = 0.0, "MIN_NOTIONAL"
            if q and abs(q) * P > 2 * abs(notional):
                q, why = 0.0, "ROUNDING_TOO_COARSE"
            sg = sigma(self.paper, s, day)
            coins[s] = dict(P=P, w=w, target=q, why=why, sigma=sg, phase="LIMIT", n_limit=0, n_market=0, cid=None, stop_cid=None,
                            stopped=False, alerted=False, start_pos=self.ex.position(s))
            z = float(d.get("z24") or 0.0)
            if q:
                lines.append(f"{s}: {'LONG' if q > 0 else 'SHORT'} {abs(q):g} hedef (~{abs(q) * P:.2f}$) | z24 {z:+.2f}")
            elif not w and self.cfg["leg"] in ("F", "G"):
                lines.append(f"{s}: sinyal yok (|z24| {abs(z):.2f} < {F1_THRESHOLD}), pozisyon yok")
            elif not w:
                lines.append(f"{s}: pozisyon yok")
            else:
                small.append(s)
        if small:
            lines.append(f"{'/'.join(small)}: bu sermayede emir yok (borsa minimum tutari)")
        summary = self.day_summary(day, equity)
        self.st.update(day=day, equity_day=eq, equity_open=equity, coins=coins)
        self.event(kind="PLAN", day=iso(day), equity=eq, mult=mult, coins={s: dict(target=c["target"], w=c["w"], why=c["why"]) for s, c in coins.items()})
        self.say("\n".join(summary + [f"Bugun ({iso(day)[:10]}), sermaye {eq:.2f}$" + (f" | DVT x{mult:.2f}" if self.cfg["leg"] in ("B", "G") else "") + ":"] + lines))
        return True

    def day_summary(self, day, equity):
        """Lines on the previous day: equity change, realised PnL / fees / funding from the exchange's income log, drawdown from the peak."""
        prev, prev_eq = self.st.get("day"), self.st.get("equity_open")
        if prev is None or not prev_eq:
            return [f"Baslangic bakiyesi {equity:.2f}$"]
        ch = equity - prev_eq
        peak = self.st.get("peak") or equity
        out = [f"Dun ({iso(prev)[:10]}): {ch:+.2f}$ ({ch / prev_eq * 100:+.2f}%) | bakiye {equity:.2f}$ | tepeden {(equity / peak - 1) * 100:.1f}%"]
        try:
            inc = self.ex.income(prev, day)
        except Exception:
            inc = None
        if inc:
            out.append("  " + " | ".join(f"{lbl} {inc.get(k, 0.0):+.2f}$" for k, lbl in (("REALIZED_PNL", "kar/zarar"), ("COMMISSION", "ucret"),
                                                                                       ("FUNDING_FEE", "fonlama")) if k in inc))
        return out

    def order_status(self, s, c):
        if not c["cid"]:
            return None
        o = self.ex.get_order(s, c["cid"])
        return None if o is None else o.get("status")

    def dead_man(self, s, c, arm):
        """countdownCancelAll while a limit order rests: if the executor stops running, Binance cancels the resting order instead of
        letting it fill unwatched (the exchange stop is only placed at settle). Armed only when this account has no open stop on the
        coin, so a cancel-all can never touch a protective stop; disarmed before the stop is placed. Failures are alerts, never blocking."""
        if arm and not c.get("dms"):
            try:
                if self.ex.stops(s):
                    return
            except Exception:
                return
        if not arm and not c.get("dms"):
            return
        try:
            self.ex.countdown(s, DEAD_MAN_MS if arm else 0)
            c["dms"] = arm
        except Exception as e:
            self.event(kind="DEAD_MAN_ERROR", symbol=s, arm=arm, error=str(e))
            if not arm:
                self.say(f"{s}: UYARI olu adam sayaci kapatilamadi ({e}); acik emir yok, stop yeniden kontrol edilecek")

    def step_limit(self, s, c):
        f = self.filters[s]
        st = self.order_status(s, c)
        if st in ("NEW", "PARTIALLY_FILLED"):
            self.dead_man(s, c, True)  # heartbeat: the countdown is refreshed on every run while the order rests
            return
        pos = self.ex.position(s)
        delta = round_step(c["target"] - pos, f["step"])
        if abs(delta) < f["step"] / 2:
            return self.settle(s, c)
        if c["n_limit"] >= MAX_LIMIT:
            return
        reduce = pos != 0 and (c["target"] == 0 or (c["target"] > 0) != (pos > 0) or abs(c["target"]) < abs(pos))
        qty = abs(pos) if (pos != 0 and c["target"] != 0 and (c["target"] > 0) != (pos > 0)) else abs(delta)  # flip: close first
        side = "BUY" if delta > 0 else "SELL"
        if not reduce and qty * c["P"] < f["min_notional"]:
            self.event(kind="SKIP_MIN_NOTIONAL", symbol=s, qty=qty)
            return self.settle(s, c)
        bid, ask = self.ex.book(s)
        px = round_step(min(c["P"], bid), f["tick"], ROUND_FLOOR) if side == "BUY" else round_step(max(c["P"], ask), f["tick"], ROUND_CEILING)
        c["n_limit"] += 1
        c["cid"] = f"cl{iso(self.st['day'])[5:10].replace('-', '')}{s}{c['n_limit']}"
        self.save()  # the client id is durable before the request
        try:
            self.ex.order(s, side, qty, "LIMIT", c["cid"], price=px, reduce_only=reduce)
            self.event(kind="LIMIT", symbol=s, side=side, qty=qty, price=px, reduce_only=reduce, cid=c["cid"])
            self.dead_man(s, c, True)
        except ApiError as e:
            self.event(kind="LIMIT_REJECTED", symbol=s, cid=c["cid"], error=str(e))

    def step_fallback(self, s, c):
        f = self.filters[s]
        if c["cid"]:
            self.ex.cancel(s, c["cid"])
        pos = self.ex.position(s)
        delta = round_step(c["target"] - pos, f["mkt_step"])
        if abs(delta) >= f["mkt_step"] / 2 and c["n_market"] < MAX_MARKET:
            reduce = pos != 0 and abs(c["target"]) < abs(pos) and (c["target"] == 0 or (c["target"] > 0) == (pos > 0))
            if reduce or abs(delta) * c["P"] >= f["min_notional"]:
                c["n_market"] += 1
                cid = f"cm{iso(self.st['day'])[5:10].replace('-', '')}{s}{c['n_market']}"
                self.save()
                try:
                    self.ex.order(s, "BUY" if delta > 0 else "SELL", abs(delta), "MARKET", cid, reduce_only=reduce)
                    self.event(kind="MARKET", symbol=s, qty=delta, reduce_only=reduce, cid=cid)
                    self.say(f"{s}: limit 60 dk icinde dolmadi, piyasa emri {delta:+g}")
                except ApiError as e:
                    self.event(kind="MARKET_REJECTED", symbol=s, cid=cid, error=str(e))
                    self.say(f"{s}: piyasa emri reddedildi: {e}")
                    return
        self.settle(s, c)

    def settle(self, s, c):
        c["phase"], c["cid"] = "SETTLED", None
        self.dead_man(s, c, False)  # off before the stop exists
        self.place_stop(s, c)
        c["held"] = 0.0 if c["stopped"] else self.ex.position(s)
        c["settled_at"] = self.now
        self.event(kind="SETTLED", symbol=s, position=c["held"], target=c["target"])
        self.say_position(s, c)
        if abs(c["held"] - c["target"]) >= self.filters[s]["step"] / 2:
            self.say(f"{s}: hedef {c['target']:+g}, tutulan {c['held']:+g}" + (f" ({c['why']})" if c["why"] else ""))

    def say_position(self, s, c):
        """Entry / exit / flip / resize line once the day's orders are settled (fill price = exchange entry price; exits at about the mark)."""
        a, b = c.get("start_pos", 0.0) or 0.0, c["held"]
        side = lambda q: "LONG" if q > 0 else "SHORT"
        stop = f" | stop {c['stop_trigger']:g}" if c.get("stop_cid") and c.get("stop_trigger") else ""
        try:
            px = self.ex.entry_price(s) if b else self.ex.mark(s)
        except Exception:
            px = None
        at = f" @ {px:g}" if px else ""
        if not a and not b:
            return
        if not a:
            how = "piyasa emri" if c.get("n_market") else "limit, maker"
            self.say(f"GIRIS {s} {side(b)} {abs(b):g}{at} (~{abs(b) * (px or c['P']):.2f}$, {how}){stop}")
        elif not b:
            self.say(f"CIKIS {s} {side(a)} {abs(a):g} kapandi" + (f" ~{px:g}" if px else "") + " (sonuc yarinki ozette)")
        elif (a > 0) != (b > 0):
            self.say(f"CEVIRME {s} {side(a)} -> {side(b)} {abs(b):g}{at}{stop}")
        elif abs(a - b) >= self.filters[s]["step"] / 2:
            self.say(f"BOYUT {s} {side(b)} {abs(a):g} -> {abs(b):g}{stop}")
        else:
            self.say(f"DEVAM {s} {side(b)} {abs(b):g}{stop}")

    def place_stop(self, s, c):
        for x in self.ex.stops(s):
            self.ex.cancel_stop(s, x["clientAlgoId"])
        pos = self.ex.position(s)
        c["stop_cid"] = None
        if not pos:
            return
        c["sigma"] = c["sigma"] or sigma(self.paper, s, self.st["day"])  # the paper store may have caught up since the plan
        if c["sigma"]:
            k = STOP_SIGMA * c["sigma"]
        else:  # never hold a position without an exchange stop
            k = FALLBACK_STOP
            if not c.get("fallback_stop"):
                c["fallback_stop"] = True
                self.event(kind="STOP_FALLBACK", symbol=s, distance=k)
                self.say(f"{s}: UYARI sigma yok, felaket stopu yedek mesafeyle (%{k * 100:.0f}) konuyor")
        tick = self.filters[s]["tick"]
        trig = round_step(c["P"] * (1 - k), tick, ROUND_FLOOR) if pos > 0 else round_step(c["P"] * (1 + k), tick, ROUND_CEILING)
        mk = self.ex.mark(s)
        if (pos > 0 and mk <= trig) or (pos < 0 and mk >= trig):
            try:
                self.ex.order(s, "SELL" if pos > 0 else "BUY", abs(pos), "MARKET", f"cx{iso(self.st['day'])[5:10].replace('-', '')}{s}{c.get('n_stop', 0) + 1}",
                              reduce_only=True)
            except ApiError as e:  # still open and beyond the stop: alert, retried on every later run
                c["n_stop"] = c.get("n_stop", 0) + 1
                c["stop_error"] = str(e)
                self.event(kind="STOP_CLOSE_REJECTED", symbol=s, trigger=trig, mark=mk, error=str(e))
                self.say(f"{s}: UYARI fiyat stopun otesinde ama kapatma emri reddedildi ({e}); her calismada (15 dk) yeniden denenecek")
                return
            c["stopped"], c["stop_error"] = True, None
            self.event(kind="STOP_AT_PLACEMENT", symbol=s, trigger=trig, mark=mk)
            self.say(f"{s}: fiyat felaket stopunun otesinde, pozisyon kapatildi")
            return
        cid = f"cs{iso(self.st['day'])[5:10].replace('-', '')}{s}{c.get('n_stop', 0) + 1}"
        c["n_stop"] = c.get("n_stop", 0) + 1
        try:
            self.ex.place_stop(s, "SELL" if pos > 0 else "BUY", trig, cid)
        except ApiError as e:  # position stays open without a stop: alert, retried on every later run
            c["stop_error"] = str(e)
            self.event(kind="STOP_REJECTED", symbol=s, trigger=trig, error=str(e))
            self.say(f"{s}: UYARI felaket stopu konamadi ({e}); her calismada (15 dk) yeniden denenecek")
            return
        c["stop_cid"], c["stop_error"], c["stop_trigger"] = cid, None, trig
        self.event(kind="STOP", symbol=s, trigger=trig, sigma=c["sigma"], cid=cid)

    def closure(self, s, c):
        """Why a held position is gone (reporting only; the executor stays flat until the next decision whatever the answer).
        STOP only when the stop's algo record shows a trigger (triggerTime / actualOrderId); otherwise the closing fill's order id says
        who closed it (APP_PREFIXES = Binance app, autoclose / adl = exchange). Anything unclear is UNKNOWN, never STOP."""
        out = dict(kind="UNKNOWN")
        try:
            a = self.ex.algo_status(s, c["stop_cid"]) if c.get("stop_cid") else None
            if a and (int(a.get("triggerTime") or 0) > 0 or a.get("actualOrderId")):
                out["kind"] = "STOP"
        except Exception as e:
            out["algo_error"] = str(e)
        try:
            side = "BUY" if c["held"] < 0 else "SELL"
            fills = [t for t in self.ex.trades(s, c.get("settled_at") or self.st["day"]) if t.get("side") == side]
            if fills:
                q = sum(float(t["qty"]) for t in fills)
                out.update(px=sum(float(t["price"]) * float(t["qty"]) for t in fills) / q, pnl=sum(float(t.get("realizedPnl") or 0) for t in fills),
                           fee=sum(float(t.get("commission") or 0) for t in fills))
                cid = fills[-1].get("clientOrderId") or self.ex.order_cid(s, fills[-1]["orderId"])
                out["order"] = cid
                if out["kind"] != "STOP":
                    low = cid.lower()
                    app = next((p for p in APP_PREFIXES if low.startswith(p + "_")), None)
                    if app:
                        out.update(kind="MANUAL", app=app)
                    elif "autoclose" in low or low.startswith("adl"):
                        out["kind"] = "FORCED"
        except Exception as e:
            out["trades_error"] = str(e)
        return out

    def reconcile(self, s, c):
        if c.get("dms"):  # a dead-man countdown that failed to switch off at settle
            self.dead_man(s, c, False)
        pos = self.ex.position(s)
        f = self.filters[s]
        if c.get("stop_error") and pos and not c["stopped"] and c.get("n_stop", 0) < STOP_RETRIES:
            self.place_stop(s, c)
            if c.get("stop_error"):
                return
        held = c.get("held") or 0.0
        if not c["stopped"] and held and abs(pos) < f["step"] / 2:  # closed outside the executor: stop, Binance app, liquidation
            c["stopped"] = True
            try:  # a closePosition stop left with nothing to protect
                if c.get("stop_cid") and any(x["clientAlgoId"] == c["stop_cid"] for x in self.ex.stops(s)):
                    self.ex.cancel_stop(s, c["stop_cid"])
            except Exception as e:
                self.event(kind="STOP_CANCEL_ERROR", symbol=s, error=str(e))
            info = self.closure(s, c)
            self.event(kind={"STOP": "STOPPED", "MANUAL": "CLOSED_MANUAL", "FORCED": "CLOSED_FORCED"}.get(info["kind"], "CLOSED_UNKNOWN"),
                       symbol=s, **{k: v for k, v in info.items() if k != "kind"})
            res = ""
            if "px" in info:
                res = f" @ {info['px']:g} | kar/zarar {info['pnl']:+.2f}$ | ucret {-info['fee']:+.3f}$"
            text = {"STOP": f"STOP {s}: felaket stopu tetiklendi" + (res or (f" (~{c['stop_trigger']:g})" if c.get("stop_trigger") else "")),
                    "MANUAL": f"{s}: pozisyon elle kapatildi ({info.get('app')}){res}",
                    "FORCED": f"UYARI {s}: pozisyonu borsa zorla kapatti (tasfiye / ADL){res}"}.get(info["kind"], f"{s}: pozisyon kapandi, sebep belirlenemedi{res}")
            self.say(text + "; bir sonraki karara kadar duz")
            return
        if not c["stopped"] and held and abs(pos - held) < f["step"] / 2 and c.get("stop_cid") and not c.get("stop_error"):
            try:  # the position is open but its exchange stop is gone (cancelled by hand or by Binance): put it back
                present = any(x["clientAlgoId"] == c["stop_cid"] for x in self.ex.stops(s))
            except Exception as e:  # unknown: checked again on the next run
                self.event(kind="STOP_CHECK_ERROR", symbol=s, error=str(e))
                present = True
            if not present:
                self.event(kind="STOP_MISSING", symbol=s, cid=c["stop_cid"])
                try:
                    self.place_stop(s, c)
                except Exception as e:  # network error: stop_error makes the retry branch above try again on every run
                    c["stop_error"] = str(e)
                    self.event(kind="STOP_REJECTED", symbol=s, error=str(e))
                if not c["stopped"]:
                    self.say(f"{s}: UYARI felaket stopu borsada yoktu, " + ("konamadi, her calismada (15 dk) denenecek" if c.get("stop_error")
                                                                             else f"yeniden kondu ({c['stop_trigger']:g})"))
        expected = 0.0 if c["stopped"] else c["held"]
        if abs(pos - expected) >= f["step"] / 2 and not c["alerted"]:
            c["alerted"] = True
            self.event(kind="MISMATCH", symbol=s, position=pos, expected=expected)
            self.say(f"{s}: UYARI borsadaki pozisyon {pos:+g} != beklenen {expected:+g} (otomatik islem yapilmadi)")

    def run(self):
        self.ex.sync_time()
        if not self.ex.one_way():
            raise SystemExit("hedge mode is not supported: switch the account to one-way mode")
        self.filters = self.ex.filters()
        equity = self.ex.equity()
        self.st["peak"] = max(self.st["peak"] or equity, equity)
        kill_file = (self.dir / "KILL").exists()
        if not self.st["killed"] and (kill_file or equity <= self.st["peak"] * (1 - self.cfg["kill_dd"])):
            self.st["killed"] = True
            self.save()
            self.flatten("KILL dosyasi" if kill_file else f"kill-switch: sermaye {equity:.2f}$ <= tepe {self.st['peak']:.2f}$ x {1 - self.cfg['kill_dd']:.2f}")
        if self.st["killed"]:
            for s in SYMBOLS:
                if self.ex.position(s):
                    self.flatten("kill-switch aktif, pozisyon bulundu")
                    break
            return self.finish(equity)
        day = self.now // DAY * DAY
        if self.st["day"] != day:
            dec = decisions_for(self.paper, day)
            if not dec or not self.new_day(day, dec, equity):
                if self.now >= day + 2 * H and any(self.ex.position(s) for s in SYMBOLS):
                    if self.flatten(f"{iso(day)[:10]} karari 02:00'ye kadar yok"):  # a failed close is retried on the next run
                        self.st["day"] = day
                        self.st["coins"] = {}
                return self.finish(equity)
            for s in self.cfg.get("symbols", SYMBOLS):
                try:
                    self.ex.setup(s)
                except ApiError as e:
                    self.event(kind="SETUP_ERROR", symbol=s, error=str(e))
        for s, c in self.st["coins"].items():
            if c["phase"] == "LIMIT" and self.now >= day + H:
                self.step_fallback(s, c)
            elif c["phase"] == "LIMIT":
                self.step_limit(s, c)
            elif c["phase"] == "SETTLED":
                self.reconcile(s, c)
        return self.finish(equity)

    def finish(self, equity):
        self.save()
        with (self.dir / "equity.jsonl").open("a", encoding="utf-8") as fh:  # per-run equity for the paper vs live report
            fh.write(json.dumps(dict(at=iso(self.now), equity=round(equity, 6), day=iso(self.st["day"]) if self.st["day"] is not None else None)) + "\n")
        status = dict(now=iso(self.now), mode=self.cfg["mode"], leg=self.cfg["leg"], equity=equity, peak=self.st["peak"], killed=self.st["killed"],
                      day=iso(self.st["day"]) if self.st["day"] is not None else None, coins=self.st["coins"], events=self.events)
        atomic_write(self.dir / "status.json", json.dumps(status, indent=1))
        if self.msgs and self.cfg["telegram"]:
            name = "CROWD-F1" if self.cfg["leg"] == "F" else f"CROWD bacak {self.cfg['leg']}"
            head = f"🔴 CANLI {name} (gercek para)" if self.cfg["mode"] == "live" else f"⚪ {self.cfg['mode'].upper()} {name} (gercek emir yok)"
            telegram(head + "\n" + "\n".join(self.msgs))
        return status


def config(code_dir, preflight=False):
    mode = os.environ.get("CROWD_LIVE_MODE", "dry")
    if mode not in BASES:
        raise SystemExit(f"unknown CROWD_LIVE_MODE {mode}")
    if mode == "live" and not preflight:  # preflight places no orders
        allowed = code_dir / "live_allowed.json"
        if os.environ.get("CROWD_LIVE_CONFIRM") != "I_ACCEPT_REAL_ORDERS" or not allowed.exists() or \
                not json.loads(allowed.read_text(encoding="utf-8")).get("allow_live_orders"):
            raise SystemExit("live mode is locked: needs CROWD_LIVE_CONFIRM and live_allowed.json from an unfrozen pipeline_freeze.json")
    leg = os.environ.get("CROWD_LIVE_LEG", "A")
    if leg not in ("A", "B", "C", "D", "E", "F", "G"):
        raise SystemExit("CROWD_LIVE_LEG must be one of A, B, C, D, E, F, G")
    leverage = int(os.environ.get("CROWD_LIVE_LEVERAGE", str(LEVERAGE)))
    if not 1 <= leverage <= 5:
        raise SystemExit("CROWD_LIVE_LEVERAGE must be 1..5")
    symbols = tuple(x.strip().upper() for x in os.environ.get("CROWD_LIVE_SYMBOLS", ",".join(SYMBOLS)).split(",") if x.strip())
    if not symbols or any(s not in SYMBOLS for s in symbols):
        raise SystemExit(f"CROWD_LIVE_SYMBOLS must be a subset of {','.join(SYMBOLS)}")
    return dict(mode=mode, leg=leg, symbols=symbols, leverage=leverage, scale=float(os.environ.get("CROWD_LIVE_SCALE", "1.0")), kill_dd=float(os.environ.get("CROWD_LIVE_KILL_DD", "0.35")),
                equity_cap=float(os.environ.get("CROWD_LIVE_EQUITY_CAP", "0") or 0), base=os.environ.get("CROWD_LIVE_BASE_URL", BASES[mode]),
                dry_equity=float(os.environ.get("CROWD_LIVE_DRY_EQUITY", "100")), telegram=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--paper-state", required=True)
    ap.add_argument("--now-ms", type=int)
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="signed read-only checks (time, one-way mode, equity, positions, open stops); no orders")
    a = ap.parse_args()
    state = Path(a.state)
    state.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
        lock = open(state / ".lock", "w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        pass
    cfg = config(Path(__file__).resolve().parent, a.preflight)
    cfg["telegram"] = not a.no_telegram
    if cfg["mode"] == "dry":
        ex = DryBinance(cfg["base"], state / "dry_account.json", cfg["dry_equity"], a.now_ms or int(time.time() * 1000))
    else:
        key, secret = os.environ.get("BINANCE_API_KEY"), os.environ.get("BINANCE_API_SECRET")
        if not key or not secret:
            raise SystemExit("BINANCE_API_KEY / BINANCE_API_SECRET missing")
        ex = Binance(cfg["base"], key, secret)
        ex.leverage = cfg["leverage"]
    if a.preflight:
        ex.sync_time()
        out = dict(mode=cfg["mode"], base=cfg["base"], one_way=ex.one_way(), equity=ex.equity(), filters=ex.filters(),
                   positions={s: ex.position(s) for s in SYMBOLS}, open_stops={s: len(ex.stops(s)) for s in SYMBOLS})
        try:  # BNB fee discount only applies with fee burn on and BNB in the futures wallet
            out["fees"] = {s: ex.fee_info(s) for s in cfg["symbols"]}
        except Exception as e:
            out["fees"] = f"unavailable: {e}"
        print(json.dumps(out, indent=1))
        return
    st = Executor(ex, state, Path(a.paper_state), cfg, a.now_ms or int(time.time() * 1000)).run()
    print(json.dumps(dict(now=st["now"], mode=st["mode"], leg=st["leg"], equity=st["equity"], killed=st["killed"], day=st["day"],
                          coins={s: dict(target=c["target"], phase=c["phase"], why=c["why"]) for s, c in st["coins"].items()},
                          events=[e["kind"] for e in st["events"]])))


if __name__ == "__main__":
    main()
