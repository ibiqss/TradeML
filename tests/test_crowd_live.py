"""Safety and behaviour tests for tools/crowd_live.py against an in-memory exchange (no network)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_live as cl  # noqa: E402

H, DAY = cl.H, cl.DAY
D = 1792022400000  # 2026-10-15T00:00:00Z
PRICES = dict(BTC=82000.0, ETH=4000.0, SOL=200.0)
FILTERS = dict(BTC=dict(step=0.001, min_qty=0.001, mkt_step=0.001, tick=0.1, min_notional=50.0),
               ETH=dict(step=0.001, min_qty=0.001, mkt_step=0.001, tick=0.01, min_notional=20.0),
               SOL=dict(step=0.01, min_qty=0.01, mkt_step=0.01, tick=0.01, min_notional=5.0))


class Fake(cl.Binance):
    def __init__(self, equity=100.0):
        super().__init__("http://fake")
        self.eq, self.pos, self.orders, self.algo, self.log = equity, {}, {}, {}, []
        self.fill_limits = False

    def sync_time(self):
        pass

    def filters(self):
        return FILTERS

    def book(self, s):
        return PRICES[s] - 0.5, PRICES[s] + 0.5

    def mark(self, s):
        return PRICES[s]

    def equity(self):
        return self.eq

    def position(self, s):
        return self.pos.get(s, 0.0)

    def entry_price(self, s):
        return PRICES[s] if self.pos.get(s) else None

    def income(self, start, end):
        return dict(REALIZED_PNL=0.5, COMMISSION=-0.01)

    def one_way(self):
        return True

    def setup(self, s):
        pass

    def _fill(self, s, side, qty):
        self.pos[s] = round(self.pos.get(s, 0.0) + (qty if side == "BUY" else -qty), 8)

    def order(self, s, side, qty, kind, cid, price=None, reduce_only=False):
        assert cid not in self.orders, "client order id reused"
        self.log.append(dict(s=s, side=side, qty=qty, kind=kind, reduce_only=reduce_only, price=price))
        status = "NEW"
        if kind == "MARKET" or self.fill_limits:
            self._fill(s, side, qty)
            status = "FILLED"
        self.orders[cid] = dict(s=s, side=side, qty=qty, status=status)
        return dict(status=status)

    def get_order(self, s, cid):
        return self.orders.get(cid)

    def cancel(self, s, cid):
        if cid in self.orders and self.orders[cid]["status"] in ("NEW", "PARTIALLY_FILLED"):
            self.orders[cid]["status"] = "CANCELED"

    def open_orders(self, s, algo=False):
        if algo:
            return self.stops(s)
        return [dict(o, clientOrderId=k) for k, o in self.orders.items() if o["s"] == s and o["status"] in ("NEW", "PARTIALLY_FILLED")]

    def cancel_regular(self, s):
        for o in self.open_orders(s):
            self.cancel(s, o["clientOrderId"])

    def cancel_all(self, s):
        for o in self.orders.values():
            if o["s"] == s and o["status"] == "NEW":
                o["status"] = "CANCELED"
        self.algo = {k: v for k, v in self.algo.items() if v["s"] != s}

    def stops(self, s):
        return [dict(clientAlgoId=k, **v) for k, v in self.algo.items() if v["s"] == s]

    def place_stop(self, s, side, trigger, cid):
        self.algo[cid] = dict(s=s, side=side, trigger=trigger, triggerPrice=str(trigger), algoStatus="NEW",
                              orderType="STOP_MARKET", closePosition=True, workingType="MARK_PRICE")

    def place_tp(self, s, side, qty, price, cid):
        assert cid not in self.orders, "client order id reused"
        self.log.append(dict(s=s, side=side, qty=qty, kind="TP_LIMIT", reduce_only=True, price=price, cid=cid))
        self.orders[cid] = dict(s=s, side=side, qty=qty, origQty=str(qty), price=str(price), status="NEW")
        return dict(clientOrderId=cid, status="NEW")

    def cancel_stop(self, s, cid):
        self.algo.pop(cid, None)
        self.cancelled = (self.cancelled or []) + [cid]

    cancelled = None

    # 2026-11-17 extras: stop records, fills, dead-man switch
    fired, fills, countdowns = None, None, None

    def algo_status(self, s, cid):
        if cid in (self.fired or set()):
            return dict(clientAlgoId=cid, algoStatus="FINISHED", triggerTime=1, actualOrderId="99")
        return dict(clientAlgoId=cid, algoStatus="NEW" if cid in self.algo else "EXPIRED", triggerTime=0, actualOrderId="")

    def trades(self, s, start):
        return [t for t in (self.fills or []) if t["symbol"] == f"{s}USDT"]

    def order_cid(self, s, order_id):
        return {t["orderId"]: t["cid"] for t in self.fills or []}[order_id]

    def countdown(self, s, ms):
        self.countdowns = (self.countdowns or []) + [(s, ms)]


def paper(tmp, day=D, w=dict(BTC=1.0, ETH=-1.0, SOL=0.5)):
    p = tmp / "paper"
    p.mkdir(exist_ok=True)
    with (p / "decisions.jsonl").open("a", encoding="utf-8") as fh:
        for s in cl.SYMBOLS:
            fh.write(json.dumps(dict(symbol=s, time=cl.iso(day), CROWD_MA200=w[s], close_at_decision_time=PRICES[s])) + "\n")
    for s in cl.SYMBOLS:  # alternating +-2% daily closes -> sigma ~ 2%
        k = {str(day - H - i * DAY): PRICES[s] * (1.02 if i % 2 else 1.0) for i in range(61)}
        (p / f"store_{s}.json").write_text(json.dumps(dict(kline=k)), encoding="utf-8")
    return p


CFG = dict(mode="dry", leg="A", scale=1.0, kill_dd=0.35, equity_cap=0.0, telegram=False)


def run(ex, tmp, now, cfg=CFG):
    st = tmp / "live"
    st.mkdir(exist_ok=True)
    return cl.Executor(ex, st, tmp / "paper", cfg, now).run()


def test_plan_rounds_to_lot_and_drops_below_min_notional(tmp_path):
    paper(tmp_path)
    ex = Fake()
    s = run(ex, tmp_path, D + 3 * 60_000)
    c = s["coins"]
    assert c["BTC"]["target"] == 0.0 and c["BTC"]["why"] == "BELOW_ONE_LOT"  # 33 $ < one 0.001 BTC lot (82 $)
    assert c["ETH"]["target"] == pytest.approx(-0.008)  # -33.3 $ / 4000
    assert c["SOL"]["target"] == pytest.approx(0.08)  # 16.7 $ / 200
    kinds = {(o["s"], o["kind"]) for o in ex.log}
    assert kinds == {("ETH", "LIMIT"), ("SOL", "LIMIT")}
    eth = next(o for o in ex.log if o["s"] == "ETH")
    assert eth["side"] == "SELL" and eth["price"] >= PRICES["ETH"] and not eth["reduce_only"]


def test_unfilled_limit_falls_back_to_market_after_60_min_and_places_stop(tmp_path):
    paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 30 * 60_000)  # still resting, no new order
    assert sum(o["kind"] == "LIMIT" for o in ex.log) == 2
    s = run(ex, tmp_path, D + 62 * 60_000)
    assert ex.pos["ETH"] == pytest.approx(-0.008) and ex.pos["SOL"] == pytest.approx(0.08)
    assert sum(o["kind"] == "MARKET" for o in ex.log) == 2
    stops = {v["s"]: v for v in ex.algo.values()}
    sg = s["coins"]["SOL"]["sigma"]
    assert stops["SOL"]["side"] == "SELL" and stops["SOL"]["trigger"] == pytest.approx(200 * (1 - 4 * sg), abs=0.01)
    assert stops["ETH"]["side"] == "BUY" and stops["ETH"]["trigger"] > 4000
    run(ex, tmp_path, D + 2 * H)  # reconcile only
    assert len(ex.log) == 4


def test_filled_limit_settles_without_market_order(tmp_path):
    paper(tmp_path)
    ex = Fake()
    ex.fill_limits = True
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 8 * 60_000)
    run(ex, tmp_path, D + 62 * 60_000)
    assert [o["kind"] for o in ex.log] == ["LIMIT", "LIMIT"]
    assert len(ex.algo) == 2


def test_sign_flip_closes_reduce_only_first(tmp_path):
    paper(tmp_path)
    ex = Fake()
    ex.pos["ETH"] = 0.01  # long from yesterday, today's target short
    ex.fill_limits = True
    run(ex, tmp_path, D + 3 * 60_000)
    first = next(o for o in ex.log if o["s"] == "ETH")
    assert first["side"] == "SELL" and first["reduce_only"] and first["qty"] == pytest.approx(0.01)
    run(ex, tmp_path, D + 8 * 60_000)
    second = [o for o in ex.log if o["s"] == "ETH"][1]
    assert second["side"] == "SELL" and not second["reduce_only"] and ex.pos["ETH"] == pytest.approx(-0.008)


def test_kill_switch_flattens_and_blocks_new_days(tmp_path):
    paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 62 * 60_000)
    ex.eq = 64.0  # -36 % from the 100 $ peak
    s = run(ex, tmp_path, D + 5 * H)
    assert s["killed"] and all(v == 0 for v in ex.pos.values()) and not ex.algo
    paper(tmp_path, D + DAY)
    n = len(ex.log)
    run(ex, tmp_path, D + DAY + 3 * 60_000)
    assert len(ex.log) == n


def test_kill_file_flattens(tmp_path):
    paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 62 * 60_000)
    (tmp_path / "live" / "KILL").write_text("x")
    s = run(ex, tmp_path, D + 3 * H)
    assert s["killed"] and all(v == 0 for v in ex.pos.values())


def test_missing_decision_flattens_after_two_hours(tmp_path):
    paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 62 * 60_000)
    n = len(ex.log)
    run(ex, tmp_path, D + DAY + 30 * 60_000)  # no decision for D+1 yet: wait
    assert len(ex.log) == n and ex.pos["SOL"] != 0
    run(ex, tmp_path, D + DAY + 2 * H + 60_000)
    assert all(v == 0 for v in ex.pos.values())


def test_triggered_stop_is_not_reentered(tmp_path):
    paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 62 * 60_000)
    cid = next(k for k, v in ex.algo.items() if v["s"] == "SOL")
    ex.algo.pop(cid)
    ex.pos["SOL"] = 0.0  # exchange stop fired
    n = len(ex.log)
    s = run(ex, tmp_path, D + 4 * H)
    assert s["coins"]["SOL"]["stopped"] and len(ex.log) == n


def test_live_mode_is_locked(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWD_LIVE_MODE", "live")
    monkeypatch.delenv("CROWD_LIVE_CONFIRM", raising=False)
    with pytest.raises(SystemExit):
        cl.config(tmp_path)
    monkeypatch.setenv("CROWD_LIVE_CONFIRM", "I_ACCEPT_REAL_ORDERS")
    (tmp_path / "live_allowed.json").write_text(json.dumps(dict(allow_live_orders=False)))
    with pytest.raises(SystemExit):
        cl.config(tmp_path)
    (tmp_path / "live_allowed.json").write_text(json.dumps(dict(allow_live_orders=True)))
    with pytest.raises(SystemExit):
        cl.config(tmp_path)
    profile = json.loads((Path(cl.__file__).resolve().parents[1] / "config/crowd_live_authorization.json").read_text())["live_profile"]
    (tmp_path / "live_allowed.json").write_text(json.dumps(dict(allow_live_orders=True, live_profile=profile)))
    for k, v in profile.items():
        monkeypatch.setenv("CROWD_LIVE_" + k.upper(), ",".join(v) if k == "symbols" else str(v))
    assert cl.config(tmp_path)["mode"] == "live"
    monkeypatch.setenv("CROWD_LIVE_SYMBOLS", "BTC,SOL")
    with pytest.raises(SystemExit):
        cl.config(tmp_path)


def test_equity_cap_limits_size(tmp_path):
    paper(tmp_path)
    ex = Fake(equity=15000.0)  # testnet-sized balance
    s = run(ex, tmp_path, D + 3 * 60_000, dict(CFG, equity_cap=300.0))
    assert s["coins"]["BTC"]["target"] == pytest.approx(0.001)  # 100 $ -> one lot
    assert s["coins"]["ETH"]["target"] == pytest.approx(-0.025)


def test_rejected_stop_after_fill_latches_and_flattens(tmp_path):
    paper(tmp_path)
    ex = Fake()
    ok = ex.place_stop

    def boom(*a, **k):
        raise cl.ApiError(400, -4120, "STOP_ORDER_SWITCH_ALGO")
    ex.place_stop = boom
    run(ex, tmp_path, D + 3 * 60_000)
    s = run(ex, tmp_path, D + 62 * 60_000)
    assert s["killed"] and s["flat_verified"] and not ex.algo and not any(ex.pos.values())
    assert any(e["kind"] == "STOP_REJECTED" for e in s["events"])
    ex.place_stop = ok
    s = run(ex, tmp_path, D + 3 * H)
    assert not ex.algo and not any(ex.pos.values()) and s["killed"]


def test_preflight_bypasses_live_lock_only(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWD_LIVE_MODE", "live")
    monkeypatch.delenv("CROWD_LIVE_CONFIRM", raising=False)
    assert cl.config(tmp_path, preflight=True)["mode"] == "live"
    with pytest.raises(SystemExit):
        cl.config(tmp_path)


def test_twenty_dollar_f1_account_trades_sol_only(tmp_path, monkeypatch):
    """2026-11-15 live start: 20 USD, leg F, cap 20. At November 2026 prices BTC rounds to zero and ETH is under its 20 USD minimum,
    so only SOL gets a position (~1/3 of equity); BTC / ETH get no order."""
    for s, p in dict(BTC=64000.0, ETH=1770.0, SOL=70.0).items():
        monkeypatch.setitem(PRICES, s, p)
    p = paper(tmp_path, w=dict(BTC=-1.0, ETH=-1.0, SOL=-1.0))
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    (p / "decisions.jsonl").write_text("".join(json.dumps(dict(r, z24=2.3)) + "\n" for r in rows), encoding="utf-8")
    ex = Fake(equity=20.0)
    s = run(ex, tmp_path, D + 3 * 60_000, dict(CFG, leg="F", equity_cap=20.0))
    c = s["coins"]
    assert c["BTC"]["target"] == 0.0 and c["ETH"]["target"] == 0.0 and c["ETH"]["why"] == "MIN_NOTIONAL"
    assert c["SOL"]["target"] == pytest.approx(-0.10)  # -6.67 $ / 70 -> 0.0952 -> 0.10 lot (7 $ >= 5 $ minimum)
    assert {o["s"] for o in ex.log} == {"SOL"}
    run(ex, tmp_path, D + 62 * 60_000, dict(CFG, leg="F", equity_cap=20.0))
    ex.eq = 15.0  # after a 25 % loss SOL falls under its 5 USD minimum (0.07 x 70 = 4.9 $): the account goes quiet before the 35 % kill
    with (p / "decisions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(dict(r, time=cl.iso(D + DAY), z24=2.3)) + "\n" for r in rows))
    s = run(ex, tmp_path, D + DAY + 3 * 60_000, dict(CFG, leg="F", equity_cap=20.0))
    assert s["coins"]["SOL"]["target"] == 0.0 and s["coins"]["SOL"]["why"] == "MIN_NOTIONAL" and not s["killed"]


def test_telegram_lines_entry_stop_exit_and_daily_summary(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(cl, "telegram", lambda text: sent.append(text) or True)
    for s, px in dict(BTC=64000.0, ETH=1770.0, SOL=70.0).items():
        monkeypatch.setitem(PRICES, s, px)
    p = paper(tmp_path, w=dict(BTC=-1.0, ETH=-1.0, SOL=-1.0))
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    (p / "decisions.jsonl").write_text("".join(json.dumps(dict(r, z24=2.3)) + "\n" for r in rows), encoding="utf-8")
    cfg = dict(CFG, mode="live", leg="F", equity_cap=20.0, telegram=True)
    ex = Fake(equity=20.0)
    run(ex, tmp_path, D + 3 * 60_000, cfg)
    assert sent[-1].startswith("🔴 CANLI CROWD-F1") and "Baslangic bakiyesi 20.00$" in sent[-1]
    assert "SOL: SHORT 0.1 hedef" in sent[-1] and "BTC/ETH: bu sermayede emir yok" in sent[-1]
    run(ex, tmp_path, D + 62 * 60_000, cfg)  # limit unfilled -> market, then stop
    assert "GIRIS SOL SHORT 0.1 @ 70" in sent[-1] and "| stop " in sent[-1]
    with (p / "decisions.jsonl").open("a", encoding="utf-8") as fh:  # next day: no signal -> close
        fh.write("".join(json.dumps(dict(r, time=cl.iso(D + DAY), z24=0.2)) + "\n" for r in rows))
    ex.eq = 20.4
    run(ex, tmp_path, D + DAY + 3 * 60_000, cfg)
    assert "Dun (2026-10-15): +0.40$ (+2.00%)" in sent[-1] and "kar/zarar +0.50$ | ucret -0.01$" in sent[-1]
    assert "SOL: sinyal yok" in sent[-1]
    run(ex, tmp_path, D + DAY + 62 * 60_000, cfg)
    assert any("CIKIS SOL SHORT 0.1 kapandi" in m for m in sent[-2:])


def test_flatten_survives_an_error_on_one_coin_and_retries(tmp_path):
    """2026-11-15 audit: a cancel / close error on one coin must not stop the kill-switch from closing the others."""
    paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 62 * 60_000)
    assert ex.pos["ETH"] and ex.pos["SOL"]
    ex.orders["rest"] = dict(s="BTC", status="NEW")
    cancel_regular, order = ex.cancel_regular, ex.order

    def bad_cancel(s):
        if s == "BTC":
            raise cl.ApiError(400, -9999, "unexpected")
        cancel_regular(s)

    def bad_order(s, *a, **k):
        if s == "ETH":
            raise cl.ApiError(400, -9999, "unexpected")
        return order(s, *a, **k)
    ex.cancel_regular, ex.order = bad_cancel, bad_order
    ex.eq = 60.0
    s = run(ex, tmp_path, D + 5 * H)
    assert s["killed"] and ex.pos["SOL"] == 0 and ex.pos["ETH"] != 0
    assert {e["kind"] for e in s["events"]} >= {"FLATTEN_CANCEL_ERROR", "FLATTEN_ERROR", "FLATTEN"}
    ex.cancel_regular, ex.order = cancel_regular, order
    run(ex, tmp_path, D + 6 * H)  # killed + position found -> closed on the next run
    assert all(v == 0 for v in ex.pos.values())


def test_failed_missing_decision_flatten_is_retried(tmp_path):
    paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 62 * 60_000)
    order = ex.order

    def boom(*a, **k):
        raise cl.ApiError(400, -9999, "unexpected")
    ex.order = boom
    run(ex, tmp_path, D + DAY + 2 * H + 60_000)
    assert ex.pos["SOL"] != 0
    ex.order = order
    run(ex, tmp_path, D + DAY + 3 * H + 60_000)
    assert all(v == 0 for v in ex.pos.values())


def test_missing_sigma_still_gets_a_fallback_stop(tmp_path):
    p = paper(tmp_path)
    (p / "store_SOL.json").unlink()
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    s = run(ex, tmp_path, D + 62 * 60_000)
    stops = {v["s"]: v for v in ex.algo.values()}
    assert stops["SOL"]["trigger"] == pytest.approx(200 * (1 - cl.FALLBACK_STOP), abs=0.01)
    assert any(e["kind"] == "STOP_FALLBACK" for e in s["events"])


@pytest.mark.parametrize("field,value", [("CROWD_MA200", 30.0), ("CROWD_MA200", float("nan")), ("close_at_decision_time", 20.0),
                                         ("close_at_decision_time", 0.0), ("close_at_decision_time", None)])
def test_corrupt_decision_row_places_no_order_and_flattens_after_two_hours(tmp_path, field, value):
    p = paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)
    run(ex, tmp_path, D + 62 * 60_000)
    n = len(ex.log)
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    with (p / "decisions.jsonl").open("a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(dict(r, time=cl.iso(D + DAY), **({field: value} if r["symbol"] == "SOL" else {}))) + "\n" for r in rows))
    s = run(ex, tmp_path, D + DAY + 3 * 60_000)
    assert len(ex.log) == n and [e["kind"] for e in s["events"]] == ["PLAN_REJECTED"]
    s = run(ex, tmp_path, D + DAY + 8 * 60_000)
    assert len(ex.log) == n and not s["events"]  # alerted once
    run(ex, tmp_path, D + DAY + 2 * H + 60_000)
    assert all(v == 0 for v in ex.pos.values())


def test_sol_only_full_capital_and_multi_assets_setup(tmp_path, monkeypatch):
    """2026-11-16: live account trades SOL only with the whole 20 USD (CROWD_LIVE_SYMBOLS=SOL, SCALE=3); BTC / ETH stay flat without an order
    or a message. A Multi-Assets account rejects ISOLATED (-4168): setup goes on and still sets the leverage."""
    for s, px in dict(BTC=65000.0, ETH=1830.0, SOL=72.71).items():
        monkeypatch.setitem(PRICES, s, px)
    p = paper(tmp_path, w=dict(BTC=-1.0, ETH=-1.0, SOL=-1.0))
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    (p / "decisions.jsonl").write_text("".join(json.dumps(dict(r, z24=2.0)) + "\n" for r in rows), encoding="utf-8")
    sent = []
    monkeypatch.setattr(cl, "telegram", lambda text: sent.append(text) or True)
    ex = Fake(equity=22.9)
    s = run(ex, tmp_path, D + 3 * 60_000, dict(CFG, mode="live", leg="F", scale=3.0, equity_cap=20.0, symbols=("SOL",), telegram=True))
    c = s["coins"]
    assert c["SOL"]["target"] == pytest.approx(-0.28)  # -20 $ / 72.71 = -0.275 -> 0.28 lot (20.36 $)
    assert c["BTC"]["why"] == c["ETH"]["why"] == "NOT_TRADED" and c["BTC"]["target"] == c["ETH"]["target"] == 0.0
    assert {o["s"] for o in ex.log} == {"SOL"}
    assert "BTC" not in sent[-1] and "ETH" not in sent[-1] and "SOL: SHORT 0.28 hedef" in sent[-1]

    calls = []

    def fake_call(method, path, params=None, signed=False):
        calls.append(path)
        if path == "/fapi/v1/marginType":
            raise cl.ApiError(400, -4168, "Unable to adjust to isolated-margin mode under the Multi-Assets mode.")
        return {"symbol": "SOLUSDT", "leverage": cl.LEVERAGE}
    b = cl.Binance("http://fake", "k", "s")
    b._call = fake_call
    b.setup("SOL")
    assert calls == ["/fapi/v1/marginType", "/fapi/v1/leverage"]


def test_symbols_env_is_validated(monkeypatch, tmp_path):
    monkeypatch.setenv("CROWD_LIVE_SYMBOLS", "SOL")
    assert cl.config(tmp_path)["symbols"] == ("SOL",)
    monkeypatch.setenv("CROWD_LIVE_SYMBOLS", "SOL,DOGE")
    with pytest.raises(SystemExit):
        cl.config(tmp_path)
    monkeypatch.delenv("CROWD_LIVE_SYMBOLS")
    assert cl.config(tmp_path)["symbols"] == ("BTC", "ETH", "SOL")


def test_one_x_leverage_sizes_under_capital_and_sets_exchange_leverage(tmp_path, monkeypatch):
    """2026-11-16 (user: no leverage): CROWD_LIVE_LEVERAGE=1 sizes the SOL position to 97 % of the capped capital, rounded toward zero, so
    the margin always covers the position; setup sends leverage 1 to the exchange."""
    for s, px in dict(BTC=65000.0, ETH=1830.0, SOL=72.71).items():
        monkeypatch.setitem(PRICES, s, px)
    p = paper(tmp_path, w=dict(BTC=-1.0, ETH=-1.0, SOL=-1.0))
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    (p / "decisions.jsonl").write_text("".join(json.dumps(dict(r, z24=2.0)) + "\n" for r in rows), encoding="utf-8")
    ex = Fake(equity=22.9)
    s = run(ex, tmp_path, D + 3 * 60_000, dict(CFG, leg="F", scale=3.0, equity_cap=20.0, symbols=("SOL",), leverage=1))
    q = s["coins"]["SOL"]["target"]
    assert q == pytest.approx(-0.26) and abs(q) * 72.71 <= 20.0  # -19.4 $ / 72.71 = -0.2668 -> -0.26 (18.90 $), never -0.27
    other = tmp_path / "b"
    other.mkdir()
    paper(other, w=dict(BTC=-1.0, ETH=-1.0, SOL=1.0))
    s2 = run(Fake(equity=19.0), other, D + 3 * 60_000, dict(CFG, leg="A", scale=3.0, equity_cap=20.0, symbols=("SOL",), leverage=1))
    assert 0 < s2["coins"]["SOL"]["target"] * 72.71 <= 19.0 * 0.97 + 1e-9  # under the cap: long side, still below the capital

    calls = []
    b = cl.Binance("http://fake", "k", "s")
    b.leverage = 1
    b._call = lambda method, path, params=None, signed=False: calls.append((path, (params or {}).get("leverage"))) or {"symbol": "SOLUSDT", "leverage": 1}
    b.setup("SOL")
    assert ("/fapi/v1/leverage", 1) in calls


def test_leverage_env_is_validated(monkeypatch, tmp_path):
    monkeypatch.setenv("CROWD_LIVE_LEVERAGE", "1")
    assert cl.config(tmp_path)["leverage"] == 1
    monkeypatch.setenv("CROWD_LIVE_LEVERAGE", "20")
    with pytest.raises(SystemExit):
        cl.config(tmp_path)


# ---- 2026-11-17: outside closes, stop guard, dead-man switch, old state on deploy

def live_like_state(tmp, held=-0.14, stop_cid="cs1117SOL1"):
    """state.json as it was on the server when this code was deployed (no settled_at / dms keys)."""
    st = tmp / "live"
    st.mkdir(exist_ok=True)
    coin = lambda P, tgt, why, cid=None, h=0.0: dict(P=P, w=0.0, target=tgt, why=why, sigma=0.03, phase="SETTLED", n_limit=0, n_market=0, cid=None,  # noqa: E731
                                                     stop_cid=cid, stopped=False, alerted=False, start_pos=0.0, held=h)
    s = dict(day=D, peak=23.0, killed=False, notes=[], equity_day=20.0, equity_open=22.9,
             coins=dict(BTC=coin(65000.0, 0.0, "NOT_TRADED"), ETH=coin(1830.0, 0.0, "NOT_TRADED"),
                        SOL=dict(coin(71.52, held, None, stop_cid, held), n_limit=1, n_stop=1, stop_error=None, stop_trigger=80.44, w=-0.54)))
    (st / "state.json").write_text(json.dumps(s), encoding="utf-8")


def test_deploy_over_open_position_does_nothing(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(cl, "telegram", lambda text: sent.append(text) or True)
    paper(tmp_path)
    live_like_state(tmp_path)
    ex = Fake(equity=22.7)
    ex.pos["SOL"] = -0.14
    ex.algo["cs1117SOL1"] = dict(s="SOL", side="BUY", trigger=80.44)
    for t in (D + 5 * H + 2 * 60_000, D + 5 * H + 17 * 60_000):
        s = run(ex, tmp_path, t, dict(CFG, mode="live", leg="G", telegram=True))
    assert not ex.log and not ex.cancelled and not ex.countdowns and not sent
    assert "cs1117SOL1" in ex.algo and not s["coins"]["SOL"]["stopped"]


def test_manual_close_in_binance_app_is_reported_as_manual(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(cl, "telegram", lambda text: sent.append(text) or True)
    paper(tmp_path)
    live_like_state(tmp_path, held=-0.09, stop_cid="cs1116SOL1")
    ex = Fake(equity=22.9)  # 2026-11-16 live: closed from the iOS app at 71.17, Binance expired the stop
    ex.fills = [dict(symbol="SOLUSDT", side="SELL", price="71.71", qty="0.09", realizedPnl="0", commission="0.0032", orderId=1, cid="cm1116SOL1"),
                dict(symbol="SOLUSDT", side="BUY", price="71.17", qty="0.09", realizedPnl="0.0486", commission="0.0032", orderId=2,
                     cid="ios_z5foux07jKtpw0FiyZ4L")]
    s = run(ex, tmp_path, D + 17 * H + 2 * 60_000, dict(CFG, mode="live", leg="G", telegram=True))
    assert s["coins"]["SOL"]["stopped"] and not ex.log
    ev = [e for e in s["events"] if e["kind"] == "CLOSED_MANUAL"]
    assert ev and ev[0]["app"] == "ios" and ev[0]["pnl"] == pytest.approx(0.0486)
    assert "SOL: pozisyon elle kapatildi (ios) @ 71.17 | kar/zarar +0.05$" in sent[-1] and "felaket" not in sent[-1]
    s = run(ex, tmp_path, D + 17 * H + 17 * 60_000, dict(CFG, mode="live", leg="G", telegram=True))
    assert len(sent) == 1 and not ex.log  # reported once, then quiet and flat


def test_triggered_stop_reports_fill_and_leftover_stop_is_cancelled(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(cl, "telegram", lambda text: sent.append(text) or True)
    paper(tmp_path)
    live_like_state(tmp_path)
    ex = Fake(equity=21.0)
    ex.fired = {"cs1117SOL1"}
    ex.fills = [dict(symbol="SOLUSDT", side="BUY", price="80.5", qty="0.14", realizedPnl="-1.25", commission="0.0056", orderId=7, cid="x")]
    s = run(ex, tmp_path, D + 9 * H + 2 * 60_000, dict(CFG, mode="live", leg="G", telegram=True))
    assert any(e["kind"] == "STOPPED" for e in s["events"]) and "STOP SOL: felaket stopu tetiklendi @ 80.5 | kar/zarar -1.25$" in sent[-1]
    live_like_state(tmp_path)  # same, but the stop record shows no trigger and the fill's order is unknown: neutral wording, never STOP
    ex2 = Fake(equity=21.0)
    ex2.algo["cs1117SOL1"] = dict(s="SOL", side="BUY", trigger=80.44)  # Binance left the closePosition stop: it is cancelled
    ex2.fills = [dict(symbol="SOLUSDT", side="BUY", price="75", qty="0.14", realizedPnl="-0.5", commission="0.005", orderId=8, cid="zz123")]
    s = run(ex2, tmp_path, D + 9 * H + 2 * 60_000, dict(CFG, mode="live", leg="G", telegram=True))
    assert "sebep belirlenemedi" in sent[-1] and "STOP" not in sent[-1] and ex2.cancelled == ["cs1117SOL1"] and not ex2.log


def test_closure_lookup_errors_never_block(tmp_path):
    paper(tmp_path)
    live_like_state(tmp_path)
    ex = Fake(equity=21.0)

    def boom(*a, **k):
        raise cl.ApiError(500, -1000, "down")
    ex.algo_status = ex.trades = boom
    s = run(ex, tmp_path, D + 9 * H, dict(CFG, mode="live", leg="G"))
    assert s["coins"]["SOL"]["stopped"] and any(e["kind"] == "CLOSED_UNKNOWN" for e in s["events"])


def test_missing_stop_on_open_position_is_put_back(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(cl, "telegram", lambda text: sent.append(text) or True)
    monkeypatch.setitem(PRICES, "SOL", 72.0)
    paper(tmp_path)
    live_like_state(tmp_path)
    ex = Fake(equity=22.7)
    ex.pos["SOL"] = -0.14  # position open, stop cancelled by hand
    s = run(ex, tmp_path, D + 6 * H, dict(CFG, mode="live", leg="G", telegram=True))
    assert len([v for v in ex.algo.values() if v["s"] == "SOL"]) == 1 and not ex.log
    assert any(e["kind"] == "STOP_MISSING" for e in s["events"]) and "felaket stopu borsada yoktu, yeniden kondu" in sent[-1]


def test_dead_man_switch_only_without_a_stop_and_off_at_settle(tmp_path):
    paper(tmp_path)
    ex = Fake()
    run(ex, tmp_path, D + 3 * 60_000)  # new day, no positions, no stops: armed on every coin with a limit
    run(ex, tmp_path, D + 8 * 60_000)  # heartbeat
    armed = [x for x in ex.countdowns if x[1] == cl.DEAD_MAN_MS]
    assert {s for s, _ in armed} == {"ETH", "SOL"} and len(armed) == 4  # BTC is under its minimum: no limit, no countdown
    run(ex, tmp_path, D + 62 * 60_000)  # fallback -> settle: off, then stops
    assert sorted(x for x in ex.countdowns if x[1] == 0) == [("ETH", 0), ("SOL", 0)]
    ex2 = Fake()  # a coin that already has an exchange stop (position carried over) is never armed
    other = tmp_path / "b"
    other.mkdir()
    paper(other)
    ex2.pos["SOL"], ex2.algo["csold"] = 1.0, dict(s="SOL", side="SELL", trigger=150.0)
    run(ex2, other, D + 3 * 60_000)
    assert "SOL" not in {s for s, _ in ex2.countdowns or []}


def test_dry_account_reports_its_own_stop(tmp_path):
    d = cl.DryBinance("http://x", tmp_path / "a.json", 100.0, D)
    d.acct["stops"]["cs1"] = dict(symbol="SOL", side="SELL", triggerPrice=90.0, placed=D)
    assert d.algo_status("SOL", "cs1")["triggerTime"] == 0
    d.acct["stops"].pop("cs1")
    d.acct["fired"] = {"cs1": D + 60_000}
    a = d.algo_status("SOL", "cs1")
    assert a["triggerTime"] and a["actualOrderId"]
    d.countdown("SOL", 1000)  # no network in dry mode
    assert d.fee_info("SOL")["maker"] == cl.MAKER_FEE


def test_reads_are_retried_once_orders_never(monkeypatch):
    import urllib.error
    calls = []

    def flaky(req, timeout):
        calls.append(req.get_method())
        raise urllib.error.URLError("blip")
    monkeypatch.setattr(cl.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(cl.time, "sleep", lambda s: None)
    b = cl.Binance("http://fake", "k", "s")
    with pytest.raises(urllib.error.URLError):
        b._call("GET", "/fapi/v1/time")
    assert calls == ["GET", "GET"]
    calls.clear()
    with pytest.raises(urllib.error.URLError):
        b._call("POST", "/fapi/v1/order", dict(symbol="SOLUSDT"), signed=True)
    assert calls == ["POST"]


def test_network_error_while_putting_back_a_missing_stop_flattens(tmp_path, monkeypatch):
    import urllib.error
    sent = []
    monkeypatch.setattr(cl, "telegram", lambda text: sent.append(text) or True)
    monkeypatch.setitem(PRICES, "SOL", 72.0)
    paper(tmp_path)
    live_like_state(tmp_path)
    ex = Fake(equity=22.7)
    ex.pos["SOL"] = -0.14
    ok = ex.place_stop

    def blip(*a, **k):
        raise urllib.error.URLError("timeout")
    ex.place_stop = blip
    s = run(ex, tmp_path, D + 6 * H, dict(CFG, mode="live", leg="G", telegram=True))
    assert s["coins"]["SOL"]["stop_error"] and "konamadi" in sent[-1] and not ex.algo
    ex.place_stop = ok
    s = run(ex, tmp_path, D + 6 * H + 15 * 60_000, dict(CFG, mode="live", leg="G", telegram=True))
    assert s["killed"] and s["flat_verified"] and ex.pos["SOL"] == 0 and ex.log[-1]["reduce_only"]


def test_partial_fill_is_protected_in_the_watcher_before_cancel(tmp_path, monkeypatch):
    p = paper(tmp_path)
    decisions = p / "decisions.jsonl"
    decisions.write_text("\n".join(json.dumps(dict(json.loads(x), inputs_complete=True, decided_at=cl.iso(D + 60_000)))
                                   for x in decisions.read_text().splitlines()))
    ex = Fake()
    base = D + 180_000
    ticks = []
    def sleep(seconds):
        assert not ticks and seconds == 1
        ticks.append(seconds)
        order = next(iter(ex.orders.values()))
        order.update(status="PARTIALLY_FILLED", executedQty="0.03")
        ex._fill("SOL", "BUY", 0.03)
    def cancel(s, cid):
        assert ex.stops(s)[0]["closePosition"] and ex.stops(s)[0]["side"] == "SELL"
        ex.orders[cid]["status"] = "CANCELED"
    monkeypatch.setattr(cl.time, "sleep", sleep)
    monkeypatch.setattr(cl.time, "time", lambda: base / 1000 + len(ticks))
    ex.cancel = cancel
    st = tmp_path / "live"
    st.mkdir()
    status = cl.Executor(ex, st, tmp_path / "paper", dict(CFG, symbols=("SOL",)), base).run(watch=True)
    assert len(ticks) == 1 and len(ex.log) == 1 and status["coins"]["SOL"]["held"] == 0.03
    assert not status["killed"] and not ex.open_orders("SOL") and len(ex.algo) == 1
    assert status["coins"]["SOL"]["settled_at"] == base + 1000


def test_missing_leverage_confirmation_blocks_entries_and_permits_reduction(tmp_path):
    paper(tmp_path)
    ex = Fake()
    ex.pos["ETH"] = 0.01
    def bad_setup(s):
        raise ValueError("missing leverage ack")
    ex.setup = bad_setup
    status = run(ex, tmp_path, D + 180_000)
    assert status["coins"]["SOL"]["why"] == "SETUP_ERROR"
    assert len(ex.log) == 1 and ex.log[0]["s"] == "ETH" and ex.log[0]["reduce_only"]
    client = cl.Binance("http://fake")
    client._call = lambda *args, **kwargs: {"symbol": "SOLUSDT", "leverage": 5}
    with pytest.raises(ValueError, match="leverage"):
        client.setup("SOL")


@pytest.mark.parametrize("halt", ["stale", "kill"])
def test_sol_cleanup_does_not_touch_other_symbols_and_checks_flat_orders(tmp_path, halt):
    paper(tmp_path)
    ex = Fake()
    ex.pos["ETH"] = 5
    ex.orders["btc"] = dict(s="BTC", status="NEW")
    ex.orders["sol"] = dict(s="SOL", status="NEW")
    st = tmp_path / "live"
    st.mkdir()
    if halt == "kill":
        (st / "KILL").touch()
        ex.cancel_regular = lambda s: None
        result = run(ex, tmp_path, D + 13 * H, dict(CFG, symbols=("SOL",)))
        assert result["killed"] and not result["flat_verified"]
        ex.cancel_regular = Fake.cancel_regular.__get__(ex)
    run(ex, tmp_path, D + 13 * H, dict(CFG, symbols=("SOL",)))
    assert not ex.log and not ex.open_orders("SOL") and ex.open_orders("BTC") and ex.pos["ETH"] == 5


def test_market_ack_reconciled_after_restart_without_resubmitting(tmp_path):
    paper(tmp_path)
    ex = Fake()
    cfg = dict(CFG, symbols=("SOL",))
    run(ex, tmp_path, D + 180_000, cfg)
    real_order = ex.order
    def no_result(*args, **kwargs):
        real_order(*args, **kwargs)
        return {"status": "NEW"}
    ex.order = no_result
    first = run(ex, tmp_path, D + H, cfg)
    assert first["coins"]["SOL"]["phase"] == "MARKET_PENDING"
    second = run(ex, tmp_path, D + H + 1000, cfg)
    assert second["coins"]["SOL"]["phase"] == "SETTLED" and ex.stops("SOL") and len(ex.log) == 2


def test_pending_order_from_yesterday_cannot_be_replaced_with_new_plan(tmp_path):
    paper(tmp_path)
    ex = Fake()
    cfg = dict(CFG, symbols=("SOL",))
    run(ex, tmp_path, D + 180_000, cfg)
    paper(tmp_path, D + DAY)
    result = run(ex, tmp_path, D + DAY + 180_000, cfg)
    assert result["killed"] and result["flat_verified"] and len(ex.log) == 1
    assert not ex.open_orders("SOL")


def test_filled_exit_removes_old_protection_and_disarms(tmp_path):
    paper(tmp_path, w=dict(BTC=0, ETH=0, SOL=0))
    ex = Fake()
    ex.pos["SOL"] = 0.10
    ex.place_stop("SOL", "SELL", 180, "csold")
    ex.fill_limits = True
    result = run(ex, tmp_path, D + 180_000, dict(CFG, symbols=("SOL",)))
    assert ex.log[0]["reduce_only"] and not ex.stops("SOL")
    assert result["coins"]["SOL"]["held"] == 0 and result["coins"]["SOL"]["phase"] == "SETTLED"


def _g300(tmp_path, monkeypatch, dvt):
    """300 USD leg G day: all three coins short at full signal (z24 2.0) with the given DVT multiplier."""
    for s, px in dict(BTC=60000.0, ETH=1700.0, SOL=70.0).items():
        monkeypatch.setitem(PRICES, s, px)
    p = paper(tmp_path, w=dict(BTC=-1.0, ETH=-1.0, SOL=-1.0))
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    (p / "decisions.jsonl").write_text("".join(json.dumps(dict(r, z24=2.0)) + "\n" for r in rows), encoding="utf-8")
    (p / "legs").mkdir(exist_ok=True)
    (p / "legs" / "legs.json").write_text(json.dumps(dict(days=[dict(time=cl.iso(D), dvt_mult=dvt)])), encoding="utf-8")


@pytest.mark.parametrize("lev,dvt,scale", [(1, 1.14, 1 / 1.71), (2, 1.14, 1.0), (2, 2.0, 1.94 / 3.0)])
def test_gross_cap_scales_all_coins_alike(tmp_path, monkeypatch, lev, dvt, scale):
    """2026-11-24: at 300 USD, scale 1.5, three full-signal coins need sum |w| = 3 x 1/3 x DVT x 1.5 (1.71 at DVT 1.14, 3.0 at DVT 2).
    Above what the leverage covers every coin is scaled by the same factor, so the orders fit the margin and keep the signal's ratios."""
    _g300(tmp_path, monkeypatch, dvt)
    s = run(Fake(equity=300.0), tmp_path, D + 3 * 60_000, dict(CFG, leg="G", scale=1.5, equity_cap=300.0, leverage=lev))
    c = s["coins"]
    w0 = -1 / 3 * dvt * 1.5
    for k in cl.SYMBOLS:
        assert c[k]["w"] == pytest.approx(w0 * scale)
    plan = next(e for e in s["events"] if e["kind"] == "PLAN")
    assert plan["gross"] == pytest.approx(3 * abs(w0)) and plan["gross_scale"] == pytest.approx(scale)
    assert sum(abs(c[k]["target"]) * PRICES[k] for k in cl.SYMBOLS) <= lev * 300.0 * 0.97 + 1e-9
    assert all(c[k]["target"] < 0 for k in cl.SYMBOLS)


def test_gross_cap_ignores_coins_the_account_does_not_trade(tmp_path, monkeypatch):
    """SOL-only account (the 20 USD live profile): BTC / ETH weights never count toward the cap, SOL keeps its full size."""
    _g300(tmp_path, monkeypatch, 1.14)
    s = run(Fake(equity=20.0), tmp_path, D + 3 * 60_000, dict(CFG, leg="G", scale=1.5, equity_cap=20.0, symbols=("SOL",), leverage=1))
    assert s["coins"]["SOL"]["w"] == pytest.approx(-1 / 3 * 1.14 * 1.5)
    assert next(e for e in s["events"] if e["kind"] == "PLAN")["gross_scale"] == 1.0


def _h_sol_setup(tmp_path, monkeypatch, h_mult=1.8, sol_px=70.0, z24=2.1, spike_vol=False):
    monkeypatch.setitem(PRICES, "SOL", sol_px)
    p = paper(tmp_path, w=dict(BTC=-1.0, ETH=-1.0, SOL=-1.0))
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    (p / "decisions.jsonl").write_text("".join(json.dumps(dict(r, z24=z24)) + "\n" for r in rows), encoding="utf-8")
    (p / "ext").mkdir(exist_ok=True)
    ext_day = dict(time=cl.iso(D), mult={s: dict(C=1.0, D=1.0, E=1.0, H=h_mult) for s in cl.SYMBOLS})
    (p / "ext" / "ext.json").write_text(json.dumps(dict(days=[ext_day])), encoding="utf-8")
    if spike_vol:
        # Quiet 50d (+-1%), volatile last 10d (+-6%) -> vr10 >> 1.50
        k = {}
        px = sol_px
        for i in range(60, -1, -1):
            t_open = D - H - i * DAY
            mv = (0.06 if i % 2 else -0.06) if i <= 10 else (0.01 if i % 2 else -0.01)
            px = sol_px * (1.0 + mv)
            k[str(t_open)] = px
        (p / "store_SOL.json").write_text(json.dumps(dict(kline=k)), encoding="utf-8")
    return p


def test_leg_h_single_coin_sol_gross_cap_1_5_and_volcap10(tmp_path, monkeypatch):
    _h_sol_setup(tmp_path, monkeypatch, h_mult=1.8, sol_px=70.0, z24=2.1, spike_vol=False)
    cfg = dict(CFG, leg="H", symbols=("SOL",), leverage=2, scale=3.0, gross_cap=1.5, exit_mode="SPIKE30_VOLCAP10", kill_dd=0.5)
    s = run(Fake(equity=24.5), tmp_path, D + 3 * 60_000, cfg)
    # raw w = -1/3 * 1.8 * 3.0 = -1.8 -> capped at -1.5x => notional ~ 36.75$ / 70 = -0.53 SOL
    assert s["coins"]["SOL"]["w"] == pytest.approx(-1.5)
    assert s["coins"]["SOL"]["target"] == pytest.approx(-0.53)
    assert s["coins"]["SOL"]["volcap"] == 1.0

    # Now with volatile last 10d -> VOLCAP_10D trims weight strictly below 1.5
    tmp2 = tmp_path / "volspike"
    tmp2.mkdir()
    _h_sol_setup(tmp2, monkeypatch, h_mult=1.0, sol_px=70.0, z24=2.1, spike_vol=True)
    s2 = run(Fake(equity=24.5), tmp2, D + 3 * 60_000, cfg)
    assert 0.35 <= s2["coins"]["SOL"]["volcap"] < 0.85
    assert abs(s2["coins"]["SOL"]["w"]) < 0.85


def test_spike30_tp_placed_filled_intraday_cancels_stop_and_reenters_next_day(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(cl, "telegram", lambda text: sent.append(text) or True)
    p = _h_sol_setup(tmp_path, monkeypatch, h_mult=1.0, sol_px=70.0, z24=2.1, spike_vol=False)
    cfg = dict(CFG, mode="live", leg="H", symbols=("SOL",), leverage=2, scale=3.0, gross_cap=1.5,
               exit_mode="SPIKE30_VOLCAP10", kill_dd=0.5, telegram=True)
    ex = Fake(equity=24.5)
    ex.fill_limits = True

    # Day 1 00:03: entry limit fills -> settles -> disaster stop + 3-sigma limit TP both placed
    s1 = run(ex, tmp_path, D + 3 * 60_000, cfg)
    c1 = s1["coins"]["SOL"]
    assert c1["phase"] == "SETTLED" and c1["held"] == pytest.approx(-0.35)
    assert c1["stop_cid"] and c1["tp_cid"] and c1["tp_cid"].startswith("ct")
    # sigma ~ 2.02% -> 3*sigma ~ 6.06% -> TP price for SHORT below 70*(1-0.06) = 65.80
    assert c1["tp_price"] < 65.90
    assert any(o["kind"] == "TP_LIMIT" and o["side"] == "BUY" and o["reduce_only"] for o in ex.log)
    assert "| TP " in sent[-1]

    # Day 1 12:00: TP fills intraday on Binance -> position becomes 0, stop canceled, TP_FILLED reported
    tp_cid = c1["tp_cid"]
    ex.pos["SOL"] = 0.0
    ex.orders[tp_cid]["status"] = "FILLED"
    ex.fills = [dict(symbol="SOLUSDT", side="BUY", qty="0.35", price=str(c1["tp_price"]),
                     realizedPnl="1.50", commission="0.004", orderId="777", cid=tp_cid)]
    s_mid = run(ex, tmp_path, D + 12 * H, cfg)
    assert s_mid["coins"]["SOL"]["stopped"] is True
    assert not ex.stops("SOL")
    assert any(e["kind"] == "TP_FILLED" for e in s_mid["events"])
    assert "KAR AL SOL: 3σ limit TP doldu" in sent[-1]

    # Day 2 00:03: signal persists -> cleanly re-enters a fresh SHORT position
    with (p / "decisions.jsonl").open("a", encoding="utf-8") as fh:
        for sym in cl.SYMBOLS:
            fh.write(json.dumps(dict(symbol=sym, time=cl.iso(D + DAY), CROWD_MA200=-1.0,
                                     close_at_decision_time=PRICES[sym], z24=2.1)) + "\n")
    ext = json.loads((p / "ext" / "ext.json").read_text(encoding="utf-8"))
    ext["days"].append(dict(time=cl.iso(D + DAY), mult={sym: dict(C=1.0, D=1.0, E=1.0, H=1.0) for sym in cl.SYMBOLS}))
    (p / "ext" / "ext.json").write_text(json.dumps(ext), encoding="utf-8")
    k_sol = json.loads((p / "store_SOL.json").read_text(encoding="utf-8"))["kline"]
    k_sol[str(D + DAY - H)] = 67.0
    (p / "store_SOL.json").write_text(json.dumps(dict(kline=k_sol)), encoding="utf-8")
    ex.fills = []
    s2 = run(ex, tmp_path, D + DAY + 3 * 60_000, cfg)
    assert s2["coins"]["SOL"]["phase"] == "SETTLED" and s2["coins"]["SOL"]["held"] == pytest.approx(-0.35)
    assert s2["coins"]["SOL"]["tp_cid"] and s2["coins"]["SOL"]["tp_cid"] != tp_cid


def test_spike30_stale_tp_canceled_on_new_day_and_rejected_tp_does_not_kill(tmp_path, monkeypatch):
    p = _h_sol_setup(tmp_path, monkeypatch, h_mult=1.0, sol_px=70.0, z24=2.1, spike_vol=False)
    cfg = dict(CFG, leg="H", symbols=("SOL",), leverage=2, scale=3.0, gross_cap=1.5, exit_mode="SPIKE30_VOLCAP10", kill_dd=0.5)
    ex = Fake(equity=24.5)
    ex.fill_limits = True

    # Reject TP at settle -> position MUST stay protected & NOT killed, retries on reconcile
    orig_tp = ex.place_tp
    ex.place_tp = lambda *a, **k: (_ for _ in ()).throw(cl.ApiError(400, -1000, "temp_tp_err"))
    s1 = run(ex, tmp_path, D + 3 * 60_000, cfg)
    assert not s1["killed"] and s1["coins"]["SOL"]["held"] == pytest.approx(-0.35) and s1["coins"]["SOL"]["tp_cid"] is None
    assert any(e["kind"] == "TP_REJECTED" for e in s1["events"])

    # Reconcile succeeds when API recovers
    ex.place_tp = orig_tp
    s1r = run(ex, tmp_path, D + 4 * H, cfg)
    old_tp = s1r["coins"]["SOL"]["tp_cid"]
    assert old_tp and ex.orders[old_tp]["status"] == "NEW"

    # Day 2 starts while Day 1 TP is still open -> old TP is canceled cleanly before Day 2 sizing
    with (p / "decisions.jsonl").open("a", encoding="utf-8") as fh:
        for sym in cl.SYMBOLS:
            fh.write(json.dumps(dict(symbol=sym, time=cl.iso(D + DAY), CROWD_MA200=0.0,
                                     close_at_decision_time=PRICES[sym], z24=0.1)) + "\n")
    ext = json.loads((p / "ext" / "ext.json").read_text(encoding="utf-8"))
    ext["days"].append(dict(time=cl.iso(D + DAY), mult={sym: dict(C=1.0, D=1.0, E=1.0, H=0.0) for sym in cl.SYMBOLS}))
    (p / "ext" / "ext.json").write_text(json.dumps(ext), encoding="utf-8")
    s2 = run(ex, tmp_path, D + DAY + 3 * 60_000, cfg)
    assert ex.orders[old_tp]["status"] == "CANCELED"
    assert s2["coins"]["SOL"]["held"] == 0.0 and not s2["killed"]


def test_config_validates_gross_cap_and_exit_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("CROWD_LIVE_MODE", "dry")
    monkeypatch.setenv("CROWD_LIVE_LEG", "H")
    monkeypatch.setenv("CROWD_LIVE_LEVERAGE", "2")
    monkeypatch.setenv("CROWD_LIVE_GROSS_CAP", "2.5")
    with pytest.raises(SystemExit):
        cl.config(tmp_path)
    monkeypatch.setenv("CROWD_LIVE_GROSS_CAP", "1.5")
    monkeypatch.setenv("CROWD_LIVE_EXIT_MODE", "BOGUS")
    with pytest.raises(SystemExit):
        cl.config(tmp_path)
    monkeypatch.setenv("CROWD_LIVE_EXIT_MODE", "SPIKE30_VOLCAP10")
    cfg = cl.config(tmp_path)
    assert cfg["leg"] == "H" and cfg["gross_cap"] == 1.5 and cfg["exit_mode"] == "SPIKE30_VOLCAP10"


def test_pb15_paper_mode_boosts_size_on_adverse_1sigma_bounce(tmp_path, monkeypatch):
    p = _h_sol_setup(tmp_path, monkeypatch, h_mult=1.0, sol_px=70.0, z24=2.1, spike_vol=False)
    # SHORT position: yesterday bounced +4% against us (~2 sigma > 1 sigma) -> PB15 boosts weight by 1.5x
    k = json.loads((p / "store_SOL.json").read_text(encoding="utf-8"))["kline"]
    k[str(D - H - DAY)] = 67.0
    k[str(D - H)] = 70.0
    (p / "store_SOL.json").write_text(json.dumps(dict(kline=k)), encoding="utf-8")
    cfg_pb = dict(CFG, leg="H", symbols=("BTC", "ETH", "SOL"), leverage=2, scale=1.0, exit_mode="SPIKE30_VOLCAP10_PB15")
    s = run(Fake(equity=1000.0), tmp_path, D + 3 * 60_000, cfg_pb)
    # Base SOL w = -1/3 * 1.0 = -0.3333; PB15 x1.5 -> -0.50
    assert s["coins"]["SOL"]["w"] == pytest.approx(-0.5)


def test_place_tp_uses_gtx_post_only_and_new_day_cancels_orphan_ct(tmp_path, monkeypatch):
    # 1) Verify Binance.place_tp sends timeInForce="GTX" (Post-Only)
    captured = []
    b = cl.Binance("https://fapi.binance.com", "k", "s")
    monkeypatch.setattr(b, "_call", lambda m, p, params, signed=False: captured.append((m, p, params)) or {})
    b.place_tp("SOL", "BUY", 0.5, 65.12, "ct1206SOL1")
    assert captured and captured[0][2]["timeInForce"] == "GTX" and captured[0][2]["reduceOnly"] == "true"

    # 2) Verify new_day() cancels orphaned ct* TP order even when state.tp_cid is None!
    p = _h_sol_setup(tmp_path, monkeypatch, h_mult=1.0, sol_px=70.0, z24=2.1, spike_vol=False)
    cfg = dict(CFG, leg="H", symbols=("SOL",), leverage=2, scale=3.0, gross_cap=1.5, exit_mode="SPIKE30_VOLCAP10", kill_dd=0.5)
    ex = Fake(equity=24.5)
    ex.fill_limits = True
    s1 = run(ex, tmp_path, D + 3 * 60_000, cfg)
    assert s1["coins"]["SOL"]["phase"] == "SETTLED"
    # Inject an orphaned ct* order that state doesn't know about (simulates timeout clearing tp_cid)
    ex.orders["ctORPHAN1"] = dict(s="SOL", side="BUY", qty=0.35, origQty="0.35", price="65.0", status="NEW")
    st_path = tmp_path / "live" / "state.json"
    st_data = json.loads(st_path.read_text(encoding="utf-8"))
    st_data["coins"]["SOL"]["tp_cid"] = None
    st_path.write_text(json.dumps(st_data), encoding="utf-8")

    # Day 2 starts -> orphan ctORPHAN1 MUST be canceled!
    with (p / "decisions.jsonl").open("a", encoding="utf-8") as fh:
        for sym in cl.SYMBOLS:
            fh.write(json.dumps(dict(symbol=sym, time=cl.iso(D + DAY), CROWD_MA200=0.0,
                                     close_at_decision_time=PRICES[sym], z24=0.1)) + "\n")
    ext = json.loads((p / "ext" / "ext.json").read_text(encoding="utf-8"))
    ext["days"].append(dict(time=cl.iso(D + DAY), mult={sym: dict(C=1.0, D=1.0, E=1.0, H=0.0) for sym in cl.SYMBOLS}))
    (p / "ext" / "ext.json").write_text(json.dumps(ext), encoding="utf-8")
    run(ex, tmp_path, D + DAY + 3 * 60_000, cfg)
    assert ex.orders["ctORPHAN1"]["status"] == "CANCELED"


def test_partial_fill_still_restores_missing_stop_and_pb15_reconciles_tp(tmp_path, monkeypatch):
    _h_sol_setup(tmp_path, monkeypatch, h_mult=1.0, sol_px=70.0, z24=2.1, spike_vol=False)
    cfg = dict(CFG, leg="H", symbols=("SOL",), leverage=2, scale=3.0, gross_cap=1.5, exit_mode="SPIKE30_VOLCAP10_PB15", kill_dd=0.5)
    ex = Fake(equity=24.5)
    ex.fill_limits = True
    s1 = run(ex, tmp_path, D + 3 * 60_000, cfg)
    # 1) PB15 reconcile recovers TP after TP was missing
    old_tp = s1["coins"]["SOL"]["tp_cid"]
    ex.orders.pop(old_tp, None)
    s1r = run(ex, tmp_path, D + 2 * H, cfg)
    assert s1r["coins"]["SOL"]["tp_cid"] and s1r["coins"]["SOL"]["tp_cid"] != old_tp

    # 2) Partial fill (pos shrinks from -0.35 to -0.15) + exchange stop disappears -> stop MUST STILL be restored!
    ex.pos["SOL"] = -0.15
    ex.algo.clear()
    s2 = run(ex, tmp_path, D + 4 * H, cfg)
    assert ex.stops("SOL"), "disaster stop must be restored even after a partial fill!"
    assert any(e["kind"] == "STOP_MISSING" for e in s2["events"])
    assert any(e["kind"] == "MISMATCH" for e in s2["events"])


def test_dry_binance_sync_time_enforces_stop_before_tp_on_same_bar(tmp_path, monkeypatch):
    dry = cl.DryBinance("https://fapi.binance.com", tmp_path / "dry.json", 1000.0, D)
    dry.acct["pos"]["SOL"] = 10.0
    dry.acct["entry"]["SOL"] = 100.0
    dry.acct["last_tick"] = D
    dry.acct["stops"]["cs1"] = dict(symbol="SOL", side="SELL", triggerPrice=90.0, placed=D)
    dry.acct["orders"]["ct1"] = dict(symbol="SOL", side="SELL", qty=10.0, price=110.0, status="NEW", placed=D, reduce_only=True)
    monkeypatch.setattr(dry, "funding_rates", lambda s, a, b: [])
    # Single 1m bar hits BOTH stop (lo=88 <= 90) and TP (hi=112 > 110) -> STOP MUST WIN & TP CANCELED!
    monkeypatch.setattr(dry, "klines_1m", lambda s, a, b: [(D + 60_000, 112.0, 88.0)] if s == "SOL" else [])
    dry.now = D + 120_000
    dry.sync_time()
    assert dry.acct["pos"]["SOL"] == 0.0
    assert "cs1" in dry.acct["fired"]
    assert dry.acct["orders"]["ct1"]["status"] == "CANCELED"
    assert dry.acct["fills"][-1]["kind"] == "STOP"
