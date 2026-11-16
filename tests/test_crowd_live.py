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
        if cid in self.orders and self.orders[cid]["status"] == "NEW":
            self.orders[cid]["status"] = "CANCELED"

    def cancel_all(self, s):
        for o in self.orders.values():
            if o["s"] == s and o["status"] == "NEW":
                o["status"] = "CANCELED"
        self.algo = {k: v for k, v in self.algo.items() if v["s"] != s}

    def stops(self, s):
        return [dict(clientAlgoId=k, **v) for k, v in self.algo.items() if v["s"] == s]

    def place_stop(self, s, side, trigger, cid):
        self.algo[cid] = dict(s=s, side=side, trigger=trigger)

    def cancel_stop(self, s, cid):
        self.algo.pop(cid, None)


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
    assert cl.config(tmp_path)["mode"] == "live"


def test_equity_cap_limits_size(tmp_path):
    paper(tmp_path)
    ex = Fake(equity=15000.0)  # testnet-sized balance
    s = run(ex, tmp_path, D + 3 * 60_000, dict(CFG, equity_cap=300.0))
    assert s["coins"]["BTC"]["target"] == pytest.approx(0.001)  # 100 $ -> one lot
    assert s["coins"]["ETH"]["target"] == pytest.approx(-0.025)


def test_rejected_stop_alerts_and_is_retried(tmp_path):
    paper(tmp_path)
    ex = Fake()
    ok = ex.place_stop

    def boom(*a, **k):
        raise cl.ApiError(400, -4120, "STOP_ORDER_SWITCH_ALGO")
    ex.place_stop = boom
    run(ex, tmp_path, D + 3 * 60_000)
    s = run(ex, tmp_path, D + 62 * 60_000)
    assert not ex.algo and s["coins"]["SOL"]["stop_error"]
    assert any(e["kind"] == "STOP_REJECTED" for e in s["events"])
    ex.place_stop = ok
    s = run(ex, tmp_path, D + 3 * H)
    assert {v["s"] for v in ex.algo.values()} == {"ETH", "SOL"} and not s["coins"]["SOL"]["stop_error"]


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
    cancel_all, order = ex.cancel_all, ex.order

    def bad_cancel(s):
        if s == "BTC":
            raise cl.ApiError(400, -9999, "unexpected")
        cancel_all(s)

    def bad_order(s, *a, **k):
        if s == "ETH":
            raise cl.ApiError(400, -9999, "unexpected")
        return order(s, *a, **k)
    ex.cancel_all, ex.order = bad_cancel, bad_order
    ex.eq = 60.0
    s = run(ex, tmp_path, D + 5 * H)
    assert s["killed"] and ex.pos["SOL"] == 0 and ex.pos["ETH"] != 0
    assert {e["kind"] for e in s["events"]} >= {"FLATTEN_CANCEL_ERROR", "FLATTEN_ERROR", "FLATTEN"}
    ex.cancel_all, ex.order = cancel_all, order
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
        return {}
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
    b._call = lambda method, path, params=None, signed=False: calls.append((path, (params or {}).get("leverage"))) or {}
    b.setup("SOL")
    assert ("/fapi/v1/leverage", 1) in calls


def test_leverage_env_is_validated(monkeypatch, tmp_path):
    monkeypatch.setenv("CROWD_LIVE_LEVERAGE", "1")
    assert cl.config(tmp_path)["leverage"] == 1
    monkeypatch.setenv("CROWD_LIVE_LEVERAGE", "20")
    with pytest.raises(SystemExit):
        cl.config(tmp_path)
