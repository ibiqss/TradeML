"""U3 (2026-10-23 audit): the dry-mode exchange simulates fills, fees, funding, stops and marked equity like the paper legs, and leg F."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import crowd_live as cl  # noqa: E402
from test_crowd_live import CFG, FILTERS, PRICES, D, H, paper, run  # noqa: E402


def test_paired_sol_requires_both_on_time_plans_and_complete_rows(tmp_path):
    from live_vs_paper import paired_sol
    ledger = {}
    for leg in ("F", "G"):
        account = tmp_path / (leg + "_200")
        account.mkdir()
        days = [f"2026-11-{d:02d}" for d in range(14, 19)]
        events = [dict(kind="PLAN", day=d + "T00:00:00Z",
                       at=d + ("T09:18:32Z" if leg == "G" and i in (0, 3) else "T00:03:00Z")) for i, d in enumerate(days)]
        (account / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
        ledger[leg] = [dict(symbol="SOL", time=d + "T00:00:00Z", status="PENDING" if i == 4 else "DONE",
                            net_pct=[100, -10, 10, 100, None][i]) for i, d in enumerate(days)]
    result = paired_sol({"ledger": ledger}, tmp_path)
    assert [d["day"] for d in result["days"]] == days[1:3]
    assert result["missing_timely_plan"] == [days[3]]
    assert result["metrics"]["G"] == {"net_pct": -1.0, "max_dd_pct": 10.0}


class Sim(cl.DryBinance):
    """DryBinance with scripted public data: bars[s] = [(open_ms, high, low)], funding[s] = [(time, rate, mark)], marks[s] = price."""

    def __init__(self, tmp, now, equity=100.0):
        super().__init__("http://fake", tmp / "dry_account.json", equity, now)
        self.bars, self.fund, self.marks = {s: [] for s in cl.SYMBOLS}, {s: [] for s in cl.SYMBOLS}, dict(PRICES)

    def klines_1m(self, s, start, end):
        return [b for b in self.bars[s] if start <= b[0] < end]

    def funding_rates(self, s, start, end):
        return [f for f in self.fund[s] if start <= f[0] <= end]

    def book(self, s):
        return self.marks[s] - 0.5, self.marks[s] + 0.5

    def mark(self, s):
        return self.marks[s]

    def filters(self):
        return FILTERS


def reopen(tmp, now):
    """A new process on the next run: state reloaded from disk, scripted data carried over."""
    def make(old):
        ex = Sim(tmp, now)
        ex.bars, ex.fund, ex.marks = old.bars, old.fund, old.marks
        return ex
    return make


def test_limit_fills_only_when_traded_through_and_pays_maker_fee(tmp_path):
    paper(tmp_path, w=dict(BTC=0.0, ETH=0.0, SOL=1.0))
    (tmp_path / "live").mkdir()
    ex = Sim(tmp_path / "live", D)
    run(ex, tmp_path, D + 3 * 60_000)                         # SOL limit buy at <= 200 (bid 199.5)
    o = next(v for v in ex.acct["orders"].values() if v["symbol"] == "SOL")
    px = o["price"]
    ex.bars["SOL"] = [(D + 10 * 60_000, 201.0, px * (1 - 0.5e-4))]  # touches but not through by 1 bp: no fill
    ex = reopen(tmp_path / "live", D + 20 * 60_000)(ex)
    run(ex, tmp_path, D + 20 * 60_000)
    assert ex.position("SOL") == 0.0
    ex.bars["SOL"].append((D + 25 * 60_000, 201.0, px * (1 - 2e-4)))  # through by 2 bp: filled at the limit price
    ex = reopen(tmp_path / "live", D + 30 * 60_000)(ex)
    run(ex, tmp_path, D + 30 * 60_000)
    assert ex.position("SOL") == pytest.approx(0.17)                # 33.3 $ / 200 = 0.167 -> lot 0.01
    f = ex.acct["fills"][-1]
    assert f["kind"] == "LIMIT" and f["price"] == px and f["fee"] == pytest.approx(0.17 * px * cl.MAKER_FEE, abs=1e-6)


def test_equity_marks_open_pnl_and_realises_on_close_with_funding(tmp_path):
    (tmp_path / "live").mkdir()
    ex = Sim(tmp_path / "live", D)
    ex.order("SOL", "BUY", 1.0, "MARKET", "m1")              # at the ask 200.5, taker fee
    w0 = 100.0 - 200.5 * cl.TAKER_FEE
    assert ex.acct["wallet"] == pytest.approx(w0)
    ex.marks["SOL"] = 210.0
    assert ex.equity() == pytest.approx(w0 + 9.5)
    ex.fund["SOL"] = [(D + 8 * H, 0.0001, 210.0)]            # long pays 1 x 0.0001 x 210
    ex.now = D + 9 * H
    ex.sync_time()
    assert ex.acct["wallet"] == pytest.approx(w0 - 0.021)
    ex.order("SOL", "SELL", 1.0, "MARKET", "m2")             # at the bid 209.5
    assert ex.position("SOL") == 0.0
    assert ex.equity() == pytest.approx(w0 - 0.021 + 9.0 - 209.5 * cl.TAKER_FEE)


def test_dry_stop_triggers_on_the_bar_and_closes_at_the_trigger(tmp_path):
    (tmp_path / "live").mkdir()
    ex = Sim(tmp_path / "live", D)
    ex.order("SOL", "BUY", 1.0, "MARKET", "m1")
    ex.place_stop("SOL", "SELL", 180.0, "cs1")
    ex.bars["SOL"] = [(D + 2 * H, 199.0, 185.0), (D + 3 * H, 190.0, 179.0)]
    ex.now = D + 4 * H
    ex.sync_time()
    assert ex.position("SOL") == 0.0 and not ex.stops("SOL")
    assert ex.acct["fills"][-1]["kind"] == "STOP" and ex.acct["fills"][-1]["price"] == 180.0


def test_leg_f_trades_only_strong_crowd_days(tmp_path):
    p = paper(tmp_path, w=dict(BTC=1.0, ETH=-1.0, SOL=0.5))
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    z = dict(BTC=-0.9, ETH=0.6, SOL=-1.2)
    (p / "decisions.jsonl").write_text("".join(json.dumps(dict(r, z24=z[r["symbol"]])) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "live").mkdir()
    ex = Sim(tmp_path / "live", D + 3 * 60_000, equity=1000.0)
    s = run(ex, tmp_path, D + 3 * 60_000, dict(CFG, leg="F"))
    assert s["coins"]["ETH"]["w"] == 0.0                      # |z24| 0.6 < 0.75
    assert s["coins"]["BTC"]["w"] == pytest.approx(1 / 3) and s["coins"]["SOL"]["w"] == pytest.approx(0.5 / 3)


def test_leg_g_is_f1_with_b_s_dvt_size(tmp_path):
    p = paper(tmp_path, w=dict(BTC=1.0, ETH=-1.0, SOL=0.5))
    rows = [json.loads(x) for x in (p / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    z = dict(BTC=-0.9, ETH=0.6, SOL=-1.2)
    (p / "decisions.jsonl").write_text("".join(json.dumps(dict(r, z24=z[r["symbol"]])) + "\n" for r in rows), encoding="utf-8")
    (p / "legs").mkdir()
    (p / "legs" / "legs.json").write_text(json.dumps(dict(days=[dict(time=cl.iso(D), dvt_mult=1.6)])), encoding="utf-8")
    (tmp_path / "live").mkdir()
    ex = Sim(tmp_path / "live", D + 3 * 60_000, equity=1000.0)
    s = run(ex, tmp_path, D + 3 * 60_000, dict(CFG, leg="G"))
    assert s["coins"]["ETH"]["w"] == 0.0                      # |z24| 0.6 < 0.75: F1 filter still applies
    assert s["coins"]["BTC"]["w"] == pytest.approx(1 / 3 * 1.6) and s["coins"]["SOL"]["w"] == pytest.approx(0.5 / 3 * 1.6)  # x B's dvt_mult


def test_leg_g_waits_for_the_dvt_multiplier_like_leg_b(tmp_path):
    p = paper(tmp_path)
    (tmp_path / "live").mkdir()
    ex = Sim(tmp_path / "live", D + 3 * 60_000, equity=1000.0)
    s = run(ex, tmp_path, D + 3 * 60_000, dict(CFG, leg="G"))
    assert s["coins"] == {}                                   # legs/legs.json with today's dvt_mult not written yet: no plan


def test_v1_dry_account_carries_its_balance(tmp_path):
    p = tmp_path / "dry_account.json"
    p.write_text(json.dumps(dict(equity=100.0, pos={"SOL": 0.08}, orders={}, stops={})), encoding="utf-8")
    ex = Sim(tmp_path, D)
    assert ex.acct["wallet"] == 100.0 and ex.equity() == pytest.approx(100.0)  # unknown entry -> marked at the mark until it trades


def test_live_vs_paper_report_lines_up_days_and_explains_differences(tmp_path):
    import live_vs_paper as lvp
    p = tmp_path / "paper"
    (p / "legs").mkdir(parents=True)
    (p / "legs" / "legs.json").write_text(json.dumps(dict(
        days=[dict(time="2026-10-15T00:00:00Z", A=0.004, status="DONE"), dict(time="2026-10-16T00:00:00Z", A=-0.002, status="PENDING")],
        ledger=dict(A=[dict(time="2026-10-15T00:00:00Z", symbol="BTC", weight=0.3333), dict(time="2026-10-15T00:00:00Z", symbol="SOL", weight=0.1667)]))),
        encoding="utf-8")
    lv = tmp_path / "live"
    lv.mkdir()
    (lv / "equity.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
        dict(at="2026-10-15T00:03:00Z", equity=100.0), dict(at="2026-10-15T05:02:00Z", equity=100.7),
        dict(at="2026-10-16T00:03:00Z", equity=100.5))), encoding="utf-8")
    (lv / "events.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
        dict(kind="PLAN", at="2026-10-15T00:03:00Z", day="2026-10-15T00:00:00Z",
             coins=dict(BTC=dict(target=0.0, w=0.3333, why="BELOW_ONE_LOT"), SOL=dict(target=0.08, w=0.1667, why=None))),
        dict(kind="LIMIT", at="2026-10-15T00:03:00Z", symbol="SOL"))), encoding="utf-8")
    r = lvp.report(lv, p, "A")["days"]
    assert r[0]["day"] == "2026-10-15" and r[0]["paper_net_pct"] == 0.4 and r[0]["live_ret_pct"] == 0.5
    assert r[0]["coins"]["BTC"]["why"] == "BELOW_ONE_LOT" and r[0]["order_events"] == ["SOL:LIMIT"]
    assert r[0]["fills"] is None and r[0]["fees"] is None
    assert r[1]["paper_net_pct"] is None and r[1]["live_ret_pct"] is None


def test_simulation_clock_survives_runs_without_trades(tmp_path):
    """Regression (found on the server 2026-10-23): a run with nothing to do did not persist last_tick, so every new process restarted the
    clock at 'now' and resting stops / funding were never processed."""
    p = tmp_path / "dry_account.json"
    p.write_text(json.dumps(dict(equity=100.0, pos={"SOL": -0.16}, orders={}, stops={"cs1": dict(symbol="SOL", side="BUY", triggerPrice=210.0)})),
                 encoding="utf-8")
    ex = Sim(tmp_path, D)
    ex.sync_time()                                             # first process: nothing to process yet
    ex2 = Sim(tmp_path, D + 3 * H)                             # next hourly process
    ex2.bars["SOL"] = [(D + 2 * H, 211.0, 205.0)]              # crossed the short's stop in between
    ex2.sync_time()
    assert ex2.position("SOL") == 0.0 and ex2.acct["fills"][-1]["kind"] == "STOP"
