"""K2/C4 paper recorder (server, pandas venv) + the CROWD+K2C4 portfolio leg. Public data only: no keys, no orders.

Data store STATE/k2c4/store/*.parquet (append-only by timestamp): Binance perp 1h klines (open time), Binance spot 1h closes, Coinbase BTC/ETH/SOL-USD and
USDT-USD 1h closes, Binance open-interest history (1h, sumOpenInterest), funding. Seeded once from the research snapshots (tools/k2c4_paper_seed.py).
Every run: refresh the store, rebuild the arrays with tools/k2c4_features.arrays (parity-tested against research: identical decisions and trades),
run tools/k2c4_core.decisions, append decisions at or after K_START to decisions.jsonl the first time they are seen (append-only, decided_at),
execute the logged decisions with tools/k2c4_core.execute (structural stop, K2 168h / C4 72h, 20 bps round trip, funding; PENDING marked to the
last close), daily MTM at F = 0.25 of capital per trade. Portfolio leg P = 0.68 x CROWD A (maker) + 1.77 x K2C4 (equal-risk weights from
research, PLAN_portfolio_sleeves.md). Telegram on new K2C4 entries / exits and a daily portfolio line.
Usage: python crowd paper venv: k2c4_paper.py --state DIR [--seed-dir DIR] [--no-fetch] [--no-telegram] [--now-ms MS] [--start-ms MS]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import crowd_paper as cp
import k2c4_core as core
import k2c4_features as kf

SYMBOLS = ("BTC", "ETH", "SOL")
K_START_MS = 1792281600000  # 2026-10-18T00:00:00Z
HOLD = {"K2": 168, "C4": 72}
F = 0.25
W_CROWD, W_K2C4 = 0.68, 1.77
# three-sleeve portfolio (RESULTS_crowd_trend_long.md): effective multipliers of CROWD-A, K2C4 (F = 0.25) and TREND_LONG at the CROWD risk level
W3 = dict(CROWD=0.503, K2C4=1.314, TREND=1.737)
# CROWD-F1 (threshold 0.75, legs leg F) + K2C4 at equal risk, scaled to the CROWD risk level (same method; BASE check gives 0.677 / 1.769)
W_F1 = dict(CROWD=0.728, K2C4=1.745)
TREND_COST = 0.0006  # per unit of position change (maker-fallback level; research used the maker fill model)
LOT_SIZES = (200.0, 1000.0)
LOT_FILTERS = dict(BTC=(0.001, 0.001, 50.0), ETH=(0.001, 0.001, 20.0), SOL=(0.01, 0.01, 5.0))


def target_qty(w, eq, px, sym):
    if not w or not px or px <= 0 or eq <= 0:
        return 0.0
    step, min_qty, min_notional = LOT_FILTERS[sym]
    notional = abs(w) * eq
    q = round(float(np.floor(notional / px / step + 0.5)) * step, 8)
    if q * px < min_notional or q < min_qty or q * px > 2.0 * notional:
        return 0.0
    return float(np.copysign(q, w))


def k2c4_lot_book(trades, data, k_start_day, start_eq):
    """Daily compounded K2C4 equity at account size start_eq with Binance BTC/ETH/SOL lot limits."""
    per_trade = []
    all_days = set()
    for t in trades:
        a = data[t["symbol"]]
        e, k, side = t["j"], t["exit_j"], t["side"]
        c = a["close"]
        value = np.array([side * (c[i] / c[e] - 1) for i in range(e, k)] + [side * (t["exit"] / c[e] - 1)])
        held = np.arange(k - e + 1) > 0
        if t["status"] == "STOP":
            held[-1] = False
        pnl = np.diff(value, prepend=0.0) - side * np.nan_to_num(a["fund_hourly"][e:k + 1]) * held
        pnl[0] -= core.COST / 2
        if t["status"] != "PENDING":
            pnl[-1] -= core.COST / 2
        by_d = pd.Series(pnl, index=a["_index"][e:k + 1]).groupby(lambda ts: ts.floor("D")).sum()
        by_d = by_d[by_d.index >= k_start_day]
        if len(by_d):
            d0 = by_d.index[0]
            all_days.update(by_d.index)
            per_trade.append((d0, t["symbol"], side, float(c[e]), by_d))
    eq, peak, dd = float(start_eq), float(start_eq), 0.0
    skipped, total_tr = 0, len(per_trade)
    real_w = {}
    days = sorted(all_days)
    for d in days:
        for idx, (d0, sym, side, px, _) in enumerate(per_trade):
            if d0 == d and idx not in real_w:
                q = target_qty(side * F, eq, px, sym)
                if not q:
                    skipped += 1
                    real_w[idx] = 0.0
                else:
                    real_w[idx] = abs(q) * px / eq
        day_net = 0.0
        for idx, (_, _, _, _, by_d) in enumerate(per_trade):
            if idx in real_w and real_w[idx] > 0.0 and d in by_d.index:
                day_net += real_w[idx] * float(by_d.loc[d])
        eq = max(0.0, eq * (1.0 + day_net))
        peak = max(peak, eq)
        dd = min(dd, (eq / peak - 1.0) if peak > 0 else -1.0)
    tot_pct = (eq / start_eq - 1.0) * 100.0 if start_eq > 0 else 0.0
    return dict(start=start_eq, equity=round(eq, 2), total_pct=round(tot_pct, 2), max_dd_pct=round(dd * 100.0, 2),
                days=len(days), skipped_trades=skipped, total_trades=total_tr)


def trend_long_daily(data, start):
    """TREND_LONG: per coin weight = max(tsmom, 0) x min(2, 0.20 / 30-day vol of 00:00 closes), 1/3 of capital, decided at 00:00 and held 24h."""
    parts = []
    for s, arr in data.items():
        idx = arr["_index"]
        c = pd.Series(arr["close"], index=idx)
        fund = pd.Series(arr["fund_hourly"], index=idx)
        days = idx[idx.hour == 0]
        cd = c.reindex(days)
        vol = cd.pct_change().rolling(30, min_periods=20).std() * np.sqrt(365)
        w = (pd.Series(arr["tsmom"], index=idx).reindex(days).clip(lower=0) * (0.20 / vol).clip(upper=2.0)).fillna(0.0) / 3
        nxt = cd.shift(-1)
        f24 = fund.rolling(24).sum().shift(-24).reindex(days)
        net = w * (nxt / cd - 1) - w * f24 - (w - w.shift(1).fillna(0.0)).abs() * TREND_COST
        parts.append(net[(net.index >= start) & nxt.notna()])
    return pd.concat(parts, axis=1).fillna(0.0).sum(axis=1) if parts else pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
H = 3_600_000


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "tradebotu-k2c4-paper"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def merge(path, new, key="timestamp"):
    old = pd.read_parquet(path) if path.exists() else None
    d = new if old is None else pd.concat([old, new], ignore_index=True)
    d[key] = pd.to_datetime(d[key], utc=True)
    d = d.drop_duplicates(key, keep="first").sort_values(key)  # append-only: an existing timestamp is never rewritten
    tmp = path.with_suffix(".tmp")
    d.to_parquet(tmp, index=False)
    tmp.replace(path)
    return d


def fetch(store, now_ms):
    errs = {}
    for s in SYMBOLS:
        try:
            rows = get(f"https://fapi.binance.com/fapi/v1/klines?symbol={s}USDT&interval=1h&limit=1000")
            k = pd.DataFrame([dict(timestamp=pd.Timestamp(int(r[0]), unit="ms", tz="UTC"), open=float(r[1]), high=float(r[2]), low=float(r[3]),
                                   close=float(r[4]), volume=float(r[5]), taker_buy_volume=float(r[9])) for r in rows if int(r[0]) + H <= now_ms])
            merge(store / f"perp_{s}.parquet", k)
            rows = get(f"https://api.binance.com/api/v3/klines?symbol={s}USDT&interval=1h&limit=1000")
            merge(store / f"spot_{s}.parquet", pd.DataFrame([dict(timestamp=pd.Timestamp(int(r[0]), unit="ms", tz="UTC"), close=float(r[4]))
                                                               for r in rows if int(r[0]) + H <= now_ms]))
            rows = get(f"https://fapi.binance.com/futures/data/openInterestHist?symbol={s}USDT&period=1h&limit=500")
            merge(store / f"oi_{s}.parquet", pd.DataFrame([dict(timestamp=pd.Timestamp(int(r["timestamp"]), unit="ms", tz="UTC"),
                                                                 sum_open_interest=float(r["sumOpenInterest"])) for r in rows if int(r["timestamp"]) <= now_ms]))
            start = int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=20)).timestamp() * 1000)
            rows = get(f"https://fapi.binance.com/fapi/v1/fundingRate?symbol={s}USDT&startTime={start}&limit=1000")
            merge(store / f"funding_{s}.parquet", pd.DataFrame([dict(timestamp=pd.Timestamp(int(r["fundingTime"]), unit="ms", tz="UTC"),
                                                                     funding_rate=float(r["fundingRate"])) for r in rows if int(r["fundingTime"]) <= now_ms]))
        except Exception as e:
            errs[s] = repr(e)[:200]
    end = pd.Timestamp(now_ms, unit="ms", tz="UTC").floor("h")
    for prod, name in [(f"{s}-USD", f"cb_{s}") for s in SYMBOLS] + [("USDT-USD", "cb_USDT")]:
        try:
            st = end - pd.Timedelta(hours=290)
            q = urllib.parse.urlencode(dict(granularity=3600, start=st.strftime("%Y-%m-%dT%H:%M:%SZ"), end=end.strftime("%Y-%m-%dT%H:%M:%SZ")))
            rows = get(f"https://api.exchange.coinbase.com/products/{prod}/candles?{q}")
            merge(store / f"{name}.parquet", pd.DataFrame([dict(timestamp=pd.Timestamp(int(r[0]), unit="s", tz="UTC"), close=float(r[4]))
                                                           for r in rows if int(r[0]) * 1000 + H <= now_ms]))
        except Exception as e:
            errs[name] = repr(e)[:200]
    return errs


def daily_mtm(trades, data):
    parts = []
    for t in trades:
        a = data[t["symbol"]]
        e, k, side = t["j"], t["exit_j"], t["side"]
        c = a["close"]
        value = np.array([side * (c[i] / c[e] - 1) for i in range(e, k)] + [side * (t["exit"] / c[e] - 1)])
        held = np.arange(k - e + 1) > 0  # settlements in (e, k]; a stop inside bar k exits before the one at k (as k2c4_core.execute)
        if t["status"] == "STOP":
            held[-1] = False
        pnl = np.diff(value, prepend=0.0) - side * np.nan_to_num(a["fund_hourly"][e:k + 1]) * held
        pnl[0] -= core.COST / 2
        if t["status"] != "PENDING":
            pnl[-1] -= core.COST / 2
        parts.append(pd.Series(F * pnl, index=a["_index"][e:k + 1]))
    if not parts:  # keep a DatetimeIndex so period filters work (pandas 3 refuses RangeIndex >= Timestamp)
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    s = pd.concat(parts).groupby(level=0).sum()
    return s.groupby(s.index.floor("D")).sum()


def execution_items(logged, data):
    """core.execute inputs from the decision log. A decision first seen after its bar (recorder down, inputs arrived late) is entered at the bar
    it was discovered on (exec_time), not backdated to the signal bar (2026-10-19 audit F3); dropped when that is past the playbook hold."""
    items = []
    for d in logged:
        arr = data[d["symbol"]]
        t = pd.Timestamp(d.get("exec_time") or d["time"])
        if t - pd.Timestamp(d["time"]) >= pd.Timedelta(hours=HOLD[d["playbook"]]):
            continue
        j = arr["_index"].get_indexer([t])[0]
        if j >= 0:
            items.append((dict(playbook=d["playbook"], symbol=d["symbol"], j=int(j), time=t, side=d["side"]), arr))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--seed-dir")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--now-ms", type=int)
    ap.add_argument("--start-ms", type=int)
    a = ap.parse_args()
    k_start = pd.Timestamp(a.start_ms or K_START_MS, unit="ms", tz="UTC")
    state = Path(a.state)
    out = state / "k2c4"
    store = out / "store"
    store.mkdir(parents=True, exist_ok=True)
    now_ms = a.now_ms or int(time.time() * 1000)
    if a.seed_dir:
        for p in Path(a.seed_dir).glob("*.parquet"):
            if not (store / p.name).exists():
                merge(store / p.name, pd.read_parquet(p))
    errs = {} if a.no_fetch else fetch(store, now_ms)
    end = pd.Timestamp(now_ms, unit="ms", tz="UTC").floor("h")
    data, new_dec = {}, []
    log = out / "decisions.jsonl"
    logged = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []
    seen = {(d["playbook"], d["symbol"], d["time"]) for d in logged}
    for s in SYMBOLS:
        perp = pd.read_parquet(store / f"perp_{s}.parquet")
        grid = pd.date_range(pd.to_datetime(perp["timestamp"], utc=True).min() + pd.Timedelta(hours=1), end, freq="h", tz="UTC")
        arr = kf.arrays(perp, pd.read_parquet(store / f"spot_{s}.parquet"), pd.read_parquet(store / f"cb_{s}.parquet"), pd.read_parquet(store / "cb_USDT.parquet"),
                        pd.read_parquet(store / f"oi_{s}.parquet"), pd.read_parquet(store / f"funding_{s}.parquet"), grid)
        data[s] = arr
        for d in core.decisions(arr, grid, s):
            if d["time"] >= k_start and (d["playbook"], s, cp.iso(int(d["time"].timestamp() * 1000))) not in seen:
                row = dict(playbook=d["playbook"], symbol=s, time=cp.iso(int(d["time"].timestamp() * 1000)), side=d["side"],
                           close=float(arr["close"][d["j"]]), decided_at=cp.iso(now_ms), exec_time=cp.iso(int(end.timestamp() * 1000)))
                new_dec.append(row)
    if new_dec:
        with log.open("a", encoding="utf-8") as fh:
            for r in sorted(new_dec, key=lambda r: (r["time"], r["symbol"], r["playbook"])):
                fh.write(json.dumps(r) + "\n")
    logged += new_dec
    items = execution_items(logged, data)
    trades, skipped = core.execute(items, HOLD)
    k_daily = daily_mtm(trades, data)
    legs = json.loads((state / "legs" / "legs.json").read_text(encoding="utf-8")) if (state / "legs" / "legs.json").exists() else {"days": []}
    a_daily = pd.Series({pd.Timestamp(r["time"]).floor("D"): r["A"] for r in legs.get("days", []) if r["status"] == "DONE"}, dtype=float)
    days = sorted(set(a_daily.index))
    port = pd.Series({d: W_CROWD * a_daily.get(d, 0.0) + W_K2C4 * float(k_daily.get(d, 0.0)) for d in days}, dtype=float)
    f_daily = pd.Series({pd.Timestamp(r["time"]).floor("D"): r["F"] for r in legs.get("days", []) if r["status"] == "DONE" and "F" in r}, dtype=float)
    port_f1 = pd.Series({d: W_F1["CROWD"] * f_daily.get(d, 0.0) + W_F1["K2C4"] * float(k_daily.get(d, 0.0)) for d in sorted(f_daily.index)}, dtype=float)
    t_daily = trend_long_daily(data, pd.Timestamp("2026-10-14", tz="UTC"))
    port3 = pd.Series({d: W3["CROWD"] * a_daily.get(d, 0.0) + W3["K2C4"] * float(k_daily.get(d, 0.0)) + W3["TREND"] * float(t_daily.get(d, 0.0))
                       for d in days if d in t_daily.index}, dtype=float)

    def summ(x):
        if len(x) == 0:
            return dict(days=0, total_pct=0.0, max_dd_pct=0.0)
        eq = (1 + x).cumprod()
        return dict(days=int(len(x)), total_pct=round(float((eq.iloc[-1] - 1) * 100), 2), max_dd_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2))
    summary = dict(K2C4=summ(k_daily[k_daily.index >= k_start.floor("D")]), A=summ(a_daily), PORTFOLIO=summ(port),
                   TREND_LONG=summ(t_daily), PORTFOLIO3=summ(port3), F1=summ(f_daily), PORTFOLIO_F1=summ(port_f1))
    tr_out = [dict(playbook=t["playbook"], symbol=t["symbol"], side=t["side"], entry_time=cp.iso(int(t["entry_time"].timestamp() * 1000)), status=t["status"],
                   entry=t["entry"], stop=t["stop"], exit=t["exit"], net_pct=round(t["net"] * 100, 3)) for t in trades]
    notified = set(json.loads((out / "notified.json").read_text(encoding="utf-8"))) if (out / "notified.json").exists() else set()
    before = set(notified)
    msgs = []
    for t in tr_out:
        side = "LONG" if t["side"] > 0 else "SHORT"
        k_open = f"open|{t['playbook']}|{t['symbol']}|{t['entry_time']}"
        if k_open not in notified:
            msgs.append(f"{t['playbook']} {t['symbol']} {side} acildi @ {t['entry']:.2f} | yapisal stop {t['stop']:.2f} | tutma {HOLD[t['playbook']]} s | boyut %{F * 100:.0f} (portfoyde x{W_K2C4})")
            notified.add(k_open)
        k_close = f"close|{t['playbook']}|{t['symbol']}|{t['entry_time']}"
        if t["status"] in ("TIME", "STOP") and k_close not in notified:
            msgs.append(f"{t['playbook']} {t['symbol']} {side} kapandi ({'stop' if t['status'] == 'STOP' else 'sure'}) @ {t['exit']:.2f} | net {t['net_pct']:+.2f}%")
            notified.add(k_close)
    if days:
        dk = f"day|{days[-1].date()}"
        if dk not in notified:
            # main line CROWD-F1 + K2C4 (user, 2026-10-23); the others are comparison only (TREND_LONG adds nothing to F1 + K2C4: audit ledger)
            if len(port_f1) and port_f1.index[-1] == days[-1]:
                msgs.append(f"ANA portfoy (0.73 x CROWD-F1 + 1.75 x K2C4) {days[-1].date()}: gun {port_f1.iloc[-1] * 100:+.2f}% | toplam {summary['PORTFOLIO_F1']['total_pct']:+.2f}% "
                            f"| DD {summary['PORTFOLIO_F1']['max_dd_pct']:.2f}% | F1 toplam {summary['F1']['total_pct']:+.2f}% | K2C4 toplam {summary['K2C4']['total_pct']:+.2f}%")
            msgs.append(f"Karsilastirma: CROWD-A + K2C4 toplam {summary['PORTFOLIO']['total_pct']:+.2f}% (DD {summary['PORTFOLIO']['max_dd_pct']:.2f}%)"
                        + (f" | uclu (+TREND_LONG) toplam {summary['PORTFOLIO3']['total_pct']:+.2f}% (DD {summary['PORTFOLIO3']['max_dd_pct']:.2f}%)" if len(port3) else ""))
            notified.add(dk)
    tg = None
    if msgs and not a.no_telegram and not a.no_fetch:
        tg = cp.telegram("TradeBOTU K2C4 + portfoy (paper)\n" + "\n".join(msgs) + "\nPaper kayit: emir yok, anahtar yok.")
        if not tg:  # not sent: retry these messages on the next run
            notified = before
    cp.atomic_write(out / "notified.json", json.dumps(sorted(notified)))
    lots = dict(K2C4={str(int(c)): k2c4_lot_book(trades, data, k_start.floor("D"), c) for c in LOT_SIZES})
    res = dict(schema_version="k2c4_paper_v1", now=cp.iso(now_ms), k_start=str(k_start), errors=errs, new_decisions=len(new_dec), logged_decisions=len(logged),
               skipped=skipped, summary=summary, lots=lots, trades=tr_out, telegram={True: "SENT", False: "FAILED", None: "NONE"}[tg],
               latest_inputs={s: {k: (None if not np.isfinite(data[s][k][-1]) else round(float(data[s][k][-1]), 4))
                                  for k in ("close", "tsmom", "ret_72h_z", "oi_72h_z", "funding_z", "cb_premium_z", "pcvd72_z")} for s in SYMBOLS},
               store_last={p.stem: str(pd.read_parquet(p)["timestamp"].max()) for p in store.glob("*.parquet")})
    cp.atomic_write(out / "k2c4.json", json.dumps(res, indent=1, default=str))
    print(json.dumps(dict(now=res["now"], new=len(new_dec), trades=len(tr_out), summary=summary, errors=errs, telegram=res["telegram"])))


if __name__ == "__main__":
    main()
    # The work and its state files are done here. On some runs the C++ thread pools of pyarrow / numpy abort during interpreter
    # teardown ("terminate called without an active exception", rc -6: 2026-10-28, 10-30, 11-12, 11-21 x2), which marked the step
    # failed and fired the unit alert. Skip the teardown; an error inside main() still raises before this line.
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
