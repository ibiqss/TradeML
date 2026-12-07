"""xsm_paper (stdlib recorder) must reproduce the research rule code exactly."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import binance_alts_study as bas  # noqa: E402
import xsm_paper as xp  # noqa: E402

DAYMS = 86_400_000


def panel(n_days=140, n_coins=24, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_days, freq="D", tz="UTC")
    cols = [f"C{i:02d}USDT" for i in range(n_coins)]
    close = pd.DataFrame(np.exp(np.cumsum(rng.normal(0, 0.06, (n_days, n_coins)), axis=0)) * 10, index=idx, columns=cols)
    close.iloc[:60, 5] = np.nan  # late listing
    close.iloc[100:, 7] = np.nan  # delisting
    qvol = pd.DataFrame(rng.uniform(5e6, 40e6, (n_days, n_coins)), index=idx, columns=cols)
    return close, qvol


def to_kl(close, qvol, rng=np.random.default_rng(9)):
    """close at panel day d = kline opened d - 1."""
    out = {}
    for s in close.columns:
        kl = {}
        prev = None
        for d, c in close[s].items():
            if np.isnan(c):
                prev = None
                continue
            t = int(d.value // 10**6 // DAYMS) - 1
            o = prev if prev is not None else c
            hi, lo = max(o, c) * (1 + rng.uniform(0, 0.3)), min(o, c) * (1 - rng.uniform(0, 0.3))
            kl[t] = [o, hi, lo, c, float(qvol.at[d, s])]
            prev = c
        out[s] = kl
    return out


def test_selection_matches_research():
    close, qvol = panel()
    kl = to_kl(close, qvol)
    elig = bas.eligible_mask(close, qvol)
    for k, wd in ((4, 6), (3, 2), (8, 0)):
        ref = bas.build_xs_momentum_weights(close, elig, "7D", k=k, rebal_weekday=wd)
        n = 0
        for d in close.index[40:]:
            if d.weekday() != wd:
                continue
            D = int(d.value // 10**6 // DAYMS)
            assert xp.weekday(D) == wd
            sc = {s: x for s, x in ((s, xp.score(kl[s], D)) for s in close.columns) if x is not None}
            got = xp.select(sc, k)
            want = {s: v for s, v in ref.loc[d].items() if v != 0}
            assert got.keys() == want.keys() and all(abs(got[s] - want[s]) < 1e-12 for s in got), (k, wd, d)
            n += len(got)
        assert n > 0


def test_leg_matches_research_daily_model():
    import smart_stops_study as ss
    close, qvol = panel(seed=5)
    kl = to_kl(close, qvol)
    for s in close.columns[:10]:
        k = kl[s]
        ks = pd.DataFrame({t: dict(zip(("open", "high", "low", "close"), v[:4])) for t, v in k.items()}).T
        ks.index = pd.to_datetime(ks.index.astype("int64") * DAYMS, unit="ms", utc=True)
        fd = {t: 0.0001 * (t % 3) for t in k}
        fds = {pd.Timestamp(t * DAYMS, unit="ms", tz="UTC"): v for t, v in fd.items()}
        for d0 in list(k)[30:90:9]:
            for side in (1.0, -1.0):
                a, how_a, _ = xp.leg(k, fd, d0, side)
                b, how_b = ss.simulate_leg_chandelier(ks, fds, pd.Timestamp(d0 * DAYMS, unit="ms", tz="UTC"), 7, side, 0.05, None, 0.5,
                                                      entry_cost=bas.TAKER_SIDE, exit_cost=bas.TAKER_SIDE, stop_slip=0.0005,
                                                      delist_pen=bas.DELIST_PENALTY)
                assert (how_a == "stop") == (how_b in ("stop", "trail_stop")) and (how_a == "delist") == (how_b == "delist")
                assert len(a) == len(b) and max(abs(a[t] - b.iloc[i]) for i, t in enumerate(sorted(a))) < 1e-12


def test_minute_fill_matches_research():
    import xsm_stops_minute as xm
    bars = [[0, 100, 101, 99, 100], [60_000, 96, 97, 90, 92]]
    m = pd.DataFrame([b[1:] for b in bars], columns=["open", "high", "low", "close"])
    for side, lvl in ((1, 95.0), (-1, 98.0)):
        assert xp.minute_fill(bars, side, lvl) == xm.minute_fill(m, side, lvl, "mid")


def test_ledger_end_to_end(tmp_path):
    close, qvol = panel(seed=7)
    kl = to_kl(close, qvol)
    st = xp.Store(tmp_path)
    for s, k in kl.items():
        st.save_kl(s, k)
    syms = list(close.columns)
    last = max(max(k) for k in kl.values())
    n = 0
    for D in range(last - 20, last + 1):
        n += xp.decide(st, syms, D * DAYMS + 300_000, fetch=False)
    assert n == 21 * 8  # 6 primary sub-books (k 3..8) + 2 shadow sub-books (SBTC, LCAP) per day
    assert xp.decide(st, syms, last * DAYMS + 300_000, fetch=False) == 0  # idempotent
    rows = xp.read_jsonl(st.decisions)
    for r in rows:  # entry open = kline open of the decision day
        for s, x in r["legs"].items():
            x["open"] = kl[s].get(r["day"], [None])[0]
    st.decisions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = xp.ledger(st, (last + 1) * DAYMS + 600_000, fetch=False)
    assert out["books"]["XSM_7D_K4"]["days"] > 0 and out["books"]["XSM_ENS"]["days"] > 0
    assert out["books"]["XSM_LCAP"]["days"] > 0 and out["books"]["XSM_LCAP_BH"]["days"] > 0
    assert out["books"]["XSM_SBTC"]["days"] == 0  # no BTCUSDT in synthetic C00..C23 panel
    k4 = [r for r in rows if r["sub"] == "K4_W6"]
    assert k4 and all(len(r["legs"]) == 8 for r in k4)


def test_btc_regime_matches_pandas_reference():
    rng = np.random.default_rng(11)
    idx = pd.date_range("2024-01-01", periods=90, freq="D", tz="UTC")
    # Calm ~35% ann vol first 55 days (FULL), then steady -20% slide (BRAKE)
    btc = pd.Series(np.exp(np.cumsum(rng.normal(0.002, 0.018, 90))) * 50_000, index=idx)
    btc.iloc[55:] *= np.linspace(1.0, 0.78, len(btc) - 55)
    close_df = pd.DataFrame({"BTCUSDT": btc})
    qvol_df = pd.DataFrame({"BTCUSDT": np.full(90, 5e8)}, index=idx)
    kl = to_kl(close_df, qvol_df)["BTCUSDT"]

    r30_ref = btc.pct_change(30)
    v20_ref = btc.pct_change().rolling(20, min_periods=15).std() * np.sqrt(365)
    saw_brake, saw_full = False, False
    for d in close_df.index[35:]:
        D = int(d.value // 10**6 // DAYMS)
        r30, v20, brake, mult = xp.btc_regime(kl, D)
        assert abs(r30 - float(r30_ref.loc[d])) < 1e-12
        assert abs(v20 - float(v20_ref.loc[d])) < 1e-12
        want_brake = (r30 < -0.07) or (v20 > 0.55)
        assert brake is want_brake and mult == (0.25 if want_brake else 1.0)
        saw_brake |= brake
        saw_full |= not brake
    assert saw_brake and saw_full


def test_shadow_selection_and_bh_scaling_parity(tmp_path):
    close, qvol = panel(n_days=90, n_coins=20, seed=17)
    # Rename coin 0 to BTCUSDT and make it fall -15% over last 30 days -> BTC brake active
    close = close.rename(columns={"C00USDT": "BTCUSDT"})
    qvol = qvol.rename(columns={"C00USDT": "BTCUSDT"})
    close.loc[close.index[55]:, "BTCUSDT"] *= np.linspace(1.0, 0.80, len(close) - 55)
    # Give BTCUSDT low volatility and steady negative return so BTC is even in bottom scores (tests exclusion!)
    # Give C01USDT a +120% 7-day parabolic spike at day 70 so LCAP must exclude it from longs
    close.loc[close.index[70], "C01USDT"] = close.loc[close.index[63], "C01USDT"] * 2.20
    qvol["C01USDT"] = 50e6
    qvol["BTCUSDT"] = 500e6

    kl = to_kl(close, qvol)
    d70 = close.index[70]
    D70 = int(d70.value // 10**6 // DAYMS)
    sc = {s: x for s, k in kl.items() if (x := xp.score(k, D70)) is not None}
    r7s = {s: xp.ret7(kl[s], D70) for s in sc}
    assert r7s["C01USDT"] > 0.50

    w_base = xp.select(sc, 4)
    w_lcap = xp.select_lcap(sc, r7s, 4, 0.50)
    w_sbtc = xp.select_sbtc(sc, True, 4)

    assert "C01USDT" in w_base and w_base["C01USDT"] > 0
    assert "C01USDT" not in w_lcap  # parabolic >50% coin filtered out of LCAP longs
    assert len([s for s, v in w_lcap.items() if v > 0]) == 4 and len([s for s, v in w_lcap.items() if v < 0]) == 4
    assert w_sbtc["BTCUSDT"] == 0.5 and len([s for s, v in w_sbtc.items() if v < 0]) == 4

    # End-to-end ledger: on a day with BTC brake active, XSM_SBTC_BH daily net == 0.25 * XSM_SBTC daily net
    st = xp.Store(tmp_path)
    for s, k in kl.items():
        st.save_kl(s, k)
    syms = list(close.columns)
    D_dec = int(close.index[75].value // 10**6 // DAYMS)
    _, _, brake, mult = xp.btc_regime(kl["BTCUSDT"], D_dec)
    assert brake is True and mult == 0.25
    xp.decide(st, syms, D_dec * DAYMS + 300_000, fetch=False)
    rows = xp.read_jsonl(st.decisions)
    for r in rows:
        for s, x in r["legs"].items():
            x["open"] = kl[s].get(r["day"], [None])[0]
    st.decisions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = xp.ledger(st, (D_dec + 5) * DAYMS + 600_000, fetch=False)
    assert out["btc_regime"]["btc_brake"] is True and out["btc_regime"]["bh_mult"] == 0.25
    for raw_k, bh_k in (("XSM_SBTC", "XSM_SBTC_BH"), ("XSM_LCAP", "XSM_LCAP_BH")):
        r_raw = out["books"][raw_k]["daily"]
        r_bh = out["books"][bh_k]["daily"]
        assert len(r_raw) == 5 and len(r_bh) == 5
        for a, b in zip(r_raw, r_bh):
            assert a["day"] == b["day"] and abs(b["net"] - 0.25 * a["net"]) < 2e-6


def test_universe_matches_research_filter():
    mk = lambda s: dict(symbol=s, contractType="PERPETUAL", quoteAsset="USDT", status="TRADING")  # noqa: E731
    info = dict(symbols=[mk("BTCUSDT"), mk("币安USDT"), mk("PAXGUSDT"), mk("XAUTUSDT"), dict(mk("ETHUSDT"), status="SETTLING"),
                         dict(mk("BTCUSDT_261225"), contractType="CURRENT_QUARTER"), dict(mk("ETHBTC"), quoteAsset="BTC")])
    assert xp.universe(info) == ["BTCUSDT"]


def test_xsm_lot_books_filters_and_small_account_skips(tmp_path):
    info = dict(symbols=[
        dict(symbol="BTCUSDT", filters=[dict(filterType="LOT_SIZE", stepSize="0.001", minQty="0.001"), dict(filterType="MIN_NOTIONAL", notional="50")]),
        dict(symbol="SOLUSDT", filters=[dict(filterType="LOT_SIZE", stepSize="0.01", minQty="0.01"), dict(filterType="MIN_NOTIONAL", notional="5")]),
    ])
    flts = xp.parse_exchange_filters(info)
    assert flts["BTCUSDT"] == [0.001, 0.001, 50.0] and flts["SOLUSDT"] == [0.01, 0.01, 5.0]
    # 0.125 * 200 = $25 < $50 BTC min notional -> skipped; $25 >= $5 SOL -> executes
    assert xp.target_qty(0.125, 200.0, 60000.0, tuple(flts["BTCUSDT"])) == 0.0
    assert xp.target_qty(0.125, 200.0, 100.0, tuple(flts["SOLUSDT"])) == 0.25

    close, qvol = panel(seed=11)
    kl = to_kl(close, qvol)
    st = xp.Store(tmp_path)
    for s, k in kl.items():
        st.save_kl(s, k)
    last = max(max(k) for k in kl.values())
    for D in range(last - 10, last + 1):
        xp.decide(st, list(close.columns), D * DAYMS + 300_000, fetch=False)
    rows = xp.read_jsonl(st.decisions)
    for r in rows:
        for s, x in r["legs"].items():
            x["open"] = kl[s].get(r["day"], [None])[0]
    st.decisions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = xp.ledger(st, (last + 1) * DAYMS + 600_000, fetch=False)
    for book in ("XSM_7D_K4", "XSM_ENS", "XSM_SBTC_BH", "XSM_LCAP_BH", "XSM_SBTC", "XSM_LCAP"):
        assert "200" in out["lots"][book] and "1000" in out["lots"][book]
    # XSM_7D_K4 has 1 sub-book -> $25/leg at $200, fits every alt leg -> closely tracks unlimited!
    un_pct = (out["books"]["XSM_7D_K4"]["equity"] - 1.0) * 100.0
    assert out["lots"]["XSM_7D_K4"]["200"]["skipped_sym_days"] == 0
    assert abs(out["lots"]["XSM_7D_K4"]["1000"]["total_pct"] - un_pct) < 0.05
    # With huge equity, lot book matches unlimited XSM_7D_K4 to rounding precision
    orig_sizes = xp.LOT_SIZES
    try:
        xp.LOT_SIZES = (1e9,)
        out_big = xp.ledger(st, (last + 1) * DAYMS + 600_000, fetch=False)
        assert abs(out_big["lots"]["XSM_7D_K4"]["1000000000"]["total_pct"] - un_pct) < 0.02
    finally:
        xp.LOT_SIZES = orig_sizes


def test_leg_spike_matches_research_exact():
    import xsm_quant_harvest as xqh
    close, qvol = panel(seed=13)
    kl = to_kl(close, qvol)
    rule = dict(xqh.RULES[0][2])  # BOTH_SPIKE_30S
    checked, tp_count = 0, 0
    for s in close.columns[:10]:
        k = kl[s]
        ks = pd.DataFrame({t: dict(zip(("open", "high", "low", "close"), v[:4])) for t, v in k.items()}).T
        ks.index = pd.to_datetime(ks.index.astype("int64") * DAYMS, unit="ms", utc=True)
        fd = {t: 0.0001 * (t % 3) for t in k}
        fds = pd.Series({pd.Timestamp(t * DAYMS, unit="ms", tz="UTC"): v for t, v in fd.items()})
        for d0 in list(k)[35:95:7]:
            sig = xp.sigma30(k, d0)
            for side in (1.0, -1.0):
                a, how_a, _ = xp.leg_spike(k, fd, d0, side, sig)
                b, meta_b = xqh.simulate_xsm_leg(ks, fds, pd.Timestamp(d0 * DAYMS, unit="ms", tz="UTC"), side, sig or 0.05, rule)
                assert how_a == meta_b["how"]
                assert len(a) == len(b)
                if a:
                    assert max(abs(a[t] - b[pd.Timestamp(t * DAYMS, unit="ms", tz="UTC")]) for t in a) < 1e-12
                checked += 1
                if how_a == "tp":
                    tp_count += 1
    assert checked > 50 and tp_count > 0


def test_leg_spike_stop_first_and_through_fill():
    # Single synthetic coin with sig30=0.05 -> dist = clip(3*0.05, 0.10, 0.45) = 0.15 -> long TP at 115.0, stop at 50.0
    # Case 1: Both stop (lo=45) and TP (hi=120) hit on day 0 -> conservative stop-first tie-break wins!
    kl_both = {10: [100.0, 120.0, 45.0, 80.0, 20e6]}
    rows, how, info = xp.leg_spike(kl_both, {}, 10, 1.0, 0.05)
    assert how == "stop" and info["kind"] == "stop" and abs(rows[10] - (-0.50 - 2 * xp.TAKER - xp.SLIP)) < 1e-12

    # Case 2: High hits 115.20 (+17 bps past 115.0) -> maker fills, through50 (needs 115.575) does NOT fill!
    kl_touch = {10: [100.0, 115.20, 99.0, 102.0, 20e6], 11: [102.0, 103.0, 101.0, 102.0, 20e6]}
    r_m, h_m, _ = xp.leg_spike(kl_touch, {}, 10, 1.0, 0.05, last_final=11, tp_cost=xp.MAKER_TP, through_bps=0.0)
    r_t, h_t, _ = xp.leg_spike(kl_touch, {}, 10, 1.0, 0.05, last_final=11, tp_cost=xp.TAKER, through_bps=0.0050)
    assert h_m == "tp" and len(r_m) == 1 and abs(r_m[10] - (0.15 - xp.MAKER_TP - xp.TAKER)) < 1e-12
    assert h_t == "open" and len(r_t) == 2

    # Case 3: High hits 116.0 (+87 bps past 115.0) -> both fill at 115.0, through50 pays TAKER instead of MAKER_TP
    kl_pass = {10: [100.0, 116.0, 99.0, 102.0, 20e6]}
    r_m2, h_m2, _ = xp.leg_spike(kl_pass, {}, 10, 1.0, 0.05, tp_cost=xp.MAKER_TP, through_bps=0.0)
    r_t2, h_t2, _ = xp.leg_spike(kl_pass, {}, 10, 1.0, 0.05, tp_cost=xp.TAKER, through_bps=0.0050)
    assert h_m2 == "tp" and h_t2 == "tp"
    assert abs((r_m2[10] - r_t2[10]) - (xp.TAKER - xp.MAKER_TP)) < 1e-12


def test_ledger_spike_books_and_legacy_decisions_backcompat(tmp_path):
    close, qvol = panel(seed=19)
    kl = to_kl(close, qvol)
    st = xp.Store(tmp_path)
    for s, k in kl.items():
        st.save_kl(s, k)
    last = max(max(k) for k in kl.values())
    for D in range(last - 14, last + 1):
        xp.decide(st, list(close.columns), D * DAYMS + 300_000, fetch=False)
    rows = xp.read_jsonl(st.decisions)
    for r in rows:
        for s, x in r["legs"].items():
            x["open"] = kl[s].get(r["day"], [None])[0]
    st.decisions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out_with_sig = xp.ledger(st, (last + 1) * DAYMS + 600_000, fetch=False)

    # Strip sig30 (simulates historical server decisions.jsonl before this upgrade) -> identical ledger!
    for r in rows:
        for x in r["legs"].values():
            x.pop("sig30", None)
    st.decisions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out_legacy = xp.ledger(st, (last + 1) * DAYMS + 600_000, fetch=False)

    for book in ("XSM_7D_K4_SPK30", "XSM_ALL7_SPK30", "XSM_ALL7_SPK30_50BP", "XSM_ENS_SPK30"):
        assert book in out_with_sig["books"] and out_with_sig["books"][book]["days"] > 0
        assert "200" in out_with_sig["lots"][book] and "1000" in out_with_sig["lots"][book]
        assert abs(out_with_sig["books"][book]["equity"] - out_legacy["books"][book]["equity"]) < 1e-5
    assert isinstance(out_with_sig["tp_events"], list) and len(out_with_sig["tp_events"]) > 0


def test_watch_records_tp_touches_isolated_from_stops_and_deduplicates_api(tmp_path, monkeypatch):
    st = xp.Store(tmp_path)
    d0 = 20_000
    # Two primary sub-books holding the SAME long coin (sig30=0.05 -> dist=0.15 -> tp_px=115.0)
    for sub in ("K4_W6", "K5_W6"):
        xp.append_jsonl(st.decisions, dict(sub=sub, day=d0, date="2024-10-04",
                                           legs={"AAAUSDT": dict(w=0.125, open=100.0, sig30=0.05)}))
    calls = []

    def fake_get(path):
        calls.append(path)
        if path == "/fapi/v1/ticker/price":
            return [{"symbol": "AAAUSDT", "price": "116.0"}]
        if "/klines" in path:
            return [[d0 * DAYMS, "115.5", "116.2", "115.0", "116.0"]]
        if "/depth" in path:
            return {"bids": [["115.9", "50"]], "asks": [["116.1", "40"]]}
        raise AssertionError(path)

    monkeypatch.setattr(xp, "get", fake_get)
    n_stop, n_tp = xp.watch(st, d0 * DAYMS + 3600_000)
    assert n_stop == 0 and n_tp == 2
    assert not st.stops.exists()  # stops.jsonl completely untouched!
    rows = xp.read_jsonl(st.tp_touches)
    assert len(rows) == 2 and all(r["tp_px"] == 115.0 and r["through_bps"] > 80 for r in rows)
    # Deduplicated: only ONE /klines and ONE /depth fetch even though 2 sub-books touched AAAUSDT!
    assert sum("/depth" in c for c in calls) == 1 and sum("/klines" in c for c in calls) == 1
    # Idempotent on second watch call
    n_stop2, n_tp2 = xp.watch(st, d0 * DAYMS + 3660_000)
    assert n_stop2 == 0 and n_tp2 == 0


def test_leg_spike_fq_matches_audit_exact():
    import xsm_fixed_qty_audit as xfqa
    close, qvol = panel(seed=13)
    kl = to_kl(close, qvol)
    checked, counts = 0, {"tp": 0, "stop": 0, "time": 0, "delist": 0}
    # Include C07USDT (delists at index 100 -> covers delist mid-leg) alongside normal coins
    for s in list(close.columns[:10]):
        k = kl[s]
        ks = pd.DataFrame({t: dict(zip(("open", "high", "low", "close"), v[:4])) for t, v in k.items()}).T
        ks.index = pd.to_datetime(ks.index.astype("int64") * DAYMS, unit="ms", utc=True)
        fd = {t: 0.0001 * ((t % 5) - 2) for t in k}
        fds = pd.Series({pd.Timestamp(t * DAYMS, unit="ms", tz="UTC"): v for t, v in fd.items()})
        day_list = list(k)[35:100:6]
        for d0 in day_list:
            sig = xp.sigma30(k, d0)
            if sig is None:
                continue
            for side in (1.0, -1.0):
                for tp_cost in (xp.MAKER_TP, xp.TAKER):
                    a, how_a, _ = xp.leg_spike_fq(k, fd, d0, side, sig, tp_cost=tp_cost)
                    b, meta_b = xfqa.simulate_leg_fixed_qty(
                        ks, fds, pd.Timestamp(d0 * DAYMS, unit="ms", tz="UTC"),
                        side, sig, tp_mult=3.0, tp_cost=tp_cost, intraday_fund_frac=0.5,
                    )
                    assert how_a == meta_b["how"]
                    assert len(a) == len(b)
                    if a:
                        err = max(abs(a[t] - b[pd.Timestamp(t * DAYMS, unit="ms", tz="UTC")]) for t in a)
                        assert err < 1e-12
                    checked += 1
                    if tp_cost == xp.MAKER_TP and how_a in counts:
                        counts[how_a] += 1
    # Also verify exact < 1e-12 parity on an explicit mid-leg delist path (narrow range so neither stop nor TP triggers first)
    delist_d0 = int(close.index[50].value // 10**6 // DAYMS)
    k_del = {delist_d0 + i: [100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 20e6] for i in range(4)}
    ks_del = pd.DataFrame({t: dict(zip(("open", "high", "low", "close"), v[:4])) for t, v in k_del.items()}).T
    ks_del.index = pd.to_datetime(ks_del.index.astype("int64") * DAYMS, unit="ms", utc=True)
    fd_del = {delist_d0 + i: 0.0002 * (i + 1) for i in range(4)}
    fds_del = pd.Series({pd.Timestamp(t * DAYMS, unit="ms", tz="UTC"): v for t, v in fd_del.items()})
    for side in (1.0, -1.0):
        a, how_a, _ = xp.leg_spike_fq(k_del, fd_del, delist_d0, side, 0.05)
        b, meta_b = xfqa.simulate_leg_fixed_qty(
            ks_del, fds_del, pd.Timestamp(delist_d0 * DAYMS, unit="ms", tz="UTC"),
            side, 0.05, tp_mult=3.0, tp_cost=xp.MAKER_TP, intraday_fund_frac=0.5,
        )
        assert how_a == "delist" and meta_b["how"] == "delist"
        assert len(a) == len(b)
        assert max(abs(a[t] - b[pd.Timestamp(t * DAYMS, unit="ms", tz="UTC")]) for t in a) < 1e-12
        counts["delist"] += 1

    assert checked > 100
    assert counts["tp"] > 0 and counts["stop"] > 0 and counts["time"] > 0 and counts["delist"] > 0


def test_leg_spike_fq_minute_fill_and_last_final():
    # Entry=100, day 0 closes at 120 -> locked q=0.01 (notional grows to 1.20), day 1 hits stop at 50 with minute fill 48
    kl = {
        10: [100.0, 122.0, 95.0, 120.0, 20e6],
        11: [118.0, 119.0, 46.0, 52.0, 20e6],
        12: [52.0, 54.0, 50.0, 53.0, 20e6],
    }
    fd = {10: 0.001, 11: 0.002}
    # sig30=0.10 -> dist=0.30 -> day 0 TP=130 (not hit), day 1 TP=156 (not hit), stop=50 hit
    rows, how, info = xp.leg_spike_fq(kl, fd, 10, 1.0, 0.10, fill=lambda t, lvl: 48.0 if t == 11 else None)
    assert how == "stop" and info["minute_fill"] == 48.0
    want_d0 = 0.01 * (120.0 - 100.0) - 1.0 * (100.0 / 100.0) * 0.001 - xp.TAKER
    want_d1 = 0.01 * (48.0 - 120.0) - 1.0 * (120.0 / 100.0) * 0.002 * 0.5 - (48.0 / 100.0) * xp.TAKER
    assert abs(rows[10] - want_d0) < 1e-12
    assert abs(rows[11] - want_d1) < 1e-12

    # last_final=10 stops early as open without horizon exit fee
    rows_open, how_open, _ = xp.leg_spike_fq(kl, fd, 10, 1.0, 0.10, last_final=10)
    assert how_open == "open" and len(rows_open) == 1 and abs(rows_open[10] - want_d0) < 1e-12


def test_ledger_fq_books_parallel_and_preserve_existing_books(tmp_path):
    close, qvol = panel(seed=19)
    kl = to_kl(close, qvol)
    st = xp.Store(tmp_path)
    for s, k in kl.items():
        st.save_kl(s, k)
    last = max(max(k) for k in kl.values())
    for D in range(last - 14, last + 1):
        xp.decide(st, list(close.columns), D * DAYMS + 300_000, fetch=False)
    rows = xp.read_jsonl(st.decisions)
    for r in rows:
        for s, x in r["legs"].items():
            x["open"] = kl[s].get(r["day"], [None])[0]
    st.decisions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = xp.ledger(st, (last + 1) * DAYMS + 600_000, fetch=False)

    # New FQ books present in both books and lots ($200 & $1000)
    for book in ("XSM_7D_K4_SPK30_FQ", "XSM_ALL7_SPK30_FQ"):
        assert book in out["books"] and out["books"][book]["days"] > 0
        assert "200" in out["lots"][book] and "1000" in out["lots"][book]

    # Existing books remain completely unchanged: recompute XSM_7D_K4_SPK30 and XSM_ALL7_SPK30 directly from leg_spike
    last_final = (last + 1) - 1
    for name, wds in (("XSM_7D_K4_SPK30", (6,)), ("XSM_ALL7_SPK30", tuple(range(7)))):
        keys = [f"K4_W{wd}" for wd in wds]
        sub_d = {kk: {} for kk in keys}
        for r in rows:
            if r["sub"] not in sub_d:
                continue
            for s, x in r["legs"].items():
                side = 1.0 if x["w"] > 0 else -1.0
                srows, _, _ = xp.leg_spike(kl[s], {}, r["day"], side, x.get("sig30"), None, last_final)
                for t, v in srows.items():
                    sub_d[r["sub"]][t] = sub_d[r["sub"]].get(t, 0.0) + abs(x["w"]) * v
        days = sorted({t for kk in keys for t in sub_d[kk] if t <= last_final})
        eq = 1.0
        for t in days:
            eq *= 1.0 + sum(sub_d[kk].get(t, 0.0) for kk in keys) / len(keys)
        assert abs(out["books"][name]["equity"] - round(eq, 6)) == 0.0

    # At huge equity, single-sub-book FQ lot book matches unlimited FQ book to rounding precision,
    # and multi-weekday ALL7 FQ lot book has zero skipped symbol-days.
    orig_sizes = xp.LOT_SIZES
    try:
        xp.LOT_SIZES = (1e9,)
        out_big = xp.ledger(st, (last + 1) * DAYMS + 600_000, fetch=False)
        un_k4_pct = (out_big["books"]["XSM_7D_K4_SPK30_FQ"]["equity"] - 1.0) * 100.0
        assert abs(out_big["lots"]["XSM_7D_K4_SPK30_FQ"]["1000000000"]["total_pct"] - un_k4_pct) < 0.02
        assert out_big["lots"]["XSM_7D_K4_SPK30_FQ"]["1000000000"]["skipped_sym_days"] == 0
        assert out_big["lots"]["XSM_ALL7_SPK30_FQ"]["1000000000"]["skipped_sym_days"] == 0
        assert out_big["lots"]["XSM_ALL7_SPK30_FQ"]["1000000000"]["total_sym_days"] > 0
    finally:
        xp.LOT_SIZES = orig_sizes
