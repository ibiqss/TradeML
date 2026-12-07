"""nl_paper (stdlib recorder) must reproduce the research rules (NL_D10_H28, NL_TP50, NL_DAILY_VT20) exactly."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import nl_dd_control as ndc  # noqa: E402
import nl_paper as npap  # noqa: E402
import nl_quant_exits as nqe  # noqa: E402

DAYMS = 86_400_000


def _panel(n_days=70, n_coins=12, seed=21):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_days, freq="D", tz="UTC")
    dfs, kls, fds, fdicts = {}, {}, {}, {}
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT") + tuple(f"NEW{i:02d}USDT" for i in range(n_coins)):
        is_maj = sym in npap.HEDGES
        sig = 0.025 if is_maj else 0.12
        mu = 0.001 if is_maj else -0.02
        c = np.exp(np.cumsum(rng.normal(mu, sig, n_days))) * (50_000 if sym == "BTCUSDT" else 10.0)
        o = np.r_[c[0], c[:-1]]
        hi = np.maximum(o, c) * (1.0 + rng.uniform(0.0, 0.22 if not is_maj else 0.03, n_days))
        lo = np.minimum(o, c) * (1.0 - rng.uniform(0.0, 0.22 if not is_maj else 0.03, n_days))
        qv = rng.uniform(15e6, 80e6, n_days)
        df = pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "quote_volume": qv}, index=idx)
        if sym == "NEW05USDT":
            df = df.iloc[:35]  # simulated delist
        dfs[sym] = df
        kls[sym] = {
            int(t.value // 10**6 // DAYMS): [float(r.open), float(r.high), float(r.low), float(r.close), float(r.quote_volume)]
            for t, r in df.iterrows()
        }
        fr = pd.Series(rng.normal(0.0001, 0.0004, len(df)), index=df.index)
        fds[sym] = fr
        fdicts[sym] = {int(t.value // 10**6 // DAYMS): float(v) for t, v in fr.items()}
    return idx, dfs, kls, fds, fdicts


def test_parity_with_research_base_tp50_and_daily_vt20():
    idx, dfs, kls, fds, fdicts = _panel()
    day_ints = [int(t.value // 10**6 // DAYMS) for t in idx]
    entries = [(f"NEW{i:02d}USDT", idx[i * 2], day_ints[i * 2]) for i in range(12)]

    for tp_drop in (None, 0.50):
        pos_res, pos_pap = [], []
        for sym, ts_e, d_e in entries:
            p_r = nqe.simulate_position(dfs[sym], dfs["BTCUSDT"], fds[sym], fds["BTCUSDT"], ts_e, 28, 1.50, tp_drop=tp_drop)
            p_p = npap.simulate_position(kls[sym], kls["BTCUSDT"], fdicts[sym], fdicts["BTCUSDT"], d_e, 28, 1.50, tp_drop=tp_drop)
            assert p_r["how"] == p_p["how"]
            pos_res.append(p_r)
            pos_pap.append(p_p)

        net_r, _ = ndc.build_scaled_book(pos_res, idx, coin_tp_cost=npap.MAKER_TP)
        net_p, _ = npap.build_book(pos_pap, day_ints, coin_tp_cost=npap.MAKER_TP)
        err = max(abs(float(net_r.iloc[k]) - net_p[d]) for k, d in enumerate(day_ints))
        assert err < 1e-12

        if tp_drop == 0.50:
            # Verify NL_DAILY_VT20 parity including exact 20 bps rebalance costs!
            vol20 = net_r.rolling(20, min_periods=10).std().shift(1) * np.sqrt(365.0)
            dscale_r = (0.20 / vol20).clip(0.25, 1.0).fillna(1.0)
            vt_r, _ = ndc.build_scaled_book(pos_res, idx, daily_scale=dscale_r, coin_tp_cost=npap.MAKER_TP)
            dscale_p = npap.compute_vol20_scale(net_p, day_ints, 0.20, 0.25)
            vt_p, _ = npap.build_book(pos_pap, day_ints, daily_scale=dscale_p, coin_tp_cost=npap.MAKER_TP)
            err_vt = max(abs(float(vt_r.iloc[k]) - vt_p[d]) for k, d in enumerate(day_ints))
            assert err_vt < 1e-12
            # Also check taker exit stress parity
            vt_rt, _ = ndc.build_scaled_book(pos_res, idx, daily_scale=dscale_r, coin_tp_cost=npap.COIN_SIDE)
            vt_pt, _ = npap.build_book(pos_pap, day_ints, daily_scale=dscale_p, coin_tp_cost=npap.COIN_SIDE)
            err_tkr = max(abs(float(vt_rt.iloc[k]) - vt_pt[d]) for k, d in enumerate(day_ints))
            assert err_tkr < 1e-12


def test_parse_listings_excludes_renamed_relisted_majors_and_gold():
    d0 = 20_000 * DAYMS
    mk = lambda sym, off, st="TRADING": dict(symbol=sym, contractType="PERPETUAL", quoteAsset="USDT", status=st, onboardDate=d0 + off * DAYMS)  # noqa: E731
    info = dict(symbols=[
        mk("BTCUSDT", 0), mk("ETHUSDT", 0), mk("SOLUSDT", 0), mk("PAXGUSDT", 0), mk("币安USDT", 0),
        mk("POLUSDT", 5),        # renamed
        mk("PEPEUSDT", 1, "SETTLING"),
        mk("1000PEPEUSDT", 10),  # relisted normalized base PEPE
        mk("FRESHUSDT", 12),     # eligible!
    ])
    parsed = npap.parse_listings(info)
    assert "BTCUSDT" not in parsed and "PAXGUSDT" not in parsed and "币安USDT" not in parsed
    assert parsed["POLUSDT"]["excluded"] == "renamed"
    assert parsed["1000PEPEUSDT"]["excluded"] == "relisted"
    assert parsed["FRESHUSDT"]["excluded"] is None and parsed["FRESHUSDT"]["trading"] is True


def test_decide_and_ledger_end_to_end(tmp_path):
    idx, dfs, kls, fds, fdicts = _panel(n_days=50, n_coins=4, seed=31)
    day_ints = [int(t.value // 10**6 // DAYMS) for t in idx]
    st = npap.Store(tmp_path)
    st.save_filters({"BTCUSDT": [0.001, 0.001, 50.0], "ETHUSDT": [0.001, 0.001, 20.0], "SOLUSDT": [0.01, 0.01, 5.0]})
    for sym, kl in kls.items():
        # Make NEW01USDT illiquid (<$10M) to verify liquidity filter
        if sym == "NEW01USDT":
            kl = {t: v[:4] + [2e6] for t, v in kl.items()}
        st.save_kl(sym, kl)
        raw_f = {str((t + 1) * DAYMS): v for t, v in fdicts[sym].items()}
        (st.dir / "funding" / f"{sym}.json").write_text(json.dumps(raw_f), encoding="utf-8")

    # NEW00 listed day 0 -> entry day 10; NEW01 illiquid -> skipped; NEW02 listed day 5 -> upcoming at day 10
    listings = {
        "NEW00USDT": dict(list_day=day_ints[0], trading=True, excluded=None),
        "NEW01USDT": dict(list_day=day_ints[0], trading=True, excluded=None),
        "NEW02USDT": dict(list_day=day_ints[5], trading=True, excluded=None),
    }
    added, upcoming = npap.decide(st, listings, day_ints[10] * DAYMS + 300_000, fetch=False)
    assert added == 1
    assert any(u["symbol"] == "NEW02USDT" and u["days_left"] == 5 for u in upcoming)
    # Idempotent second call on same day
    added2, _ = npap.decide(st, listings, day_ints[10] * DAYMS + 600_000, fetch=False)
    assert added2 == 0
    rows = npap.read_jsonl(st.decisions)
    by_s = {r["symbol"]: r["status"] for r in rows}
    assert by_s["NEW00USDT"] == "active" and by_s["NEW01USDT"] == "skipped_liquidity"

    # Decide NEW02 on day 15 too, then run ledger on day 45
    added3, _ = npap.decide(st, listings, day_ints[15] * DAYMS + 300_000, fetch=False)
    assert added3 == 1
    lg = npap.ledger(st, day_ints[45] * DAYMS + 600_000)
    assert lg["active_decisions"] == 2
    for name, *_ in npap.BOOKS:
        assert name in lg["books"] and lg["books"][name]["days"] > 20
        assert "200" in lg["lots"][name] and "1000" in lg["lots"][name]
    # On $200 account with 1-2 active slots (tot_w=0.10..0.20 -> $20..$40 < $50 BTC min), BTC lot skips legs while SOL ($5 min) executes!
    assert lg["lots"]["NL_TP50_VT20_BTC"]["200"]["skipped_leg_days"] > 0
    assert lg["lots"]["NL_TP50_VT20_SOL"]["200"]["skipped_leg_days"] == 0


def test_nl_paper_no_160d_wipe_missing_last_final_not_delist_and_vt20_scale_for_today(tmp_path):
    # 1) save_kl must retain > 200 days without pruning older history
    st = npap.Store(tmp_path)
    big_kl = {20_000 + i: [100.0, 101.0, 99.0, 100.0, 50e6] for i in range(220)}
    st.save_kl("BTCUSDT", big_kl)
    reloaded = st.kl("BTCUSDT")
    assert len(reloaded) == 220 and 20_000 in reloaded

    # 2) Missing bar on last_final itself must be treated as "open" (fetch lag), NOT fake "delist"
    coin_kl = {20_000: [10.0, 10.5, 9.5, 9.8, 20e6], 20_001: [9.8, 10.0, 9.2, 9.5, 20e6]}
    hedge_kl = {20_000 + i: [100.0, 101.0, 99.0, 100.0, 50e6] for i in range(5)}
    p_lag = npap.simulate_position(coin_kl, hedge_kl, {}, {}, 20_000, h_days=28, last_final=20_002)
    assert p_lag["how"] == "open"
    # Once last_final moves past 20_002 (now 20_003) and 20_002 is still missing -> legitimate delist!
    p_del = npap.simulate_position(coin_kl, hedge_kl, {}, {}, 20_000, h_days=28, last_final=20_003)
    assert p_del["how"] == "delist"

    # 3) vt20_scale in ledger() must reflect today (last_final + 1), NOT stale last_final
    days = list(range(20_000, 20_012))  # 12 finalized days; today = 20_012
    # First 11 days calm (+-0.5%), day 11 (last_final) huge shock (-10%) -> scale(today=20_012) < scale(yesterday=20_011)
    net_map = {20_000 + i: (0.005 if i % 2 else -0.005) for i in range(11)}
    net_map[20_011] = -0.10
    sc = npap.compute_vol20_scale(net_map, days + [20_012])
    assert sc[20_012] < sc[20_011]


def test_fq_parity_with_nl_fixed_qty_audit_tp50_and_daily_vt20():
    import nl_fixed_qty_audit as nfqa
    idx, dfs, kls, fds, fdicts = _panel(n_days=70, n_coins=12, seed=21)
    day_ints = [int(t.value // 10**6 // DAYMS) for t in idx]
    entries = [(f"NEW{i:02d}USDT", idx[i * 2], day_ints[i * 2]) for i in range(12)]

    for hedge_sym in ("BTCUSDT", "SOLUSDT"):
        for tp_drop in (None, 0.50):
            for stop_slip in (0.0, 0.0015):
                pos_res, pos_pap = [], []
                for sym, ts_e, d_e in entries:
                    p_r = nfqa.simulate_nl_fixed_qty(
                        dfs[sym], dfs[hedge_sym], fds[sym], fds[hedge_sym],
                        ts_e, H=28, stop=1.50, tp_drop=tp_drop, stop_slip=stop_slip, intraday_fund_frac=0.5,
                    )
                    p_p = npap.simulate_position_fq(
                        kls[sym], kls[hedge_sym], fdicts[sym], fdicts[hedge_sym],
                        d_e, h_days=28, stop=1.50, tp_drop=tp_drop, stop_slip=stop_slip, intraday_fund_frac=0.5,
                    )
                    assert p_r["how"] == p_p["how"]
                    assert abs(p_r["exit_c_notional"] - p_p["exit_c_notional"]) < 1e-12
                    assert abs(p_r["exit_h_notional"] - p_p["exit_h_notional"]) < 1e-12
                    pos_res.append(p_r)
                    pos_pap.append(p_p)

                net_r, _, _ = nfqa.build_fixed_qty_book(pos_res, idx, coin_tp_cost=npap.MAKER_TP)
                net_p, _ = npap.build_book_fq(pos_pap, day_ints, coin_tp_cost=npap.MAKER_TP)
                err = max(abs(float(net_r.iloc[k]) - net_p[d]) for k, d in enumerate(day_ints))
                assert err < 1e-12

                if tp_drop == 0.50 and stop_slip == 0.0015:
                    vol20 = net_r.rolling(20, min_periods=10).std().shift(1) * np.sqrt(365.0)
                    dscale_r = (0.20 / vol20).clip(0.25, 1.0).fillna(1.0)
                    vt_r, _, _ = nfqa.build_fixed_qty_book(pos_res, idx, daily_scale=dscale_r, coin_tp_cost=npap.MAKER_TP, cost_mult=1.0)
                    dscale_p = npap.compute_vol20_scale(net_p, day_ints, 0.20, 0.25)
                    vt_p, _ = npap.build_book_fq(pos_pap, day_ints, daily_scale=dscale_p, coin_tp_cost=npap.MAKER_TP)
                    err_vt = max(abs(float(vt_r.iloc[k]) - vt_p[d]) for k, d in enumerate(day_ints))
                    assert err_vt < 1e-12

                    # Stress checks: 2x costs and taker TP
                    vt_r2, _, _ = nfqa.build_fixed_qty_book(pos_res, idx, daily_scale=dscale_r, coin_tp_cost=npap.COIN_SIDE, cost_mult=2.0)
                    vt_p2, _ = npap.build_book_fq(pos_pap, day_ints, daily_scale=dscale_p, coin_tp_cost=npap.COIN_SIDE, cost_mult=2.0)
                    err_s = max(abs(float(vt_r2.iloc[k]) - vt_p2[d]) for k, d in enumerate(day_ints))
                    assert err_s < 1e-12


def test_fq_last_final_open_handling_and_ledger_fq_books(tmp_path):
    # Open trade at last_final must NOT pay exit fees or delist penalty
    coin_kl = {
        20_000: [10.0, 10.2, 9.6, 9.8, 20e6],
        20_001: [9.8, 9.9, 9.1, 9.2, 20e6],
        20_002: [9.2, 9.4, 8.9, 9.0, 20e6],
    }
    hedge_kl = {20_000 + i: [100.0, 101.0, 99.0, 100.0 + i, 50e6] for i in range(5)}
    p_open = npap.simulate_position_fq(coin_kl, hedge_kl, {}, {}, 20_000, h_days=28, last_final=20_001)
    assert p_open["how"] == "open" and sorted(p_open["pnl"]) == [20_000, 20_001]
    days_open = [20_000, 20_001]
    net_open, _ = npap.build_book_fq([p_open], days_open, last_final=20_001)
    # Day 20_000: entry cost only; Day 20_001 (still open): zero exit cost!
    assert abs(net_open[20_000] - (npap.SLOT * p_open["pnl"][20_000] - npap.SLOT * (npap.COIN_SIDE + npap.HEDGE_SIDE))) < 1e-12
    assert abs(net_open[20_001] - (npap.SLOT * p_open["pnl"][20_001])) < 1e-12

    # Missing bar on last_final itself stays open (fetch lag), moving last_final past it triggers delist + scaled penalty
    p_lag = npap.simulate_position_fq(coin_kl, hedge_kl, {}, {}, 20_000, h_days=28, last_final=20_003)
    assert p_lag["how"] == "open"
    p_del = npap.simulate_position_fq(coin_kl, hedge_kl, {}, {}, 20_000, h_days=28, last_final=20_004)
    assert p_del["how"] == "delist"
    net_del, _ = npap.build_book_fq([p_del], [20_000, 20_001, 20_002, 20_003], last_final=20_004)
    want_exit_d2 = npap.SLOT * ((9.0 / 10.0) * (npap.COIN_SIDE + npap.DELIST_PEN) + (102.0 / 100.0) * npap.HEDGE_SIDE)
    assert abs(net_del[20_002] - (npap.SLOT * p_del["pnl"][20_002] - want_exit_d2)) < 1e-12

    # End-to-end ledger includes NL_TP50_VT20_BTC_FQ & NL_TP50_VT20_SOL_FQ and keeps all 6 existing BOOKS unchanged
    idx, dfs, kls, fds, fdicts = _panel(n_days=55, n_coins=5, seed=37)
    day_ints = [int(t.value // 10**6 // DAYMS) for t in idx]
    st = npap.Store(tmp_path)
    st.save_filters({"BTCUSDT": [0.001, 0.001, 50.0], "ETHUSDT": [0.001, 0.001, 20.0], "SOLUSDT": [0.01, 0.01, 5.0]})
    for sym, kl in kls.items():
        st.save_kl(sym, kl)
        raw_f = {str((t + 1) * DAYMS): v for t, v in fdicts[sym].items()}
        (st.dir / "funding" / f"{sym}.json").write_text(json.dumps(raw_f), encoding="utf-8")
    listings = {f"NEW{i:02d}USDT": dict(list_day=day_ints[i], trading=True, excluded=None) for i in range(4)}
    for d in day_ints[10:15]:
        npap.decide(st, listings, d * DAYMS + 300_000, fetch=False)
    last_d = day_ints[-1]
    lg = npap.ledger(st, (last_d + 1) * DAYMS + 600_000)

    for book in ("NL_TP50_VT20_BTC_FQ", "NL_TP50_VT20_SOL_FQ"):
        assert book in lg["books"] and lg["books"][book]["days"] > 20
        assert "200" in lg["lots"][book] and "1000" in lg["lots"][book]
    assert lg["lots"]["NL_TP50_VT20_BTC_FQ"]["200"]["skipped_leg_days"] > 0
    assert lg["lots"]["NL_TP50_VT20_SOL_FQ"]["200"]["skipped_leg_days"] == 0

    # Verify all 6 existing BOOKS match direct simulate_position + build_book exactly
    decs = [r for r in npap.read_jsonl(st.decisions) if r.get("status") == "active"]
    days_e2e = list(range(min(r["entry_day"] for r in decs), last_d + 1))
    for name, h_sym, tp_drop, use_vt, tp_cost in npap.BOOKS:
        ps_chk = [
            npap.simulate_position(kls[r["symbol"]], kls[h_sym], fdicts[r["symbol"]], fdicts[h_sym],
                                   r["entry_day"], npap.H_DAYS, npap.STOP, tp_drop, last_final=last_d)
            for r in decs
        ]
        dscale_chk = None
        if use_vt:
            ps_tp = [
                npap.simulate_position(kls[r["symbol"]], kls[h_sym], fdicts[r["symbol"]], fdicts[h_sym],
                                       r["entry_day"], npap.H_DAYS, npap.STOP, npap.TP_DROP, last_final=last_d)
                for r in decs
            ]
            bnet_chk, _ = npap.build_book(ps_tp, days_e2e, coin_tp_cost=npap.MAKER_TP, last_final=last_d)
            dscale_chk = npap.compute_vol20_scale(bnet_chk, days_e2e + [last_d + 1])
        net_chk, _ = npap.build_book(ps_chk, days_e2e, daily_scale=dscale_chk, coin_tp_cost=tp_cost, last_final=last_d)
        eq = 1.0
        for t in days_e2e:
            eq *= 1.0 + net_chk[t]
        assert abs(lg["books"][name]["equity"] - round(eq, 6)) == 0.0
