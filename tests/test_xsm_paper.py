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
    assert n == 21 * 6  # 6 sub-books (k 3..8) decide every day; XSM_7D_K4 reuses sub-book K4_W6
    assert xp.decide(st, syms, last * DAYMS + 300_000, fetch=False) == 0  # idempotent
    rows = xp.read_jsonl(st.decisions)
    for r in rows:  # entry open = kline open of the decision day
        for s, x in r["legs"].items():
            x["open"] = kl[s].get(r["day"], [None])[0]
    st.decisions.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = xp.ledger(st, (last + 1) * DAYMS + 600_000, fetch=False)
    assert out["books"]["XSM_7D_K4"]["days"] > 0 and out["books"]["XSM_ENS"]["days"] > 0
    k4 = [r for r in rows if r["sub"] == "K4_W6"]
    assert k4 and all(len(r["legs"]) == 8 for r in k4)


def test_universe_matches_research_filter():
    mk = lambda s: dict(symbol=s, contractType="PERPETUAL", quoteAsset="USDT", status="TRADING")  # noqa: E731
    info = dict(symbols=[mk("BTCUSDT"), mk("币安USDT"), mk("PAXGUSDT"), mk("XAUTUSDT"), dict(mk("ETHUSDT"), status="SETTLING"),
                         dict(mk("BTCUSDT_261225"), contractType="CURRENT_QUARTER"), dict(mk("ETHBTC"), quoteAsset="BTC")])
    assert xp.universe(info) == ["BTCUSDT"]
