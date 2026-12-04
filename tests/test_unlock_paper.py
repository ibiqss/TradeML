"""Parity of the stdlib unlock paper recorder with the research code (tools/unlocks_wave2_study.py, tools/unlocks_shape.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import unlock_paper as up  # noqa: E402
import unlocks_wave2_study as w2  # noqa: E402

DAY = up.DAY
JSON_DIR = ROOT / "data/snapshots/unlocks_wave2_20261125/json"


def _raw(allocs):
    return {"documentedData": {"data": [{"data": [{"timestamp": d * 86_400 + h, "unlocked": v} for d, h, v in a]} for a in allocs]}}


def _days(evs):
    return [(int(t.value // 10**9 // 86_400), round(v, 9)) for t, v in evs]


def test_events_synthetic_incl_alignment_quirk():
    a = [(100, 0, 10.0), (101, 5, 10.0), (102, 0, 11.0), (110, 0, 11.0), (120, 0, 20.0), (121, 0, 30.0)]
    b = [(100, 0, 5.0), (102, 0, 5.0), (103, 0, 6.0), (121, 0, 6.0), (140, 0, 7.0), (140, 9, 8.0)]
    raw = _raw([a, b, []])
    mine = [(d, round(v, 9)) for d, v in up.unlock_events(raw)]
    assert mine == _days(w2.unlock_events_fast(raw))
    assert mine  # the case is not empty


@pytest.mark.skipif(not JSON_DIR.exists(), reason="research emission snapshots not present")
def test_events_parity_on_research_snapshots():
    files = sorted(JSON_DIR.glob("*.json"))
    files = [p for p in files if p.name != "manifest.json" and p.stat().st_size < 3_000_000][::6][:25]
    n = 0
    for p in files:
        raw = json.loads(p.read_text(encoding="utf-8"))
        mine = [(d, round(v, 9)) for d, v in up.unlock_events(raw)]
        assert mine == _days(w2.unlock_events_fast(raw)), p.name
        n += len(mine)
    assert n > 20


def _panel(seed, n=160, start=19_000, gaps=()):
    rng = np.random.default_rng(seed)
    c = 10 * np.exp(np.cumsum(rng.normal(0, 0.04, n)))
    kl = {}
    for i in range(n):
        d = start + i
        if d in gaps:
            continue
        o = c[i - 1] if i else c[0]
        kl[d] = [float(o), float(max(o, c[i]) * 1.02), float(min(o, c[i]) * 0.98), float(c[i]), float(rng.uniform(5e6, 6e7))]
    return kl


def _df(kl):
    idx = pd.to_datetime([d * DAY for d in sorted(kl)], unit="ms", utc=True)
    a = np.array([kl[d] for d in sorted(kl)])
    return pd.DataFrame(dict(open=a[:, 0], high=a[:, 1], low=a[:, 2], close=a[:, 3], quote_volume=a[:, 4]), index=idx)


def _ts(d):
    return pd.Timestamp(d * DAY, unit="ms", tz="UTC")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_filters_and_sigma_parity(seed):
    kl_c = _panel(seed, gaps={19_050, 19_051, 19_090, 19_130})
    kl_h = _panel(seed + 100)
    dc, dh = _df(kl_c), _df(kl_h)
    cl_c, cl_h = w2.close_series_from_daily(dc), w2.close_series_from_daily(dh)
    for T in (19_100, 19_120, 19_140, 19_150):
        qv = w2.causal_median_qvol(dc, _ts(T))
        mq = up.med_qvol(kl_c, T)
        assert (mq is None and np.isnan(qv)) or mq == pytest.approx(qv, rel=1e-12)
        b = w2.estimate_beta_causal(cl_c, cl_h, _ts(T))
        mb = up.beta(kl_c, kl_h, T)
        assert (mb is None and np.isnan(b)) or mb == pytest.approx(b, rel=1e-9)
        x = dc.loc[dc.index < _ts(T - 6), "close"].pct_change(fill_method=None).dropna().tail(30)
        sig = float(x.std()) if len(x) >= 20 else None
        ms = up.sigma30(kl_c, T)
        assert (ms is None and sig is None) or ms == pytest.approx(sig, rel=1e-9)
        assert up.v1_scale(ms) == pytest.approx(min(1.0, 0.05 / sig) if sig else 1.0)


def test_listing_age_and_liquidity_gates():
    kl_c, kl_h = _panel(7, start=19_000), _panel(8, start=18_900, n=300)
    assert up.filters(kl_c, kl_h, 19_060)[0] == "listing_too_recent"
    assert up.filters(kl_c, kl_h, 19_061)[0] != "listing_too_recent"
    low = {d: v[:4] + [1e6] for d, v in kl_c.items()}
    assert up.filters(low, kl_h, 19_100)[0] == "liquidity"


@pytest.mark.parametrize("delist", [False, True])
def test_trade_parity_with_eval_daily_trade(delist):
    kl_c, kl_h = _panel(11), _panel(12)
    T = 19_120
    if delist:
        for d in (T - 2, T - 1):
            kl_c.pop(d)
    dc, dh = _df(kl_c), _df(kl_h)
    f_ms = [d * DAY + h * 3_600_000 + 3 for d in range(T - 8, T + 2) for h in (0, 8, 16)]
    rng = np.random.default_rng(5)
    fc = {str(m): float(rng.normal(0, 2e-4)) for m in f_ms}
    fh = {str(m): float(rng.normal(1e-4, 1e-4)) for m in f_ms}
    to_s = lambda f: pd.Series(list(f.values()), index=pd.to_datetime([int(k) for k in f], unit="ms", utc=True).round("min"))  # noqa: E731
    beta = 1.3
    ref = w2.eval_daily_trade(dc, to_s(fc), dh, to_s(fh), _ts(T), beta, "P1_PRE")
    dec = dict(beta=beta, entry_ms=(T - 6) * DAY, p_c0=kl_c[T - 7][3], p_h0=kl_h[T - 7][3], qvol=2e7, v1=0.5)
    if delist:
        last = T - 3
        ex = dict(exit_ms=(last + 1) * DAY, p_c1=kl_c[last][3], p_h1=kl_h[last][3], delisted=True)
    else:
        ex = dict(exit_ms=T * DAY, p_c1=kl_c[T - 1][3], p_h1=kl_h[T - 1][3], delisted=False)
    got = up.trade(dec, ex, fc, fh)
    assert ref["delisted"] == delist
    for k in ("gross", "fund_net", "cost", "net"):
        assert got[k] == pytest.approx(ref[k], abs=1e-12), k
    assert got["net_v1"] == pytest.approx(0.5 * ref["net"])
    assert got["net_bucket"] == pytest.approx(got["net"] - 2 * (0.00085 - 0.0005))


def test_point_in_time_candidates(tmp_path):
    st = up.Store(tmp_path)
    D = 20_400

    def put(day, coins):
        (st.dir / "calendar" / f"{up.dstr(day)}.json").write_text(json.dumps(dict(day=day, coins=coins)), encoding="utf-8")

    put(D - 3, {"AAA": dict(ok=True, events=[[D + 6, 0.02]]), "CCC": dict(ok=True, events=[[D + 7, 0.05]])})
    put(D - 1, {"AAA": dict(ok=True, events=[[D + 6, 0.02]]), "CCC": dict(ok=True, events=[[D + 6, 0.05]])})
    put(D, {"AAA": dict(ok=True, events=[]), "BBB": dict(ok=True, events=[[D + 6, 0.03]]), "CCC": dict(ok=True, events=[[D + 6, 0.05]])})
    got = {s: (first, today, pit) for s, _, first, today, pit in up.candidates(st, D)}
    assert got == {"AAA": (D - 3, False, True), "BBB": (D, True, False), "CCC": (D - 1, True, True)}


def test_ledger_book_sums_to_event_net(tmp_path):
    st = up.Store(tmp_path)
    kl_c, kl_h = _panel(21), _panel(22)
    T = 19_120
    st.save_kl("AAAUSDT", kl_c)
    st.save_kl(up.HEDGE, kl_h)
    dec = dict(sym="AAA", T=T, T_date=up.dstr(T), status="entered", beta=0.8, qvol=5e7, v1=0.7, in_today_copy=True,
               entry_ms=(T - 6) * DAY + 15 * 60_000, p_c0=kl_c[T - 7][3] * 1.001, p_h0=kl_h[T - 7][3])
    up.append_jsonl(st.decisions, dec)
    up.append_jsonl(st.exits, dict(sym="AAA", T=T, exit_ms=T * DAY, p_c1=kl_c[T - 1][3], p_h1=kl_h[T - 1][3], delisted=False))
    out = up.ledger(st, (T + 2) * DAY)
    ev = out["events"][0]
    assert out["summary"]["closed"] == 1 and out["books"]["V0"]["days"] == 6
    # single active event: book weight 0.25 every day, so the book sums to 0.25 x event net (funding absent)
    assert sum(r["net"] for r in out["daily"]["V0"]["daily"]) == pytest.approx(0.25 * ev["net"], abs=1e-5)
    assert sum(r["net"] for r in out["daily"]["V1"]["daily"]) == pytest.approx(0.25 * 0.7 * ev["net"], abs=1e-5)
    # Lot books: beta=0.8 -> BTC hedge at $200 is 0.25*0.8*200 = $40 < $50 -> skipped; at $1000 is $200 >= $50 -> traded!
    assert out["lots"]["UNLOCK_V0"]["200"]["skipped_event_days"] == 6 and out["lots"]["UNLOCK_V0"]["200"]["total_pct"] == 0.0
    assert out["lots"]["UNLOCK_V0"]["1000"]["skipped_event_days"] == 0
    assert out["lots"]["UNLOCK_V0"]["1000"]["total_pct"] == pytest.approx((out["books"]["V0"]["equity"] - 1.0) * 100.0, abs=0.5)
