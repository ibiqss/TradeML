import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import maker_markout as m  # noqa: E402


def test_markout_sign_for_passive_buy_and_sell():
    t = [0, 500, 20000, 70000]
    p = [100.0, 100.0, 101.0, 101.0]
    r = m.markouts(t, p, [1, 1, 1, 1], [True, False, True, True], horizons=(10000,))
    # buy at 100 (t=0): P(10 s)=100 -> 0; sell at 100 (t=0.5 s): P(10.5 s)=100 -> 0; buy at 101 (t=20 s): P(30 s)=101 -> 0; last one invalid
    assert abs(r[10000]["A"]) < 1e-12 and r[10000]["n_A"] == 3
    r2 = m.markouts(t, p, [1, 1, 1, 1], [True, False, True, True], horizons=(60000,))
    # buy at 100 -> 101 = +100 bps; sell at 100 -> 101 = -100 bps; weights 100 and 100
    assert abs(r2[60000]["A"]) < 1e-9 and r2[60000]["n_A"] == 2


def test_trade_through_selects_adverse_fills():
    t = [0, 200, 5000, 20000]
    p = [100.0, 99.0, 99.0, 99.0]
    r = m.markouts(t, p, [1, 1, 1, 1], [True, True, True, True], horizons=(10000,), through_ms=1000)
    # the buy at 100 is traded through 200 ms later (99 < 100); the buys at 99 are not
    assert r[10000]["n_B"] == 1 and abs(r[10000]["B"] + 100.0) < 1e-9


def test_window_extremes_match_brute_force():
    rng = np.random.default_rng(1)
    p = rng.normal(100, 1, 300)
    end = np.minimum(np.arange(300) + 1 + rng.integers(0, 20, 300), 300)
    mn, mx = m._window_extremes(p, end)
    for i in range(300):
        seg = p[i + 1:end[i]]
        assert (mn[i] == (seg.min() if len(seg) else np.inf)) and (mx[i] == (seg.max() if len(seg) else -np.inf))


def zip_of(text):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("x.csv", text)
    return b.getvalue()


def test_read_zip_with_and_without_header():
    rows = "1,100.5,0.1,1,1,1700000000000,true\n2,100.4,0.2,2,3,1700000000001,False\n"
    a = m.read_zip(zip_of(rows))
    b = m.read_zip(zip_of("agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker\n" + rows))
    assert a["is_buyer_maker"].tolist() == [True, False] and b.equals(a)


def test_checksum():
    raw = b"abc"
    assert m.checksum_ok(raw, hashlib.sha256(raw).hexdigest() + "  file.zip\n")
    assert not m.checksum_ok(raw, "00" * 32 + "  file.zip")


def test_verdict_needs_two_coins_on_every_condition():
    ok = dict(A10=2.0, A60=2.5, B10=0.1, days_above=9)
    assert m.verdict(dict(BTC=ok, ETH=ok, SOL=dict(ok, A10=0.0)))[0] == "FIZIBIL"
    assert m.verdict(dict(BTC=ok, ETH=dict(ok, B10=-0.1), SOL=dict(ok, A10=0.0)))[0] == "FIZIBIL_DEGIL"
    assert m.verdict(dict(BTC=ok, ETH=dict(ok, days_above=8), SOL=ok))[1] == ["BTC", "SOL"]
