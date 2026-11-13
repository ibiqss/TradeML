import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hl_positions as hp  # noqa: E402


def test_bucket_edges():
    assert hp.bucket([0, 999.99, 1000, 9999, 1e4, 99999, 1e5, 999999, 1e6, 5e7]).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_label_day():
    d = pd.Timestamp("2026-11-12", tz="UTC")
    assert hp.label_day(int(pd.Timestamp("2026-11-12 00:05:15", tz="UTC").timestamp() * 1000)) == d
    assert hp.label_day(int(pd.Timestamp("2026-11-12 05:59:59", tz="UTC").timestamp() * 1000)) == d
    assert hp.label_day(int(pd.Timestamp("2026-11-12 06:00:00", tz="UTC").timestamp() * 1000)) is None
    assert hp.label_day(int(pd.Timestamp("2026-11-11 23:59:00", tz="UTC").timestamp() * 1000)) is None


def test_bucket_stats_sides_and_liquidation_distance():
    #        small long near, small long far, small long no liq, small short near, whale short far
    size = [1.0, 2.0, 1.0, -1.0, -10.0]
    notional = [100.0, 200.0, 100.0, -100.0, 1000.0]   # sign of notional is ignored, the side comes from size
    liq = [95.0, 50.0, np.nan, 104.0, 200.0]           # close 100: long 5 % away, long 50 %, none, short 4 %, short 100 %
    av = [500.0, 500.0, 500.0, 500.0, 2e6]
    r = {(x["bucket"], x["side"]): x for x in hp.bucket_stats(size, notional, liq, av, 100.0)}
    assert r[("B1", "long")] == dict(bucket="B1", side="long", n=3, usd=400.0, coin=4.0, near10=100.0, near5=100.0)
    assert r[("B1", "short")]["near10"] == 100.0 and r[("B1", "short")]["near5"] == 100.0 and r[("B1", "short")]["n"] == 1
    assert r[("B5", "short")] == dict(bucket="B5", side="short", n=1, usd=1000.0, coin=10.0, near10=0.0, near5=0.0)
    assert r[("B3", "long")]["n"] == 0 and len(r) == 10
    edge = {(x["bucket"], x["side"]): x for x in hp.bucket_stats([1.0], [100.0], [90.0], [1.0], 100.0)}
    assert edge[("B1", "long")]["near10"] == 100.0 and edge[("B1", "long")]["near5"] == 0.0   # exactly 10 % counts as near


def test_top_share():
    assert hp.top_share([10.0, -30.0, 60.0], n=1) == 0.6 and math.isnan(hp.top_share([0.0, 0.0]))


def test_wide_net_sums_to_zero_and_account_ratio():
    day = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    for b, (ln, sn, lu, su) in dict(B1=(30, 10, 300.0, 100.0), B2=(1, 1, 0.0, 0.0), B3=(1, 1, 0.0, 0.0), B4=(1, 1, 0.0, 0.0), B5=(2, 6, 700.0, 900.0)).items():
        rows += [dict(day=day, coin="BTC", bucket=b, side="long", n=ln, usd=lu, coin_size=1.0, near10=0.0, near5=0.0, liq_usd=0.0),
                 dict(day=day, coin="BTC", bucket=b, side="short", n=sn, usd=su, coin_size=1.0, near10=0.0, near5=0.0, liq_usd=0.0)]
    w = hp.wide(pd.DataFrame(rows)).iloc[0]
    assert abs(w["NET_B1"] - 0.2) < 1e-12 and abs(w["NET_B5"] + 0.2) < 1e-12 and abs(sum(w[f"NET_{b}"] for b in hp.BUCKETS)) < 1e-12
    assert abs(w["HL_ACC"] - math.log(35 / 19)) < 1e-12 and abs(w["ACC_B5"] - math.log(2 / 6)) < 1e-12 and w["usd_B5_short"] == 900.0


def test_rho_block_boot_and_period():
    a = np.arange(30.0)
    assert hp.rho(a, a * 2) == 1.0 and hp.rho(a, -a) == -1.0 and math.isnan(hp.rho(a[:5], a[:5])) and math.isnan(hp.rho(a, np.ones(30)))
    arr = dict(x=np.repeat([1.0, 2.0, 3.0], 4))
    lo, hi = hp.block_boot(lambda q: float(np.mean(q["x"])), arr, np.repeat([0, 1, 2], 4), 400, np.random.default_rng(0))
    assert 1.0 <= lo < 2.0 < hi <= 3.0
    assert [hp.period_of(pd.Timestamp(x, tz="UTC")) for x in ("2025-10-23", "2025-10-24", "2025-12-15", "2025-12-16")] == ["pre", "gap", "gap", "post"]
