"""Start independence (recursive analysis, after freqtrade's recursive-analysis; 2026-10-31).

The truncation tests in test_money_path_causality.py cut the END of the data. These cut the START: an indicator that depends on how much history
came before it (expanding / ewm / cumulative state, too-short min_periods) gives different values in the paper recorders, which start from a
shorter seed than research. After the warm-up every value must be identical, and the paper seeds must be at least that long.
Warm-ups: z = 90 days (2160 h) + 24 h mean; SMA regime = 200 daily closes; K2C4 72 h change z = 90 days + 72 h, TSMOM 56 days.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from test_money_path_causality import KEYS, _raw, _same, needs_snap  # noqa: E402

PAPER_KLINE_SEED_DAYS = 241  # crowd_paper_seed.py defaults: klines --from 2026-02-15, ratio --ratio-from 2026-07-01 (paper START 2026-10-14)
PAPER_RATIO_SEED_DAYS = 105
K2C4_SEED_DAYS = 231         # k2c4 paper store starts 2026-03-01, decisions from K_START 2026-10-18


@needs_snap
def test_crowd_research_frame_does_not_depend_on_start():
    import crowd_context_all as ca
    import crowd_variants as cv
    early = pd.date_range("2022-01-01 01:00", "2024-06-01 00:00", freq="h", tz="UTC")
    late = early[early >= pd.Timestamp("2022-09-01", tz="UTC")]
    fa, fb = ca.ctx_frame("ETH", early), ca.ctx_frame("ETH", late)
    wa, wb = pd.Series(cv.variants()["BASE"](fa), index=early), pd.Series(cv.variants()["BASE"](fb), index=late)
    m = late >= late[0] + pd.Timedelta(days=201)
    assert _same(fb.loc[m, "z24"], fa.loc[late[m], "z24"]), "z24 depends on where the data starts"
    assert _same(wb[m], wa[late[m]]), "CROWD weights depend on where the data starts"


def _store(rng, t0, days, H, DAY):
    st = dict(ratio={}, kline={}, funding={})
    for i in range(days * 24 * 12):
        st["ratio"][t0 + i * 300_000] = float(1.5 + 0.3 * math.sin(i / 900) + 0.05 * rng.normal())
    px = 100.0
    for i in range(days * 24):
        px *= 1 + 0.01 * rng.normal()
        st["kline"][t0 + i * H] = px
    for i in range(days * 3):
        st["funding"][t0 + i * 8 * H + 2] = float(1e-4 * rng.normal())
    return st


def test_crowd_paper_seed_covers_the_warm_up():
    """The paper frame from a long history and from exactly the production seed lengths gives the same decisions from START on. The frame caps
    its own history at START - 230 days, so this checks seed coverage (a 60-day ratio seed fails it); paper = research is the parity check."""
    import crowd_paper as cp
    t0 = cp.START_MS - 300 * cp.DAY
    full = _store(np.random.default_rng(5), t0, 330, cp.H, cp.DAY)
    seed = dict(ratio={t: v for t, v in full["ratio"].items() if t >= cp.START_MS - PAPER_RATIO_SEED_DAYS * cp.DAY},
                kline={t: v for t, v in full["kline"].items() if t >= cp.START_MS - PAPER_KLINE_SEED_DAYS * cp.DAY},
                funding={t: v for t, v in full["funding"].items() if t >= cp.START_MS - PAPER_KLINE_SEED_DAYS * cp.DAY})
    end = t0 + 330 * cp.DAY
    a = {r["t"]: r for r in cp.frame(full, end)}
    b = {r["t"]: r for r in cp.frame(seed, end)}
    days = [t for t in b if t >= cp.START_MS and t % cp.DAY == 0]
    assert len(days) >= 25
    for t in days:
        assert (b[t]["z24"], b[t]["regime"]) == (a[t]["z24"], a[t]["regime"]), f"paper decision at {cp.iso(t)} depends on the seed length"


@needs_snap
def test_k2c4_arrays_and_trades_do_not_depend_on_start():
    import k2c4_core as core
    import k2c4_features as kf
    raw = _raw("BTC")
    early = pd.date_range("2023-01-01 01:00", "2025-06-01 00:00", freq="h", tz="UTC")
    late = early[early >= pd.Timestamp("2024-01-01", tz="UTC")]
    args = [raw[k] for k in ("perp", "spot", "cb", "usdt", "oi", "funding")]
    a, b = kf.arrays(*args, early), kf.arrays(*args, late)
    off = len(early) - len(late)
    warm = K2C4_SEED_DAYS * 24
    for k in KEYS:
        assert _same(np.asarray(b[k])[warm:], np.asarray(a[k])[off + warm:]), f"K2C4 {k} depends on where the data starts"
    def trades(arr):
        return [(t["playbook"], t["entry_time"], t["status"], round(t["net"], 12))
                for t in core.execute([(d, arr) for d in core.decisions(arr, arr["_index"], "BTC")], {"K2": 168, "C4": 72})[0]]
    cut = late[warm]
    ta = [t for t in trades(a) if t[1] >= cut]
    tb = [t for t in trades(b) if t[1] >= cut]
    assert ta == tb, "K2C4 trades depend on where the data starts"
