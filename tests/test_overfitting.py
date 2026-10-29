"""research_core overfitting statistics (2026-10-30): formulas match pypbo; PBO / CPCV separate skill-less from skilled configurations."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import research_core as rc  # noqa: E402

PYPBO = ROOT / ".venv/src/pypbo"  # reference implementation, cloned outside git (AGPL; used only to cross-check here)


@pytest.fixture(scope="module")
def ref():
    if not (PYPBO / "pypbo/pbo.py").exists():
        pytest.skip("pypbo reference not cloned")
    sys.path.insert(0, str(PYPBO))
    import importlib
    return importlib.import_module("pypbo.pbo")  # the package re-exports a function named pbo over the module name


def _series(seed=1, n=1500, mu=0.0008, sd=0.02):
    rng = np.random.default_rng(seed)
    return pd.Series(mu + sd * rng.standard_t(5, n) / math.sqrt(5 / 3))


def test_psr_dsr_mintrl_match_pypbo(ref):
    x = _series()
    T, sr, sk, ku = len(x), x.mean() / x.std(), x.skew(), x.kurtosis() + 3
    assert rc.psr(x, 0.01) == pytest.approx(ref.psr(sr, T, sk, ku, 0.01), rel=1e-9)
    assert rc.expected_max(300) == pytest.approx(ref.expected_max(300), rel=1e-12)
    assert rc.dsr(x, 300, 0.02) == pytest.approx(ref.dsr(sr, 0.02, 300, T, sk, ku), rel=1e-9)
    assert rc.min_trl(sr, sk, ku, 0.0, 0.95) == pytest.approx(ref.minTRL(sr, sk, ku, 0.0, 0.95), rel=1e-9)


def test_pbo_is_high_for_noise_and_low_for_a_real_edge():
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 0.01, (1600, 20))
    assert 0.3 <= rc.pbo_cscv(noise, S=12)["pbo"] <= 0.7
    edge = noise.copy()
    edge[:, 3] += 0.0015                                   # one configuration with a real daily edge (Sharpe ~2.4 / year)
    assert rc.pbo_cscv(edge, S=12)["pbo"] < 0.1


def test_cpcv_select_paths_reflect_selection_skill():
    rng = np.random.default_rng(11)
    noise = rng.normal(0, 0.01, (2000, 10))
    r0 = rc.cpcv_select(noise, n_folds=8, n_test_folds=2)
    assert abs(np.median(r0["path_sharpes"])) < 0.8            # picking the best of noise is noise out of sample
    edge = noise.copy()
    edge[:, 4] += 0.0015
    r1 = rc.cpcv_select(edge, n_folds=8, n_test_folds=2)
    assert np.median(r1["path_sharpes"]) > 1.0 and r1["picks"][4] == r1["picks"].sum()
