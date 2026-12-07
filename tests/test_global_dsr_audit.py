"""Tests for tools/global_dsr_audit.py (Pillar 2 Bailey & Lopez de Prado DSR & ledger audit)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import kurtosis, skew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import global_dsr_audit as gda  # noqa: E402


def _symmetric_series_with_exact_kurtosis(target_g4: float, sr_hat: float) -> np.ndarray:
    """Build a deterministic 200-obs array with exact sample skew == 0 and requested Pearson kurtosis."""
    if abs(target_g4 - 3.0) < 1e-6:
        def excess_from_c(c: float) -> float:
            base = np.tile(np.array([-c, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, c], dtype=float), 25)
            return float(kurtosis(base, fisher=False, bias=False)) - target_g4

        c_star = float(brentq(excess_from_c, 1.0, 10.0))
        z = np.tile(np.array([-c_star, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, c_star], dtype=float), 25)
    else:
        # 20-element block with 18 zeros tiled 10 times -> T=200, skew=0, kurtosis ~ 10.2
        z = np.tile(np.array([-1.0] + [0.0] * 18 + [1.0], dtype=float), 10)
    z = z / np.std(z, ddof=1)
    return 0.01 * (z + sr_hat)


def test_dsr_decreases_monotonically_with_n_trials():
    rng = np.random.default_rng(20261206)
    returns = rng.normal(loc=0.0025, scale=0.02, size=500)
    trials = (1, 10, 100, 500)

    # 1) Explicit sr_var (1 / T benchmark)
    dsrs_explicit = [gda.compute_dsr(returns, n_trials=n, sr_var=1.0 / len(returns))["dsr"] for n in trials]
    assert dsrs_explicit[0] > dsrs_explicit[1] > dsrs_explicit[2] > dsrs_explicit[3]

    # 2) Default sr_var=None (ledger cross-sectional variance)
    dsrs_ledger = [gda.compute_dsr(returns, n_trials=n)["dsr"] for n in trials]
    assert dsrs_ledger[0] > dsrs_ledger[1] > dsrs_ledger[2] > dsrs_ledger[3]

    # n_trials == 1 must match PSR identically (SR_0 == 0)
    r1 = gda.compute_dsr(returns, n_trials=1)
    assert r1["sr_0"] == 0.0
    assert r1["dsr"] == pytest.approx(r1["psr"], abs=1e-15)


def test_se_sr_matches_normal_iid_closed_form():
    sr = 0.12
    n_obs = 400
    expected_se = math.sqrt((1.0 + 0.5 * (sr ** 2)) / (n_obs - 1))

    assert gda.compute_se_sr(sr, n_obs=n_obs, g3=0.0, g4=3.0) == pytest.approx(expected_se, rel=1e-12, abs=1e-15)

    # Full end-to-end return series constructed with exact sample g3 == 0 and g4 == 3.0
    returns = _symmetric_series_with_exact_kurtosis(target_g4=3.0, sr_hat=sr)
    assert skew(returns, bias=False) == pytest.approx(0.0, abs=1e-12)
    assert kurtosis(returns, fisher=False, bias=False) == pytest.approx(3.0, abs=1e-10)

    res = gda.compute_dsr(returns, n_trials=10, sr_var=0.0005)
    expected_e2e = math.sqrt((1.0 + 0.5 * (res["sr_hat"] ** 2)) / (res["n_obs"] - 1))
    assert res["se_sr"] == pytest.approx(expected_e2e, rel=1e-10, abs=1e-12)


def test_negative_skew_and_fat_tails_strictly_reduce_psr_and_dsr():
    sr_hat = 0.15  # positive Sharpe above SR_0 so z > 0
    n_obs = 500
    n_trials = 20
    sr_var = 0.0004  # SR_0 ~ 0.037 < sr_hat

    base = gda.compute_dsr_from_moments(sr_hat, n_obs, g3=0.0, g4=3.0, n_trials=n_trials, sr_var=sr_var)
    neg_skew = gda.compute_dsr_from_moments(sr_hat, n_obs, g3=-2.0, g4=3.0, n_trials=n_trials, sr_var=sr_var)
    fat_tail = gda.compute_dsr_from_moments(sr_hat, n_obs, g3=0.0, g4=12.0, n_trials=n_trials, sr_var=sr_var)

    assert neg_skew["se_sr"] > base["se_sr"]
    assert neg_skew["psr"] < base["psr"]
    assert neg_skew["dsr"] < base["dsr"]

    assert fat_tail["se_sr"] > base["se_sr"]
    assert fat_tail["psr"] < base["psr"]
    assert fat_tail["dsr"] < base["dsr"]

    # Also verify via full return arrays (compute_dsr) with matched T=200 and Sharpe
    r_norm = _symmetric_series_with_exact_kurtosis(target_g4=3.0, sr_hat=sr_hat)
    r_fat = _symmetric_series_with_exact_kurtosis(target_g4=10.0, sr_hat=sr_hat)
    out_norm = gda.compute_dsr(r_norm, n_trials=20, sr_var=sr_var)
    out_fat = gda.compute_dsr(r_fat, n_trials=20, sr_var=sr_var)
    assert out_norm["n_obs"] == out_fat["n_obs"] == 200
    assert out_fat["g4"] > out_norm["g4"] == pytest.approx(3.0, abs=1e-9)
    assert out_fat["psr"] < out_norm["psr"]
    assert out_fat["dsr"] < out_norm["dsr"]

    # Construct left-skewed series with matched Sharpe vs right-skewed mirror
    raw_asym = np.tile(np.array([-3.0, 0.5, 1.0, 1.5], dtype=float), 50)
    z_left = (raw_asym - raw_asym.mean()) / raw_asym.std(ddof=1)
    z_right = -z_left
    r_left = 0.01 * (z_left + sr_hat)
    r_right = 0.01 * (z_right + sr_hat)
    assert skew(r_left, bias=False) < 0.0 < skew(r_right, bias=False)
    assert kurtosis(r_left, fisher=False, bias=False) == pytest.approx(kurtosis(r_right, fisher=False, bias=False), rel=1e-12)
    out_left = gda.compute_dsr(r_left, n_trials=20, sr_var=sr_var)
    out_right = gda.compute_dsr(r_right, n_trials=20, sr_var=sr_var)
    assert out_left["psr"] < out_right["psr"]
    assert out_left["dsr"] < out_right["dsr"]


def test_ledger_parser_and_audit_on_real_trial_ledger(tmp_path):
    rows = gda.load_trial_ledger(gda.LEDGER_PATH)
    assert len(rows) >= 289

    audit = gda.audit_trial_ledger(rows, ann=365.0)
    assert audit["total_rows"] == len(rows)
    assert (
        audit["red_count"] + audit["paper_izleme_count"] + audit["kabul_count"] + audit["other_status_count"]
        == audit["total_rows"]
    )
    assert audit["unique_plans"] >= 68
    assert audit["unique_families"] >= 92
    assert audit["dsr_none_count"] >= 248
    assert audit["rows_2026_12_06"]["count"] >= 54
    assert gda.ledger_sr_variance(gda.LEDGER_PATH, ann=365.0) > 0.0

    # Parser handles blank lines in synthetic JSONL cleanly
    sample = tmp_path / "mini_ledger.jsonl"
    sample.write_text(
        "\n"
        + json.dumps({"name": "A", "family": "f1", "plan": "p1", "sharpe": 1.0, "status": "RED", "dsr": None})
        + "\n\n"
        + json.dumps({"name": "B", "family": "f2", "plan": "p2", "sharpe": 0.0, "status": "PAPER-IZLEME"})
        + "\n",
        encoding="utf-8",
    )
    mini_rows = gda.load_trial_ledger(sample)
    mini_audit = gda.audit_trial_ledger(mini_rows)
    assert mini_audit["total_rows"] == 2
    assert mini_audit["dsr_none_count"] == 2
    assert mini_audit["dsr_key_missing_count"] == 1
    assert mini_audit["dsr_explicit_null_count"] == 1


def test_end_to_end_audit_and_scale_invariance(tmp_path):
    rep = gda.run_audit(out_dir=tmp_path, write_outputs=True)
    assert (tmp_path / "global_dsr_audit.json").exists()
    assert (tmp_path / "global_dsr_audit.md").exists()

    s1 = rep["strategies"]["1x_SPLIT_50_25_25"]
    s2 = rep["strategies"]["2x_STACK"]
    assert s1["sr_ann"] == pytest.approx(s2["sr_ann"], rel=1e-12)
    assert s1["psr"] == pytest.approx(s2["psr"], rel=1e-12)
    for n_key in map(str, rep["n_eff_grid"]):
        assert s1["dsr_by_n"][n_key]["ledger_all"]["dsr"] == pytest.approx(
            s2["dsr_by_n"][n_key]["ledger_all"]["dsr"], rel=1e-12
        )
