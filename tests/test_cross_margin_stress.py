"""Unit tests for tools/cross_margin_stress.py (CVaR, liquidation boundary, Tail-Risk-Parity, safe scale)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cross_margin_stress as cms  # noqa: E402


def test_cvar_95_and_cvar_99_exact_synthetic():
    # 100 observations: 95 positive (+1%), 5 explicit tail losses [-2%, -4%, -6%, -8%, -20%]
    base = np.full(95, 0.01)
    tail = np.array([-0.02, -0.04, -0.06, -0.08, -0.20])
    series = np.concatenate([base, tail])
    rng = np.random.default_rng(42)
    shuffled = rng.permutation(series)

    cvar_95 = cms.compute_cvar(shuffled, confidence=0.95)
    cvar_99 = cms.compute_cvar(shuffled, confidence=0.99)
    assert np.isclose(cvar_95, -0.08, atol=1e-12)
    assert np.isclose(cvar_99, -0.20, atol=1e-12)

    # 200 observations: CVaR_99 takes worst 2, CVaR_95 takes worst 10
    series_200 = np.concatenate([np.full(190, 0.005), np.full(8, -0.03), np.array([-0.09, -0.15])])
    assert np.isclose(cms.compute_cvar(series_200, 0.99), -0.12, atol=1e-12)
    assert np.isclose(cms.compute_cvar(series_200, 0.95), (-0.03 * 8 - 0.09 - 0.15) / 10.0, atol=1e-12)


def test_liquidation_detector_boundary_and_safe_leverage():
    mmr = 0.02
    gross = 5.0
    # Liquidation boundary: gross * wick_loss == 1 - gross * mmr = 0.90 => wick_loss = 0.18
    crit_wick_loss = (1.0 - gross * mmr) / gross
    assert np.isclose(crit_wick_loss, 0.18, atol=1e-12)

    at_liq = cms.check_unit_liquidation(gross=gross, wick_loss=crit_wick_loss, mmr=mmr)
    assert at_liq["liquidated"] is True
    assert at_liq["margin_call"] is True
    assert np.isclose(at_liq["buffer"], 0.0, atol=1e-12)

    above_liq = cms.check_unit_liquidation(gross=gross, wick_loss=crit_wick_loss + 0.01, mmr=mmr)
    assert above_liq["liquidated"] is True
    assert above_liq["margin_call"] is True
    assert above_liq["buffer"] < 0.0

    # Just inside margin-call zone (eq < 1.5*MM = 0.15) but above liquidation (eq > MM = 0.10)
    mc_only = cms.check_unit_liquidation(gross=gross, wick_loss=0.175, mmr=mmr)
    assert mc_only["liquidated"] is False
    assert mc_only["margin_call"] is True
    assert mc_only["buffer"] > 0.0

    # Safe leverage: gross=2.0, 5% wick loss -> eq=0.90, MM=0.04, 1.5*MM=0.06
    safe = cms.check_unit_liquidation(gross=2.0, wick_loss=0.05, mmr=mmr)
    assert safe["liquidated"] is False
    assert safe["margin_call"] is False
    assert np.isclose(safe["buffer"], 0.86, atol=1e-12)

    # Full daily path stress test: safe vs unsafe leverage
    idx = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    unit_rets = pd.Series([0.01, 0.01, -0.05, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01], index=idx)

    safe_sim = cms.simulate_portfolio_stress(unit_rets * 2.0, avg_gross_mult=2.0, peak_gross_mult=2.0, mmr=mmr)
    assert safe_sim["wick_stress"]["wick_1.5x"]["liquidation_occurred"] is False
    assert safe_sim["wick_stress"]["wick_2.0x"]["liquidation_occurred"] is False
    assert safe_sim["wick_stress"]["wick_2.0x"]["margin_call_occurred"] is False

    # 9x leverage on -5% day => -45% close loss; under 2.0x wick => 90% loss >= 1 - 9*0.02 = 82% => liquidated!
    unsafe_sim = cms.simulate_portfolio_stress(unit_rets * 9.0, avg_gross_mult=9.0, peak_gross_mult=9.0, mmr=mmr)
    assert unsafe_sim["wick_stress"]["wick_2.0x"]["margin_call_occurred"] is True
    assert unsafe_sim["wick_stress"]["wick_2.0x"]["liquidation_occurred"] is True


def test_inverse_cvar_weights_sum_to_one_and_rank_tail_risk():
    idx = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
    # Exact CVaR_95 magnitudes: leg_low=0.02, leg_mid=0.04, leg_high=0.08
    df = pd.DataFrame(
        {
            "leg_low": np.r_[np.full(95, 0.005), np.full(5, -0.02)],
            "leg_mid": np.r_[np.full(95, 0.005), np.full(5, -0.04)],
            "leg_high": np.r_[np.full(95, 0.005), np.full(5, -0.08)],
        },
        index=idx,
    )
    w = cms.compute_inverse_cvar_weights(df, confidence=0.95)
    assert np.isclose(sum(w.values()), 1.0, atol=1e-12)
    assert w["leg_low"] > w["leg_mid"] > w["leg_high"]
    assert np.isclose(w["leg_low"], 4.0 / 7.0, atol=1e-12)
    assert np.isclose(w["leg_mid"], 2.0 / 7.0, atol=1e-12)
    assert np.isclose(w["leg_high"], 1.0 / 7.0, atol=1e-12)


def test_max_safe_scale_and_cocrash_diagnostics():
    idx = pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC")
    rng = np.random.default_rng(123)
    df = pd.DataFrame(
        {
            "H": rng.normal(0.002, 0.015, size=40),
            "XSM_ALL7": rng.normal(0.002, 0.015, size=40),
            "NL_VT20": rng.normal(0.001, 0.010, size=40),
        },
        index=idx,
    )
    # Inject a deterministic co-crash day
    df.iloc[10] = [-0.04, -0.03, -0.02]
    ew = (df["H"] + df["XSM_ALL7"] + df["NL_VT20"]) / 3.0

    safe = cms.compute_max_safe_scale(ew, base_avg_gross=1.0, base_peak_gross=5.0 / 3.0, base_total_weight=1.0)
    s = safe["max_safe_scale_mult"]
    assert s > 0.0
    assert cms.compute_max_dd_from_returns((s * 0.999) * ew.to_numpy()) >= -0.25 - 1e-6

    tc = cms.tail_correlation_analysis(df, ["H", "XSM_ALL7", "NL_VT20"], {"EW": {"H": 1 / 3, "XSM_ALL7": 1 / 3, "NL_VT20": 1 / 3}})
    assert tc["portfolio_tail_5pct"]["EW"]["count_3of3_red"] >= 1
    top_days = cms.worst_single_days(df, ew, ["H", "XSM_ALL7", "NL_VT20"], n=1)
    assert top_days[0]["date"] == str(idx[10].date())
    assert top_days[0]["engines_red"] == 3
