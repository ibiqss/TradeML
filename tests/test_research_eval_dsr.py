"""Tests for Upgrade 3: Bailey & Lopez de Prado Global DSR integration in tools/research_eval.py."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import global_dsr_audit as gda  # noqa: E402
import research_eval as e  # noqa: E402

SNAP_PATH = ROOT / "data/snapshots/refresh_20261014/historical/BTCUSDT_1h.parquet"
needs_snap = pytest.mark.skipif(not SNAP_PATH.exists(), reason="snapshot not present")


def _synthetic_returns(seed: int = 20261207, n: int = 800, mu: float = 0.0018, sd: float = 0.02) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC")
    return pd.Series(rng.normal(loc=mu, scale=sd, size=n), index=idx)


def test_compute_global_dsr_matches_global_dsr_audit_exact(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    rows = [
        {"name": "R1", "code_sha": "c1", "plan": "p1", "sharpe": 1.2},
        {"name": "R2", "code_sha": "c2", "plan": "p1", "sharpe": -0.4},
        {"name": "R_NULL", "code_sha": "c3", "plan": "p1", "sharpe": None},
        {"name": "R3", "code_sha": "c4", "plan": "p1", "sharpe": 0.75},
        {"name": "R4", "code_sha": "c6", "plan": "p1", "sharpe": 1.85},
    ]
    ledger.write_text("\n" + "\n".join(json.dumps(r) for r in rows) + "\n\n", encoding="utf-8")

    rets = _synthetic_returns()
    res = e.compute_global_dsr(rets, ledger_path=ledger, pre_ledger=300, ann=365.0)

    expected_n_ledger = 4  # R_NULL is excluded
    expected_n_total = expected_n_ledger + 300
    assert res["n_ledger_trials"] == expected_n_ledger
    assert res["n_trials_total"] == expected_n_total

    ref_null = gda.compute_dsr(rets, n_trials=expected_n_total, sr_var=1.0 / len(rets), ann=365.0)
    ref_emp = gda.compute_dsr(
        rets,
        n_trials=expected_n_total,
        sr_var=gda.ledger_sr_variance(ledger, ann=365.0),
        ann=365.0,
    )
    assert abs(res["psr"] - ref_null["psr"]) < 1e-12
    assert abs(res["dsr"] - ref_null["dsr"]) < 1e-12
    assert abs(res["sr_0_ann"] - ref_null["sr_0_ann"]) < 1e-12
    assert abs(res["dsr_empirical"] - ref_emp["dsr"]) < 1e-12
    assert abs(res["sr_0_empirical_ann"] - ref_emp["sr_0_ann"]) < 1e-12

    # Non-numeric string Sharpes in ledger are also safely ignored without crashing
    ledger_dirty = tmp_path / "ledger_dirty.jsonl"
    dirty_rows = rows + [{"name": "R_STR", "code_sha": "c5", "plan": "p1", "sharpe": "n/a"}, {"name": "R_BOOL", "code_sha": "c7", "plan": "p1", "sharpe": True}]
    ledger_dirty.write_text("\n".join(json.dumps(r) for r in dirty_rows) + "\n", encoding="utf-8")
    res_dirty = e.compute_global_dsr(rets, ledger_path=ledger_dirty, pre_ledger=300, ann=365.0)
    assert res_dirty["n_ledger_trials"] == expected_n_ledger
    assert abs(res_dirty["dsr_empirical"] - res["dsr_empirical"]) < 1e-12

    # Scale invariance on V_sr = 1/T and empirical V_sr
    scaled = e.compute_global_dsr(rets * 3.0, ledger_path=ledger, pre_ledger=300, ann=365.0)
    assert abs(scaled["psr"] - res["psr"]) < 1e-12
    assert abs(scaled["dsr"] - res["dsr"]) < 1e-12
    assert abs(scaled["dsr_empirical"] - res["dsr_empirical"]) < 1e-12


def test_compute_global_dsr_matches_real_trial_ledger():
    rets = _synthetic_returns(seed=99, n=1200, mu=0.0022, sd=0.02)
    res = e.compute_global_dsr(rets, ledger_path=e.LEDGER, pre_ledger=300, ann=365.0)

    audit = gda.audit_trial_ledger(gda.load_trial_ledger(e.LEDGER), ann=365.0)
    expected_n_ledger = audit["sharpe_distribution"]["count"]
    expected_n_total = expected_n_ledger + 300
    assert res["n_ledger_trials"] == expected_n_ledger
    assert res["n_trials_total"] == expected_n_total

    ref_null = gda.compute_dsr(rets, n_trials=expected_n_total, sr_var=1.0 / len(rets), ann=365.0)
    ref_emp = gda.compute_dsr(
        rets,
        n_trials=expected_n_total,
        sr_var=gda.ledger_sr_variance(e.LEDGER, ann=365.0),
        ann=365.0,
    )
    assert abs(res["psr"] - ref_null["psr"]) < 1e-12
    assert abs(res["dsr"] - ref_null["dsr"]) < 1e-12
    assert abs(res["sr_0_ann"] - ref_null["sr_0_ann"]) < 1e-12
    assert abs(res["dsr_empirical"] - ref_emp["dsr"]) < 1e-12
    assert abs(res["sr_0_empirical_ann"] - ref_emp["sr_0_ann"]) < 1e-12


def test_compute_global_dsr_missing_ledger_and_monkeypatch(tmp_path, monkeypatch):
    rets = _synthetic_returns(n=300)
    missing = tmp_path / "does_not_exist.jsonl"

    res_missing = e.compute_global_dsr(rets, ledger_path=missing)
    assert res_missing["n_ledger_trials"] == 0
    assert res_missing["n_trials_total"] == 300
    assert 0.0 <= res_missing["dsr"] <= 1.0
    assert 0.0 <= res_missing["psr"] <= 1.0
    assert res_missing["dsr_empirical"] is None
    assert res_missing["sr_0_empirical_ann"] is None

    # pre_ledger=0 on empty ledger clamps n_trials_total to >= 1 so DSR == PSR
    res_one = e.compute_global_dsr(rets, ledger_path=None, pre_ledger=0)
    assert res_one["n_trials_total"] == 1
    assert abs(res_one["dsr"] - res_one["psr"]) < 1e-12

    # Monkeypatching e.LEDGER is picked up dynamically when ledger_path is omitted
    one_row_ledger = tmp_path / "one_row.jsonl"
    one_row_ledger.write_text(json.dumps({"name": "A", "code_sha": "1", "plan": "p", "sharpe": 1.0}) + "\n", encoding="utf-8")
    monkeypatch.setattr(e, "LEDGER", one_row_ledger)
    res_patched = e.compute_global_dsr(rets)
    assert res_patched["n_ledger_trials"] == 1
    assert res_patched["n_trials_total"] == 301
    assert res_patched["dsr_empirical"] is None  # < 2 rows cannot form cross-sectional variance


@pytest.mark.parametrize(
    "bad_returns",
    [
        [],
        [0.01],
        [0.01, -0.02],
        [0.01, -0.02, 0.03],
        [0.01, np.nan, -0.02, np.nan],
        np.zeros(100),
        np.full(100, 0.002),
        [0.01, np.inf, 0.02, -0.01, 0.03],
        None,
    ],
)
def test_compute_global_dsr_degenerate_returns_never_crash(tmp_path, bad_returns):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps({"name": "A", "code_sha": "1", "plan": "p", "sharpe": 0.5}) + "\n"
        + json.dumps({"name": "B", "code_sha": "2", "plan": "p", "sharpe": 1.5}) + "\n",
        encoding="utf-8",
    )
    res = e.compute_global_dsr(bad_returns, ledger_path=ledger)
    assert res["dsr"] == 0.0
    assert res["psr"] == 0.0
    assert res["dsr_empirical"] == 0.0
    assert res["n_ledger_trials"] == 2
    assert res["n_trials_total"] == 302
    assert math.isfinite(res["sr_0_ann"])
    assert math.isfinite(res["sr_0_empirical_ann"])


def test_append_ledger_strict_dsr(tmp_path):
    p = tmp_path / "ledger.jsonl"
    base = dict(name="CAND_A", code_sha="abc123", plan="PLAN.md", sharpe=1.25)

    # Default strict_dsr=False stays 100% backward-compatible with legacy callers passing dsr=None
    assert e.append_ledger(p, dict(base, dsr=None)) is True
    assert len(e.read_ledger(p)) == 1

    # strict_dsr=True rejects None, missing key, bool, NaN, Inf, non-numeric strings
    for bad in (None, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(ValueError, match="dsr"):
            e.append_ledger(p, dict(base, name="BAD", dsr=bad), strict_dsr=True)
    with pytest.raises(ValueError, match="dsr"):
        e.append_ledger(p, dict(base, name="MISSING"), strict_dsr=True)

    # strict_dsr=True accepts finite numeric dsr including 0.0
    assert e.append_ledger(p, dict(base, name="ZERO_DSR", dsr=0.0), strict_dsr=True) is True
    assert e.append_ledger(p, dict(base, name="POS_DSR", dsr=0.73), strict_dsr=True) is True
    assert e.append_ledger(p, dict(base, name="POS_DSR", dsr=0.73), strict_dsr=True) is False  # duplicate skipped

    rows = e.read_ledger(p)
    assert [r["name"] for r in rows] == ["CAND_A", "ZERO_DSR", "POS_DSR"]
    assert rows[1]["dsr"] == 0.0
    assert rows[2]["dsr"] == 0.73


def test_evaluate_series_populates_global_dsr_with_stubbed_ctx(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        "\n".join(
            json.dumps({"name": f"T{i}", "code_sha": str(i), "plan": "p", "sharpe": s})
            for i, s in enumerate([0.2, 0.8, 1.4, -0.3])
        ) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(e, "LEDGER", ledger)

    idx = pd.date_range("2022-03-01", periods=400, freq="D", tz="UTC")
    ctx = e.Ctx.__new__(e.Ctx)
    ctx.sl = pd.DataFrame({"CROWD_F1": np.zeros(len(idx))}, index=idx)
    ctx.mask = np.ones(len(idx), dtype=bool)
    ctx.series_report = lambda full, name, trade_times, n_trials, trial_std, keys=None: dict(
        p=0.02,
        periods=dict(half1=10.0, half2=8.0, test=5.0),
        source_check=dict(same_source=None),
        dsr=None,
        psr=None,
    )

    rets = _synthetic_returns(n=400, mu=0.002, sd=0.02)
    rets.index = idx
    out = ctx.evaluate_series("SYNTH_OK", rets, trades=60)

    expected = e.compute_global_dsr(rets, ledger_path=ledger)
    assert out["status"] == "PAPER-IZLEME"
    assert out["dsr"] is not None and isinstance(out["dsr"], float) and math.isfinite(out["dsr"])
    assert 0.0 <= out["dsr"] <= 1.0
    assert isinstance(out["psr"], float) and math.isfinite(out["psr"]) and 0.0 <= out["psr"] <= 1.0
    assert isinstance(out["dsr_empirical"], float) and math.isfinite(out["dsr_empirical"])
    assert out["n_trials_total"] == expected["n_trials_total"] == 304
    assert abs(out["dsr"] - expected["dsr"]) < 1e-12
    assert abs(out["dsr_empirical"] - expected["dsr_empirical"]) < 1e-12

    # Flat/zero series must still produce numeric dsr=0.0 (never None)
    zero_out = ctx.evaluate_series("SYNTH_ZERO", pd.Series(0.0, index=idx), trades=0)
    assert zero_out["dsr"] == 0.0
    assert zero_out["psr"] == 0.0
    assert zero_out["dsr_empirical"] == 0.0
    assert zero_out["n_trials_total"] == 304


@needs_snap
def test_evaluate_series_end_to_end_real_ctx(tmp_path):
    ctx = e.Ctx(draws=100, reps=50)
    idx = ctx.sl.index
    rng = np.random.default_rng(42)
    net = pd.Series(rng.normal(loc=0.0022, scale=0.015, size=len(idx)), index=idx)

    res = ctx.evaluate_series("DSR_E2E_TEST", net, trades=120)
    full = net.reindex(ctx.sl.index).fillna(0.0)[ctx.mask]
    expected = e.compute_global_dsr(full, ledger_path=e.LEDGER)

    assert res["dsr"] is not None and isinstance(res["dsr"], float) and math.isfinite(res["dsr"])
    assert 0.0 <= res["dsr"] <= 1.0
    assert isinstance(res["psr"], float) and math.isfinite(res["psr"]) and 0.0 <= res["psr"] <= 1.0
    assert isinstance(res["dsr_empirical"], float) and math.isfinite(res["dsr_empirical"])
    assert 0.0 <= res["dsr_empirical"] <= 1.0
    assert res["n_trials_total"] >= 300
    assert res["n_trials_total"] == expected["n_trials_total"]
    assert abs(res["dsr"] - expected["dsr"]) < 1e-12
    assert abs(res["psr"] - expected["psr"]) < 1e-12
    assert abs(res["dsr_empirical"] - expected["dsr_empirical"]) < 1e-12

    # Strict ledger write succeeds with the returned dsr
    out_ledger = tmp_path / "strict_ledger.jsonl"
    assert e.append_ledger(
        out_ledger,
        dict(name=res["name"], code_sha="e2e", plan="test", sharpe=res["risk"]["sharpe"], dsr=res["dsr"]),
        strict_dsr=True,
    )

    # Zero-volatility series does not crash real Ctx.evaluate_series either
    zero_res = ctx.evaluate_series("DSR_E2E_ZERO", pd.Series(0.0, index=idx), trades=0)
    assert zero_res["dsr"] == 0.0
    assert zero_res["psr"] == 0.0
    assert zero_res["dsr_empirical"] == 0.0
    assert zero_res["n_trials_total"] >= 300
    assert zero_res["status"] == "RED"
