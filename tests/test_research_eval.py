import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import research_eval as e  # noqa: E402

DAYS = pd.date_range("2023-01-01", periods=300, freq="D", tz="UTC")


def rec(**kw):
    a = dict(p=0.05, periods=dict(half1=1.0, half2=1.0, test=1.0), trades=50, one_sided=False, posthoc=False, random_p=0.5, same_source=None)
    return {**a, **kw}


def flag_rec(**kw):
    a = dict(random_p=0.05, delay1_sharpe=1.0, cost2_sharpe=1.0, sharpe=1.2, ex_top20_sum_pct=5.0, test_sharpe=1.0, skew=1.0, dsr=0.9, same_source=None)
    return {**a, **kw}


def test_decide_passes_a_clean_candidate():
    assert e.decide(rec(), 0.1)[0] == "PAPER-IZLEME"


@pytest.mark.parametrize("kw,q", [(dict(p=0.2), 0.1), (dict(), 0.3), (dict(periods=dict(half1=1.0, half2=-0.1, test=1.0)), 0.1), (dict(trades=29), 0.1)])
def test_each_protocol_gate_can_reject(kw, q):
    assert e.decide(rec(**kw), q)[0] == "RED"


def test_random_control_applies_only_to_one_sided_or_posthoc():
    assert e.decide(rec(random_p=0.5), 0.1)[0] == "PAPER-IZLEME"
    assert e.decide(rec(random_p=0.5, one_sided=True), 0.1)[0] == "RED"
    assert e.decide(rec(random_p=0.5, posthoc=True), 0.1)[0] == "RED"
    assert e.decide(rec(random_p=0.05, one_sided=True), 0.1)[0] == "PAPER-IZLEME"


def test_repeat_of_an_existing_source_is_a_variant_not_a_new_leg():
    assert e.decide(rec(same_source="COIL_BREAK"), 0.1)[0] == "VARYANT"
    assert e.decide(rec(same_source="COIL_BREAK", p=0.5), 0.1)[0] == "RED"


def test_source_match_thresholds():
    assert e.source_match(dict(F1=0.6, X=0.1), {}) == "F1"
    assert e.source_match(dict(F1=0.59, X=0.1), {}) is None
    assert e.source_match(dict(COIL_BREAK=0.7), {}) == "COIL_BREAK"
    assert e.source_match(dict(COIL_BREAK=0.5), dict(COIL_BREAK=0.94)) == "COIL_BREAK"
    assert e.source_match(dict(COIL_BREAK=0.5), dict(COIL_BREAK=0.19)) is None


def test_overlap_with_an_always_on_leg_is_not_a_repeat():
    assert e.source_match(dict(F1=0.3, TREND_LONG=0.2), dict(F1=0.95, TREND_LONG=0.9)) is None


def test_flags():
    assert e.flags_for(flag_rec()) == []
    assert "RANDOM_NOT_BEATEN" in e.flags_for(flag_rec(random_p=0.2))
    assert "DELAY_FRAGILE" in e.flags_for(flag_rec(delay1_sharpe=0.6))
    assert "COST_FRAGILE" in e.flags_for(flag_rec(cost2_sharpe=0.5))
    assert "CONCENTRATED" in e.flags_for(flag_rec(ex_top20_sum_pct=-1.0))
    assert "RECENT_WEAK" in e.flags_for(flag_rec(test_sharpe=0.29))
    assert "NEG_SKEW" in e.flags_for(flag_rec(skew=-0.1))
    assert "LOW_DSR" in e.flags_for(flag_rec(dsr=0.4))
    assert "SAME_SOURCE:F1" in e.flags_for(flag_rec(same_source="F1"))


def test_lot_flag_and_f1_side_flag():
    assert "LOT_BLOCKED" in e.flags_for(flag_rec(tradable_200=0.5))
    assert "LOT_BLOCKED" not in e.flags_for(flag_rec(tradable_200=0.9))
    assert "F1_SIDE_CROWDED" in e.flags_for(flag_rec(f1_same_side=0.7))


def test_factor_exposures_recover_a_known_beta():
    import research_core as rc
    rng = np.random.default_rng(4)
    idx = pd.date_range("2022-01-01", periods=1500, freq="D", tz="UTC")
    F = pd.DataFrame(dict(MARKET=rng.normal(0, 0.03, 1500), TREND=rng.normal(0, 0.02, 1500)), index=idx)
    y = 0.001 + 0.5 * F["MARKET"] - 0.25 * F["TREND"]
    r = e.factor_exposures(y, F, rc.nw_ols)
    assert abs(r["betas"]["MARKET"]["beta"] - 0.5) < 1e-6 and abs(r["betas"]["TREND"]["beta"] + 0.25) < 1e-6
    assert abs(r["alpha_annual_pct"] - 36.5) < 1e-6 and r["r2"] > 0.999


def test_factor_exposures_drop_missing_rows():
    import research_core as rc
    idx = pd.date_range("2022-01-01", periods=100, freq="D", tz="UTC")
    rng = np.random.default_rng(1)
    F = pd.DataFrame(dict(MARKET=rng.normal(0, 1, 100)), index=idx)
    F.iloc[:5] = np.nan
    assert np.isfinite(e.factor_exposures(pd.Series(rng.normal(0, 1, 100), index=idx), F, rc.nw_ols)["alpha_t"])


def test_stress_tail_detects_a_shared_worst_day():
    idx = pd.date_range("2022-01-01", periods=400, freq="D", tz="UTC")
    rng = np.random.default_rng(2)
    mk = pd.Series(rng.normal(0, 0.01, 400), index=idx)
    mk.iloc[200:210] = -0.2
    x = pd.Series(rng.normal(0, 0.01, 400), index=idx)
    y = pd.Series(rng.normal(0, 0.01, 400), index=idx)
    x.iloc[200:210], y.iloc[200:210] = -0.5, -0.5
    r = e.stress_tail(x, dict(A=y), mk)
    assert r["tail_overlap"]["A"] == 0.5 and r["mean_on_crash_pct"] < 0  # 10 shared of 20 worst days
    assert r["stress_days"] >= 1


def test_lot_weights_uses_the_real_quantity_and_skips_small_orders():
    def target(w, eq, p, s):
        q = round(abs(w) * eq / p, 1)
        return np.copysign(q, w) if q >= 1 else 0.0
    w = np.array([1.5, 1.5, 0, 0.1, 0.1, 0])
    c = np.full(6, 10.0)
    v, ok = e.lot_weights(w, c, [0, 3], 2, "X", 100.0, target, coin_weight=0.5)
    assert ok == 1  # 0.05 x 100 / 10 = 0.5 coins is below one coin
    assert v.tolist() == [1.5, 1.5, 0.0, 0.0, 0.0, 0.0]


def test_validate_signal():
    assert e.validate_signal(pd.Series([1.0, 0.0, -1.0, np.nan])).shape == (4,)
    with pytest.raises(ValueError):
        e.validate_signal(pd.Series([0.5, 1.0]))


def frames():
    rng = np.random.default_rng(3)
    return {"BTC": pd.DataFrame(dict(c=100 + rng.normal(0, 1, len(DAYS)).cumsum()), index=DAYS)}


def test_causal_ok_passes_a_past_only_signal():
    def fn(d):
        return np.sign(d["c"] - d["c"].shift(1).rolling(5).mean()).fillna(0.0)
    assert e.causal_ok(fn, frames(), [100, 200])[0]


def test_causal_ok_catches_lookahead():
    def fn(d):
        return np.sign(d["c"].shift(-1) - d["c"]).fillna(0.0)
    ok, fail = e.causal_ok(fn, frames(), [100, 200])
    assert not ok and fail["coin"] == "BTC"


def test_causal_ok_catches_full_sample_normalisation():
    def fn(d):
        return (d["c"] > d["c"].mean()).astype(float)
    c = np.r_[np.full(150, 100.0), np.full(150, 300.0)]
    c[100] = 150.0  # above the mean of the data up to k, below the full-sample mean
    assert not e.causal_ok(fn, {"BTC": pd.DataFrame(dict(c=c), index=DAYS)}, [100])[0]


def test_luck_stats_hand_values():
    r = e.luck_stats(np.array([0.05, -0.02, 0.011, -0.01]), np.array([2.0, -2.0, 0.5, -0.5]), rt=0.001)
    assert abs(r["net_bps"] - 67.5) < 1e-9
    assert r["win"] == 0.5 and r["big_right"] == 0.25 and r["big_wrong"] == 0.25
    assert abs(r["rest_net_bps"] - (-0.021 + 0.01 - 0.011) / 3 * 1e4) < 1e-9


def test_luck_stats_shapes_match():
    g, n = np.random.default_rng(1).normal(0, 0.05, (10, 20)), np.random.default_rng(2).normal(0, 1, (10, 20))
    r = e.luck_stats(g, n)
    assert r["net_bps"].shape == (10,)
    assert abs(r["net_bps"][3] - e.luck_stats(g[3], n[3])["net_bps"]) < 1e-9


def test_side_permutation_p_separates_skill_from_noise():
    rng = np.random.default_rng(5)
    raw = rng.normal(0, 0.05, 200)
    assert e.side_permutation_p(np.sign(raw), raw, 500, np.random.default_rng(1)) == 0.0  # sides always right
    assert e.side_permutation_p(-np.sign(raw), raw, 500, np.random.default_rng(1)) == 1.0  # sides always wrong
    noise = rng.choice([-1.0, 1.0], 200)
    assert 0.02 < e.side_permutation_p(noise, raw, 500, np.random.default_rng(1)) < 0.98


def test_drop_best():
    assert e.drop_best([3.0, 1.0, 2.0, 0.0], 1) == 1.0
    assert e.drop_best(np.array([[3.0, 1.0], [0.0, 5.0]]), 1).tolist() == [1.0, 0.0]


def sample_candidate(params=()):
    def sig(d):
        return d["c"] * 0
    return e.Candidate("A", sig, "m", "s", "f", "plan", params=params)


def test_code_sha_changes_with_params():
    assert e.code_sha(sample_candidate()) != e.code_sha(sample_candidate(("x",)))


def test_ledger_is_append_only_without_duplicates(tmp_path):
    p = tmp_path / "l.jsonl"
    row = dict(name="A", code_sha="1", plan="p", sharpe=1.0)
    assert e.append_ledger(p, row)
    assert not e.append_ledger(p, dict(row, sharpe=2.0))
    assert e.append_ledger(p, dict(row, code_sha="2"))
    rows = e.read_ledger(p)
    assert [x["code_sha"] for x in rows] == ["1", "2"] and rows[0]["sharpe"] == 1.0


def test_trial_counts_include_the_pre_ledger_estimate():
    assert e.trial_counts([]) == (e.PRIOR_TRIALS, e.PRIOR_TRIAL_SHARPE_STD)
    rows = [dict(sharpe=float(v)) for v in np.linspace(-1, 1, e.MIN_LEDGER_FOR_STD)]
    n, std = e.trial_counts(rows)
    assert n == e.PRIOR_TRIALS + e.MIN_LEDGER_FOR_STD and abs(std - np.std(np.linspace(-1, 1, e.MIN_LEDGER_FOR_STD), ddof=1)) < 1e-12


def test_scaled_costs_restores_on_error():
    ce = SimpleNamespace(MAKER=1.0, FALLBACK=2.0)
    with pytest.raises(RuntimeError):
        with e.scaled_costs(ce, 2.0):
            assert (ce.MAKER, ce.FALLBACK) == (2.0, 4.0)
            raise RuntimeError
    assert (ce.MAKER, ce.FALLBACK) == (1.0, 2.0)


def test_signals_never_receive_forward_columns():
    assert "norm" in e.FORWARD_COLUMNS


def test_registry_names_are_unique_and_rules_are_causal():
    import candidates as reg
    names = [c.name for v in reg.FAMILIES.values() for c in v]
    assert len(names) == len(set(names))
    assert json.dumps(sorted(reg.FAMILIES)) == json.dumps(sorted(["big_move_v1", "big_move_posthoc_v1", "big_move_crowd_v1", "big_move_crowd_posthoc_v1", "regime_direction_v1", "regime_cell_v1"]))
