import math

import numpy as np
import pytest

from research.validation.rule_controls_v3 import (
    binomial_cdf, bootstrap_risk, bootstrap_settings, boundaries, clopper_pearson, decide,
    sequential_decision, sequential_settings,
)


def test_binomial_cdf_matches_exact_sum():
    for n, k, p in ((10, 3, .2), (60, 0, .05), (1000, 100, .1), (30, 30, .5)):
        exact = math.fsum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))
        assert binomial_cdf(k, n, p) == pytest.approx(exact, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("n,k,lower,upper", [
    (60, 0, 0.0, 0.0596296),          # 1 - 0.025 ** (1 / 60)
    (30, 0, 0.0, 0.1157033),
    (30, 3, 0.0211171, 0.2652885),
    (1000, 100, 0.0821053, 0.1202879),
])
def test_clopper_pearson_reference_values(n, k, lower, upper):
    low, up = clopper_pearson(k, n, .975)
    assert low == pytest.approx(lower, abs=2e-7)
    assert up == pytest.approx(upper, abs=2e-7)


def test_clopper_pearson_zero_successes_closed_form():
    for n in (30, 60, 90, 500):
        assert clopper_pearson(0, n, .975)[1] == pytest.approx(1 - .025 ** (1 / n), rel=1e-10)


def test_sequential_boundaries_are_batch_ends_then_max():
    settings = sequential_settings(max_runs=100, batch_runs=30)
    assert boundaries(settings) == [30, 60, 90, 100]


def test_look_confidence_splits_the_error_over_every_look():
    from research.validation.rule_controls_v3 import look_confidence
    settings = sequential_settings()
    assert len(boundaries(settings)) == 34
    assert look_confidence(settings) == pytest.approx(1 - .025 / 34)


def test_clear_pass_stops_at_ninety_runs():
    # Zero exceedances: the per-look bound 1 - (0.025/34)**(1/n) first drops below 0.10 at n = 90.
    settings = sequential_settings()
    result = sequential_decision(10_000., [9_000.] * 90, settings)
    assert (result["runs"], result["status"], result["exceedances"]) == (90, "PASS", 0)
    assert [step["status"] for step in result["trace"]] == ["CONTINUE", "CONTINUE", "PASS"]


def test_family_wise_false_pass_rate_is_controlled():
    # True exceedance rate exactly at the threshold: stopping PASS early must stay rare.
    rng = np.random.default_rng(11)
    settings = sequential_settings()
    early_pass = 0
    for _ in range(300):
        randoms = list(np.where(rng.random(1000) < .10, 2.0, 0.0))
        for point in boundaries(settings)[:-1]:
            step = decide(1.0, randoms[:point], settings)
            if step["status"] != "CONTINUE":
                early_pass += step["status"] == "PASS"
                break
    assert early_pass / 300 <= .025


def test_clear_fail_stops_at_first_batch():
    result = sequential_decision(10_000., [11_000.] * 15 + [9_000.] * 15, sequential_settings())
    assert (result["runs"], result["status"]) == (30, "FAIL")


def test_roster_must_stop_exactly_at_first_terminal_boundary():
    settings = sequential_settings()
    with pytest.raises(ValueError, match="continued past"):
        sequential_decision(10_000., [9_000.] * 120, settings)
    with pytest.raises(ValueError, match="stopped before"):
        sequential_decision(10_000., [9_000.] * 30, settings)
    with pytest.raises(ValueError, match="batch boundary"):
        decide(10_000., [9_000.] * 31, settings)


def test_max_runs_falls_back_to_the_v2_p90_rule():
    settings = sequential_settings(max_runs=60, batch_runs=30)
    # 6/60 exceed: bounds straddle 0.10 at both boundaries, the p90 rule decides at max_runs.
    randoms = [11_000.] * 3 + [9_000.] * 27 + [11_000.] * 3 + [9_000.] * 27
    result = sequential_decision(10_000., randoms, settings)
    assert result["runs"] == 60 and result["reason"] == "max_runs_p90_rule"
    assert result["status"] == ("PASS" if 10_000. > np.quantile(randoms, .9) else "FAIL")


def test_settings_are_locked_to_the_v2_threshold():
    with pytest.raises(ValueError):
        sequential_settings(threshold=.2)
    with pytest.raises(ValueError):
        sequential_settings(batch_runs=0)


def test_bootstrap_is_deterministic_by_seed_and_sane():
    returns = np.random.default_rng(4).normal(.0005, .01, 400)
    settings = bootstrap_settings(runs=2000)
    first, again = bootstrap_risk(returns, 10_000., settings, "s"), bootstrap_risk(returns, 10_000., settings, "s")
    other = bootstrap_risk(returns, 10_000., settings, "t")
    assert first == again and first != other
    assert 0 < first["p95_drawdown_pct"] < 100 and first["p05_terminal_equity_usdt"] < first["median_terminal_equity_usdt"]


def test_bootstrap_of_constant_gain_has_no_drawdown():
    result = bootstrap_risk([.001] * 100, 10_000., bootstrap_settings(runs=1000), "c")
    assert result["p95_drawdown_pct"] == 0
    assert result["p05_terminal_equity_usdt"] == pytest.approx(10_000. * 1.001 ** 100)


def test_bootstrap_rejects_short_or_invalid_series():
    with pytest.raises(ValueError):
        bootstrap_risk([.001] * 10, 10_000., bootstrap_settings(), "x")
    with pytest.raises(ValueError):
        bootstrap_risk([.001] * 50 + [float("nan")], 10_000., bootstrap_settings(), "x")
