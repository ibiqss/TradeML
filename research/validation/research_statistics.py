"""Power/selection diagnostics, not new governance gates or alpha acceptance.

Power planning uses a one-sided normal approximation with BOTH alpha and power.
Effective sample size is an explicit conservative assumption, never coin count.
DSR uses unannualized common-calendar returns; incomplete/adaptive historical
search stays NOT_VALIDATED. Error receipts are accounting, not invented Sharpes.
"""
from __future__ import annotations

import math
from statistics import NormalDist

NORMAL = NormalDist()


def _number(value, label, *, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(label + " must be finite and numeric")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ValueError(label + " outside its permitted range")
    return float(value)


def power_budget(*, expected_trades, std_bps, effective_sample_fraction, gross_edge_bps,
                 cost_bps, alpha=.05, power=.8, max_hypotheses=1):
    if type(expected_trades) is not int or expected_trades < 2 or type(max_hypotheses) is not int or max_hypotheses < 1:
        raise ValueError("trade and hypothesis budgets must be positive bounded integers")
    std = _number(std_bps, "standard deviation", minimum=0.)
    fraction = _number(effective_sample_fraction, "effective sample fraction", minimum=0., maximum=1.)
    edge = _number(gross_edge_bps, "hypothesized gross edge")
    cost = _number(cost_bps, "cost", minimum=0.)
    alpha = _number(alpha, "alpha", minimum=0., maximum=.5)
    power = _number(power, "power", minimum=.5, maximum=1.)
    if std <= 0 or fraction <= 0 or not 0 < alpha < .5 or not .5 < power < 1:
        raise ValueError("positive variance/effective sample and interior alpha/power required")
    effective_n = expected_trades * fraction
    if effective_n < 2:
        raise ValueError("effective sample size must be at least two")
    corrected_alpha = alpha / max_hypotheses
    if corrected_alpha <= 0 or 1 - corrected_alpha == 1:
        raise ValueError("hypothesis budget exceeds finite normal-tail precision")
    mde = (NORMAL.inv_cdf(1 - corrected_alpha) + NORMAL.inv_cdf(power)) * std / math.sqrt(effective_n)
    threshold = cost + mde
    return dict(status="FEASIBLE_ASSUMPTIONS" if edge >= threshold else "POWER_COST_BLOCKED",
        method="one_sided_normal_power_bonferroni_planning", expected_trades=expected_trades,
        effective_n=effective_n, std_bps=std, alpha=alpha, corrected_alpha=corrected_alpha,
        power=power, max_hypotheses=max_hypotheses, cost_bps=cost, mde_net_bps=mde,
        required_gross_edge_bps=threshold, hypothesized_gross_edge_bps=edge,
        scientific_status="NOT_VALIDATED", shadow_allowed=False,
        limitation="Planning assumptions, not measured power, independent trade count or economic acceptance.")


def adjusted_pvalues(pvalues, *, method="BY"):
    """BH under its dependence assumptions; BY conservatively allows dependence.

    Inputs must be valid hypothesis p-values, not PnL ranks or retry counts.
    Correction cannot repair adaptive testing of already-seen confirmation data.
    """
    if not isinstance(pvalues, dict) or not pvalues or any(not isinstance(k, str) or not k for k in pvalues):
        raise ValueError("nonempty uniquely identified hypothesis p-values required")
    if method not in {"BH", "BY"}:
        raise ValueError("unsupported FDR method")
    ordered = sorted(((key, _number(value, "p-value", minimum=0., maximum=1.))
                      for key, value in pvalues.items()), key=lambda item: (item[1], item[0]))
    count = len(ordered)
    correction = math.fsum(1 / i for i in range(1, count + 1)) if method == "BY" else 1.
    running, adjusted = 1., {}
    for rank in range(count, 0, -1):
        key, value = ordered[rank - 1]
        running = min(running, value * count * correction / rank)
        adjusted[key] = running
    return {key: adjusted[key] for key in pvalues}


def deflated_sharpe(calendar_returns, *, effective_trials, trial_sharpe_variance,
                    history_complete, previously_seen, temporally_independent):
    """Bailey/Lopez de Prado expected-max benchmark and nonnormal PSR.

    All SRs and their variance MUST share an unannualized calendar clock.
    Trial correlation and serial dependence cannot be inferred from three coins.
    Never replace missing ERROR performance with zero or drop failed hypotheses.
    """
    if any(type(flag) is not bool for flag in (history_complete, previously_seen, temporally_independent)):
        raise ValueError("explicit history/exposure/dependence declarations required")
    if not isinstance(calendar_returns, (list, tuple)) or len(calendar_returns) < 4:
        raise ValueError("at least four common-calendar returns required")
    values = [_number(value, "calendar return") for value in calendar_returns]
    missing = []
    if not history_complete: missing.append("complete_search_history")
    if previously_seen: missing.append("unseen_confirmation_data")
    if not temporally_independent: missing.append("serial_dependence_method")
    if effective_trials is None: missing.append("effective_trial_count")
    if trial_sharpe_variance is None: missing.append("comparable_trial_sharpe_variance")
    n = len(values)
    mean = math.fsum(values) / n
    m2 = math.fsum((v - mean)**2 for v in values) / n
    if m2 <= 0:
        raise ValueError("Sharpe requires nonzero calendar-return variance")
    sd = math.sqrt(m2 * n / (n - 1))
    sr = mean / sd
    output = dict(status="NOT_VALIDATED", observations=n, unannualized_sharpe=sr,
                  missing=missing, diagnostic_probability=None, shadow_allowed=False)
    if effective_trials is None or trial_sharpe_variance is None:
        return output
    trials = _number(effective_trials, "effective trials", minimum=1.)
    variance = _number(trial_sharpe_variance, "trial Sharpe variance", minimum=0.)
    if trials > 1 and (1 - 1 / trials == 1 or 1 - 1 / (trials * math.e) == 1):
        raise ValueError("effective trials exceed finite normal-tail precision")
    gamma = .5772156649015329
    benchmark = 0. if trials == 1 else math.sqrt(variance) * (
        (1 - gamma) * NORMAL.inv_cdf(1 - 1 / trials) + gamma * NORMAL.inv_cdf(1 - 1 / (trials * math.e)))
    # The asymptotic formula can be negative near one effective trial;
    # searching cannot lower the zero-null benchmark.
    benchmark = max(0., benchmark)
    skew = math.fsum((v - mean)**3 for v in values) / n / m2**1.5
    kurtosis = math.fsum((v - mean)**4 for v in values) / n / m2**2
    denominator = 1 - skew * sr + (kurtosis - 1) * sr**2 / 4
    if denominator <= 0:
        raise ValueError("invalid nonnormal Sharpe standard error")
    probability = NORMAL.cdf((sr - benchmark) * math.sqrt(n - 1) / math.sqrt(denominator))
    output.update(expected_max_sharpe=benchmark, skewness=skew, raw_kurtosis=kurtosis,
                  diagnostic_probability=probability,
                  status="COMPUTED_DIAGNOSTIC" if not missing else "NOT_VALIDATED")
    return output
