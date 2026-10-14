"""Staged research gates: discovery, validation and confirmation are separate decisions (2026-10-14).

Research tooling only. Nothing here approves shadow/live trading (config/pipeline_freeze.json stays authoritative).

Feature flag: TRADEBOTU_GATE_MODE = "legacy" (default) | "staged". Callers keep their original boolean rules in legacy
mode; rollback = unset the variable (or pass mode="legacy").

Design (measured in analysis/strategy_factory/ideas/gate_refactor_20261014):
- Discovery ranks promising candidates. No universal t >= 2/3 and no universal minimum trade count: uncertainty is carried
  as a standard error over the EFFECTIVE sample (independent clusters, not trades). Statuses: DISCOVERED,
  UNDERPOWERED (positive but weak — retained, never treated as negative alpha), ECONOMICALLY_UNVIABLE (net <= 0 after
  costs), REQUIRES_VALIDATION (top of the discovered list within the campaign's validation budget).
- Validation is a robustness screen on held-out history (folds, neighbours, cost stress, bootstrap): VALIDATION_SUPPORTED,
  VALIDATION_FAILED, INCONCLUSIVE. Previously inspected history is never evidence of deployability.
- Confirmation is the only acceptance: frozen parameters, unseen chronological data, pre-registered one-sided test with
  a family-wise alpha split over the campaign's confirmation slots: FORWARD_CONFIRMED, FORWARD_FAILED, INSUFFICIENT_EVIDENCE.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from statistics import NormalDist

from research.validation.research_statistics import adjusted_pvalues, power_budget

NORMAL = NormalDist()
GATE_MODE_ENV = "TRADEBOTU_GATE_MODE"
LEGACY, STAGED = "legacy", "staged"

DISCOVERED, UNDERPOWERED, ECONOMICALLY_UNVIABLE, REQUIRES_VALIDATION = "DISCOVERED", "UNDERPOWERED", "ECONOMICALLY_UNVIABLE", "REQUIRES_VALIDATION"
VALIDATION_SUPPORTED, VALIDATION_FAILED, INCONCLUSIVE = "VALIDATION_SUPPORTED", "VALIDATION_FAILED", "INCONCLUSIVE"
FORWARD_CONFIRMED, FORWARD_FAILED, INSUFFICIENT_EVIDENCE = "FORWARD_CONFIRMED", "FORWARD_FAILED", "INSUFFICIENT_EVIDENCE"


def gate_mode(override=None):
    mode = (override or os.environ.get(GATE_MODE_ENV) or LEGACY).strip().lower()
    if mode not in (LEGACY, STAGED):
        raise ValueError(f"{GATE_MODE_ENV} must be '{LEGACY}' or '{STAGED}'")
    return mode


@dataclass(frozen=True)
class DiscoveryPolicy:
    z_discover: float = 1.0          # one-sided p <= 0.16: a ranking threshold, not evidence
    z_rank: float = 1.0              # rank by mean - z_rank * se (uncertainty-aware)
    cost_stress_multiplier: float = 1.5
    alpha: float = 0.05              # used only to report the minimum detectable effect
    power: float = 0.8


@dataclass(frozen=True)
class ValidationPolicy:
    z_support: float = 1.0
    z_fail: float = -1.0
    min_positive_fold_share: float = 0.6
    q_max: float = 0.10


@dataclass(frozen=True)
class ConfirmationPolicy:
    family_alpha: float = 0.05       # family-wise over the campaign's confirmation slots (Bonferroni)


def _se(std_bps, n_eff, se_bps):
    if se_bps is not None:
        return float(se_bps)
    if std_bps is None or n_eff is None or n_eff < 2:
        return None
    return float(std_bps) / math.sqrt(n_eff)


def discovery_status(*, mean_net_bps, cost_bps, n_obs, std_bps=None, se_bps=None, effective_n=None, policy=DiscoveryPolicy()):
    """Classify one candidate from its discovery-window statistics (net of base costs).

    effective_n: independent clusters (e.g. cross-coin overlapping events merged); defaults to n_obs.
    Either std_bps (per observation) or se_bps (already cluster-robust) must be given.
    """
    n_eff = effective_n if effective_n is not None else n_obs
    se = _se(std_bps, n_eff, se_bps)
    stressed = mean_net_bps - (policy.cost_stress_multiplier - 1) * cost_bps
    out = dict(mean_net_bps=mean_net_bps, stressed_net_bps=stressed, cost_bps=cost_bps, n_obs=n_obs, effective_n=n_eff,
               se_bps=se, z=None, lower_bound_bps=None, mde_net_bps=None, cost_fragile=bool(mean_net_bps > 0 and stressed <= 0))
    if se is None or not math.isfinite(se) or se <= 0 or n_eff is None or n_eff < 2:
        out["status"] = UNDERPOWERED if mean_net_bps > 0 else ECONOMICALLY_UNVIABLE
        out["reason"] = "too few independent observations to estimate uncertainty"
        return out
    z = mean_net_bps / se
    out.update(z=z, lower_bound_bps=mean_net_bps - policy.z_rank * se,
               mde_net_bps=(NORMAL.inv_cdf(1 - policy.alpha) + NORMAL.inv_cdf(policy.power)) * se)
    if n_obs >= 2 and std_bps is not None:
        out["power_budget"] = power_budget(expected_trades=int(n_obs), std_bps=float(std_bps), effective_sample_fraction=min(1.0, n_eff / n_obs),
                                           gross_edge_bps=float(mean_net_bps + cost_bps), cost_bps=float(cost_bps), alpha=policy.alpha, power=policy.power)["status"]
    if mean_net_bps <= 0:
        out["status"], out["reason"] = ECONOMICALLY_UNVIABLE, "net expectancy <= 0 after base costs"
    elif z >= policy.z_discover:
        out["status"], out["reason"] = DISCOVERED, "positive net expectancy above the ranking threshold"
    else:
        out["status"], out["reason"] = UNDERPOWERED, "positive but below the ranking threshold; retained, not negative evidence"
    return out


def promote_for_validation(results, budget):
    """results: {candidate_id: discovery_status dict}. The top `budget` DISCOVERED candidates by lower bound (and not
    cost-fragile) become REQUIRES_VALIDATION. Returns a new dict; inputs are not mutated."""
    ranked = sorted((k for k, v in results.items() if v["status"] == DISCOVERED and not v["cost_fragile"]),
                    key=lambda k: results[k]["lower_bound_bps"], reverse=True)
    out = {k: dict(v) for k, v in results.items()}
    for k in ranked[:max(0, int(budget))]:
        out[k]["status"] = REQUIRES_VALIDATION
    return out


def validation_status(*, fold_means_bps, fold_ses_bps, neighbor_means_bps=(), cost_stress_mean_bps=None, bootstrap_lower_bps=None,
                      q_value=None, policy=ValidationPolicy()):
    """Robustness screen on held-out folds (chronological, purged). Inverse-variance pooled z across folds."""
    pairs = [(m, s) for m, s in zip(fold_means_bps, fold_ses_bps) if s is not None and s > 0 and math.isfinite(m)]
    if not pairs:
        return dict(status=INCONCLUSIVE, reason="no usable folds")
    w = [1 / s ** 2 for _, s in pairs]
    mean = sum(wi * m for wi, (m, _) in zip(w, pairs)) / sum(w)
    se = math.sqrt(1 / sum(w))
    z = mean / se
    pos_share = sum(m > 0 for m, _ in pairs) / len(pairs)
    neigh_ok = (sorted(neighbor_means_bps)[len(neighbor_means_bps) // 2] > 0) if neighbor_means_bps else True
    stress_ok = cost_stress_mean_bps is None or cost_stress_mean_bps > 0
    boot_ok = bootstrap_lower_bps is None or bootstrap_lower_bps > 0
    q_ok = q_value is None or q_value <= policy.q_max
    out = dict(pooled_mean_bps=mean, pooled_se_bps=se, z=z, positive_fold_share=pos_share, neighbors_ok=neigh_ok, cost_stress_ok=stress_ok,
               bootstrap_ok=boot_ok, q_ok=q_ok, folds=len(pairs))
    if z <= policy.z_fail or (mean <= 0 and not stress_ok):
        out["status"] = VALIDATION_FAILED
    elif z >= policy.z_support and pos_share >= policy.min_positive_fold_share and neigh_ok and stress_ok and boot_ok and q_ok:
        out["status"] = VALIDATION_SUPPORTED
    else:
        out["status"] = INCONCLUSIVE
    return out


def validation_qvalues(pvalues, method="BH"):
    return adjusted_pvalues(pvalues, method=method)


def confirmation_status(*, forward_mean_bps, forward_se_bps, n_obs, planned_n, previously_seen, parameters_frozen, preregistered, slots,
                        policy=ConfirmationPolicy()):
    """Pre-registered one-sided test on unseen forward data. alpha per candidate = family_alpha / slots."""
    if previously_seen or not parameters_frozen or not preregistered:
        missing = [k for k, ok in (("unseen_data", not previously_seen), ("frozen_parameters", parameters_frozen), ("preregistration", preregistered)) if not ok]
        return dict(status=INSUFFICIENT_EVIDENCE, reason="confirmation preconditions missing: " + ", ".join(missing))
    if forward_se_bps is None or forward_se_bps <= 0 or n_obs < 2:
        return dict(status=INSUFFICIENT_EVIDENCE, reason="not enough forward observations")
    alpha = policy.family_alpha / max(1, int(slots))
    z = forward_mean_bps / forward_se_bps
    p = 1 - NORMAL.cdf(z)
    out = dict(z=z, p_one_sided=p, alpha_per_candidate=alpha, n_obs=n_obs, planned_n=planned_n)
    if p <= alpha:
        out["status"] = FORWARD_CONFIRMED
    elif NORMAL.cdf(z) <= policy.family_alpha or (n_obs >= planned_n and forward_mean_bps <= 0):
        out["status"] = FORWARD_FAILED  # significantly negative, or non-positive at the planned horizon
    else:
        out["status"] = INSUFFICIENT_EVIDENCE
    return out
