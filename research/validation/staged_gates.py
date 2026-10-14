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


UNKNOWN_UNCERTAINTY = "UNKNOWN_UNCERTAINTY"

# Standard-error provenance. Only ROBUST estimates (computed from raw observations with serial / cross-coin dependence
# handled) may be promoted to validation; NAIVE (iid) and APPROXIMATE (derived from rounded or mismatched summary
# statistics) candidates keep their discovery status but are flagged and never promoted automatically.
SE_ROBUST = {"newey_west", "interval_cluster", "day_cluster", "week_cluster", "cluster"}
SE_NAIVE = {"iid"}


def se_quality(method):
    if method in SE_ROBUST:
        return "ROBUST"
    if method in SE_NAIVE:
        return "NAIVE"
    if method and str(method).startswith("derived"):
        return "APPROXIMATE"
    return "UNSPECIFIED" if method is None else "APPROXIMATE"


def _se(std_bps, n_eff, se_bps):
    if se_bps is not None:
        return float(se_bps)
    if std_bps is None or n_eff is None or n_eff < 2:
        return None
    return float(std_bps) / math.sqrt(n_eff)


def discovery_status(*, mean_net_bps, cost_bps, n_obs, std_bps=None, se_bps=None, effective_n=None, se_method=None, policy=DiscoveryPolicy()):
    """Classify one candidate from its discovery-window statistics (net of base costs).

    effective_n: independent clusters (e.g. cross-coin overlapping events merged); defaults to n_obs.
    Either std_bps (per observation) or se_bps (already cluster-robust) must be given; se_method records how the
    standard error was obtained (see se_quality). Missing or invalid uncertainty -> UNKNOWN_UNCERTAINTY (never DISCOVERED).
    """
    n_eff = effective_n if effective_n is not None else n_obs
    se = _se(std_bps, n_eff, se_bps)
    quality = se_quality(se_method if se_bps is not None else ("iid" if std_bps is not None else None))
    out = dict(mean_net_bps=mean_net_bps, cost_bps=cost_bps, n_obs=n_obs, effective_n=n_eff, se_bps=se, se_method=se_method, se_quality=quality,
               z=None, lower_bound_bps=None, mde_net_bps=None, stressed_net_bps=None, cost_fragile=False)
    if mean_net_bps is None or not math.isfinite(float(mean_net_bps)):
        out["status"], out["reason"] = UNKNOWN_UNCERTAINTY, "no expectancy estimate"
        return out
    stressed = mean_net_bps - (policy.cost_stress_multiplier - 1) * cost_bps
    out.update(stressed_net_bps=stressed, cost_fragile=bool(mean_net_bps > 0 and stressed <= 0))
    if se is None or not math.isfinite(se) or se <= 0 or n_eff is None or n_eff < 2:
        out["status"] = UNKNOWN_UNCERTAINTY
        out["reason"] = "uncertainty cannot be estimated from the available observations (not negative evidence)"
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


def promote_for_validation(results, budget, require_robust=True):
    """results: {candidate_id: discovery_status dict}. The top `budget` DISCOVERED candidates by lower bound (and not
    cost-fragile) become REQUIRES_VALIDATION. Returns a new dict; inputs are not mutated."""
    ranked = sorted((k for k, v in results.items() if v["status"] == DISCOVERED and not v["cost_fragile"] and (not require_robust or v.get("se_quality") == "ROBUST")),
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
    # Negative EVIDENCE only: a non-positive point estimate on a short window is insufficient evidence, not failure
    # (the 2026-10-14 version also failed every mean <= 0, rejecting ~13% of true Sharpe-1 candidates).
    if z <= policy.z_fail:
        out["status"] = VALIDATION_FAILED
    elif z >= policy.z_support and pos_share >= policy.min_positive_fold_share and neigh_ok and stress_ok and boot_ok and q_ok:
        out["status"] = VALIDATION_SUPPORTED
    else:
        out["status"] = INCONCLUSIVE
    return out


def validation_qvalues(pvalues, method="BH"):
    return adjusted_pvalues(pvalues, method=method)


def confirmation_status(*, forward_mean_bps, forward_se_bps, n_obs, planned_n, previously_seen, parameters_frozen, preregistered, slots,
                        policy=ConfirmationPolicy(), ledger=None, campaign=None, candidate=None, preregistration_id=None, look=1):
    """Pre-registered one-sided test on unseen forward data. alpha per candidate = family_alpha / slots.
    With a trial_registry.AlphaLedger, alpha is also capped by the campaign's remaining global budget and spent
    (append-only), so repeated campaigns cannot reset the error budget."""
    if previously_seen or not parameters_frozen or not preregistered:
        missing = [k for k, ok in (("unseen_data", not previously_seen), ("frozen_parameters", parameters_frozen), ("preregistration", preregistered)) if not ok]
        return dict(status=INSUFFICIENT_EVIDENCE, reason="confirmation preconditions missing: " + ", ".join(missing))
    if forward_se_bps is None or forward_se_bps <= 0 or n_obs < 2:
        return dict(status=INSUFFICIENT_EVIDENCE, reason="not enough forward observations")
    alpha = policy.family_alpha / max(1, int(slots))
    if ledger is not None:
        if not campaign or not candidate or not preregistration_id:
            raise ValueError("campaign, candidate and preregistration_id are required when an alpha ledger is used")
        prior = ledger.existing(campaign, candidate, preregistration_id, look)
        alpha = prior["alpha"] if prior else min(alpha, ledger.allocation(campaign) / max(1, int(slots)), ledger.remaining(campaign))
        if alpha <= 0:
            return dict(status=INSUFFICIENT_EVIDENCE, reason="campaign alpha budget exhausted")
        alpha = ledger.spend(campaign, candidate, alpha, preregistration_id=preregistration_id, look=look, note="confirmation_status")["alpha"]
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


# ---------------------------------------------------------------- dependence-aware standard errors
def newey_west_se(values, lags=5):
    """HAC (Bartlett) standard error of the mean for serially dependent observations (e.g. daily book returns)."""
    import numpy as np
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 3:
        return None
    e = x - x.mean()
    s = (e @ e) / n
    for L in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - L / (lags + 1)) * (e[L:] @ e[:-L]) / n
    return math.sqrt(max(s, 0.0) / n)


def interval_clusters(starts, ends):
    """Cluster ids for observations whose [start, end] holding windows overlap (transitively), across all assets.
    Inputs need not be sorted; ids follow the input order."""
    import numpy as np
    s = np.asarray(starts)
    e = np.asarray(ends)
    order = np.argsort(s, kind="stable")
    cid = np.empty(len(s), dtype=int)
    c, cur_end = -1, None
    for i in order:
        if cur_end is None or s[i] > cur_end:
            c += 1
            cur_end = e[i]
        elif e[i] > cur_end:
            cur_end = e[i]
        cid[i] = c
    return cid


def robust_event_candidate(cid, net_bps, starts, ends, **extra):
    """Candidate dict for staged gates from raw event-level net returns (bps) and holding windows."""
    import numpy as np
    net = np.asarray(net_bps, dtype=float)
    out = dict(id=cid, mean_net_bps=float(net.mean()) if len(net) else None, n_obs=int(len(net)), **extra)
    if len(net) >= 2:
        clusters = interval_clusters(starts, ends)
        se, G = cluster_se(net, clusters)
        out.update(se_bps=se, effective_n=G, se_method="interval_cluster", naive_se_bps=float(net.std(ddof=1) / math.sqrt(len(net))))
    return out


def cluster_se(values, clusters):
    """Cluster-robust standard error of the mean (clusters = independent events, e.g. overlapping cross-coin windows)."""
    import numpy as np
    x = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    if len(x) < 2:
        return None, 0
    e = x - x.mean()
    sums = {}
    for ci, ei in zip(c, e):
        sums[ci] = sums.get(ci, 0.0) + ei
    G = len(sums)
    if G < 2:
        return None, G
    v = sum(s * s for s in sums.values()) * G / (G - 1) / len(x) ** 2
    return math.sqrt(v), G


# ---------------------------------------------------------------- pre-registered group-sequential confirmation
_BOUNDARY_CACHE = {}


def sequential_boundaries(alpha, info_fractions, kind="obf", draws=400_000, seed=20261014):
    """One-sided group-sequential z boundaries for looks at the given information fractions (last = 1).
    kind 'obf' (O'Brien-Fleming shape c/sqrt(t)) or 'pocock' (constant c); c is solved by deterministic Monte Carlo of
    the Brownian score so that P(cross any boundary | null) = alpha. Pre-register looks and kind before any data."""
    import numpy as np
    key = (round(alpha, 10), tuple(round(f, 10) for f in info_fractions), kind)
    if key in _BOUNDARY_CACHE:
        return list(_BOUNDARY_CACHE[key])
    t = np.asarray(info_fractions, dtype=float)
    if not (np.all(np.diff(t) > 0) and abs(t[-1] - 1) < 1e-12 and t[0] > 0):
        raise ValueError("information fractions must increase to 1")
    rng = np.random.default_rng(seed)
    inc = rng.standard_normal((draws, len(t))) * np.sqrt(np.diff(np.concatenate([[0.0], t])))
    z = np.cumsum(inc, axis=1) / np.sqrt(t)
    shape = 1 / np.sqrt(t) if kind == "obf" else np.ones_like(t)
    lo, hi = 0.5, 6.0
    for _ in range(60):
        c = (lo + hi) / 2
        cross = (z >= c * shape).any(axis=1).mean()
        lo, hi = (c, hi) if cross > alpha else (lo, c)
    b = list(hi * shape)
    _BOUNDARY_CACHE[key] = b
    return b


def sequential_confirmation(z_by_look, boundaries, *, previously_seen, parameters_frozen, preregistered):
    """z_by_look: z statistics observed so far at the pre-registered looks (cumulative data)."""
    if previously_seen or not parameters_frozen or not preregistered:
        return dict(status=INSUFFICIENT_EVIDENCE, reason="confirmation preconditions missing")
    for k, (z, b) in enumerate(zip(z_by_look, boundaries)):
        if z >= b:
            return dict(status=FORWARD_CONFIRMED, look=k + 1, z=z, boundary=b)
    if len(z_by_look) == len(boundaries):
        return dict(status=FORWARD_FAILED if z_by_look[-1] <= 0 else INSUFFICIENT_EVIDENCE, look=len(z_by_look), z=z_by_look[-1])
    return dict(status=INSUFFICIENT_EVIDENCE, look=len(z_by_look), z=z_by_look[-1] if z_by_look else None)


# ---------------------------------------------------------------- common entry point for research tools
def stage_candidates(candidates, *, campaign, family, window, cost_bps, validation_slots=5, registry=None, policy=DiscoveryPolicy()):
    """Discovery statuses for one tool run. candidates: dicts with id, mean_net_bps, se_bps or std_bps, n_obs,
    optional effective_n and params. All candidates are appended to the trial registry (when given), nothing is
    filtered by a trade count, and the top `validation_slots` by lower bound become REQUIRES_VALIDATION."""
    res = {}
    for c in candidates:
        res[str(c["id"])] = discovery_status(mean_net_bps=float(c["mean_net_bps"]) if c.get("mean_net_bps") is not None else None, se_method=c.get("se_method"),
                                             cost_bps=float(c.get("cost_bps", cost_bps)), n_obs=int(c.get("n_obs") or 0),
                                             std_bps=c.get("std_bps"), se_bps=c.get("se_bps"), effective_n=c.get("effective_n"), policy=policy)
    for c in candidates:
        res[str(c["id"])]["legacy_pruned"] = bool(c.get("legacy_pruned", False))
        if c.get("naive_se_bps") is not None:
            res[str(c["id"])]["naive_se_bps"] = c["naive_se_bps"]
    res = promote_for_validation(res, validation_slots)
    if registry is not None:
        for c in candidates:
            r = res[str(c["id"])]
            registry.append(dict(campaign=campaign, family=family, trial_id=str(c["id"]), params=c.get("params", {}), window_start=str(window[0])[:10],
                                 window_end=str(window[1])[:10], stage="discovery", metric="net_bps", value=r["mean_net_bps"], status=r["status"],
                                 z=r["z"], se_bps=r["se_bps"], se_method=r["se_method"], se_quality=r["se_quality"], n_obs=r["n_obs"],
                                 effective_n=r["effective_n"], legacy_pruned=r["legacy_pruned"]))
    return res


def write_staged_report(out_dir, name, statuses, meta):
    """Separate file next to the tool's legacy output (the legacy file is never modified)."""
    import json
    from pathlib import Path
    counts = {}
    for v in statuses.values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    path = Path(out_dir) / f"{name}_staged.json"
    path.write_text(json.dumps(dict(schema_version="staged_gates_v1", gate_mode=STAGED, counts=counts, meta=meta, candidates=statuses),
                               indent=1, default=str), encoding="utf-8")
    return path


def staged_hook(out_dir, name, candidates, *, campaign, family, window, cost_bps, mode=None):
    """One call per tool: no-op in legacy mode; in staged mode classify, register and write <name>_staged.json."""
    if gate_mode(mode) != STAGED:
        return None
    from research.validation.trial_registry import TrialRegistry, is_contaminated
    reg = TrialRegistry()
    st = stage_candidates(candidates, campaign=campaign, family=family, window=window, cost_bps=cost_bps, registry=reg)
    meta = dict(campaign=campaign, family=family, window=[str(window[0]), str(window[1])], registry=str(reg.path),
                window_contaminated=is_contaminated(str(window[0])[:10], str(window[1])[:10]),
                note="Discovery statuses only. Contaminated windows are never confirmation evidence.")
    return write_staged_report(out_dir, name, st, meta)
