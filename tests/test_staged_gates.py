"""Staged discovery/validation/confirmation gates, the trial registry and the legacy rollback path."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from research.validation import staged_gates as sg  # noqa: E402
from research.validation import trial_registry as tr  # noqa: E402
import intraday_engine as ie  # noqa: E402


def ev(n, net, t, test_n=30, test_net=5.0):
    return dict(selection=dict(trades=dict(n=n, net_bps=net, t=t)), test=dict(trades=dict(n=test_n, net_bps=test_net)))


def test_default_mode_is_legacy_and_unknown_mode_rejected(monkeypatch):
    monkeypatch.delenv(sg.GATE_MODE_ENV, raising=False)
    assert sg.gate_mode() == "legacy"
    monkeypatch.setenv(sg.GATE_MODE_ENV, "staged")
    assert sg.gate_mode() == "staged"
    with pytest.raises(ValueError):
        sg.gate_mode("permissive")


def test_legacy_works_unchanged(monkeypatch):
    monkeypatch.delenv(sg.GATE_MODE_ENV, raising=False)
    assert ie.works(ev(150, 12.0, 2.5)) is True
    assert ie.works(ev(60, 40.0, 3.0)) is False          # legacy: < 100 trades
    assert ie.works(ev(150, 12.0, 1.5)) is False         # legacy: t < 2
    assert ie.works(ev(150, 12.0, 2.5, test_net=-1.0)) is False


def test_staged_mode_keeps_rare_but_strong_candidates(monkeypatch):
    monkeypatch.setenv(sg.GATE_MODE_ENV, "staged")
    assert ie.works(ev(60, 40.0, 3.0)) is True           # rare event family is no longer killed by the count gate
    assert ie.works(ev(150, 12.0, 1.5)) is True          # t 1.5 is discovered (ranking), not accepted
    assert ie.works(ev(150, -3.0, -0.5)) is False
    monkeypatch.setenv(sg.GATE_MODE_ENV, "legacy")       # rollback
    assert ie.works(ev(60, 40.0, 3.0)) is False


def test_discovery_statuses():
    d = sg.discovery_status(mean_net_bps=-2.0, cost_bps=20, n_obs=500, std_bps=80)
    assert d["status"] == sg.ECONOMICALLY_UNVIABLE
    d = sg.discovery_status(mean_net_bps=3.0, cost_bps=20, n_obs=100, std_bps=300)
    assert d["status"] == sg.UNDERPOWERED and d["mde_net_bps"] > 3.0
    d = sg.discovery_status(mean_net_bps=230.0, cost_bps=20, n_obs=40, std_bps=735, effective_n=32)
    assert d["status"] == sg.DISCOVERED and d["effective_n"] == 32
    d = sg.discovery_status(mean_net_bps=5.0, cost_bps=20, n_obs=1, std_bps=50)
    assert d["status"] == sg.UNKNOWN_UNCERTAINTY          # too few observations: uncertainty unknown, never negative evidence
    d = sg.discovery_status(mean_net_bps=8.0, cost_bps=20, n_obs=4000, std_bps=100)
    assert d["status"] == sg.DISCOVERED and d["cost_fragile"] is True


def test_promotion_budget_ranks_by_lower_bound_and_skips_cost_fragile():
    res = {"a": sg.discovery_status(mean_net_bps=100, cost_bps=20, n_obs=10, std_bps=300),
           "b": sg.discovery_status(mean_net_bps=60, cost_bps=20, n_obs=400, std_bps=300),
           "c": sg.discovery_status(mean_net_bps=8, cost_bps=20, n_obs=40000, std_bps=100)}
    out = sg.promote_for_validation(res, budget=1, require_robust=False)  # iid SE inputs (NAIVE)
    assert out["b"]["status"] == sg.REQUIRES_VALIDATION and out["a"]["status"] == sg.DISCOVERED
    assert out["c"]["status"] == sg.DISCOVERED and res["b"]["status"] == sg.DISCOVERED


def test_validation_statuses():
    ok = sg.validation_status(fold_means_bps=[20, 15, 30], fold_ses_bps=[10, 10, 10], neighbor_means_bps=[10, 12, 5], cost_stress_mean_bps=10, bootstrap_lower_bps=2)
    assert ok["status"] == sg.VALIDATION_SUPPORTED
    bad = sg.validation_status(fold_means_bps=[-20, -15, -30], fold_ses_bps=[10, 10, 10])
    assert bad["status"] == sg.VALIDATION_FAILED
    mixed = sg.validation_status(fold_means_bps=[10, -8, 6], fold_ses_bps=[10, 10, 10])
    assert mixed["status"] == sg.INCONCLUSIVE


def test_confirmation_refuses_seen_data_and_splits_alpha():
    c = sg.confirmation_status(forward_mean_bps=50, forward_se_bps=10, n_obs=300, planned_n=300, previously_seen=True, parameters_frozen=True, preregistered=True, slots=1)
    assert c["status"] == sg.INSUFFICIENT_EVIDENCE and "unseen_data" in c["reason"]
    c1 = sg.confirmation_status(forward_mean_bps=19, forward_se_bps=10, n_obs=300, planned_n=300, previously_seen=False, parameters_frozen=True, preregistered=True, slots=1)
    c2 = sg.confirmation_status(forward_mean_bps=19, forward_se_bps=10, n_obs=300, planned_n=300, previously_seen=False, parameters_frozen=True, preregistered=True, slots=4)
    assert c1["status"] == sg.FORWARD_CONFIRMED and c2["status"] == sg.INSUFFICIENT_EVIDENCE
    f = sg.confirmation_status(forward_mean_bps=-1, forward_se_bps=10, n_obs=300, planned_n=300, previously_seen=False, parameters_frozen=True, preregistered=True, slots=1)
    assert f["status"] == sg.FORWARD_FAILED


def test_registry_is_append_only_and_flags_contaminated_windows(tmp_path):
    reg = tr.TrialRegistry(tmp_path / "trials.jsonl")
    base = dict(campaign="c1", family="f1", params={"k": 1}, stage="discovery", metric="sharpe_daily_unannualized")
    reg.append(dict(base, trial_id="t1", window_start="2022-03-01", window_end="2025-11-01", value=0.05))
    reg.append(dict(base, trial_id="t2", family="f2", window_start="2026-10-12", window_end="2027-10-12", value=0.02))
    rows = reg.load()
    assert [r["contaminated_window"] for r in rows] == [True, False]
    assert reg.count(campaign="c1") == 2
    d = reg.deflation_inputs(campaign="c1")
    assert d["trials"] == 2 and d["families"] == 2 and d["trial_sharpe_variance"] > 0
    lines = (tmp_path / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["value"] = 9.9
    (tmp_path / "trials.jsonl").write_text(json.dumps(tampered, sort_keys=True) + "\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        reg.load()
    with pytest.raises(ValueError):
        reg.append(dict(campaign="c1"))


def test_campaign_budget_alpha_split():
    b = tr.CampaignBudget(campaign="c", confirmation_slots=4)
    assert abs(b.confirmation_alpha_per_candidate() - 0.0125) < 1e-12
    assert tr.is_contaminated("2026-01-01", "2026-02-01") and not tr.is_contaminated("2026-10-12", "2027-01-01")
