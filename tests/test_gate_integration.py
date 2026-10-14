"""Shared staged-gate interface across research tools: legacy default is a no-op, staged mode writes a separate report and
registers every candidate; sequential confirmation, alpha ledger and dependence-aware errors."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from research.validation import staged_gates as sg  # noqa: E402
from research.validation import trial_registry as tr  # noqa: E402

IDEAS = ROOT / "analysis/strategy_factory/ideas"
STATUSES = {sg.DISCOVERED, sg.UNDERPOWERED, sg.ECONOMICALLY_UNVIABLE, sg.REQUIRES_VALIDATION, sg.UNKNOWN_UNCERTAINTY}


def _fixtures():
    import combo_context_study
    import crowd_5m
    import indicator_sweep
    import intraday_atlas
    import lessons40
    import playbook2_wf
    import playbook_param_wf
    atlas_rows = [dict(cell=f"c{i}", direction="FADE", horizon="1s", n_train=500 + i, days_train=40 + i,
                       taker=dict(train_bps=(-1) ** i * 3.0 + i * 0.1, train_t=(-1) ** i * 1.5)) for i in range(6)]
    return {
        "crowd_5m": crowd_5m.staged_candidates(json.loads((IDEAS / "crowd_5m_20261014/crowd_5m.json").read_text(encoding="utf-8"))["cells"]),
        "indicator_sweep": indicator_sweep.staged_candidates(json.loads((IDEAS / "indicator_sweep_20261012/indicator_sweep.json").read_text(encoding="utf-8"))["rows"]),
        "combo_context_A": combo_context_study.staged_candidates(json.loads((IDEAS / "combo_context_20261012/combo_context_A.json").read_text(encoding="utf-8"))),
        "lessons40": lessons40.staged_candidates(json.loads((IDEAS / "lessons40_20261013/lessons.json").read_text(encoding="utf-8"))["hypotheses"]),
        "intraday_atlas": intraday_atlas.staged_candidates(atlas_rows),
        "playbook_param_wf": [playbook_param_wf.staged_candidate("K2", (1, 2, 3, 4), dict(trades=12, net_bps=180.0, t=2.1)),
                              playbook_param_wf.staged_candidate("K2", (1, 2, 3, 5), dict(trades=0, net_bps=None, t=None))],
        "playbook2_wf": [playbook2_wf.staged_candidate("C4", (0, 1, 2, 0), dict(trades=8, net_bps=-40.0, t=-0.5))],
    }


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv(tr.REGISTRY_ENV, str(tmp_path / "trials.jsonl"))
    monkeypatch.setenv(tr.ALPHA_LEDGER_ENV, str(tmp_path / "alpha.jsonl"))
    return tmp_path


def test_every_tool_adapter_produces_valid_candidates():
    for name, cands in _fixtures().items():
        assert cands, name
        for c in cands:
            assert {"id", "mean_net_bps", "n_obs"} <= set(c), name


def test_legacy_mode_is_a_noop(isolated, monkeypatch):
    monkeypatch.delenv(sg.GATE_MODE_ENV, raising=False)
    for name, cands in _fixtures().items():
        assert sg.staged_hook(isolated, name, cands, campaign=name, family=name, window=("2022-03-01", "2024-07-01"), cost_bps=20.0) is None
    assert not list(isolated.glob("*_staged.json")) and not (isolated / "trials.jsonl").exists()


def test_staged_mode_writes_separate_report_and_registers_all(isolated, monkeypatch):
    monkeypatch.setenv(sg.GATE_MODE_ENV, "staged")
    total = 0
    for name, cands in _fixtures().items():
        path = sg.staged_hook(isolated, name, cands, campaign=name, family=name, window=("2022-03-01", "2024-07-01"), cost_bps=20.0)
        rep = json.loads(Path(path).read_text(encoding="utf-8"))
        assert set(v["status"] for v in rep["candidates"].values()) <= STATUSES
        assert len(rep["candidates"]) == len(cands) and rep["meta"]["window_contaminated"] is True
        total += len(cands)
    rows = tr.TrialRegistry().load()
    assert len(rows) == total and all(r["stage"] == "discovery" for r in rows)


def test_rare_event_candidates_are_not_rejected_for_count():
    import playbook_param_wf
    c = playbook_param_wf.staged_candidate("K2", (1, 1, 1, 1), dict(trades=12, net_bps=180.0, t=2.1))
    st = sg.stage_candidates([c], campaign="x", family="x", window=("2022-03-01", "2024-07-01"), cost_bps=20.0, validation_slots=0)
    assert st[c["id"]]["status"] == sg.DISCOVERED


def test_validation_distinguishes_insufficient_from_negative_evidence():
    weak_negative = sg.validation_status(fold_means_bps=[-3.0, 1.0, -2.0], fold_ses_bps=[10.0, 10.0, 10.0])
    assert weak_negative["status"] == sg.INCONCLUSIVE
    strong_negative = sg.validation_status(fold_means_bps=[-15.0, -12.0, -20.0], fold_ses_bps=[10.0, 10.0, 10.0])
    assert strong_negative["status"] == sg.VALIDATION_FAILED


def test_sequential_boundaries_control_type_one_error():
    for kind in ("obf", "pocock"):
        b = sg.sequential_boundaries(0.05, (1 / 3, 2 / 3, 1.0), kind=kind)
        rng = np.random.default_rng(7)
        inc = rng.standard_normal((200_000, 3)) * math.sqrt(1 / 3)
        z = np.cumsum(inc, axis=1) / np.sqrt(np.array([1 / 3, 2 / 3, 1.0]))
        crossed = (z >= np.array(b)).any(axis=1).mean()
        assert abs(crossed - 0.05) < 0.004, (kind, crossed)
    obf = sg.sequential_boundaries(0.05, (1 / 3, 2 / 3, 1.0), kind="obf")
    assert obf[0] > obf[1] > obf[2] > 1.645
    seen = sg.sequential_confirmation([5.0], obf, previously_seen=True, parameters_frozen=True, preregistered=True)
    assert seen["status"] == sg.INSUFFICIENT_EVIDENCE


def test_alpha_ledger_cannot_be_reset_by_new_campaigns(isolated):
    led = tr.AlphaLedger(policy="k^-2")
    a1 = led.allocation("c1")
    assert abs(a1 - 0.05 * 6 / math.pi ** 2) < 1e-12
    led.spend("c1", "cand", a1 / 2, preregistration_id="p1")
    assert led.allocation("c2") == pytest.approx(a1 / 4)
    with pytest.raises(ValueError):
        led.spend("c1", "cand2", a1, preregistration_id="p1")
    led.spend("c2", "cand", led.allocation("c2"), preregistration_id="p2")
    assert tr.AlphaLedger(policy="k^-2").remaining("c2") == pytest.approx(0.0, abs=1e-15)
    assert tr.AlphaLedger(policy="k^-2").campaign_index("c3") == 3


def test_confirmation_spends_from_the_global_ledger(isolated):
    led = tr.AlphaLedger()
    kw = dict(forward_mean_bps=30, forward_se_bps=10, n_obs=500, planned_n=500, previously_seen=False, parameters_frozen=True, preregistered=True, slots=2)
    a = sg.confirmation_status(ledger=led, campaign="c1", candidate="x", preregistration_id="p1", **kw)
    assert a["alpha_per_candidate"] == pytest.approx(min(0.025, led.allocation("c1") / 2))
    sg.confirmation_status(ledger=led, campaign="c1", candidate="y", preregistration_id="p1", **kw)
    assert led.remaining("c1") == pytest.approx(0.0, abs=1e-12)
    again = sg.confirmation_status(ledger=led, campaign="c1", candidate="x", preregistration_id="p1", **kw)
    assert again["alpha_per_candidate"] == pytest.approx(a["alpha_per_candidate"])  # duplicate run reuses its alpha
    third = sg.confirmation_status(ledger=led, campaign="c1", candidate="z", preregistration_id="p1", **kw)
    assert third["status"] == sg.INSUFFICIENT_EVIDENCE and "exhausted" in third["reason"]
    with pytest.raises(ValueError):
        sg.confirmation_status(ledger=led, campaign="c1", candidate="w", **kw)


def test_dependence_aware_standard_errors():
    rng = np.random.default_rng(3)
    e = rng.standard_normal(4000)
    x = np.convolve(e, np.ones(5) / 5, mode="same")  # positively autocorrelated
    iid = x.std(ddof=1) / math.sqrt(len(x))
    assert sg.newey_west_se(x, lags=10) > 1.5 * iid
    se, G = sg.cluster_se([1.0, 1.2, 0.8, 3.0, 2.8], [0, 0, 0, 1, 1])
    assert G == 2 and se > 0
