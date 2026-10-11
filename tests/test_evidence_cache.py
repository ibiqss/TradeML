import datetime as dt
import json

import pytest

from research.execution import evidence_cache as cache

KEY = "a" * 64


@pytest.fixture(autouse=True)
def _directory(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADEBOTU_EVIDENCE_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(cache, "audit_due", lambda kind, key, today=None: False)


def test_round_trip_and_disable_switch(monkeypatch):
    assert cache.get("rule_replay", KEY) is None
    cache.put("rule_replay", KEY, {"x": [1, 2.5, "y"]})
    assert cache.get("rule_replay", KEY) == {"x": [1, 2.5, "y"]}
    monkeypatch.setenv("TRADEBOTU_EVIDENCE_CACHE", "off")
    assert cache.get("rule_replay", KEY) is None


def test_identical_recomputation_is_accepted_and_a_different_one_contradicts():
    cache.put("rule_replay", KEY, {"x": 1})
    cache.put("rule_replay", KEY, {"x": 1})
    with pytest.raises(ValueError, match="contradicted"):
        cache.put("rule_replay", KEY, {"x": 2})
    with pytest.raises(ValueError, match="contradicted"):
        cache.get("rule_replay", KEY)


def test_tampered_entry_is_rejected(tmp_path):
    cache.put("rule_replay", KEY, {"x": 1})
    path = tmp_path / "rule_replay" / f"{KEY}.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["value"] = {"x": 999}
    path.write_text(json.dumps(entry), encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        cache.get("rule_replay", KEY)


def test_non_json_values_are_never_cached():
    cache.put("rule_replay", KEY, {"x": float("nan")})
    assert cache.get("rule_replay", KEY) is None


def test_keys_and_kinds_are_validated():
    with pytest.raises(ValueError):
        cache.get("../evil", KEY)
    with pytest.raises(ValueError):
        cache.get("rule_replay", "not-a-hash")


def test_audit_rotates_about_one_in_twenty():
    from research.execution.evidence_cache import AUDIT_RATE
    import importlib
    real = importlib.reload(cache).audit_due
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(2000)]
    share = sum(real("rule_replay", KEY, day) for day in days) / len(days)
    assert abs(share - 1 / AUDIT_RATE) < 0.02
