import json

import pytest
from live_trading.core.shadow_bundle import (
    ShadowBundleError,
    _validate_declared_roster,
    validate_shadow_registry,
)

IDS = ["LONG_FROZEN_CORE_69K", "SHORT_CAUSAL_RANKER_SIDEWAYS_H96",
       "SHORT_CAUSAL_RANKER_TRANSITION_H96"]


def test_three_declared_identities_not_four_legacy_sleeves():
    _validate_declared_roster(dict(schema_version="shadow_roster_v1",
        candidate_ids=IDS, live_execution_enabled=False),
        [dict(bundle=dict(candidate_id=x)) for x in reversed(IDS)])


@pytest.mark.parametrize("actual", [IDS[:2], IDS + ["OLD"], IDS[:2] + [IDS[0]],
                                   IDS[:2] + ["SHORT_HIGHVOL_SWEEP_FLOW_SOFT"]])
def test_roster_drift_rejected(actual):
    with pytest.raises(ShadowBundleError, match="roster mismatch"):
        _validate_declared_roster(dict(schema_version="shadow_roster_v1",
            candidate_ids=IDS, live_execution_enabled=False),
            [dict(bundle=dict(candidate_id=x)) for x in actual])


@pytest.mark.parametrize("change", [dict(candidate_ids=[]), dict(candidate_ids=IDS+[IDS[0]]),
    dict(live_execution_enabled=True), dict(live_execution_enabled=0), dict(schema_version="other")])
def test_invalid_contract_rejected(change):
    contract = dict(schema_version="shadow_roster_v1", candidate_ids=IDS, live_execution_enabled=False)
    contract.update(change)
    with pytest.raises(ShadowBundleError):
        _validate_declared_roster(contract, [dict(bundle=dict(candidate_id=x)) for x in IDS])


def test_intentional_empty_live_disabled_registry_is_valid_no_trade_state(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({
        "registry_status": "RESEARCH_RESTART_EMPTY",
        "active_candidate_count": 0,
        "candidates": [],
        "live_promotion": False,
        "common_rules": {
            "real_orders": False,
            "live_execution_enabled": False,
        },
    }), encoding="utf-8")

    assert validate_shadow_registry(path) == []


@pytest.mark.parametrize("flags", [{"live": True}, {"live_promotion": False}])
def test_empty_registry_without_explicit_live_disabled_attestation_is_rejected(tmp_path, flags):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({
        "registry_status": "RESEARCH_RESTART_EMPTY",
        "active_candidate_count": 0,
        "candidates": [],
        **flags,
    }), encoding="utf-8")

    with pytest.raises(ShadowBundleError, match="no active shadow candidates"):
        validate_shadow_registry(path)
