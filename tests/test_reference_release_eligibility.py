"""Release roster must reflect the governed bundle decision."""

from unittest.mock import Mock

import pytest

from analysis.strategy_factory.research_governance import CHECKS
from deploy.reference_release import roster_gate_status


def _status(*, validation_status="PASS", allowed=True,
            bundle_status="SHADOW_OBSERVATION_ALLOWED", unresolved=None):
    gates = {key: {"status": "PASS"} for key in CHECKS}
    if unresolved:
        gates[unresolved]["status"] = "NOT_VALIDATED"
    validation = Mock()
    validation.to_dict.return_value = dict(validation_status=validation_status,
                                           shadow_observation_allowed=allowed, gates=gates)
    bundle = Mock()
    bundle.to_dict.return_value = {"status": bundle_status}
    return roster_gate_status(validation, bundle)


@pytest.mark.parametrize("gate", ["walk_forward", "independent_signal", "random_p90_beaten"])
def test_release_roster_blocks_unresolved_research_gate(gate):
    assert _status(unresolved=gate)["observation_eligibility"] == "BLOCKED"


def test_release_roster_blocks_stale_allowed_label_with_research_more():
    result = _status(validation_status="RESEARCH_MORE")
    assert result["observation_eligibility"] == "BLOCKED"
    assert result["scientific_status"] == "NOT_VALIDATED"


def test_release_roster_blocks_paused_bundle():
    assert _status(bundle_status="SHADOW_PAUSED")["observation_eligibility"] == "BLOCKED"


def test_release_roster_allows_only_all_passed_snapshot_and_active_bundle():
    result = _status()
    assert result["observation_eligibility"] == "ALLOWED"
    assert result["scientific_status"] == "NOT_VALIDATED"
    assert result["economic_status"] == "NOT_VALIDATED"
