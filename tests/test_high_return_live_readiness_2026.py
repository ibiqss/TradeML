from analysis.strategy_factory.high_return_live_readiness_2026 import (
    audit_candidate,
    components_for_sleeves,
    parse_candidate_components,
)


def test_parse_candidate_components_splits_symbol_stacks() -> None:
    candidate_id = "portfolio::BTC::a::b||ETH::c::d+e::f"

    parsed = parse_candidate_components(candidate_id)

    assert parsed == {"BTC": ["a::b"], "ETH": ["c::d", "e::f"]}


def test_components_for_sleeves_collects_unique_components() -> None:
    components = components_for_sleeves(["SLEEVE_01"])

    assert "BTC" in components
    assert "ETH" in components
    assert "spot_perp::spot_flat_perp_panic_long::d4::x48::mid20_stop_low20_or_fixed" in components["BTC"]


def test_legacy_single_sleeve_candidate_is_blocked_by_current_registry_contract() -> None:
    audit = audit_candidate(
        {
            "candidate_id": "CANDIDATE_SINGLE_SLEEVE_01",
            "decision": "PORTFOLIO_INCUBATION_READY_RESEARCH_ONLY",
            "sleeves": ["SLEEVE_01"],
        }
    )

    # The old single-sleeve readiness fixture is intentionally no longer
    # executable.  Current shadow runs are registry/bundle-backed and live
    # candidate selection/risk sizing remain disabled.
    assert audit["live_readiness_decision"] == "BLOCKED_MISSING_LIVE_MAPPING"
    assert audit["missing_live_components"] == []
    assert {gap["type"] for gap in audit["config_gaps"]} >= {
        "paper_candidate_not_selected",
        "paper_component_allowlist_mismatch",
    }
