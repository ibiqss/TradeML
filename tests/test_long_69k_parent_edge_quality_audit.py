from analysis.strategy_factory.long_69k_parent_edge_quality_audit import build_report


def test_edge_quality_audit_does_not_confuse_parity_with_quality() -> None:
    report = build_report()
    assert report["event_parity"]["pass"] is True
    assert report["status"] == "RESEARCH_MORE"
    assert "FULL_SAMPLE_LOSS_GATES_WITHOUT_TIMING_CONTROLS" in report["quality_flags"]
    assert all(not item["validated_for_parent_quality"] for item in report["loss_gate_audit"])
