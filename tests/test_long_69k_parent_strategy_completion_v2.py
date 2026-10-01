from analysis.strategy_factory.long_69k_parent_strategy_completion_v2 import build_report


def test_completion_v2_has_nine_economic_decisions_and_preserves_parent():
    report = build_report()
    assert report["status"] == "RESEARCH_COMPLETE_KEEP_FROZEN_CORE"
    assert [step["step"] for step in report["steps"]] == list(range(1, 10))
    assert report["economic_summary"]["raw_parent_trade_count"] == 250
    assert abs(report["economic_summary"]["raw_parent_net_return_bps"] - 69255.74988684748) < 1e-6
    assert report["research_only"] is True
    assert report["shadow_bundle_generation"] is False
    assert report["live_promotion"] is False


def test_failed_layers_do_not_leak_into_selected_alpha():
    report = build_report()
    by_step = {step["step"]: step for step in report["steps"]}
    assert by_step[3]["selected_policy"] is None
    assert by_step[7]["selected_policy"] is None
    assert by_step[8]["selected_policy"] is None
    assert by_step[8]["research_status"] == "COMPLETE_DISABLED_TIMING_FAIL"
    assert report["economic_summary"]["accepted_alpha_increment_bps"] == 0.0
