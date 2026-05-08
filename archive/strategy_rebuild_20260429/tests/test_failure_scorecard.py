# -*- coding: utf-8 -*-

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.failure_scorecard import build_failure_scorecard, score_hypothesis_failure  # noqa: E402


def _summary(**overrides):
    base = {
        "total_trades": 900,
        "win_rate": 37.0,
        "total_pnl_pct": -35.0,
        "max_drawdown": 42.0,
        "profit_factor": 0.72,
        "sharpe_ratio": -0.5,
        "avg_win": 40.0,
        "avg_loss": -70.0,
        "score": -999.0,
        "reason_counts": {"SL": 520, "TP": 120, "STALE": 80},
        "diagnostics": {
            "mae_mfe": {
                "avg_mae_pct": 1.8,
                "avg_mfe_pct": 2.2,
                "loss_median_mae_atr": 3.1,
                "win_median_mfe_atr": 1.4,
            },
            "by_side": [
                {"side": "LONG", "trades": 450, "profit_factor": 0.8, "pnl": -1000},
                {"side": "SHORT", "trades": 450, "profit_factor": 0.7, "pnl": -1200},
            ],
            "worst_failure_clusters": [
                {"group": {"reason": "SL"}, "trades": 20, "pnl": -100.0},
                {"group": {"reason": "SL"}, "trades": 20, "pnl": -90.0},
                {"group": {"reason": "SL"}, "trades": 20, "pnl": -80.0},
                {"group": {"reason": "SL"}, "trades": 20, "pnl": -70.0},
                {"group": {"reason": "SL"}, "trades": 20, "pnl": -60.0},
            ],
            "filter_candidates": [],
        },
    }
    base.update(overrides)
    return base


def _hypothesis(summary=None, layer_effects=None, signals=1300):
    return {
        "name": "synthetic_trigger",
        "decision": "REJECT",
        "final_signals": {"long": signals // 2, "short": signals // 2, "total": signals},
        "best_exit_profile": "baseline",
        "exit_profiles": [{"profile": "baseline", "summary": summary or _summary()}],
        "layer_effects": layer_effects
        if layer_effects is not None
        else [
            {"stage": "S1", "signals_removed": 200, "improved_profit_factor": True, "improved_pnl": True},
            {"stage": "S2", "signals_removed": 300, "improved_profit_factor": False, "improved_pnl": True},
        ],
    }


def test_scorecard_tags_overtrade_risk_and_no_edge():
    card = score_hypothesis_failure(_hypothesis(), bars=80000)

    assert card["failure_score"] > 50
    assert "NO_EDGE" in card["failure_tags"]
    assert "OVERTRADING" in card["failure_tags"]
    assert "RISK_DAMAGE" in card["failure_tags"]
    assert "EXIT_MISMATCH" in card["failure_tags"]
    assert card["weakest_components"]
    assert card["root_cause_summary"]
    assert card["next_experiments"]
    assert card["action_priority"] == "P0_DROP"


def test_context_filter_candidates_change_recommendation():
    summary = _summary(
        total_trades=220,
        total_pnl_pct=-9.0,
        max_drawdown=18.0,
        profit_factor=0.96,
    )
    summary["diagnostics"]["filter_candidates"] = [
        {
            "filter": "atr_regime_bucket != extreme",
            "candidate_score": 18.0,
            "dropped_trade_ratio": 0.25,
        }
    ]
    hyp = _hypothesis(summary=summary, signals=260)

    card = score_hypothesis_failure(hyp, bars=80000)

    assert "CONTEXT_FILTERABLE" in card["failure_tags"]
    assert card["recommendation"] == "REFINE_CONTEXT_FILTERS"
    assert card["top_context_filter_candidates"][0]["filter"] == "atr_regime_bucket != extreme"
    assert card["action_priority"] == "P2_RESEARCH_REFINEMENT"
    assert "atr_regime_bucket != extreme" in card["next_experiments"][0]


def test_filter_value_health_rewards_useful_ablation_layers():
    poor_layers = [{"stage": "S1", "signals_removed": 0, "improved_profit_factor": False, "improved_pnl": False}]
    good_layers = [
        {"stage": "S1", "signals_removed": 1000, "improved_profit_factor": True, "improved_pnl": True},
        {"stage": "S2", "signals_removed": 1000, "improved_profit_factor": True, "improved_pnl": True},
        {"stage": "S3", "signals_removed": 1000, "improved_profit_factor": False, "improved_pnl": True},
    ]

    poor = score_hypothesis_failure(_hypothesis(layer_effects=poor_layers), bars=80000)
    good = score_hypothesis_failure(_hypothesis(layer_effects=good_layers), bars=80000)

    assert good["component_health"]["filter_value_health"] > poor["component_health"]["filter_value_health"]
    assert "FILTERS_HELP" in good["failure_tags"]


def test_build_failure_scorecard_report_shape():
    report = build_failure_scorecard(
        {
            "report": "SOL_TASK_INDICATOR_LAB_V1",
            "symbol": "SOL",
            "timeframe": "15m",
            "data": {"bars": 80000},
            "hypotheses": [_hypothesis(), _hypothesis(summary=_summary(total_trades=80, profit_factor=1.02, total_pnl_pct=-2.0, max_drawdown=12.0), signals=100)],
        }
    )

    assert report["schema_version"] == "failure_scorecard_v1"
    assert report["scoring_contract"]["live_promotion"] is False
    assert len(report["scorecards"]) == 2
    assert set(report["ranking_by_failure_score"]) == {"synthetic_trigger"}
    assert report["failure_tag_counts"]
    assert report["action_priority_counts"]
    assert report["playbook"][0]["next_experiments"]
