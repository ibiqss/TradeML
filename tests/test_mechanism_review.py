# -*- coding: utf-8 -*-

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from analysis.strategy_factory.mechanism import (  # noqa: E402
    NextAction,
    load_negative_evidence,
    validate_mechanism,
)
from analysis.strategy_factory.mechanism_review import (  # noqa: E402
    build_report,
    discover_available_features,
    review_mechanism,
)
from data.futures_context import (  # noqa: E402
    atomic_write_context,
    normalize_funding_response,
    normalize_premium_index_response,
)
from data.microstructure import aggtrade_output_path, atomic_write_parquet  # noqa: E402


def _mechanism(required_data=None) -> dict:
    return {
        "id": "test_mechanism",
        "family": "test_family",
        "market_mechanism": "market reason",
        "why_edge_should_exist": "forced flow",
        "trapped_actor": "late leveraged traders",
        "pressure_source": "forced exit pressure",
        "observable_pressure": "closed candle pressure proxy",
        "observable_pressure_features": ["delta_ratio"],
        "release_trigger": "pressure starts to unwind",
        "release_trigger_features": ["close_location_pct"],
        "our_trade": "trade against trapped side",
        "why_now": "release trigger just appeared",
        "autopsy_plan": {
            "primary_failure_questions": ["side failure?"],
            "allowed_breakdowns": ["side"],
            "timing_sensitive": True,
            "refinement_requires_new_review": True,
        },
        "required_data": required_data or ["SOL_1H_OHLCV", "FEATURE_LAYER"],
        "observable_event": {"type": "event"},
        "expected_forward_behavior": {"direction": "forward"},
        "eligible_regimes": ["range"],
        "falsification_tests": ["random-like"],
        "kill_criteria": {"global": "fail null"},
        "promotion_criteria": {"global": "beat null"},
        "research_budget": {"max_diagnostic_variants": 1},
    }


def test_incomplete_mechanism_rejected():
    result = review_mechanism({"id": "bad"}, {"SOL_1H_OHLCV"})

    assert result["next_action"] == NextAction.MECHANISM_REJECTED.value
    assert "family" in result["missing_fields"]


def test_required_data_missing_needs_data():
    result = review_mechanism(_mechanism(["SOL_1H_OHLCV", "FUNDING"]), {"SOL_1H_OHLCV"})

    assert result["next_action"] == NextAction.NEEDS_DATA.value
    assert "FUNDING" in result["missing_data"]


def test_missing_observable_contract_rejects_mechanism():
    spec = _mechanism()
    spec.pop("observable_pressure_features")

    result = review_mechanism(spec, {"SOL_1H_OHLCV", "FEATURE_LAYER"})

    assert result["next_action"] == NextAction.MECHANISM_REJECTED.value
    assert result["reason"] == "MISSING_REQUIRED_MECHANISM_FIELDS"
    assert "observable_pressure_features" in result["missing_fields"]


def test_incomplete_autopsy_plan_rejects_mechanism():
    spec = _mechanism()
    spec["autopsy_plan"] = {"allowed_breakdowns": ["side"]}

    result = review_mechanism(spec, {"SOL_1H_OHLCV", "FEATURE_LAYER"})

    assert result["next_action"] == NextAction.MECHANISM_REJECTED.value
    assert result["reason"] == "MISSING_OBSERVABLE_MECHANISM_CONTRACT"
    assert "autopsy_plan.primary_failure_questions" in result["missing_fields"]


def test_liquidation_required_data_missing_needs_data():
    result = review_mechanism(_mechanism(["SOL_1H_OHLCV", "FEATURE_LAYER", "LIQUIDATIONS"]), {"SOL_1H_OHLCV", "FEATURE_LAYER"})

    assert result["next_action"] == NextAction.NEEDS_DATA.value
    assert "LIQUIDATIONS" in result["missing_data"]


def test_funding_context_file_marks_data_available(tmp_path):
    funding = normalize_funding_response(
        [
            {
                "symbol": "SOLUSDT",
                "fundingRate": "0.0001",
                "fundingTime": 1700000000000,
                "markPrice": "100.0",
            }
        ]
    )
    atomic_write_context(funding, tmp_path / "SOLUSDT_funding.parquet")

    available = discover_available_features(
        "SOL",
        ROOT / "data" / "historical",
        futures_context_dir=tmp_path,
    )

    assert "FUNDING" in available
    assert "FUTURES_CONTEXT" in available


def test_premium_context_file_marks_data_available(tmp_path):
    premium = normalize_premium_index_response(
        [[1700000000000, "0.0001", "0.0002", "0", "0.0001", 1700000899999, "0"]],
        symbol="SOL",
    )
    atomic_write_context(premium, tmp_path / "SOLUSDT_premium_index_1h.parquet")

    available = discover_available_features(
        "SOL",
        ROOT / "data" / "historical",
        futures_context_dir=tmp_path,
    )

    assert "PREMIUM_INDEX" in available
    assert "FUTURES_CONTEXT" in available


def test_microstructure_file_marks_data_available(tmp_path):
    atomic_write_parquet(
        pd.DataFrame(
            {
                "timestamp": [pd.Timestamp("2026-01-01")],
                "symbol": ["SOLUSDT"],
                "agg_trade_count": [1],
                "agg_trade_volume": [1.0],
                "agg_trade_quote_volume": [100.0],
            }
        ),
        aggtrade_output_path("SOL", context_dir=tmp_path),
    )

    available = discover_available_features(
        "SOL",
        ROOT / "data" / "historical",
        microstructure_dir=tmp_path,
    )

    assert "MICROSTRUCTURE" in available


def test_microstructure_required_data_missing_needs_data():
    result = review_mechanism(_mechanism(["SOL_1H_OHLCV", "FEATURE_LAYER", "MICROSTRUCTURE"]), {"SOL_1H_OHLCV", "FEATURE_LAYER"})

    assert result["next_action"] == NextAction.NEEDS_DATA.value
    assert "MICROSTRUCTURE" in result["missing_data"]


def test_measurable_mechanism_requests_diagnostics():
    result = review_mechanism(_mechanism(), {"SOL_1H_OHLCV", "FEATURE_LAYER"})

    assert result["next_action"] == NextAction.RUN_MECHANISM_DIAGNOSTICS.value
    assert result["status"] == "REVIEW_READY"


def test_negative_evidence_duplicate_blocks_mechanism_without_override():
    result = review_mechanism(
        _mechanism(),
        {"SOL_1H_OHLCV", "FEATURE_LAYER"},
        negative_evidence=[{"mechanism_id": "test_mechanism"}],
    )

    assert result["next_action"] == NextAction.MECHANISM_REJECTED.value
    assert result["reason"] == "DUPLICATE_NEGATIVE_EVIDENCE"
    assert result["required_override"] == "supersedes_negative_evidence"


def test_negative_evidence_duplicate_can_be_overridden_explicitly():
    spec = _mechanism()
    spec["supersedes_negative_evidence"] = {
        "prior_mechanism_id": "test_mechanism",
        "changed_data": ["new independent data source"],
        "changed_event_definition": "materially different event definition",
        "why_prior_failure_no_longer_applies": "old failure tested a different causal event",
        "reviewer_note": "manual council approval for a new diagnostic",
    }
    result = review_mechanism(
        spec,
        {"SOL_1H_OHLCV", "FEATURE_LAYER"},
        negative_evidence=[{"mechanism_id": "test_mechanism"}],
    )

    assert result["next_action"] == NextAction.RUN_MECHANISM_DIAGNOSTICS.value
    assert result["duplicate_negative_evidence_warning"] is True


def test_default_negative_evidence_contains_killed_blueprints():
    evidence = load_negative_evidence(ROOT / "analysis" / "strategy_factory" / "negative_evidence.json")
    ids = {row["mechanism_id"] for row in evidence}

    assert "session_range_reversion_limit" in ids
    assert "volatility_compression_expansion" in ids


def test_build_report_is_research_only_and_loads_mechanisms():
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp_path = Path(tmp)
        mechanism_dir = tmp_path / "mechanisms"
        mechanism_dir.mkdir()
        (mechanism_dir / "one.json").write_text(json.dumps(_mechanism()), encoding="utf-8")
        report = build_report(
            symbol="SOL",
            data_dir=ROOT / "data" / "historical",
            mechanism_dir=mechanism_dir,
            negative_evidence_path=ROOT / "analysis" / "strategy_factory" / "negative_evidence.json",
        )

    assert report["mechanism_count"] == 1
    assert report["research_only"] is True
    assert report["live_promotion"] is False
    assert report["strategy_candidate_generation"] is False
