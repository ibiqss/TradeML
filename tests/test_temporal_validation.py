from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.strategy_factory.temporal_validation import (
    WALK_FORWARD_RAW_REPLAY_CAPABILITY,
    WALK_FORWARD_REQUIRED_FOLD_BINDINGS,
    WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS,
    normalize_walk_forward_schedule,
    rolling_refit,
    walk_forward_schedule_hash,
)


def _inputs():
    index = pd.date_range("2026-01-01", periods=24, freq="h", tz="UTC")
    features = pd.DataFrame({"x": np.arange(len(index), dtype=float)}, index=index)
    targets = pd.Series(np.arange(len(index), dtype=float) * 2, index=index)
    # Labels are only usable after a two-bar outcome horizon.
    available = pd.Series(index + pd.Timedelta(2, unit="h"), index=index)
    folds = [
        {"train_start": index[0], "test_start": index[12], "test_end": index[16]},
        {"train_start": index[0], "test_start": index[16], "test_end": index[20]},
    ]
    return features, targets, available, folds


class _RecordingModel:
    def __init__(self):
        self.fit_index = None
        self.fit_target = None

    def fit(self, features, targets):
        self.fit_index = features.index.copy()
        self.fit_target = targets.copy()
        self.value = float(targets.mean())
        return self

    def predict(self, features):
        # The prediction API receives features only, never test targets.
        return features["x"].to_numpy() + self.value


def test_rolling_refit_emits_fold_scoped_predictions_and_remains_unvalidated():
    features, targets, available, folds = _inputs()
    models = []

    def model_factory():
        model = _RecordingModel()
        models.append(model)
        return model

    result = rolling_refit(
        features,
        targets,
        available,
        folds,
        model_factory,
        holdout_start=features.index[22],
        purge_bars=1,
        embargo_bars=1,
    )

    assert result["contract_status"] == "PASS"
    assert result["status"] == "NOT_VALIDATED"
    assert "exact raw-input fold replay" in result["reason"]
    assert result["raw_replay_contract"] == {
        "schema_version": "registered_walk_forward_raw_replay_contract_v1",
        "status": "CAPABILITY_REQUIRED",
        "required_capability": WALK_FORWARD_RAW_REPLAY_CAPABILITY,
        "required_per_fold_artifacts": list(WALK_FORWARD_REQUIRED_FOLD_ARTIFACTS),
        "required_per_fold_bindings": list(WALK_FORWARD_REQUIRED_FOLD_BINDINGS),
        "governance_must_recompute_from_registered_inputs": True,
    }
    assert len(models) == 2 and models[0] is not models[1]
    for model, fold in zip(models, folds):
        cutoff = fold["test_start"] - pd.Timedelta(2, unit="h")  # purge + embargo
        assert model.fit_index.max() < cutoff
        assert model.fit_target.index.equals(model.fit_index)
        assert model.fit_index.max() + pd.Timedelta(2, unit="h") < fold["test_start"] - pd.Timedelta(1, unit="h")

    ledger = result["model_prediction_ledger"]
    assert list(ledger.columns) == ["fold", "decision_at", "prediction"]
    assert ledger["fold"].value_counts().to_dict() == {0: 4, 1: 4}
    assert ledger["decision_at"].tolist() == [stamp.isoformat() for stamp in features.index[12:20]]
    assert result["predictions"].index.equals(features.index[12:20])
    assert [fold["test_features_hash"] for fold in result["folds"]]


def _schedule():
    value = {
        "schema_version": "registered_walk_forward_schedule_v1",
        "method": "purged_rolling_raw_execution_v1",
        "timeframe": "1h",
        "purge_bars": 2,
        "embargo_bars": 1,
        "label_horizon_bars": 2,
        "folds": [{
            "fold_id": "fold_001",
            "symbol": "SOL",
            "train_start": "2026-01-01T00:00:00Z",
            "train_end_exclusive": "2026-01-03T00:00:00Z",
            "test_start": "2026-01-04T00:00:00Z",
            "test_end_exclusive": "2026-01-05T00:00:00Z",
        }],
    }
    value["schedule_sha256"] = walk_forward_schedule_hash(value)
    return value


def test_registered_walk_forward_schedule_hashes_canonical_ordered_boundaries():
    schedule = _schedule()

    assert walk_forward_schedule_hash(schedule) == schedule["schedule_sha256"]
    normalized = normalize_walk_forward_schedule(schedule)
    assert normalized["folds"][0]["test_start"] == "2026-01-04T00:00:00Z"

    changed = {**schedule, "folds": [dict(schedule["folds"][0], test_end_exclusive="2026-01-05T01:00:00Z")]}
    assert walk_forward_schedule_hash(changed) != schedule["schedule_sha256"]


def test_registered_walk_forward_schedule_rejects_gap_shorter_than_purge_plus_embargo():
    schedule = _schedule()
    schedule["folds"][0]["test_start"] = "2026-01-03T02:00:00Z"

    with pytest.raises(ValueError, match="gap is shorter than purge plus embargo"):
        walk_forward_schedule_hash(schedule)


def test_registered_walk_forward_schedule_rejects_non_utc_boundaries():
    schedule = _schedule()
    schedule["folds"][0]["test_start"] = "2026-01-04T01:00:00+01:00"

    with pytest.raises(ValueError, match="aware UTC boundary"):
        walk_forward_schedule_hash(schedule)


def test_rolling_refit_rejects_overlapping_test_folds():
    features, targets, available, folds = _inputs()
    folds[1]["test_start"] = features.index[15]
    with pytest.raises(ValueError, match="overlapping test folds"):
        rolling_refit(
            features,
            targets,
            available,
            folds,
            _RecordingModel,
            holdout_start=features.index[22],
            purge_bars=1,
            embargo_bars=1,
        )


def test_rolling_refit_rejects_availability_before_feature_time():
    features, targets, available, folds = _inputs()
    available.iloc[5] = features.index[5] - pd.Timedelta(1, unit="min")
    with pytest.raises(ValueError, match="invalid outcome availability"):
        rolling_refit(
            features,
            targets,
            available,
            folds,
            _RecordingModel,
            holdout_start=features.index[22],
            purge_bars=1,
            embargo_bars=1,
        )


def test_rolling_refit_rejects_model_reuse_across_folds():
    features, targets, available, folds = _inputs()
    model = _RecordingModel()
    with pytest.raises(ValueError, match="model reused across folds"):
        rolling_refit(
            features,
            targets,
            available,
            folds,
            lambda: model,
            holdout_start=features.index[22],
            purge_bars=1,
            embargo_bars=1,
        )


def test_rolling_refit_rejects_nonfinite_predictions():
    features, targets, available, folds = _inputs()

    class NonfiniteModel(_RecordingModel):
        def predict(self, features):
            return np.full(len(features), np.nan)

    with pytest.raises(ValueError, match="invalid predictions"):
        rolling_refit(
            features,
            targets,
            available,
            folds,
            NonfiniteModel,
            holdout_start=features.index[22],
            purge_bars=1,
            embargo_bars=1,
        )
