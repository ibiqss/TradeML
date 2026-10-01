"""Verify a declared, locally generated model before trusted deserialization.

The enclosing immutable bundle must pin the metadata hash. A model file alone
is never an authority to run inference or reinterpret a historical candidate.
"""
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def utc(value):
    result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("model timestamps require timezone")
    return result.astimezone(timezone.utc)


def read_declared(root, reference):
    root = Path(root).resolve()
    path = (root / reference["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("model artifact escapes bundle root")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
        raise ValueError("model artifact hash mismatch")
    return raw


def verify_model(root, reference, *, candidate_id, candidate_version, symbol,
                 feature_schema_hash, decision_at):
    metadata = json.loads(read_declared(root, reference))
    expected = dict(schema_version="frozen_ranker_v1", candidate_id=candidate_id,
                    candidate_version=candidate_version, symbol=symbol,
                    feature_schema_hash=feature_schema_hash, live_execution_enabled=False)
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"model identity mismatch: {key}")
    if metadata.get("live_execution_enabled") is not False:
        raise ValueError("model live execution must be false")
    cutoff = utc(metadata["fit_cutoff"])
    if metadata.get("model_purpose") not in {"historical_replay", "production"}:
        raise ValueError("model purpose missing")
    if metadata["model_purpose"] == "production":
        if not cutoff <= utc(metadata["model_available_at"]) <= utc(metadata["inference_start"]):
            raise ValueError("production model availability mismatch")
    if utc(metadata["max_training_label_available_at"]) >= cutoff:
        raise ValueError("training labels cross fit cutoff")
    if not cutoff <= utc(metadata["inference_start"]) <= utc(decision_at):
        raise ValueError("model is unavailable at decision time")
    if metadata.get("threshold_source") != "purged_training_only":
        raise ValueError("threshold must use purged training rows")
    if metadata.get("sklearn_version") != version("scikit-learn"):
        raise ValueError("model library version mismatch")
    columns = metadata.get("feature_columns")
    if not isinstance(columns, list) or not columns:
        raise ValueError("model feature order missing or ambiguous")
    if not all(isinstance(x, str) and x for x in columns):
        raise ValueError("model feature names invalid")
    if len(set(columns)) != len(columns):
        raise ValueError("model feature order ambiguous")
    medians = metadata.get("training_medians")
    if not isinstance(medians, dict) or set(medians) != set(columns):
        raise ValueError("training imputation schema mismatch")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in medians.values()):
        raise ValueError("training imputation values invalid")
    threshold = metadata.get("threshold")
    if type(threshold) not in (int, float) or not math.isfinite(threshold):
        raise ValueError("model threshold invalid")
    # Read and verify the exact bytes used for loading, avoiding a check/load
    # race. These bytes must originate from the trusted registered local fit.
    # Export metadata names its sibling model, including when the complete
    # pair is relocated into a bundle's artifacts/ directory. Keep both the
    # outer metadata hash and the sibling model hash/path boundary enforced.
    metadata_directory = (Path(root).resolve() / reference['path']).parent
    return metadata, read_declared(metadata_directory, metadata["model_artifact"])


def load_frozen_model(root, reference, **identity):
    metadata, raw = verify_model(root, reference, **identity)
    import joblib
    model = joblib.load(io.BytesIO(raw))
    if int(getattr(model, "n_features_in_", -1)) != len(metadata["feature_columns"]):
        raise ValueError("model feature count mismatch")
    return model, metadata


def predict_frozen(model, metadata, features):
    """Inference only: never fit, recompute a quantile or learn new medians."""
    import numpy as np
    columns = metadata["feature_columns"]
    if list(features.columns) != columns:
        raise ValueError("inference feature order mismatch")
    prepared = features.replace([np.inf, -np.inf], np.nan).fillna(metadata["training_medians"])
    scores = np.asarray(model.predict(prepared), dtype=float)
    if scores.shape != (len(prepared),) or not np.isfinite(scores).all():
        raise ValueError("invalid inference scores")
    return scores, scores >= metadata["threshold"]
