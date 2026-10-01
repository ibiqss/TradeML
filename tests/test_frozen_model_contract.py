import hashlib
import json
import pytest
from live_trading.core import frozen_model as module


def fixture(tmp_path, monkeypatch, **changes):
    monkeypatch.setattr(module, "version", lambda _: "test-version")
    binary = tmp_path / "model.bin"
    binary.write_bytes(b"not deserialized by verification")
    payload = dict(schema_version="frozen_ranker_v1", candidate_id="SHORT",
        candidate_version="purged-v1", symbol="BTC", feature_schema_hash="schema-hash",
        live_execution_enabled=False, model_purpose="historical_replay", fit_cutoff="2026-01-15T00:00:00Z",
        max_training_label_available_at="2026-01-14T23:00:00Z",
        inference_start="2026-01-15T00:00:00Z", threshold_source="purged_training_only",
        sklearn_version="test-version", feature_columns=["flow", "oi"], threshold=0.8,
        training_medians=dict(flow=0.1, oi=0.2),
        model_artifact=dict(path="model.bin", sha256=hashlib.sha256(binary.read_bytes()).hexdigest()))
    payload.update(changes)
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps(payload), encoding="utf-8")
    reference = dict(path="metadata.json", sha256=hashlib.sha256(meta.read_bytes()).hexdigest())
    identity = dict(candidate_id="SHORT", candidate_version="purged-v1", symbol="BTC",
                    feature_schema_hash="schema-hash", decision_at="2026-01-16T00:00:00Z")
    return reference, identity


def test_valid_declared_model_bytes(tmp_path, monkeypatch):
    ref, identity = fixture(tmp_path, monkeypatch)
    meta, raw = module.verify_model(tmp_path, ref, **identity)
    assert meta["feature_columns"] == ["flow", "oi"]
    assert raw == b"not deserialized by verification"


def test_relocated_metadata_loads_only_its_hashed_sibling(tmp_path, monkeypatch):
    folder=tmp_path/'artifacts';folder.mkdir()
    ref,identity=fixture(folder,monkeypatch)
    ref['path']='artifacts/'+ref['path']
    (tmp_path/'model.bin').write_bytes(b'wrong root sibling must never load')
    assert module.verify_model(tmp_path,ref,**identity)[1]==b'not deserialized by verification'
    (folder/'model.bin').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'): module.verify_model(tmp_path,ref,**identity)


@pytest.mark.parametrize("changes", [
    dict(max_training_label_available_at="2026-01-15T00:00:00Z"),
    dict(inference_start="2026-01-17T00:00:00Z"),
    dict(candidate_version="legacy"), dict(symbol="ETH"),
    dict(feature_schema_hash="other"), dict(sklearn_version="other"),
    dict(threshold_source="holdout"), dict(feature_columns=["flow", "flow"]),
    dict(live_execution_enabled=True), dict(threshold=float("nan")),
    dict(live_execution_enabled=0), dict(training_medians={}),
    dict(training_medians=dict(flow=float("nan"), oi=0.2)),
    dict(model_purpose="unknown"),
    dict(model_purpose="production", model_available_at="2026-01-16T00:00:00Z"),
])
def test_incompatible_model_rejected(tmp_path, monkeypatch, changes):
    ref, identity = fixture(tmp_path, monkeypatch, **changes)
    with pytest.raises(ValueError):
        module.verify_model(tmp_path, ref, **identity)


def test_model_tampering_rejected_before_load(tmp_path, monkeypatch):
    ref, identity = fixture(tmp_path, monkeypatch)
    (tmp_path / "model.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        module.verify_model(tmp_path, ref, **identity)


def test_inference_uses_frozen_medians_and_order(tmp_path, monkeypatch):
    import pandas as pd
    ref, identity = fixture(tmp_path, monkeypatch)
    meta, _ = module.verify_model(tmp_path, ref, **identity)
    class Model:
        def predict(self, values):
            assert values.iloc[0].tolist() == [0.1, 0.2]
            return [0.8]
    frame = pd.DataFrame({"flow": [float("nan")], "oi": [float("inf")]})
    scores, accepted = module.predict_frozen(Model(), meta, frame)
    assert scores.tolist() == [0.8] and accepted.tolist() == [True]
    with pytest.raises(ValueError, match="order"):
        module.predict_frozen(Model(), meta, frame[["oi", "flow"]])
