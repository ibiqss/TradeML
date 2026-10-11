import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolated_evidence_cache(tmp_path_factory):
    """Keep test recomputations out of the operator's .runtime/evidence_cache."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("TRADEBOTU_EVIDENCE_CACHE_DIR", str(tmp_path_factory.mktemp("evidence_cache")))
    yield
    monkeypatch.undo()
