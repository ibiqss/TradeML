import os

import pytest


@pytest.fixture(autouse=True, scope="session")
def _isolated_evidence_cache(tmp_path_factory):
    """Keep test recomputations out of the operator's .runtime/evidence_cache."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setenv("TRADEBOTU_EVIDENCE_CACHE_DIR", str(tmp_path_factory.mktemp("evidence_cache")))
    # Every engine run in the suite is a differential test: lean drop-in vs Backtrader, outputs must be identical.
    if "TRADEBOTU_ENGINE" not in os.environ:
        monkeypatch.setenv("TRADEBOTU_ENGINE", "verify")
    yield
    monkeypatch.undo()
