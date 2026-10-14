import os
import sys
import types
from pathlib import Path

import pytest

# Some third-party wheels (py_clob_client, py_order_utils, py_builder_signing_sdk) install a top-level `tests`
# package into site-packages. This repo's tests/ has no __init__.py, so that regular package would shadow it and
# `from tests.<fixture> import ...` would fail. Pin the name to this directory for the test session only.
_TESTS_DIR = str(Path(__file__).resolve().parent)
_existing = sys.modules.get("tests")
if _existing is None or list(getattr(_existing, "__path__", [])) != [_TESTS_DIR]:
    _pkg = types.ModuleType("tests")
    _pkg.__path__ = [_TESTS_DIR]
    sys.modules["tests"] = _pkg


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
