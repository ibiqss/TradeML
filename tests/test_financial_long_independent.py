import ast
from pathlib import Path
import pytest

from research.validation.financial_long_independent import SOURCE_PATH


def test_oracle_does_not_import_production_signal_or_feature_builders():
    source = (Path(__file__).resolve().parents[1]/SOURCE_PATH).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not any(p.startswith("research.features") or p.startswith("research.strategies") for p in imports)
    assert "generate_reference_long_signal_masks" in source
    assert 'received_at_unknown_policy="NOT_VALIDATED"' in source
    assert 'kwargs["consumed_start"]' in source


@pytest.mark.parametrize("path", ["../outside.json", ".env", ".hidden/proof.json", "proof.txt"])
def test_reporting_refs_cannot_escape_or_read_secrets(tmp_path, path):
    from analysis.strategy_factory.registered_financial_assessment_reporting import _ref
    with pytest.raises((ValueError, FileNotFoundError)):
        _ref(tmp_path, path)
