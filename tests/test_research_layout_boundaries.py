from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
import typing

import pytest

from tools.verify_layout import _active_source, _classify

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {
    "registered_long_input_adapter": "research.execution.long_inputs",
    "registered_short_input_adapter": "research.execution.short_inputs",
    "registered_trial_inputs": "research.execution.registered_inputs",
    "decision_trace": "research.execution.decision_trace",
    "registered_short_signal_generator": "research.strategies.short_ranker",
}


@pytest.mark.parametrize("legacy,canonical", ALIASES.items())
def test_compatibility_imports_have_one_module_identity(legacy, canonical):
    old = importlib.import_module("analysis.strategy_factory." + legacy)
    current = importlib.import_module(canonical)
    assert old is current
    assert Path(current.__file__).resolve().is_relative_to(ROOT / "research")


def test_pure_core_import_does_not_load_exploratory_labs():
    script = """
import sys
from research.execution import long_inputs, short_inputs
from research.strategies import short_ranker
from research.strategies import rule_primitives, rule_expression_graph, rule_lifecycle_contract
from research.execution import rule_lifecycle, rule_lifecycle_inputs
from research.validation import rule_primitives_reference, rule_expression_reference, rule_lifecycle_reference
for name in sys.modules:
    if name.startswith('analysis.strategy_factory.'):
        assert not any(token in name for token in ('_search', '_autopsy', '_grid_research', 'contextual_regime_research', 'short_70k_causal_ranker', 'research_experiment', 'three_reference_strategy_backtrader')), name
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("relative", [
    "research/features/hourly.py", "research/features/context.py", "research/features/regimes.py",
    "research/strategies/long_core.py", "research/strategies/short_features.py",
    "research/validation/long_reference.py",
    "research/features/price_regime.py", "research/validation/regime_reference.py",
    "research/strategies/rule_primitives.py", "research/strategies/rule_expression_graph.py",
    "research/strategies/rule_lifecycle_contract.py", "research/execution/rule_lifecycle.py",
    "research/execution/rule_lifecycle_inputs.py",
    "research/validation/rule_primitives_reference.py", "research/validation/rule_expression_reference.py",
    "research/validation/rule_lifecycle_reference.py",
])
def test_feature_and_signal_modules_do_not_expose_search_or_io(relative):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert not functions & {"run", "main", "register", "save_report", "evaluate_experiment"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in {"open", "exec", "eval"}
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr not in {"read_parquet", "read_csv", "read_text", "read_bytes", "write_text", "write_bytes", "to_csv", "to_parquet"}


def test_layout_and_source_baseline_recognize_new_implementation():
    for relative in ("research/features/hourly.py", "research/execution/long_inputs.py",
                     "research/strategies/short_ranker.py", "research/validation/long_reference.py"):
        assert _active_source(Path(relative))
        assert _classify(Path(relative)) != "unclassified_root"


def test_registered_workers_do_not_pin_exploratory_labs_as_runtime_code():
    from analysis.strategy_factory.registered_long_execution import _REQUIRED_RUNTIME_SOURCE_PATHS as long_sources
    from analysis.strategy_factory.registered_short_execution import _REQUIRED_RUNTIME_SOURCE_PATHS as short_sources
    for path in long_sources | short_sources:
        assert not any(token in path for token in ("_search.py", "_autopsy.py", "_grid_research.py", "contextual_regime_research.py", "short_70k_causal_ranker.py", "research_experiment.py", "three_reference_strategy_backtrader.py"))
    assert "research/strategies/long_core.py" in long_sources
    assert "research/strategies/short_ranker.py" in short_sources


def test_gate_split_preserves_every_calculation_body():
    from tests.research_gate_split_snapshot import GATE_BODY_AST_SHA256

    class Normalize(ast.NodeTransformer):
        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name) and node.value.id == "gov":
                return ast.copy_location(ast.Name(id=node.attr, ctx=node.ctx), node)
            return self.generic_visit(node)

    assert len(GATE_BODY_AST_SHA256) == 21
    for reference, expected_hash in GATE_BODY_AST_SHA256.items():
        module, function = reference.split(":")
        if reference == "research.validation.correctness:_validate_causality_evidence":
            # The original mask equations remain diagnostics; authority now
            # delegates to real selected-trial raw-prefix execution.
            function = "_validate_legacy_causality_consistency"
        if reference == "research.validation.correctness:validate_causality_gate":
            # Deliberate semantic repair, covered by content/E2E regressions.
            continue
        if reference == "research.validation.costs:_validate_cost_stress_artifacts":
            # Native outputs are bound through selected result -> execution ->
            # ledger instead of requiring an output hash in preregistered inputs.
            continue
        if reference == "research.validation.portfolio:validate_portfolio_risk_gate":
            # Deliberate unit repair: dollar loss cannot be compared to a bps
            # threshold. Regressions check registered-capital normalization.
            continue
        path = ROOT / (module.replace(".", "/") + ".py")
        node = next(item for item in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(item, ast.FunctionDef) and item.name == function)
        normalized = Normalize().visit(node)
        # Python 3.13 changed ast.dump to omit empty fields; the fingerprints were taken with the old format.
        extra = {"show_empty": True} if sys.version_info >= (3, 13) else {}
        actual = ast.dump(ast.Module(body=normalized.body, type_ignores=[]), include_attributes=False, **extra)
        assert hashlib.sha256(actual.encode()).hexdigest() == expected_hash, reference


@pytest.mark.parametrize("name", ["correctness", "walk_forward", "monte_carlo", "controls", "portfolio", "costs", "economics"])
def test_gate_type_annotations_have_valid_module_bindings(name):
    module = importlib.import_module("research.validation." + name)
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    annotation_names = {node.id for item in ast.walk(tree) if isinstance(item, ast.AnnAssign)
                        for node in ast.walk(item.annotation) if isinstance(node, ast.Name)}
    assert annotation_names <= set(vars(module)) | set(vars(builtins))
    for value in vars(module).values():
        if callable(value) and getattr(value, "__module__", None) == module.__name__:
            # Future annotations must also resolve without injecting locals
            # from the monolithic governance module.
            typing.get_type_hints(value)


@pytest.mark.parametrize("legacy,names,target", [
    ("contextual_regime_research.py", ("_safe_div", "_fast_asset_frame_from_frames"), "features/hourly.py"),
    ("regime_mechanism_search.py", ("_safe_div", "_join_context_from_tables"), "features/context.py"),
    ("research_experiment.py", ("normalize_frame", "classify_regimes"), "features/regimes.py"),
    ("short_70k_causal_ranker.py", ("_features",), "strategies/short_features.py"),
    ("long_50k_trade_autopsy.py", ("_choice_masks",), "strategies/long_core.py"),
])
def test_extracted_equations_are_identical_to_preserved_legacy(legacy, names, target):
    def functions(path):
        return {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(node, ast.FunctionDef)}
    before = functions(ROOT / "analysis/strategy_factory" / legacy)
    after = functions(ROOT / "research" / target)
    assert all(before[name] == after[name] for name in names)
