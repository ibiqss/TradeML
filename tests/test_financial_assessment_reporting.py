import copy

import pytest

from analysis.strategy_factory import registered_financial_assessment_reporting as reporting


def fixture(monkeypatch):
    proof_ref = dict(path="comparison.json",sha256="a"*64)
    result_ref = dict(path="result.json",sha256="b"*64)
    execution_ref = dict(path="execution.json",sha256="c"*64)
    values = dict(comparison=dict(registration={},selected_result=result_ref),
        result=dict(execution_artifacts=dict(execution=execution_ref)),
        execution=dict(strategy_identity_hash="identity",economic_engine_result=dict(economic_input_hash="input")))
    monkeypatch.setattr(reporting.gov,"_read_verified_json",lambda root,ref: values[ref["path"].split(".")[0]])
    monkeypatch.setattr(reporting.runner,"_canonical_registration",lambda *_: dict(plan=dict(strategy_identity=dict(identity_hash="identity"))))
    return proof_ref,values


def test_followup_binds_exact_selected_strategy_and_financial_input(monkeypatch):
    ref,values = fixture(monkeypatch)
    proof,plan = reporting._followup(".",ref,"identity",dict(economic_input_hash="input"))
    assert proof is values["comparison"]
    assert plan["strategy_identity"]["identity_hash"] == "identity"


@pytest.mark.parametrize("field,wrong",[("strategy_identity_hash","other"),("economic_input_hash","other")])
def test_relabelled_or_different_financial_source_is_rejected(monkeypatch,field,wrong):
    ref,values = fixture(monkeypatch)
    if field == "economic_input_hash":
        values["execution"]["economic_engine_result"][field] = wrong
    else:
        values["execution"][field] = wrong
    with pytest.raises(ValueError,match="same selected financial input"):
        reporting._followup(".",ref,"identity",dict(economic_input_hash="input"))


def test_different_registered_strategy_is_not_an_accepted_followup(monkeypatch):
    ref,_ = fixture(monkeypatch)
    with pytest.raises(ValueError,match="different strategy identity"):
        reporting._followup(".",ref,"other",dict(economic_input_hash="input"))


@pytest.mark.parametrize("bad",[True,float("nan"),float("inf")])
def test_percentile_comparison_rejects_nonfinite_and_booleans(bad):
    assert reporting.math_isclose(bad,1.) is False


def test_percentile_comparison_accepts_only_declared_small_numeric_tolerance():
    assert reporting.math_isclose(1.,1.+1e-10) is True
    assert reporting.math_isclose(1.,1.01) is False
