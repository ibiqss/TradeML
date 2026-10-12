"""The lean Backtrader drop-in must reproduce the Backtrader engine exactly, and say so loudly when it does not."""
import pytest

from research.execution import economic_backtrader as eb, lean_backtrader
from tests.test_economic_backtrader import execute, inputs


def test_twin_runs_the_same_source_on_the_lean_namespace():
    twin = lean_backtrader.twin()
    assert twin._ENGINE_BACKEND == "lean" and eb._ENGINE_BACKEND == "backtrader"
    assert twin.bt is lean_backtrader.bt and twin.EconomicStrategy is not eb.EconomicStrategy
    assert twin.EconomicBroker.__mro__[1] is eb.EconomicBroker.__mro__[1]  # Backtrader's own BackBroker


def test_lean_and_backtrader_outputs_are_identical_including_order_refs(monkeypatch):
    frames, marks = inputs(30)
    t = frames["SOL"].index
    frames["SOL"].loc[t[10], "setup"] = 1
    marks["SOL"].loc[t[12], "low"] = 95.
    events = [dict(symbol="SOL", timestamp=t[2], funding_rate=.001, mark_price=100.)]
    monkeypatch.setenv("TRADEBOTU_ENGINE", "lean")
    lean = execute(frames, marks, events)
    monkeypatch.setenv("TRADEBOTU_ENGINE", "backtrader")
    reference = execute(frames, marks, events)
    lean.pop("trades"), reference.pop("trades")  # entry_ref: process-global order counter
    lean.pop("funding_cash_events"), reference.pop("funding_cash_events")
    assert eb._same_output(lean, reference)
    monkeypatch.setenv("TRADEBOTU_ENGINE", "verify")
    execute(frames, marks, events)  # runs both from the same order ref and compares everything


def test_verify_mode_rejects_any_difference(monkeypatch):
    frames, marks = inputs()
    twin = lean_backtrader.twin()
    real = twin._run_economic_engine

    def tampered(*args, **kwargs):
        output = real(*args, **kwargs)
        output["final_cash_usdt"] += 1e-12
        return output

    monkeypatch.setattr(twin, "_run_economic_engine", tampered)
    monkeypatch.setenv("TRADEBOTU_ENGINE", "verify")
    with pytest.raises(RuntimeError, match="lean engine output differs"):
        execute(frames, marks)


def test_outside_the_lean_scope_falls_back_to_backtrader(monkeypatch):
    frames, marks = inputs()
    twin = lean_backtrader.twin()

    def unsupported(*args, **kwargs):
        raise ValueError(lean_backtrader.UNSUPPORTED + "synthetic capability gap")

    monkeypatch.setattr(twin, "_run_economic_engine", unsupported)
    monkeypatch.setenv("TRADEBOTU_ENGINE", "lean")
    assert len(execute(frames, marks)["trades"]) == 1


def test_same_output_is_type_strict():
    assert eb._same_output(dict(a=[1.0, float("nan")]), dict(a=[1.0, float("nan")]))
    assert not eb._same_output(dict(a=1), dict(a=1.0))
    assert not eb._same_output([1, 2], [1, 2, 3])
