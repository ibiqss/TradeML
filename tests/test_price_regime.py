"""Regime context correctness, not profitable-strategy or shadow acceptance."""
import json

import numpy as np
import pandas as pd
import pytest

from research.features.price_regime import KIND, FIELDS, HISTORY, contract, contract_hash, numeric_regimes, derive
from research.features.market_context import join_context
from research.execution.context_inputs import required_sources, _availability_policies, attach_context
from research.validation.regime_reference import reference_regimes
from research.validation.rule_reference import reference_context_join
from tests.test_market_context_pipeline import binding, source, context_program
from tests.test_rule_program_pipeline import frame, rule_plan


def native(n=2600):
    t = np.arange(n)
    rng = np.random.default_rng(871)
    ret = .001 * np.sin(t/190) + rng.normal(0, .001, n) * np.where(t%700 > 650, 9., 1.)
    dates = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    return source(dates, 100*np.exp(np.cumsum(ret)))


def regime_binding(field="regime_code", symbol="BTC", availability="observed"):
    return binding(KIND, symbol, field, availability, age=3600)


def test_full_mask_matches_independent_native_arithmetic_and_all_six_states():
    table = native()
    actual, oracle = numeric_regimes(table), reference_regimes(table)
    pd.testing.assert_frame_equal(actual[list(FIELDS)], oracle)
    assert set(actual.regime_code.dropna()) == set(range(6))
    assert actual.regime_code.iloc[:744].isna().all()
    assert actual.regime_code.iloc[744:].notna().all()
    assert contract()["fitted"] is False


@pytest.mark.parametrize("cut", [0, 1, 743, 744, 745, 1000, 2300])
def test_prefix_and_suffix_changes_do_not_rewrite_past_values_or_hashes(cut):
    table = native()
    full = derive(table, "regime_code")
    prefix = derive(table.iloc[:cut], "regime_code")
    pd.testing.assert_frame_equal(prefix, full.iloc[:cut], check_dtype=cut != 0)
    changed = table.copy()
    changed.loc[cut:, "value"] *= 11.
    pd.testing.assert_frame_equal(derive(changed, "regime_code").iloc[:cut], full.iloc[:cut])


@pytest.mark.parametrize("problem", ["gap", "offgrid", "nan", "zero", "bool"])
def test_invalid_window_unknown_until_full_history_recovers(problem):
    table = native(1900)
    if problem == "gap":
        table = table.drop(index=900).reset_index(drop=True)
    elif problem == "offgrid":
        table.loc[900, "observed_at"] += pd.Timedelta(seconds=1)
        table.loc[900, "available_at"] += pd.Timedelta(seconds=1)
    else:
        table["value"] = table.value.astype(object)
        table.loc[900, "value"] = {"nan": np.nan, "zero": 0., "bool": True}[problem]
    values = numeric_regimes(table)
    assert values.regime_code.iloc[900:1643].isna().all()
    assert values.regime_code.iloc[1645:].notna().all()
    pd.testing.assert_frame_equal(values[list(FIELDS)], reference_regimes(table))


def test_flat_prices_and_empty_source_unknown_not_neutral():
    table = native(900)
    table.value = 100.
    assert numeric_regimes(table).regime_code.isna().all()
    assert derive(table.iloc[:0], "regime_code").empty


def test_all_dependency_receipts_and_proofs_are_required_with_nanosecond_precision():
    table = native(1800)
    receipt = table.observed_at.iloc[1200] + pd.Timedelta(nanoseconds=37)
    table.loc[500, "available_at"] = receipt
    table.loc[500, "proven"] = False
    result = derive(table, "regime_code")
    assert result.available_at.iloc[900] == receipt
    assert not result.proven.iloc[900]
    assert result.proven.iloc[1245]
    assert result.available_at.iloc[1245] == table.observed_at.iloc[1245]


def test_bounded_runtime_history_has_identical_current_value_and_provenance():
    table = native(1200)
    full = derive(table, "regime_code")
    bounded = derive(table.iloc[-HISTORY:], "regime_code")
    assert bounded.iloc[-1].to_dict() == full.iloc[-1].to_dict()
    changed = table.copy()
    changed.loc[0, "available_at"] = table.observed_at.iloc[-1] + pd.Timedelta(days=2)
    changed.loc[0, "proven"] = False
    assert derive(changed, "regime_code").iloc[-1].to_dict() == full.iloc[-1].to_dict()


def test_native_peer_computation_precedes_asof_join_and_unknown_blocks():
    table = native(1000)
    raw = frame(80)
    raw.index = pd.date_range(table.observed_at.iloc[820], periods=80, freq="h")
    clocks = pd.Series(raw.index+pd.Timedelta(hours=1), index=raw.index)
    table.available_at += pd.Timedelta(seconds=10)
    contexts = dict(btc_state=regime_binding())
    sources = {("ohlcv_1h", "BTC", "close"): table}
    result = join_context(contexts, "SOL", raw, clocks, sources)
    oracle = reference_context_join(contexts, "SOL", raw, clocks, sources)
    pd.testing.assert_frame_equal(result, oracle)
    assert result.attrs == oracle.attrs
    expected = numeric_regimes(table).regime_code.iloc[820:900].to_numpy()
    np.testing.assert_array_equal(result.btc_state, expected)
    # The same native states are independent of recipient cadence/history.
    alternate = join_context(contexts, "SOL", raw.iloc[::3], clocks.iloc[::3], sources)
    np.testing.assert_array_equal(alternate.btc_state, result.btc_state.iloc[::3])
    table.loc[850, "value"] = np.nan
    result = join_context(contexts, "SOL", raw, clocks, sources)
    assert result.btc_state.iloc[30:].isna().all()


def test_raw_source_binding_deduplicates_and_cannot_accept_precomputed_labels():
    p = context_program(btc_state=regime_binding(), btc_direction=regime_binding("direction_code"),
                        self_state=regime_binding(symbol="SELF"))
    assert required_sources(p, ["SOL"]) == [("ohlcv_1h", "BTC", "close"), ("ohlcv_1h", "SOL", "close")]
    p["context"]["btc_direction"]["availability"] = "diagnostic"
    with pytest.raises(ValueError, match="conflicting"):
        _availability_policies(p, ["SOL"])
    with pytest.raises(ValueError, match="exact registered source"):
        attach_context(p, {"SOL": frame(1)}, {}, {(KIND, "BTC", "regime_code"): native(1)})


def registered_regime_plan(root, diagnostic=False):
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from live_trading.core.reference_market_store import ReferenceMarketStore
    plan = rule_plan(root)
    raw = pd.read_parquet(root/"SOL_ohlcv_1h.parquet")
    table = native(1116)
    dates = pd.date_range(raw.timestamp.iloc[0]-pd.Timedelta(hours=900), periods=len(table), freq="h")
    prices = pd.DataFrame(dict(timestamp=dates, open=table.value, high=table.value*1.01,
                              low=table.value*.99, close=table.value, volume=1.))
    prices.to_parquet(root/"BTC.parquet", index=False)
    ref = dict(path="BTC.parquet", sha256=gov.file_hash(root/"BTC.parquet"), role="context", input_kind="ohlcv_1h", symbol="BTC")
    if not diagnostic:
        capture = ReferenceMarketStore(root/"regime.sqlite3")
        capture.record_many([("candle_1h", "BTCUSDT", row.timestamp.isoformat(),
                              (row.timestamp+pd.Timedelta(hours=1)).isoformat(),
                              {k:float(getattr(row,k)) for k in ("open","high","low","close","volume")})
                             for row in prices.itertuples(index=False)])
        capture.snapshot(root/"regime_snapshot.sqlite3")
        proof = dict(path="regime_snapshot.sqlite3", sha256=gov.file_hash(root/"regime_snapshot.sqlite3"))
        ref["context_receipt_artifact"] = proof
        plan["inputs"].append(dict(proof, role="context", input_kind="observed_market_context"))
    plan["inputs"].append(ref)
    p = context_program(btc_state=regime_binding(availability="diagnostic" if diagnostic else "observed"))
    p["setup"] = dict(left={"field":"btc_state"}, op="ge", right={"value":0})
    (root/"program.json").write_text(json.dumps(p), encoding="utf-8")
    return bind_rule_plan(plan, root, dict(path="program.json", sha256=gov.file_hash(root/"program.json")), plan["execution"]["profile_artifact"])


@pytest.mark.parametrize("diagnostic", [False, True])
def test_registered_prepare_and_independent_full_decision_evidence(tmp_path, diagnostic):
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    from research.validation.rule_evidence import comparison
    plan = registered_regime_plan(tmp_path, diagnostic)
    prepared = prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))
    assert prepared[1]["SOL"].btc_state.notna().all()
    spec = plan["trial_specs"][0]["parameters"]["market_context_contract"]["price_regime"]
    assert spec == dict(specification=contract(), sha256=contract_hash())
    result = comparison(tmp_path, plan)
    assert result["mismatches"] == 0
    assert result["observed_availability"] is not diagnostic


def test_calendar_blocks_transport_raw_closes_then_recompute_regime():
    from research.validation.context_blocks import block_context_sources
    table = native(1600)
    clock = pd.DatetimeIndex(table.observed_at.iloc[800:1400]) - pd.Timedelta(hours=1)
    moved = block_context_sources({("ohlcv_1h", "BTC", "close"):table}, clock, clock, [0, 300], 300,
                                 {"BTC":[2., 7.]}, warmup_hours=744)[("ohlcv_1h", "BTC", "close")]
    assert len(moved) == 1344
    values = numeric_regimes(moved)
    pd.testing.assert_frame_equal(values[list(FIELDS)], reference_regimes(moved))
    assert values.regime_code.iloc[744:].notna().all()
    # A changed block boundary changes the raw volatility path, not frozen tags.
    old = numeric_regimes(table).regime_code.iloc[1100:1124].to_numpy()
    assert not np.array_equal(values.regime_code.iloc[1044:1068].to_numpy(), old)


def test_registered_mc_keeps_regime_warmup_and_runs_existing_wallet(tmp_path, monkeypatch):
    from tests.test_market_context_pipeline import lock_fixture_controls
    from research.execution.rule_execution import prepare
    from research.execution.registered_inputs import verify_registered_inputs
    from research.execution import context_inputs
    from research.validation.rule_controls import run_case
    plan = lock_fixture_controls(registered_regime_plan(tmp_path), tmp_path)
    prepared = prepare(plan, verify_registered_inputs(tmp_path, plan["inputs"]))
    seen = []
    original = context_inputs.attach_context

    def capture(*args):
        joined = original(*args)
        seen.append(joined["SOL"].btc_state)
        return joined

    monkeypatch.setattr(context_inputs, "attach_context", capture)
    case = next(c for c in plan["rule_gate_protocol"]["cases"] if c["kind"] == "monte_carlo")
    result = run_case(plan, prepared, case)
    assert seen and seen[0].notna().all()
    assert result["metrics"]["closed_trades"] > 0
    assert result["scientific_status"] == "NOT_VALIDATED"


def test_runtime_adapter_uses_collector_history_not_precomputed_tags(tmp_path):
    import hashlib
    from analysis.strategy_factory import research_governance as gov
    from analysis.strategy_factory.rule_plan import bind_rule_plan
    from research.execution.rule_release import create_profile
    from live_trading.strategies.declarative import RuleProgramAdapter
    from tests.test_economic_backtrader import profile
    plan = registered_regime_plan(tmp_path)
    p = json.loads((tmp_path/"program.json").read_text(encoding="utf-8"))
    risk = create_profile(profile(), p, plan["execution"]["profile_id"])
    (tmp_path/"release.json").write_text(json.dumps(risk), encoding="utf-8")
    plan = bind_rule_plan(plan, tmp_path, plan["execution"]["program_artifact"],
                         dict(path="release.json", sha256=gov.file_hash(tmp_path/"release.json")))
    bundle = dict(candidate_id=plan["candidate_id"], candidate_version=plan["candidate_version"],
        blueprint_hash=plan["strategy_identity"]["blueprint_hash"], execution_profile=risk,
        strategy_parameters=plan["trial_specs"][0]["parameters"], side="LONG", timeframe="1h", symbols=["SOL"], component="fixture")
    adapter = RuleProgramAdapter(tmp_path, bundle)
    table = pd.read_parquet(tmp_path/"SOL_ohlcv_1h.parquet").iloc[-8:]
    raw = table.set_index("timestamp")[["open","high","low","close","volume"]]
    raw.attrs["rule_receipt_records"] = tuple(dict(bar_open=row.timestamp.isoformat(), available_at=row.available_at.isoformat(),
        source_hash=hashlib.sha256(json.dumps([float(getattr(row,k)) for k in ("open","high","low","close","volume")],
                                             separators=(",", ":")).encode()).hexdigest(), revision=0) for row in table.itertuples(index=False))
    now = raw.index[-1]+pd.Timedelta(hours=1)
    assert adapter.analyze_closed(raw, "SOL", decision_at=now).signal is None
    result = adapter.analyze_closed(raw, "SOL", decision_at=now, context_capture=(tmp_path/"regime_snapshot.sqlite3").read_bytes())
    assert result.signal == "LONG"
    assert result.metadata["market_context"]["btc_state"]["proven"]
    assert not result.metadata["execution_allowed"]
