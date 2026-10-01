"""Small generative checks for identity and fail-closed pipeline invariants."""

import math

import pytest
from hypothesis import given, strategies as st

from analysis.pipeline_contracts import PIPELINE_STATUSES, canonical_hash, status_transition_allowed


pytestmark = pytest.mark.unit


_json_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10_000, max_value=10_000),
    st.text(max_size=32),
)
_json_values = st.recursive(
    _json_scalars,
    lambda children: st.one_of(
        st.lists(children, max_size=6),
        st.dictionaries(st.text(min_size=1, max_size=16), children, max_size=6),
    ),
    max_leaves=24,
)


def _reverse_mappings(value):
    if isinstance(value, dict):
        return {key: _reverse_mappings(item) for key, item in reversed(list(value.items()))}
    if isinstance(value, list):
        return [_reverse_mappings(item) for item in value]
    return value


@given(st.dictionaries(st.text(min_size=1, max_size=16), _json_values, max_size=12))
def test_canonical_hash_is_invariant_to_mapping_insertion_order(payload):
    """Contract identities must not depend on how equivalent mappings were built."""

    reordered = _reverse_mappings(payload)
    assert canonical_hash(payload) == canonical_hash(reordered)


@given(st.floats(allow_nan=False, allow_infinity=False, width=64))
def test_canonical_hash_accepts_finite_float_values(value):
    assert len(canonical_hash({"value": value})) == 64


@given(st.sampled_from([float("nan"), float("inf"), float("-inf")]))
def test_canonical_hash_rejects_every_non_finite_float(value):
    with pytest.raises(ValueError):
        canonical_hash({"value": value})
    assert not math.isfinite(value)


_unknown_state = st.text(max_size=32).filter(lambda state: state not in PIPELINE_STATUSES)


@given(_unknown_state, st.one_of(_unknown_state, st.sampled_from(tuple(PIPELINE_STATUSES))))
def test_unknown_current_pipeline_states_cannot_open_transitions(state, target):
    assert status_transition_allowed(state, target) is False


@given(_unknown_state)
def test_unknown_pipeline_states_cannot_self_transition(state):
    assert status_transition_allowed(state, state) is False


@given(st.sampled_from(tuple(PIPELINE_STATUSES)), _unknown_state)
def test_unknown_target_pipeline_states_cannot_open_transitions(state, target):
    assert status_transition_allowed(state, target) is False
