import pandas as pd
import pytest

from research.validation.financial_portfolio_blocks import block_inputs,sampled_starts
from research.execution.economic_backtrader import run_economic_engine
from tests.test_economic_backtrader import inputs, profile


def test_joint_block_join_preserves_price_shapes_actual_funding_offsets_and_open_lifecycle():
    frames, marks = inputs(12)
    t = frames["SOL"].index
    event = dict(symbol="SOL",timestamp=t[1]+pd.Timedelta(milliseconds=7),funding_rate=.001,mark_price=100.)
    raw, mark, funding = block_inputs(frames,marks,[event],[0,0,0],4,12)
    assert len(raw["SOL"]) == 12
    assert len(funding) == 3
    assert all(e["timestamp"].microsecond == 7000 for e in funding)
    assert all(e["funding_rate"] == .001 for e in funding)
    # The first trade crosses a block join and retains its original duration;
    # restarting independent engines for blocks would lose this ownership.
    result = run_economic_engine(raw,mark,funding,profile(),side="LONG",delay=0,horizon=5,
        extensions=None,loss_pause=False,legacy_reservations=False,exit_mode="next_open",cost_bps=20.)
    assert result["trades"][0]["entry_time"] == t[1].isoformat()
    assert result["trades"][0]["exit_time"] == t[6].isoformat()
    assert result["trades"][0]["funding_pnl_usdt"] == pytest.approx(-.1)


@pytest.mark.parametrize("starts", [[-1,0,0],[10,0,0],[True,0,0],[0,0]])
def test_malformed_block_schedule_fails_closed(starts):
    frames,marks = inputs(12)
    with pytest.raises(ValueError):
        block_inputs(frames,marks,[],starts,4,12)


def test_scale_linking_applies_identically_to_trade_mark_and_funding_prices():
    frames,marks = inputs(12)
    frames["SOL"].loc[frames["SOL"].index[4:], ["open","high","low","close"]] *= 2
    marks["SOL"].loc[marks["SOL"].index[4:], ["open","high","low","close"]] *= 2
    event = dict(symbol="SOL",timestamp=frames["SOL"].index[5],funding_rate=.001,mark_price=200.)
    raw,mark,funding = block_inputs(frames,marks,[event],[0,4,8],4,12)
    assert raw["SOL"].open.iloc[4] == 100.
    assert mark["SOL"].open.iloc[4] == 100.
    assert funding[0]["mark_price"] == 100.


def test_real_calendar_schedule_preserves_weekday_hour_and_funding_phase():
    import random
    starts = sampled_starts(504,168,336,random.Random(42))
    assert all(i%168 == 0 for i in starts)
    frames,marks = inputs(504)
    clock = frames["SOL"].index
    events = [dict(symbol="SOL",timestamp=stamp+pd.Timedelta(milliseconds=3),funding_rate=.001,mark_price=100.)
        for stamp in clock if stamp.hour in (0,8,16)]
    _,_,funding = block_inputs(frames,marks,events,starts,168,336)
    assert len(funding) == 42
    assert all(e["timestamp"].hour in (0,8,16) and e["timestamp"].microsecond == 3000 for e in funding)


@pytest.mark.parametrize("block",[True,0,24,169])
def test_phase_sampling_rejects_nonweekly_or_malformed_blocks(block):
    import random
    with pytest.raises(ValueError):
        sampled_starts(504,block,336,random.Random(42))
