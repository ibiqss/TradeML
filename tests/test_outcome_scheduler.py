import pytest
from analysis.strategy_factory.outcome_scheduler import closed_loss_window


def event(s,o,p=-100,symbol='BTC'):
    return dict(symbol=symbol,signal_available_at=f'2026-01-01T{s:02d}:00:00+00:00',
                entry_time=f'2026-01-01T{s:02d}:00:00+00:00',
                outcome_available_at=f'2026-01-01T{o:02d}:00:00+00:00',net_return_bps=p)


def test_future_loss_cannot_pause_earlier_signal():
    rows=[event(0,10),event(1,11,symbol='ETH'),event(5,12,symbol='SOL')]
    assert len(closed_loss_window(rows)[0])==3


def test_simultaneous_losses_release_before_new_signal():
    rows=[event(0,10),event(1,10,symbol='ETH'),event(10,12,symbol='SOL')]
    kept,diag=closed_loss_window(rows)
    assert len(kept)==2 and len(diag['rejected'])==1


def test_rejected_loss_never_affects_future_pause():
    rows=[event(0,1),event(1,2,symbol='ETH'),event(2,4,symbol='SOL'),event(5,6)]
    kept,diag=closed_loss_window(rows,pause_hours=2)
    assert [r['signal_available_at'][11:13] for r in kept]==['00','01','05']


@pytest.mark.parametrize('field',['signal_available_at','outcome_available_at'])
def test_missing_explicit_times_rejected(field):
    r=event(0,1); del r[field]
    with pytest.raises(KeyError): closed_loss_window([r])


def test_duplicate_and_nan_rejected():
    with pytest.raises(ValueError,match='Duplicate'): closed_loss_window([event(0,1),event(0,1)])
    with pytest.raises(ValueError,match='Non-finite'): closed_loss_window([event(0,1,float('nan'))])


def test_costs_change_loss_pause_not_just_final_pnl():
    rows=[event(0,1,10),event(1,2,10,symbol='ETH'),event(2,3,50,symbol='SOL')]
    assert len(closed_loss_window(rows)[0])==3
    assert len(closed_loss_window(rows,extra_cost_bps=30)[0])==2
