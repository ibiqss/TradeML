import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from analysis.strategy_factory.ranker_reference import raw_features, reference_predict, reference_trades


def test_independent_tree_traversal_matches_numeric_model():
    x = np.random.default_rng(17).normal(size=(240, 4))
    x[::9, 1] = np.nan
    y = x[:, 0] ** 2 - x[:, 2]
    model = HistGradientBoostingRegressor(max_iter=12, random_state=7).fit(x, y)
    np.testing.assert_allclose(reference_predict(model, x), model.predict(x), atol=1e-12)


def test_reference_horizon_and_duplicate_lifecycle():
    idx = pd.date_range('2025-01-01', periods=12, freq='h', tz='UTC')
    frame = pd.DataFrame({'open':100., 'close':99.}, index=idx)
    rows = reference_trades(frame, np.ones(12, dtype=bool), 2, horizon=3)
    assert len(rows) == 2
    assert rows[0]['entry_time'] == idx[3].isoformat()
    assert rows[0]['exit_time'] == idx[5].isoformat()
    assert rows[0]['net_return_bps'] == 80.


def test_reference_refuses_missing_candle():
    idx = pd.date_range('2025-01-01', periods=8, freq='h', tz='UTC').delete(2)
    frame = pd.DataFrame({'open':100., 'close':99.}, index=idx)
    assert reference_trades(frame, [True]+[False]*6, 0, horizon=3) == []


def test_acceptance_uses_registered_purge_and_embargo():
    from tools.run_registered_acceptance import training_mask
    idx = pd.date_range('2025-01-01', periods=300, freq='h', tz='UTC')
    plan = {'split': {'purge_bars': 100, 'embargo_bars': 1}}
    mask = training_mask(idx, idx[0], idx[200], plan)
    assert idx[mask].max() == idx[97]
    plan['split']['embargo_bars'] = 3
    assert idx[training_mask(idx, idx[0], idx[200], plan)].max() == idx[95]


def test_raw_reference_prefix_and_range_contract(monkeypatch, tmp_path):
    idx = pd.date_range('2025-01-01', periods=420, freq='h', tz='UTC')
    c = 100 + np.arange(len(idx)) * .3 + np.sin(np.arange(len(idx)))
    prices = pd.DataFrame(dict(timestamp=idx, open=c, high=c+.1, low=c-.1,
                               close=c, volume=100., taker_buy_volume=60.))
    micro = pd.DataFrame(dict(timestamp=idx, agg_large_delta_quote_10k=5.,
                              agg_trade_quote_volume=100., agg_large_delta_quote_50k=2.,
                              agg_large_sell_quote_50k=10.))
    oi = pd.DataFrame(dict(timestamp=idx, open_interest=1000.+np.arange(len(idx))))
    funding = pd.DataFrame(dict(timestamp=idx[::8], funding_rate=.0001))
    def read(path):
        name = str(path)
        if 'aggtrades' in name:
            return micro.copy()
        if 'funding' in name:
            return funding.copy()
        if 'metrics' in name or 'open_interest' in name:
            return oi.copy()
        return prices.copy()
    monkeypatch.setattr(pd, 'read_parquet', read)
    full, labels = raw_features(tmp_path, ('BTC',))
    prefix, prefix_labels = raw_features(tmp_path, ('BTC',), available_at=idx[360])
    pd.testing.assert_frame_equal(full['BTC'].iloc[:360], prefix['BTC'])
    pd.testing.assert_series_equal(labels['BTC'].iloc[:360], prefix_labels['BTC'])
    assert full['BTC'].range_position48.dropna().between(0, 1).all()
