"""Read-only explanation of tree-boundary disagreements; never fits a model."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.strategy_factory.ranker_reference import raw_features, reference_predict
from analysis.strategy_factory.regime_mechanism_search import _load_frames
from analysis.strategy_factory.short_70k_active_mechanism_expansion import _prep
from analysis.strategy_factory.short_70k_causal_ranker import _features


def inspect(directory):
    directory = Path(directory)
    frames = _load_frames(('BTC','ETH','SOL'), ROOT/'data/historical', ROOT/'data/microstructure', ROOT/'data/futures_context', allow_derived_oi=True)
    independent, _ = raw_features(ROOT)
    results = {}
    for symbol, frame in frames.items():
        saved = json.loads((directory/f'model_{symbol}.json').read_text())
        trees = [np.rec.fromarrays(list(t.values()), names=list(t)) for t in saved['trees']]
        model = SimpleNamespace(_baseline_prediction=np.array(saved['baseline_prediction']), _predictors=[[SimpleNamespace(nodes=t)] for t in trees])
        x = _features(_prep(frame, symbol)).fillna(saved['medians']).fillna(0.)
        y = independent[symbol].reindex(index=x.index, columns=x.columns).fillna(saved['medians']).fillna(0.)
        delta = np.abs(reference_predict(model,x)-reference_predict(model,y))
        examples = []
        for pos in np.flatnonzero(delta > 1e-8)[:8]:
            for ti, nodes in enumerate(trees):
                at = 0
                while not nodes[at]['is_leaf']:
                    n = nodes[at]
                    feature = int(n['feature_idx'])
                    a, b = float(x.iloc[pos,feature]), float(y.iloc[pos,feature])
                    threshold = float(n['num_threshold'])
                    if (a <= threshold) != (b <= threshold):
                        examples.append(dict(time=x.index[pos].isoformat(), score_difference=float(delta[pos]), tree=ti, feature=x.columns[feature], canonical=a, reference=b, boundary=threshold))
                        break
                    at = int(n['left'] if a <= threshold else n['right'])
                else:
                    continue
                break
        results[symbol] = dict(score_differences=int((delta>1e-8).sum()), examples=examples)
    return results


if __name__ == '__main__':
    print(json.dumps(inspect(sys.argv[1]), indent=2))
